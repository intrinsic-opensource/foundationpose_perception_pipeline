#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hermetic CPU-only unit tests for `cad_seg` core (templates, AMG, and multi-cue scoring)."""

from __future__ import annotations

import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from foundationpose_perception_pipeline.inference.cad_seg import (
    CadTemplateBank,
    SceneProposals,
    build_or_load_template_bank,
    generate_scene_proposals,
    icosphere_viewpoints,
    prefilter_by_3d_extent,
    prepare_masked_crops,
    render_cad_templates,
    sample_depth_filtered_grid,
    score_proposals_for_cad,
)


def _make_box_mesh_mm(sx: float, sy: float, sz: float) -> tuple[np.ndarray, np.ndarray]:
    """Create a closed outward-oriented rectangular box mesh centered at origin in mm."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    vertices = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _make_cylinder_mesh_mm(
    radius_mm: float,
    height_mm: float,
    *,
    segments: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a closed cylinder mesh centered at origin in mm."""
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False, dtype=np.float32)
    xs = radius_mm * np.cos(angles)
    ys = radius_mm * np.sin(angles)
    hz = height_mm * 0.5

    bottom_ring = np.stack([xs, ys, np.full_like(xs, -hz)], axis=-1)
    top_ring = np.stack([xs, ys, np.full_like(xs, hz)], axis=-1)
    centers = np.array([[0.0, 0.0, -hz], [0.0, 0.0, hz]], dtype=np.float32)
    vertices = np.concatenate([bottom_ring, top_ring, centers], axis=0)

    bottom_center = 2 * segments
    top_center = 2 * segments + 1
    faces: list[tuple[int, int, int]] = []
    for i in range(segments):
        nxt = (i + 1) % segments
        b0, b1 = i, nxt
        t0, t1 = segments + i, segments + nxt
        faces.append((b0, b1, t1))
        faces.append((b0, t1, t0))
        faces.append((bottom_center, b1, b0))
        faces.append((top_center, t0, t1))
    return vertices, np.asarray(faces, dtype=np.int32)


def _make_dense_uv_sphere_mm(radius_mm: float, stacks: int = 90, slices: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Create a high-poly UV sphere (>15k faces) to exercise vertex-clustering decimation."""
    phi = np.linspace(0.05, math.pi - 0.05, stacks, dtype=np.float32)
    theta = np.linspace(0.0, 2.0 * math.pi, slices, endpoint=False, dtype=np.float32)
    pp, tt = np.meshgrid(phi, theta, indexing="ij")
    x = radius_mm * np.sin(pp) * np.cos(tt)
    y = radius_mm * np.sin(pp) * np.sin(tt)
    z = radius_mm * np.cos(pp)
    vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=-1)

    faces: list[tuple[int, int, int]] = []
    for r in range(stacks - 1):
        for c in range(slices):
            nc = (c + 1) % slices
            v00 = r * slices + c
            v01 = r * slices + nc
            v10 = (r + 1) * slices + c
            v11 = (r + 1) * slices + nc
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
    return vertices, np.asarray(faces, dtype=np.int32)


def _deterministic_crop_encoder(
    crops_nchw: np.ndarray,
    *,
    patch_grid: int = 16,
    embed_dim: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight deterministic stand-in for DINOv2 capturing per-patch RGB & energy stats."""
    batch, _, height, width = crops_nchw.shape
    ph = height // patch_grid
    pw = width // patch_grid
    # Reshape into (B, 3, G, ph, G, pw) -> per-patch mean/std/spatial descriptors.
    trimmed = crops_nchw[:, :, : patch_grid * ph, : patch_grid * pw]
    blocks = trimmed.reshape(batch, 3, patch_grid, ph, patch_grid, pw)
    patch_mean = blocks.mean(axis=(3, 5)).transpose(0, 2, 3, 1).reshape(batch, patch_grid * patch_grid, 3)
    patch_std = blocks.std(axis=(3, 5)).transpose(0, 2, 3, 1).reshape(batch, patch_grid * patch_grid, 3)
    patch_abs = np.abs(blocks).mean(axis=(3, 5)).transpose(0, 2, 3, 1).reshape(batch, patch_grid * patch_grid, 3)
    patch_sq = (blocks * blocks).mean(axis=(3, 5)).transpose(0, 2, 3, 1).reshape(batch, patch_grid * patch_grid, 3)

    # Pad up to embed_dim with channel cross-terms so distinct RGB appearances separate cleanly.
    rg = patch_mean[:, :, 0:1] - patch_mean[:, :, 1:2]
    gb = patch_mean[:, :, 1:2] - patch_mean[:, :, 2:3]
    br = patch_mean[:, :, 2:3] - patch_mean[:, :, 0:1]
    luma = patch_mean.mean(axis=-1, keepdims=True)
    raw_patches = np.concatenate([patch_mean, patch_std, patch_abs, patch_sq, rg, gb, br, luma], axis=-1)
    patch_tokens = raw_patches[:, :, :embed_dim].astype(np.float32)

    cls_raw = np.concatenate(
        [
            crops_nchw.mean(axis=(2, 3)),
            crops_nchw.std(axis=(2, 3)),
            np.abs(crops_nchw).mean(axis=(2, 3)),
            (crops_nchw * crops_nchw).mean(axis=(2, 3)),
            patch_tokens.mean(axis=1)[:, -4:],
        ],
        axis=-1,
    )[:, :embed_dim].astype(np.float32)

    cls_tokens = cls_raw / np.maximum(np.linalg.norm(cls_raw, axis=-1, keepdims=True), 1e-8)
    patch_tokens = patch_tokens / np.maximum(np.linalg.norm(patch_tokens, axis=-1, keepdims=True), 1e-8)
    return cls_tokens, patch_tokens


class TemplatesTest(unittest.TestCase):
    def test_icosphere_viewpoints_counts_and_unit_norms(self) -> None:
        v0 = icosphere_viewpoints(0)
        v1 = icosphere_viewpoints(1)
        v2 = icosphere_viewpoints(2)
        self.assertEqual(v0.shape, (12, 3))
        self.assertEqual(v1.shape, (42, 3))
        self.assertEqual(v2.shape, (162, 3))
        self.assertEqual(v1.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(v1, axis=1), 1.0, atol=1e-5)
        # All 42 viewpoints must be distinct.
        dots = v1 @ v1.T
        np.fill_diagonal(dots, -1.0)
        self.assertLess(float(dots.max()), 0.99)
        with self.assertRaises(ValueError):
            icosphere_viewpoints(-1)

    def test_render_cad_templates_cube_and_cylinder_geometry(self) -> None:
        cube_v, cube_f = _make_box_mesh_mm(100.0, 100.0, 100.0)
        rgb, masks, extents_m, diameter_m = render_cad_templates(cube_v, cube_f, num_views=42, image_size=128)
        self.assertEqual(rgb.shape, (42, 128, 128, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(masks.shape, (42, 128, 128))
        self.assertEqual(masks.dtype, bool)
        np.testing.assert_allclose(extents_m, [0.1, 0.1, 0.1], atol=1e-4)
        self.assertAlmostEqual(diameter_m, math.sqrt(3.0) * 0.1, places=4)
        # Every view must contain a non-empty shaded silhouette and black background.
        for view_idx in range(42):
            self.assertGreater(int(masks[view_idx].sum()), 500)
            self.assertEqual(int(rgb[view_idx][~masks[view_idx]].max()), 0)
            self.assertGreater(int(rgb[view_idx][masks[view_idx]].mean()), 40)

        cyl_v, cyl_f = _make_cylinder_mesh_mm(30.0, 160.0)
        _, cyl_masks, cyl_ext, cyl_diam = render_cad_templates(cyl_v, cyl_f, num_views=15, image_size=96)
        self.assertEqual(cyl_masks.shape, (15, 96, 96))
        np.testing.assert_allclose(cyl_ext, [0.06, 0.06, 0.16], atol=2e-3)
        self.assertAlmostEqual(cyl_diam, math.hypot(0.06, 0.16), places=3)

    def test_render_cad_templates_vertex_colors(self) -> None:
        cube_v, cube_f = _make_box_mesh_mm(80.0, 80.0, 80.0)
        red_float = np.tile(np.array([[1.0, 0.1, 0.1]], dtype=np.float32), (cube_v.shape[0], 1))
        rgb_red, masks_red, _, _ = render_cad_templates(
            cube_v, cube_f, vertex_colors=red_float, num_views=6, image_size=96
        )
        fg_pixels = rgb_red[masks_red]
        self.assertGreater(float(fg_pixels[:, 0].mean()), float(fg_pixels[:, 1].mean()) * 4.0)
        self.assertGreater(float(fg_pixels[:, 0].mean()), float(fg_pixels[:, 2].mean()) * 4.0)

    def test_render_cad_templates_decimates_large_mesh_quickly(self) -> None:
        verts, faces = _make_dense_uv_sphere_mm(50.0)
        self.assertGreater(faces.shape[0], 15_000)
        t0 = time.perf_counter()
        rgb, masks, extents_m, diameter_m = render_cad_templates(verts, faces, num_views=42, image_size=224)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(rgb.shape, (42, 224, 224, 3))
        self.assertTrue(np.all(masks.sum(axis=(1, 2)) > 5000))
        np.testing.assert_allclose(extents_m, [0.1, 0.1, 0.1], atol=2e-3)
        self.assertAlmostEqual(diameter_m, 0.1, places=2)
        # Generous CI guard while validating fast CPU rasterization.
        self.assertLess(elapsed_ms, 2000.0)

    def test_build_or_load_template_bank_cache_and_batching(self) -> None:
        cube_v, cube_f = _make_box_mesh_mm(100.0, 80.0, 60.0)
        seen_batches: list[int] = []

        def tracked_encoder(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            seen_batches.append(crops.shape[0])
            return _deterministic_crop_encoder(crops)

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "tpl_cache"
            bank1 = build_or_load_template_bank(
                "dataset:obj_001",
                cube_v,
                cube_f,
                tracked_encoder,
                cache_dir=cache_dir,
                num_views=70,
                patch_grid=16,
            )
            # 70 views must be chunked into <=64 batches (64 + 6).
            self.assertEqual(seen_batches, [64, 6])
            self.assertIsInstance(bank1, CadTemplateBank)
            self.assertEqual(bank1.cls_tokens.shape, (70, 16))
            self.assertEqual(bank1.patch_tokens.shape, (70, 256, 16))
            self.assertEqual(bank1.patch_fg_masks.shape, (70, 256))
            self.assertEqual(bank1.template_areas.shape, (70,))
            np.testing.assert_allclose(np.linalg.norm(bank1.cls_tokens, axis=1), 1.0, atol=1e-5)

            # Second call with same geometry hits disk cache without calling encoder.
            seen_batches.clear()
            bank2 = build_or_load_template_bank(
                "dataset:obj_001",
                cube_v,
                cube_f,
                tracked_encoder,
                cache_dir=cache_dir,
                num_views=70,
                patch_grid=16,
            )
            self.assertEqual(seen_batches, [])
            self.assertEqual(bank2.cad_sha256, bank1.cad_sha256)
            np.testing.assert_allclose(bank2.cls_tokens, bank1.cls_tokens)
            np.testing.assert_array_equal(bank2.patch_fg_masks, bank1.patch_fg_masks)

            # Changing geometry alters SHA-256 and recomputes.
            bank3 = build_or_load_template_bank(
                "dataset:obj_001",
                cube_v * 1.2,
                cube_f,
                tracked_encoder,
                cache_dir=cache_dir,
                num_views=70,
                patch_grid=16,
            )
            self.assertNotEqual(bank3.cad_sha256, bank1.cad_sha256)
            self.assertEqual(seen_batches, [64, 6])

            # Corrupt cache file is gracefully ignored and rebuilt.
            for npz_file in cache_dir.glob("*.npz"):
                npz_file.write_bytes(b"corrupt-zip-bytes")
            seen_batches.clear()
            bank4 = build_or_load_template_bank(
                "dataset:obj_001",
                cube_v,
                cube_f,
                tracked_encoder,
                cache_dir=cache_dir,
                num_views=70,
                patch_grid=16,
            )
            self.assertEqual(seen_batches, [64, 6])
            self.assertEqual(bank4.cad_sha256, bank1.cad_sha256)


class AmgTest(unittest.TestCase):
    def test_sample_depth_filtered_grid_filters_and_falls_back(self) -> None:
        pts_all = sample_depth_filtered_grid(120, 160, grid_size=8)
        self.assertEqual(pts_all.shape, (64, 2))
        self.assertEqual(pts_all.dtype, np.float32)
        self.assertTrue(np.all((pts_all[:, 0] > 0) & (pts_all[:, 0] < 160)))
        self.assertTrue(np.all((pts_all[:, 1] > 0) & (pts_all[:, 1] < 120)))

        # Left half valid (1.0m), right half invalid (0, NaN, out-of-range).
        depth = np.zeros((60, 80), dtype=np.float32)
        depth[:, :40] = 1.0
        depth[:30, 40:] = np.nan
        depth[30:, 40:] = 5.0
        pts_filtered = sample_depth_filtered_grid(
            120, 160, grid_size=8, depth_m=depth, min_depth_m=0.5, max_depth_m=2.0
        )
        self.assertEqual(pts_filtered.shape, (32, 2))
        self.assertTrue(np.all(pts_filtered[:, 0] < 80.0))

        # When filtering drops every point, fall back to the full grid.
        pts_fallback = sample_depth_filtered_grid(
            120, 160, grid_size=4, depth_m=np.zeros((60, 80), dtype=np.float32)
        )
        self.assertEqual(pts_fallback.shape, (16, 2))

    def test_generate_scene_proposals_scaling_stability_and_nms(self) -> None:
        img_h, img_w = 120, 160
        enc_size = 1024
        seen_batch_sizes: list[int] = []
        seen_coords_max = 0.0

        def fake_decoder(
            point_coords: np.ndarray,
            point_labels: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            nonlocal seen_coords_max
            bsz = point_coords.shape[0]
            seen_batch_sizes.append(bsz)
            self.assertEqual(point_coords.shape, (bsz, 1, 2))
            self.assertEqual(point_labels.shape, (bsz, 1))
            self.assertEqual(point_labels.dtype, np.int32)
            self.assertTrue(np.all(point_labels == 1))
            seen_coords_max = max(seen_coords_max, float(point_coords.max()))

            logits = np.full((bsz, 3, 64, 64), -4.0, dtype=np.float32)
            ious = np.full((bsz, 3), 0.1, dtype=np.float32)

            for i in range(bsz):
                px = float(point_coords[i, 0, 0])
                if px < enc_size * 0.5:
                    # Channel 0: crisp stable mask on left object (duplicate across left points).
                    logits[i, 0, 12:36, 8:28] = 5.0
                    ious[i, 0] = 0.90 + 0.001 * i
                    # Channel 1: unstable blurry logits (between -0.5 and +0.5 -> stability 0.0).
                    logits[i, 1, 10:40, 6:30] = 0.4
                    ious[i, 1] = 0.95
                    # Channel 2: tiny mask below min_mask_pixels.
                    logits[i, 2, 2:3, 2:3] = 5.0
                    ious[i, 2] = 0.95
                else:
                    # Channel 0: crisp stable mask on right object.
                    logits[i, 0, 20:44, 38:56] = 5.0
                    ious[i, 0] = 0.85
            return logits, ious

        proposals = generate_scene_proposals(
            fake_decoder,
            image_height=img_h,
            image_width=img_w,
            encoder_size=enc_size,
            grid_size=4,
            batch_size=6,
            pred_iou_thresh=0.7,
            stability_thresh=0.75,
            nms_iou_thresh=0.7,
            min_mask_pixels=64,
        )
        # 16 points in chunks of 6 -> [6, 6, 4].
        self.assertEqual(seen_batch_sizes, [6, 6, 4])
        self.assertGreater(seen_coords_max, 500.0)
        self.assertIsInstance(proposals, SceneProposals)
        # Left duplicates collapse to 1, right duplicates collapse to 1 -> exactly 2 proposals.
        self.assertEqual(proposals.masks.shape, (2, img_h, img_w))
        self.assertEqual(proposals.boxes_xyxy.shape, (2, 4))
        self.assertEqual(proposals.iou_scores.shape, (2,))
        self.assertEqual(proposals.stability_scores.shape, (2,))
        # Higher IoU left object is ranked first.
        self.assertGreater(float(proposals.iou_scores[0]), float(proposals.iou_scores[1]))
        self.assertLess(float(proposals.boxes_xyxy[0, 2]), img_w * 0.6)
        self.assertGreater(float(proposals.boxes_xyxy[1, 0]), img_w * 0.4)

    def test_generate_scene_proposals_nms_runs_at_native_res_before_upsampling(self) -> None:
        img_h, img_w = 240, 320

        def duplicate_decoder(
            point_coords: np.ndarray,
            point_labels: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            bsz = point_coords.shape[0]
            logits = np.full((bsz, 3, 64, 64), -4.0, dtype=np.float32)
            ious = np.full((bsz, 3), 0.1, dtype=np.float32)
            # Channel 0: identical large mask across all 16 points -> should collapse to 1 in NMS.
            logits[:, 0, 10:30, 10:30] = 5.0
            ious[:, 0] = 0.90
            # Channel 1: identical tiny 1x1 native mask -> upsamples to ~19px (< min_mask_pixels=64).
            logits[:, 1, 55:56, 55:56] = 5.0
            ious[:, 1] = 0.88
            return logits, ious

        real_resize = cv2.resize
        with mock.patch(
            "foundationpose_perception_pipeline.inference.cad_seg.amg.cv2.resize",
            wraps=real_resize,
        ) as resize_spy:
            proposals = generate_scene_proposals(
                duplicate_decoder,
                image_height=img_h,
                image_width=img_w,
                grid_size=4,
                batch_size=8,
                pred_iou_thresh=0.7,
                stability_thresh=0.75,
                nms_iou_thresh=0.7,
                min_mask_pixels=64,
            )

        # 32 pre-NMS masks (16 large + 16 tiny) collapse to 2 post-NMS masks before upsampling;
        # only those 2 get resized, and the tiny mask is dropped by final min_mask_pixels.
        self.assertEqual(resize_spy.call_count, 2)
        self.assertEqual(proposals.masks.shape, (1, img_h, img_w))
        self.assertGreaterEqual(int(proposals.masks[0].sum()), 64)

    def test_generate_scene_proposals_empty_when_all_rejected(self) -> None:
        def low_iou_decoder(
            point_coords: np.ndarray,
            point_labels: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            bsz = point_coords.shape[0]
            return (
                np.full((bsz, 3, 32, 32), -5.0, dtype=np.float32),
                np.full((bsz, 3), 0.2, dtype=np.float32),
            )

        proposals = generate_scene_proposals(
            low_iou_decoder, image_height=80, image_width=100, grid_size=2
        )
        self.assertEqual(proposals.masks.shape, (0, 80, 100))
        self.assertEqual(proposals.boxes_xyxy.shape, (0, 4))
        self.assertEqual(proposals.iou_scores.shape, (0,))
        self.assertEqual(proposals.stability_scores.shape, (0,))


class ScoringTest(unittest.TestCase):
    def test_prefilter_by_3d_extent_rejects_background_and_tiny_speck(self) -> None:
        height, width = 240, 320
        fx = fy = 500.0
        k_mat = np.array([[fx, 0.0, 160.0], [0.0, fy, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        # At z=1.0m with f=500px, 50px spans 0.10m (matching a 10cm cube).
        depth_m = np.full((height, width), 1.0, dtype=np.float32)
        depth_m[0:30, 0:30] = np.nan

        mask_matching = np.zeros((height, width), dtype=bool)
        mask_matching[95:145, 135:185] = True  # 50x50px -> 0.10m x 0.10m

        mask_background = np.zeros((height, width), dtype=bool)
        mask_background[10:230, 10:310] = True  # 300x220px -> 0.60m x 0.44m (6x too big)

        mask_tiny = np.zeros((height, width), dtype=bool)
        mask_tiny[100:106, 50:56] = True  # 6x6px -> 0.012m x 0.012m (too small)

        mask_invalid_depth = np.zeros((height, width), dtype=bool)
        mask_invalid_depth[5:25, 5:25] = True  # All NaN depth

        masks = np.stack([mask_background, mask_matching, mask_tiny, mask_invalid_depth], axis=0)
        cad_extents = np.array([0.10, 0.10, 0.10], dtype=np.float32)
        cad_diameter = math.sqrt(3.0) * 0.10

        keep, geo_scores = prefilter_by_3d_extent(
            masks,
            depth_m=depth_m,
            camera_matrix=k_mat,
            cad_extents_m=cad_extents,
            cad_diameter_m=cad_diameter,
        )
        np.testing.assert_array_equal(keep, np.array([1], dtype=np.int64))
        self.assertGreater(float(geo_scores[0]), 0.85)

        # Graceful neutral fallback when depth or intrinsics are missing.
        keep_no_depth, scores_no_depth = prefilter_by_3d_extent(
            masks,
            depth_m=None,
            camera_matrix=k_mat,
            cad_extents_m=cad_extents,
            cad_diameter_m=cad_diameter,
        )
        np.testing.assert_array_equal(keep_no_depth, np.arange(4, dtype=np.int64))
        np.testing.assert_allclose(scores_no_depth, 0.5)

    def test_prepare_masked_crops_masks_background_to_imagenet_mean(self) -> None:
        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        rgb[:, :] = [10, 20, 240]  # Bright blue clutter background.
        mask = np.zeros((100, 100), dtype=bool)
        mask[30:70, 30:70] = True
        rgb[mask] = [250, 20, 20]  # Red foreground object.

        boxes = np.array([[30.0, 30.0, 70.0, 70.0]], dtype=np.float32)
        crops, fg_masks = prepare_masked_crops(rgb, mask[None], boxes, crop_size=224, patch_grid=16)
        self.assertEqual(crops.shape, (1, 3, 224, 224))
        self.assertEqual(crops.dtype, np.float32)
        self.assertEqual(fg_masks.shape, (1, 256))
        self.assertEqual(fg_masks.dtype, bool)
        # Corners lie in the padded/background region -> ImageNet mean -> ~0.0 after normalization.
        np.testing.assert_allclose(crops[0, :, 0, 0], 0.0, atol=0.02)
        # Center lies in the red foreground -> positive R, negative G/B.
        self.assertGreater(float(crops[0, 0, 112, 112]), 1.5)
        self.assertLess(float(crops[0, 2, 112, 112]), -1.0)
        self.assertGreater(int(fg_masks[0].sum()), 100)

        # Empty input returns properly shaped empty arrays.
        empty_crops, empty_fg = prepare_masked_crops(
            rgb,
            np.zeros((0, 100, 100), dtype=bool),
            np.zeros((0, 4), dtype=np.float32),
        )
        self.assertEqual(empty_crops.shape, (0, 3, 224, 224))
        self.assertEqual(empty_fg.shape, (0, 256))

    def test_score_proposals_for_cad_ranks_matching_object_and_uses_feature_cache(self) -> None:
        # Build two distinct colored CAD models: red cube and green elongated cylinder.
        cube_v, cube_f = _make_box_mesh_mm(100.0, 100.0, 100.0)
        cube_colors = np.tile(np.array([[220, 40, 40]], dtype=np.uint8), (cube_v.shape[0], 1))

        cyl_v, cyl_f = _make_cylinder_mesh_mm(35.0, 160.0)
        cyl_colors = np.tile(np.array([[40, 210, 60]], dtype=np.uint8), (cyl_v.shape[0], 1))

        cube_bank = build_or_load_template_bank(
            "red_cube",
            cube_v,
            cube_f,
            _deterministic_crop_encoder,
            vertex_colors=cube_colors,
            num_views=12,
        )
        cyl_bank = build_or_load_template_bank(
            "green_cyl",
            cyl_v,
            cyl_f,
            _deterministic_crop_encoder,
            vertex_colors=cyl_colors,
            num_views=12,
        )

        # Render one view of each CAD into a synthetic 320x240 scene with consistent depth.
        cube_rgb, cube_mask, _, _ = render_cad_templates(
            cube_v, cube_f, vertex_colors=cube_colors, num_views=1, image_size=64
        )
        cyl_rgb, cyl_mask, _, _ = render_cad_templates(
            cyl_v, cyl_f, vertex_colors=cyl_colors, num_views=1, image_size=80
        )

        scene_h, scene_w = 240, 320
        scene_rgb = np.full((scene_h, scene_w, 3), 120, dtype=np.uint8)
        depth_m = np.full((scene_h, scene_w), 1.0, dtype=np.float32)
        k_mat = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        # Place red cube at left (y=80..144, x=30..94).
        m_cube = np.zeros((scene_h, scene_w), dtype=bool)
        m_cube[80:144, 30:94] = cube_mask[0]
        scene_rgb[80:144, 30:94][cube_mask[0]] = cube_rgb[0][cube_mask[0]]

        # Place green cylinder at right (y=70..150, x=190..270).
        m_cyl = np.zeros((scene_h, scene_w), dtype=bool)
        m_cyl[70:150, 190:270] = cyl_mask[0]
        scene_rgb[70:150, 190:270][cyl_mask[0]] = cyl_rgb[0][cyl_mask[0]]

        # Add a huge background proposal that should be filtered by 3D extent.
        m_bg = np.ones((scene_h, scene_w), dtype=bool)

        def _box(m: np.ndarray) -> np.ndarray:
            ys, xs = np.nonzero(m)
            return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)

        proposals = SceneProposals(
            masks=np.stack([m_bg, m_cyl, m_cube], axis=0),
            boxes_xyxy=np.stack([_box(m_bg), _box(m_cyl), _box(m_cube)], axis=0),
            iou_scores=np.array([0.95, 0.90, 0.90], dtype=np.float32),
            stability_scores=np.array([0.95, 0.95, 0.95], dtype=np.float32),
        )

        encode_calls = 0

        def counting_encoder(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nonlocal encode_calls
            encode_calls += crops.shape[0]
            return _deterministic_crop_encoder(crops)

        feature_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        # Target 1: red cube -> proposal index 2 (left) must rank first, background filtered.
        boxes_c, scores_c, masks_c = score_proposals_for_cad(
            proposals,
            scene_rgb,
            cube_bank,
            counting_encoder,
            depth_m=depth_m,
            camera_matrix=k_mat,
            confidence_threshold=0.2,
            top_k=5,
            feature_cache=feature_cache,
        )
        self.assertGreaterEqual(scores_c.shape[0], 1)
        self.assertEqual(boxes_c.dtype, np.float32)
        self.assertEqual(scores_c.dtype, np.float32)
        self.assertEqual(masks_c.dtype, bool)
        self.assertTrue(np.all(np.diff(scores_c) <= 1e-6))
        # Top-ranked mask must be the red cube mask.
        self.assertTrue(np.array_equal(masks_c[0], m_cube))
        # Proposal 0 (background) was pre-filtered so it was never encoded.
        self.assertNotIn(0, feature_cache)
        self.assertIn(2, feature_cache)
        first_encode_calls = encode_calls

        # Target 2: green cylinder -> proposal index 1 (right) must rank first, reusing cache.
        _, scores_g, masks_g = score_proposals_for_cad(
            proposals,
            scene_rgb,
            cyl_bank,
            counting_encoder,
            depth_m=depth_m,
            camera_matrix=k_mat,
            confidence_threshold=0.2,
            top_k=5,
            feature_cache=feature_cache,
        )
        self.assertGreaterEqual(scores_g.shape[0], 1)
        self.assertTrue(np.array_equal(masks_g[0], m_cyl))
        # Every non-background proposal already cached in target 1 was not re-encoded.
        self.assertLessEqual(encode_calls - first_encode_calls, 1)

        # Empty proposals edge case.
        empty_props = SceneProposals(
            masks=np.zeros((0, scene_h, scene_w), dtype=bool),
            boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
            iou_scores=np.zeros((0,), dtype=np.float32),
            stability_scores=np.zeros((0,), dtype=np.float32),
        )
        eb, es, em = score_proposals_for_cad(empty_props, scene_rgb, cube_bank, counting_encoder)
        self.assertEqual(eb.shape, (0, 4))
        self.assertEqual(es.shape, (0,))
        self.assertEqual(em.shape, (0, scene_h, scene_w))


if __name__ == "__main__":
    unittest.main()
