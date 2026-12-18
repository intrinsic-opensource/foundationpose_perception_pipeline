#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hermetic CPU-only unit tests for `cad_seg` core (templates, AMG, and multi-cue scoring)."""

from __future__ import annotations

import inspect
import math
import os
import stat
import sys
import tempfile
import time
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from foundationpose_perception_pipeline.inference.cad_seg import (
    DEFAULT_CONSENSUS_IOU_FLOOR,
    DEFAULT_CONSENSUS_MIN_HITS,
    DEFAULT_NUM_INPLANE_ROTATIONS,
    DEFAULT_TOP_K,
    CadTemplateBank,
    SceneProposals,
    build_or_load_template_bank,
    compute_cad_sha256,
    ensure_rgb_uint8,
    generate_scene_proposals,
    icosphere_viewpoints,
    prefilter_by_3d_extent,
    prepare_masked_crops,
    render_cad_templates,
    sample_depth_filtered_grid,
    score_proposals_for_cad,
    score_single_mask_for_cad,
)
from foundationpose_perception_pipeline.inference.cad_seg.amg import (
    DEFAULT_CONSENSUS_MAX_AREA_FRAC,
    DEFAULT_CONSENSUS_MAX_MASKS,
)
from foundationpose_perception_pipeline.inference.cad_seg.scoring import (
    _compute_appearance_scores,
    _view_coupled_geometric_consistency_score,
)
from foundationpose_perception_pipeline.inference.cad_seg.templates import (
    TEMPLATE_CACHE_VERSION,
    _try_load_cached_bank,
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


def _make_recessed_box_mesh_mm() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a non-convex box with a recessed pocket whose angled inner walls have pos_frac > 0.95.

    Outer faces are subdivided so >95% of triangles satisfy ``dot(face_center, face_normal) > 0``.
    The ``+Z`` face opens into a recessed pocket with an undercut right wall colored bright red
    whose normal in ``view_dir=(0, 0, 1)`` has ``n_cam.z > 0.08`` (dropped by orthographic culling)
    while remaining front-facing under perspective (``dot(n_cam, face_center_cam) < 0``).
    """
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    colors: list[tuple[float, float, float]] = []

    blue = (30.0, 60.0, 210.0)
    red = (240.0, 20.0, 20.0)

    def _add_quad(
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        color: tuple[float, float, float],
        subdiv: int = 1,
    ) -> None:
        a = np.array(p0, dtype=np.float64)
        b = np.array(p1, dtype=np.float64)
        c = np.array(p2, dtype=np.float64)
        d = np.array(p3, dtype=np.float64)
        base = len(verts)
        for iy in range(subdiv + 1):
            v = iy / subdiv
            for ix in range(subdiv + 1):
                u = ix / subdiv
                pt = (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d
                verts.append((float(pt[0]), float(pt[1]), float(pt[2])))
                colors.append(color)
        stride = subdiv + 1
        for iy in range(subdiv):
            for ix in range(subdiv):
                i00 = base + iy * stride + ix
                i10 = i00 + 1
                i01 = i00 + stride
                i11 = i01 + 1
                faces.append((i00, i10, i11))
                faces.append((i00, i11, i01))

    # Outer 5 faces of [-50, 50]^3 (subdivided into 5x5x2 = 50 triangles each -> 250 outward tris).
    s = 50.0
    _add_quad((-s, -s, -s), (-s, s, -s), (s, s, -s), (s, -s, -s), blue, subdiv=5)  # -Z
    _add_quad((-s, -s, -s), (s, -s, -s), (s, -s, s), (-s, -s, s), blue, subdiv=5)  # -Y
    _add_quad((s, s, -s), (-s, s, -s), (-s, s, s), (s, s, s), blue, subdiv=5)      # +Y
    _add_quad((s, -s, -s), (s, s, -s), (s, s, s), (s, -s, s), blue, subdiv=5)      # +X
    _add_quad((-s, s, -s), (-s, -s, -s), (-s, -s, s), (-s, s, s), blue, subdiv=5)  # -X

    # Front rim on +Z surrounding cavity opening [-42, 42] x [-40, 40].
    rx, ry = 42.0, 40.0
    _add_quad((-s, -s, s), (s, -s, s), (s, -ry, s), (-s, -ry, s), blue, subdiv=2)
    _add_quad((-s, ry, s), (s, ry, s), (s, s, s), (-s, s, s), blue, subdiv=2)
    _add_quad((-s, -ry, s), (-rx, -ry, s), (-rx, ry, s), (-s, ry, s), blue, subdiv=2)
    _add_quad((rx, -ry, s), (s, -ry, s), (s, ry, s), (rx, ry, s), blue, subdiv=2)

    # Recessed floor at z = +10 (outward normal +Z).
    bx, by, bz = 47.0, 40.0, 10.0
    _add_quad((-rx, -by, bz), (bx, -by, bz), (bx, by, bz), (-rx, by, bz), blue, subdiv=2)

    # Recessed undercut right wall from (x=42, z=50) to (x=47, z=10) colored RED.
    # Outward normal into cavity: normalize((-40, 0, -5)) -> n_cam.z = +0.124 > 0.08,
    # while perspective dot(n_cam, c_cam) < 0 from view_dir=(0, 0, 1).
    _add_quad((rx, -ry, s), (rx, ry, s), (bx, by, bz), (bx, -by, bz), red, subdiv=1)

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        np.asarray(colors, dtype=np.float32),
    )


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
        rgb, masks, extents_m, diameter_m = render_cad_templates(
            cube_v, cube_f, num_views=42, num_inplane_rotations=1, image_size=128
        )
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
        _, cyl_masks, cyl_ext, cyl_diam = render_cad_templates(
            cyl_v, cyl_f, num_views=15, num_inplane_rotations=1, image_size=96
        )
        self.assertEqual(cyl_masks.shape, (15, 96, 96))
        np.testing.assert_allclose(cyl_ext, [0.06, 0.06, 0.16], atol=2e-3)
        self.assertAlmostEqual(cyl_diam, math.hypot(0.06, 0.16), places=3)

    def test_render_cad_templates_four_way_inplane_roll_default(self) -> None:
        self.assertEqual(DEFAULT_NUM_INPLANE_ROTATIONS, 4)
        box_v, box_f = _make_box_mesh_mm(120.0, 60.0, 30.0)
        rgb, masks, _, _ = render_cad_templates(box_v, box_f, num_views=6, image_size=96)
        self.assertEqual(rgb.shape, (24, 96, 96, 3))
        self.assertEqual(masks.shape, (24, 96, 96))
        base_rgb = rgb[:6]
        base_masks = masks[:6]
        for k in (1, 2, 3):
            np.testing.assert_array_equal(rgb[k * 6 : (k + 1) * 6], np.rot90(base_rgb, k=k, axes=(1, 2)))
            np.testing.assert_array_equal(
                masks[k * 6 : (k + 1) * 6], np.rot90(base_masks, k=k, axes=(1, 2))
            )

        with self.assertRaises(ValueError):
            render_cad_templates(box_v, box_f, num_views=6, num_inplane_rotations=0, image_size=64)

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
        self.assertEqual(rgb.shape, (168, 224, 224, 3))
        self.assertTrue(np.all(masks.sum(axis=(1, 2)) > 5000))
        np.testing.assert_allclose(extents_m, [0.1, 0.1, 0.1], atol=2e-3)
        self.assertAlmostEqual(diameter_m, 0.1, places=2)
        # Generous CI guard while validating fast CPU rasterization.
        self.assertLess(elapsed_ms, 2000.0)

    def test_uv_textured_rendering_and_cache_invalidation(self) -> None:
        # Build a dark box (in mm) with a separate +Z label quad carrying a high-contrast
        # 2x2 textured pattern (white/red on top half, green/blue on bottom half), stored in
        # meters in the mocked trimesh scene to also exercise unit normalization.
        box_v, box_f = _make_box_mesh_mm(100.0, 100.0, 20.0)
        tex_arr = np.zeros((64, 64, 3), dtype=np.uint8)
        tex_arr[:32, :32] = [245, 245, 245]  # top-left white (glTF u<0.5, v>0.5)
        tex_arr[:32, 32:] = [240, 20, 20]    # top-right red (glTF u>0.5, v>0.5)
        tex_arr[32:, :32] = [20, 235, 20]    # bottom-left green (glTF u<0.5, v<0.5)
        tex_arr[32:, 32:] = [20, 60, 240]    # bottom-right blue (glTF u>0.5, v<0.5)
        tex_img = Image.fromarray(tex_arr)

        # Label quad sits slightly above +Z face (z = +10.2 mm -> +0.0102 m).
        label_v_m = np.array(
            [
                [-0.045, -0.045, 0.0102],
                [0.045, -0.045, 0.0102],
                [0.045, 0.045, 0.0102],
                [-0.045, 0.045, 0.0102],
            ],
            dtype=np.float32,
        )
        label_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        label_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)

        body_geom = types.SimpleNamespace(
            vertices=box_v * 1e-3,
            faces=box_f,
            visual=types.SimpleNamespace(
                kind="texture",
                defined=True,
                uv=None,
                material=types.SimpleNamespace(baseColorFactor=np.array([3, 3, 3, 255], dtype=np.uint8)),
            ),
        )
        label_geom = types.SimpleNamespace(
            vertices=label_v_m,
            faces=label_f,
            visual=types.SimpleNamespace(
                kind="texture",
                defined=True,
                uv=label_uv,
                material=types.SimpleNamespace(baseColorTexture=tex_img, baseColorFactor=None),
            ),
        )
        class _FakeGraph(dict):
            def __init__(self, mapping: dict) -> None:
                super().__init__(mapping)
                self.nodes_geometry = list(mapping.keys())

        fake_scene = types.SimpleNamespace(
            graph=_FakeGraph(
                {
                    "body": (np.eye(4, dtype=np.float64), "body"),
                    "label": (np.eye(4, dtype=np.float64), "label"),
                }
            ),
            geometry={"body": body_geom, "label": label_geom},
        )
        fake_trimesh = types.ModuleType("trimesh")
        fake_trimesh.load = lambda _path, force="scene": fake_scene  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            glb_path = Path(tmp) / "textured_part.glb"
            glb_path.write_bytes(b"glb-payload-v1")

            with mock.patch.dict(sys.modules, {"trimesh": fake_trimesh}):
                # num_views=1 views directly along +Z looking at the textured label face.
                rgb, masks, extents_m, _ = render_cad_templates(
                    box_v,
                    box_f,
                    mesh_path=glb_path,
                    num_views=1,
                    num_inplane_rotations=1,
                    image_size=128,
                )

            np.testing.assert_allclose(extents_m, [0.02, 0.1, 0.1], atol=1e-4)
            fg = rgb[0][masks[0]]
            self.assertGreater(int(masks[0].sum()), 2000)
            # All four textured regions (white, red, green, blue) must appear in the rendered view.
            white_px = np.count_nonzero((fg[:, 0] > 160) & (fg[:, 1] > 160) & (fg[:, 2] > 160))
            red_px = np.count_nonzero((fg[:, 0] > 140) & (fg[:, 1] < 60) & (fg[:, 2] < 60))
            green_px = np.count_nonzero((fg[:, 1] > 140) & (fg[:, 0] < 60) & (fg[:, 2] < 60))
            blue_px = np.count_nonzero((fg[:, 2] > 140) & (fg[:, 0] < 60) & (fg[:, 1] < 90))
            self.assertGreater(white_px, 100)
            self.assertGreater(red_px, 100)
            self.assertGreater(green_px, 100)
            self.assertGreater(blue_px, 100)

            # Cache SHA-256 invalidates when mesh_path file bytes or num_inplane_rotations change.
            sha_v1_r4 = compute_cad_sha256(box_v, box_f, mesh_path=glb_path, num_inplane_rotations=4)
            sha_v1_r1 = compute_cad_sha256(box_v, box_f, mesh_path=glb_path, num_inplane_rotations=1)
            sha_no_path = compute_cad_sha256(box_v, box_f, mesh_path=None, num_inplane_rotations=4)
            self.assertNotEqual(sha_v1_r4, sha_v1_r1)
            self.assertNotEqual(sha_v1_r4, sha_no_path)

            glb_path.write_bytes(b"glb-payload-v2-different-texture")
            sha_v2_r4 = compute_cad_sha256(box_v, box_f, mesh_path=glb_path, num_inplane_rotations=4)
            self.assertNotEqual(sha_v1_r4, sha_v2_r4)

            # Missing mesh_path or absent trimesh falls back cleanly without error.
            rgb_missing, masks_missing, _, _ = render_cad_templates(
                box_v,
                box_f,
                mesh_path=Path(tmp) / "does_not_exist.glb",
                num_views=1,
                num_inplane_rotations=1,
                image_size=64,
            )
            self.assertGreater(int(masks_missing[0].sum()), 200)
            self.assertGreater(float(rgb_missing[0][masks_missing[0]].mean()), 80.0)

    def test_dark_albedo_luminance_guard_lifts_black_mesh_but_preserves_contrast_label(self) -> None:
        box_v, box_f = _make_box_mesh_mm(120.0, 80.0, 20.0)

        # 1. Uniformly near-black vertex-colored mesh must be lifted to neutral shaded gray.
        black_vc = np.full((box_v.shape[0], 3), 6, dtype=np.uint8)
        rgb_black, masks_black, _, _ = render_cad_templates(
            box_v, box_f, vertex_colors=black_vc, num_views=6, num_inplane_rotations=1, image_size=96
        )
        rgb_gray, _, _, _ = render_cad_templates(
            box_v, box_f, vertex_colors=None, num_views=6, num_inplane_rotations=1, image_size=96
        )
        np.testing.assert_array_equal(rgb_black, rgb_gray)
        self.assertGreater(float(rgb_black[masks_black].mean()), 90.0)

        # 2. Uniformly dark textured mesh (mirroring ssd_tray.glb: [3,3,3] + [28,28,28] texture)
        # must also fall back to neutral shaded gray.
        dark_tex = Image.fromarray(np.full((32, 32, 3), 28, dtype=np.uint8))
        quad_uv = np.zeros((box_v.shape[0], 2), dtype=np.float32)
        quad_uv[:, 0] = (box_v[:, 0] - box_v[:, 0].min()) / np.ptp(box_v[:, 0])
        quad_uv[:, 1] = (box_v[:, 1] - box_v[:, 1].min()) / np.ptp(box_v[:, 1])

        class _FakeGraph(dict):
            def __init__(self, mapping: dict) -> None:
                super().__init__(mapping)
                self.nodes_geometry = list(mapping.keys())

        dark_geom = types.SimpleNamespace(
            vertices=box_v * 1e-3,
            faces=box_f,
            visual=types.SimpleNamespace(
                kind="texture",
                defined=True,
                uv=quad_uv,
                material=types.SimpleNamespace(baseColorTexture=dark_tex, baseColorFactor=None),
            ),
        )
        dark_scene = types.SimpleNamespace(
            graph=_FakeGraph({"tray": (np.eye(4, dtype=np.float64), "tray")}),
            geometry={"tray": dark_geom},
        )

        # 3. High-contrast black body + bright white textured label (mirroring ssd.glb)
        # must preserve its white label and lift dark body slightly via the dark-albedo floor.
        white_tex = Image.fromarray(np.full((32, 32, 3), 240, dtype=np.uint8))
        label_v_m = np.array(
            [
                [-0.04, -0.025, 0.0102],
                [0.04, -0.025, 0.0102],
                [0.04, 0.025, 0.0102],
                [-0.04, 0.025, 0.0102],
            ],
            dtype=np.float32,
        )
        label_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        label_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        body_geom = types.SimpleNamespace(
            vertices=box_v * 1e-3,
            faces=box_f,
            visual=types.SimpleNamespace(
                kind="texture",
                defined=True,
                uv=None,
                material=types.SimpleNamespace(baseColorFactor=np.array([2, 2, 2, 255], dtype=np.uint8)),
            ),
        )
        label_geom = types.SimpleNamespace(
            vertices=label_v_m,
            faces=label_f,
            visual=types.SimpleNamespace(
                kind="texture",
                defined=True,
                uv=label_uv,
                material=types.SimpleNamespace(baseColorTexture=white_tex, baseColorFactor=None),
            ),
        )
        ssd_scene = types.SimpleNamespace(
            graph=_FakeGraph(
                {
                    "body": (np.eye(4, dtype=np.float64), "body"),
                    "label": (np.eye(4, dtype=np.float64), "label"),
                }
            ),
            geometry={"body": body_geom, "label": label_geom},
        )

        fake_trimesh = types.ModuleType("trimesh")
        scenes_by_name = {"tray.glb": dark_scene, "ssd.glb": ssd_scene}
        fake_trimesh.load = lambda path, force="scene": scenes_by_name[Path(path).name]  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            tray_path = Path(tmp) / "tray.glb"
            ssd_path = Path(tmp) / "ssd.glb"
            tray_path.write_bytes(b"tray")
            ssd_path.write_bytes(b"ssd")

            with mock.patch.dict(sys.modules, {"trimesh": fake_trimesh}):
                rgb_tray, masks_tray, _, _ = render_cad_templates(
                    box_v, box_f, mesh_path=tray_path, num_views=6, num_inplane_rotations=1, image_size=96
                )
                rgb_ssd, masks_ssd, _, _ = render_cad_templates(
                    box_v, box_f, mesh_path=ssd_path, num_views=1, num_inplane_rotations=1, image_size=128
                )

            # Dark tray lifted to neutral shaded gray (not pitch black).
            self.assertGreater(float(rgb_tray[masks_tray].mean()), 90.0)
            # High-contrast SSD preserves bright white label and shaded dark body (not [0,0,0]).
            fg_ssd = rgb_ssd[0][masks_ssd[0]].mean(axis=1)
            self.assertGreater(float(np.percentile(fg_ssd, 95)), 160.0)
            self.assertLess(float(np.percentile(fg_ssd, 10)), 50.0)
            self.assertGreater(float(np.percentile(fg_ssd, 10)), 8.0)

    def test_gltf_none_base_color_defaults_white_and_untextured_pbr_guard(self) -> None:
        box_v, box_f = _make_box_mesh_mm(100.0, 60.0, 40.0)

        class _FakeGraph(dict):
            def __init__(self, mapping: dict) -> None:
                super().__init__(mapping)
                self.nodes_geometry = list(mapping.keys())

        def _make_pbr_scene(bcf: np.ndarray | None, main_color: np.ndarray | None = None) -> object:
            mat = types.SimpleNamespace(
                baseColorFactor=bcf,
                baseColorTexture=None,
                main_color=main_color,
            )
            geom = types.SimpleNamespace(
                vertices=box_v * 1e-3,
                faces=box_f,
                visual=types.SimpleNamespace(kind="texture", defined=True, uv=None, material=mat),
            )
            return types.SimpleNamespace(
                graph=_FakeGraph({"part": (np.eye(4, dtype=np.float64), "part")}),
                geometry={"part": geom},
            )

        scenes = {
            "white_omitted_bcf.glb": _make_pbr_scene(
                None, main_color=np.array([102, 102, 102, 255], dtype=np.uint8)
            ),
            "mid_dark_alu.glb": _make_pbr_scene(np.array([98, 98, 98, 255], dtype=np.uint8)),
            "dark_gray.glb": _make_pbr_scene(np.array([51, 51, 51, 255], dtype=np.uint8)),
            "bright_white.glb": _make_pbr_scene(np.array([214, 214, 214, 255], dtype=np.uint8)),
            "chromatic_copper.glb": _make_pbr_scene(np.array([200, 90, 40, 255], dtype=np.uint8)),
        }
        fake_trimesh = types.ModuleType("trimesh")
        fake_trimesh.load = lambda path, force="scene": scenes[Path(path).name]  # type: ignore[attr-defined]

        rgb_gray, masks_gray, _, _ = render_cad_templates(
            box_v, box_f, num_views=6, num_inplane_rotations=1, image_size=96
        )
        gray_mean = float(rgb_gray[masks_gray].mean())

        with tempfile.TemporaryDirectory() as tmp:
            paths: dict[str, Path] = {}
            for name in scenes:
                p = Path(tmp) / name
                p.write_bytes(name.encode("ascii"))
                paths[name] = p

            with mock.patch.dict(sys.modules, {"trimesh": fake_trimesh}):
                rgb_omitted, masks_omitted, _, _ = render_cad_templates(
                    box_v,
                    box_f,
                    mesh_path=paths["white_omitted_bcf.glb"],
                    num_views=6,
                    num_inplane_rotations=1,
                    image_size=96,
                )
                rgb_alu, _, _, _ = render_cad_templates(
                    box_v,
                    box_f,
                    mesh_path=paths["mid_dark_alu.glb"],
                    num_views=6,
                    num_inplane_rotations=1,
                    image_size=96,
                )
                rgb_dark, _, _, _ = render_cad_templates(
                    box_v,
                    box_f,
                    mesh_path=paths["dark_gray.glb"],
                    num_views=6,
                    num_inplane_rotations=1,
                    image_size=96,
                )
                rgb_white, masks_white, _, _ = render_cad_templates(
                    box_v,
                    box_f,
                    mesh_path=paths["bright_white.glb"],
                    num_views=6,
                    num_inplane_rotations=1,
                    image_size=96,
                )
                rgb_copper, masks_copper, _, _ = render_cad_templates(
                    box_v,
                    box_f,
                    mesh_path=paths["chromatic_copper.glb"],
                    num_views=6,
                    num_inplane_rotations=1,
                    image_size=96,
                )

        # 1. glTF baseColorFactor=None defaults to white [255, 255, 255], never charcoal [102].
        omitted_mean = float(rgb_omitted[masks_omitted].mean())
        self.assertGreater(omitted_mean, gray_mean + 20.0)
        self.assertGreater(omitted_mean, 175.0)
        # 2. Untextured mid-dark metallic PBR (bcf=[98] and bcf=[51]) falls back to neutral gray.
        np.testing.assert_array_equal(rgb_alu, rgb_gray)
        np.testing.assert_array_equal(rgb_dark, rgb_gray)
        # 3. Untextured bright white (bcf=[214]) is preserved (brighter than default [205]).
        self.assertGreater(float(rgb_white[masks_white].mean()), gray_mean + 2.0)
        # 4. Untextured chromatic PBR is preserved.
        fg_copper = rgb_copper[masks_copper]
        self.assertGreater(float(fg_copper[:, 0].mean()), float(fg_copper[:, 2].mean()) * 3.0)

    def test_template_bank_v3_metadata_fields_and_legacy_cache_rejection(self) -> None:
        self.assertEqual(TEMPLATE_CACHE_VERSION, b"cad_template_bank_v3")
        box_v, box_f = _make_box_mesh_mm(160.0, 80.0, 20.0)
        calls = 0

        def counting_encoder(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nonlocal calls
            calls += 1
            return _deterministic_crop_encoder(crops)

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "tpl_cache"
            bank1 = build_or_load_template_bank(
                "slab",
                box_v,
                box_f,
                counting_encoder,
                cache_dir=cache_dir,
                num_views=12,
                num_inplane_rotations=4,
                patch_grid=16,
            )
            self.assertEqual(calls, 1)
            self.assertEqual(bank1.num_inplane_rotations, 4)
            assert bank1.template_aspect_ratios is not None
            assert bank1.template_fill_ratios is not None
            assert bank1.template_proj_extents_m is not None
            self.assertEqual(bank1.template_aspect_ratios.shape, (48,))
            self.assertEqual(bank1.template_fill_ratios.shape, (48,))
            self.assertEqual(bank1.template_proj_extents_m.shape, (48, 2))
            self.assertTrue(np.all((bank1.template_aspect_ratios > 0.0) & (bank1.template_aspect_ratios <= 1.0)))
            self.assertTrue(np.all((bank1.template_fill_ratios > 0.0) & (bank1.template_fill_ratios <= 1.0)))
            # Ascending (min_span_m, max_span_m) and identical across all 4 in-plane rolls.
            self.assertTrue(
                np.all(bank1.template_proj_extents_m[:, 0] <= bank1.template_proj_extents_m[:, 1] + 1e-6)
            )
            for roll in range(1, 4):
                np.testing.assert_allclose(
                    bank1.template_proj_extents_m[roll * 12 : (roll + 1) * 12],
                    bank1.template_proj_extents_m[:12],
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    bank1.template_aspect_ratios[roll * 12 : (roll + 1) * 12],
                    bank1.template_aspect_ratios[:12],
                    atol=1e-3,
                )

            # Warm reload preserves every v3 metadata array without invoking encoder.
            bank2 = build_or_load_template_bank(
                "slab",
                box_v,
                box_f,
                counting_encoder,
                cache_dir=cache_dir,
                num_views=12,
                num_inplane_rotations=4,
                patch_grid=16,
            )
            self.assertEqual(calls, 1)
            self.assertEqual(bank2.num_inplane_rotations, 4)
            np.testing.assert_allclose(bank2.template_aspect_ratios, bank1.template_aspect_ratios)
            np.testing.assert_allclose(bank2.template_fill_ratios, bank1.template_fill_ratios)
            np.testing.assert_allclose(bank2.template_proj_extents_m, bank1.template_proj_extents_m)

            # Legacy v2 cache (missing v3 metadata keys even with matching SHA) is cleanly rejected.
            legacy_npz = Path(tmp) / "legacy_v2.npz"
            np.savez_compressed(
                legacy_npz,
                cad_sha256=np.array(bank1.cad_sha256),
                cls_tokens=bank1.cls_tokens,
                patch_tokens=bank1.patch_tokens,
                patch_fg_masks=bank1.patch_fg_masks,
                extents_m=bank1.extents_m,
                diameter_m=np.array(bank1.diameter_m, dtype=np.float64),
                template_areas=bank1.template_areas,
            )
            self.assertIsNone(
                _try_load_cached_bank(
                    legacy_npz,
                    bank1.cad_sha256,
                    num_views=48,
                    num_inplane_rotations=4,
                    patch_grid=16,
                )
            )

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
                num_views=20,
                patch_grid=16,
            )
            # 20 views * 4 in-plane rolls = 80 templates chunked into <=64 batches (64 + 16).
            self.assertEqual(seen_batches, [64, 16])
            self.assertIsInstance(bank1, CadTemplateBank)
            self.assertEqual(bank1.cls_tokens.shape, (80, 16))
            self.assertEqual(bank1.patch_tokens.shape, (80, 256, 16))
            self.assertEqual(bank1.patch_fg_masks.shape, (80, 256))
            self.assertEqual(bank1.template_areas.shape, (80,))
            np.testing.assert_allclose(np.linalg.norm(bank1.cls_tokens, axis=1), 1.0, atol=1e-5)

            # Second call with same geometry hits disk cache without calling encoder.
            seen_batches.clear()
            bank2 = build_or_load_template_bank(
                "dataset:obj_001",
                cube_v,
                cube_f,
                tracked_encoder,
                cache_dir=cache_dir,
                num_views=20,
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
                num_views=20,
                patch_grid=16,
            )
            self.assertNotEqual(bank3.cad_sha256, bank1.cad_sha256)
            self.assertEqual(seen_batches, [64, 16])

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
                num_views=20,
                patch_grid=16,
            )
            self.assertEqual(seen_batches, [64, 16])
            self.assertEqual(bank4.cad_sha256, bank1.cad_sha256)

    def test_ensure_rgb_uint8_validates_and_converts(self) -> None:
        u8 = np.array([[[10, 20, 30], [200, 100, 50]]], dtype=np.uint8)
        out_u8 = ensure_rgb_uint8(u8)
        self.assertIs(out_u8, u8)

        f01 = np.array([[[-0.1, 0.0, 0.5], [1.0, 0.25, 0.75]]], dtype=np.float32)
        out_f01 = ensure_rgb_uint8(f01)
        self.assertEqual(out_f01.dtype, np.uint8)
        np.testing.assert_array_equal(out_f01, np.array([[[0, 0, 128], [255, 64, 191]]], dtype=np.uint8))

        f255 = np.array([[[0.0, 127.6, 260.0], [-5.0, 42.2, 255.0]]], dtype=np.float64)
        out_f255 = ensure_rgb_uint8(f255)
        self.assertEqual(out_f255.dtype, np.uint8)
        np.testing.assert_array_equal(out_f255, np.array([[[0, 128, 255], [0, 42, 255]]], dtype=np.uint8))

        for bad in (
            np.zeros((8, 8), dtype=np.uint8),
            np.zeros((8, 8, 4), dtype=np.uint8),
            np.zeros((1, 8, 8, 3), dtype=np.uint8),
            np.zeros((8, 8, 3), dtype=np.int32),
            np.zeros((8, 8, 3), dtype=np.uint16),
            np.zeros((8, 8, 3), dtype=bool),
        ):
            with self.assertRaises(ValueError):
                ensure_rgb_uint8(bad)

    def test_render_non_convex_recessed_mesh_keeps_inward_wall(self) -> None:
        verts, faces, colors = _make_recessed_box_mesh_mm()
        # Confirm the test mesh genuinely satisfies pos_frac > 0.95 (so back-face culling is active).
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        centers = (v0 + v1 + v2) / 3.0
        pos_frac = float(np.mean(np.einsum("ij,ij->i", centers, normals) > 0.0))
        self.assertGreater(pos_frac, 0.95)

        rgb, masks, _, _ = render_cad_templates(
            verts, faces, vertex_colors=colors, num_views=1, image_size=224
        )
        # Red recessed undercut wall must be visible under perspective culling (not dropped).
        fg = rgb[0][masks[0]]
        red_pixels = np.count_nonzero((fg[:, 0] > 80) & (fg[:, 0] > fg[:, 2] * 2))
        self.assertGreater(red_pixels, 50)

    def test_compute_cad_sha256_and_cache_invalidation_for_descriptor_and_precision(self) -> None:
        cube_v, cube_f = _make_box_mesh_mm(80.0, 80.0, 80.0)
        sha_base = compute_cad_sha256(
            cube_v, cube_f, num_views=12, patch_grid=16, descriptor_id="dinov2_v1", precision="fp16"
        )
        sha_same = compute_cad_sha256(
            cube_v, cube_f, num_views=12, patch_grid=16, descriptor_id="dinov2_v1", precision="fp16"
        )
        sha_diff_desc = compute_cad_sha256(
            cube_v, cube_f, num_views=12, patch_grid=16, descriptor_id="dinov2_v2", precision="fp16"
        )
        sha_diff_prec = compute_cad_sha256(
            cube_v, cube_f, num_views=12, patch_grid=16, descriptor_id="dinov2_v1", precision="fp32"
        )
        self.assertEqual(sha_base, sha_same)
        self.assertNotEqual(sha_base, sha_diff_desc)
        self.assertNotEqual(sha_base, sha_diff_prec)

        calls = 0

        def counting_encoder(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nonlocal calls
            calls += 1
            return _deterministic_crop_encoder(crops)

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "tpl_cache"
            b1 = build_or_load_template_bank(
                "obj",
                cube_v,
                cube_f,
                counting_encoder,
                cache_dir=cache_dir,
                num_views=12,
                descriptor_id="dinov2_v1",
                precision="fp16",
            )
            self.assertEqual(calls, 1)
            self.assertEqual(b1.cad_sha256, sha_base)

            # Same descriptor_id + precision hits disk cache.
            build_or_load_template_bank(
                "obj",
                cube_v,
                cube_f,
                counting_encoder,
                cache_dir=cache_dir,
                num_views=12,
                descriptor_id="dinov2_v1",
                precision="fp16",
            )
            self.assertEqual(calls, 1)

            # Changing descriptor_id or precision invalidates the cache.
            b2 = build_or_load_template_bank(
                "obj",
                cube_v,
                cube_f,
                counting_encoder,
                cache_dir=cache_dir,
                num_views=12,
                descriptor_id="dinov2_v2",
                precision="fp16",
            )
            self.assertEqual(calls, 2)
            self.assertEqual(b2.cad_sha256, sha_diff_desc)

            b3 = build_or_load_template_bank(
                "obj",
                cube_v,
                cube_f,
                counting_encoder,
                cache_dir=cache_dir,
                num_views=12,
                descriptor_id="dinov2_v1",
                precision="fp32",
            )
            self.assertEqual(calls, 3)
            self.assertEqual(b3.cad_sha256, sha_diff_prec)

    def test_corrupt_truncated_and_bad_zlib_npz_rebuilds_cleanly(self) -> None:
        cube_v, cube_f = _make_box_mesh_mm(60.0, 60.0, 60.0)
        calls = 0

        def counting_encoder(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nonlocal calls
            calls += 1
            return _deterministic_crop_encoder(crops)

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "tpl_cache"
            bank1 = build_or_load_template_bank(
                "obj", cube_v, cube_f, counting_encoder, cache_dir=cache_dir, num_views=6
            )
            self.assertEqual(calls, 1)
            npz_files = list(cache_dir.glob("*.npz"))
            self.assertEqual(len(npz_files), 1)
            npz_path = npz_files[0]

            # Truncate valid zip mid-file (triggers BadZipFile / EOFError).
            valid_bytes = npz_path.read_bytes()
            npz_path.write_bytes(valid_bytes[: max(16, len(valid_bytes) // 3)])
            bank2 = build_or_load_template_bank(
                "obj", cube_v, cube_f, counting_encoder, cache_dir=cache_dir, num_views=6
            )
            self.assertEqual(calls, 2)
            self.assertEqual(bank2.cad_sha256, bank1.cad_sha256)

            # Write a valid zip container whose compressed entry payload is corrupted (zlib.error).
            with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("cad_sha256.npy", bytes(range(256)) * 4)
            raw = bytearray(npz_path.read_bytes())
            # Flip 2 bytes inside the deflated stream right after the 30-byte local header + filename.
            header_end = 30 + len("cad_sha256.npy")
            raw[header_end + 1] ^= 0xFF
            raw[header_end + 2] ^= 0xFF
            npz_path.write_bytes(bytes(raw))

            bank3 = build_or_load_template_bank(
                "obj", cube_v, cube_f, counting_encoder, cache_dir=cache_dir, num_views=6
            )
            self.assertEqual(calls, 3)
            self.assertEqual(bank3.cad_sha256, bank1.cad_sha256)

    def test_readonly_cache_dir_falls_back_in_memory(self) -> None:
        cube_v, cube_f = _make_box_mesh_mm(60.0, 60.0, 60.0)
        with tempfile.TemporaryDirectory() as tmp:
            ro_dir = Path(tmp) / "ro_cache"
            ro_dir.mkdir(parents=True)
            os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
            try:
                # Also mock mkstemp PermissionError when running as root so test always exercises OSError path.
                if os.geteuid() == 0:
                    ctx = mock.patch(
                        "foundationpose_perception_pipeline.inference.cad_seg.templates.tempfile.mkstemp",
                        side_effect=PermissionError("read-only filesystem"),
                    )
                else:
                    ctx = mock.patch.dict(os.environ, {}, clear=False)
                with ctx, self.assertLogs(
                    "foundationpose_perception_pipeline.inference.cad_seg.templates", level="WARNING"
                ):
                    bank = build_or_load_template_bank(
                        "obj",
                        cube_v,
                        cube_f,
                        _deterministic_crop_encoder,
                        cache_dir=ro_dir,
                        num_views=6,
                    )
                self.assertEqual(bank.cls_tokens.shape, (24, 16))
                self.assertEqual(list(ro_dir.glob("*.npz")), [])
            finally:
                os.chmod(ro_dir, stat.S_IRWXU)

    def test_build_template_bank_validates_descriptor_shapes_before_saving(self) -> None:
        cube_v, cube_f = _make_box_mesh_mm(60.0, 60.0, 60.0)
        bad_encoders = [
            # Wrong cls_tokens ndim.
            lambda crops: (
                np.ones((crops.shape[0], 1, 16), dtype=np.float32),
                np.ones((crops.shape[0], 256, 16), dtype=np.float32),
            ),
            # Wrong patch count.
            lambda crops: (
                np.ones((crops.shape[0], 16), dtype=np.float32),
                np.ones((crops.shape[0], 64, 16), dtype=np.float32),
            ),
            # Mismatched embed dim between CLS and patch tokens.
            lambda crops: (
                np.ones((crops.shape[0], 16), dtype=np.float32),
                np.ones((crops.shape[0], 256, 32), dtype=np.float32),
            ),
            # Wrong view count.
            lambda crops: (
                np.ones((crops.shape[0] + 1, 16), dtype=np.float32),
                np.ones((crops.shape[0] + 1, 256, 16), dtype=np.float32),
            ),
        ]
        for bad_enc in bad_encoders:
            with tempfile.TemporaryDirectory() as tmp:
                cache_dir = Path(tmp) / "tpl_cache"
                with self.assertRaises(ValueError):
                    build_or_load_template_bank(
                        "obj",
                        cube_v,
                        cube_f,
                        bad_enc,
                        cache_dir=cache_dir,
                        num_views=6,
                        patch_grid=16,
                    )
                self.assertFalse(cache_dir.exists() and any(cache_dir.glob("*.npz")))


class AmgTest(unittest.TestCase):
    def test_sample_depth_filtered_grid_filters_and_falls_back(self) -> None:
        pts_all = sample_depth_filtered_grid(120, 160, grid_size=8)
        self.assertEqual(pts_all.shape, (64, 2))
        self.assertEqual(pts_all.dtype, np.float32)
        self.assertTrue(np.all((pts_all[:, 0] > 0) & (pts_all[:, 0] < 160)))
        self.assertTrue(np.all((pts_all[:, 1] > 0) & (pts_all[:, 1] < 120)))

        # Left half valid in-range (1.0m); top-right missing depth (0 / NaN -> KEPT);
        # bottom-right valid out-of-range (5.0m -> DROPPED).
        depth = np.zeros((60, 80), dtype=np.float32)
        depth[:, :40] = 1.0
        depth[:15, 40:] = np.nan
        depth[15:30, 40:] = 0.0
        depth[30:, 40:] = 5.0
        pts_filtered = sample_depth_filtered_grid(
            120, 160, grid_size=8, depth_m=depth, min_depth_m=0.5, max_depth_m=2.0
        )
        # 32 left-half + 16 top-right missing-depth seeds = 48 kept; 16 bottom-right dropped.
        self.assertEqual(pts_filtered.shape, (48, 2))
        self.assertFalse(np.any((pts_filtered[:, 0] >= 80.0) & (pts_filtered[:, 1] >= 60.0)))
        self.assertEqual(
            int(np.count_nonzero((pts_filtered[:, 0] >= 80.0) & (pts_filtered[:, 1] < 60.0))),
            16,
        )

        # Valid too-close depth is also dropped while negative/inf missing depth is kept.
        depth_close = np.full((60, 80), 0.2, dtype=np.float32)
        depth_close[:, :40] = -1.0
        pts_close = sample_depth_filtered_grid(
            120, 160, grid_size=8, depth_m=depth_close, min_depth_m=0.5, max_depth_m=2.0
        )
        self.assertEqual(pts_close.shape, (32, 2))
        self.assertTrue(np.all(pts_close[:, 0] < 80.0))

        # When filtering drops every point (all valid out-of-range), fall back to the full grid.
        pts_fallback = sample_depth_filtered_grid(
            120, 160, grid_size=4, depth_m=np.full((60, 80), 5.0, dtype=np.float32), max_depth_m=2.0
        )
        self.assertEqual(pts_fallback.shape, (16, 2))

    def test_amg_defaults_and_logit_copy_does_not_pin_batch(self) -> None:
        grid_sig = inspect.signature(sample_depth_filtered_grid)
        self.assertEqual(grid_sig.parameters["grid_size"].default, 24)
        amg_sig = inspect.signature(generate_scene_proposals)
        self.assertEqual(amg_sig.parameters["grid_size"].default, 24)
        self.assertEqual(amg_sig.parameters["pred_iou_thresh"].default, 0.6)
        self.assertEqual(amg_sig.parameters["stability_thresh"].default, 0.65)

        seen_logit_bases: list[object] = []

        def tracking_decoder(
            point_coords: np.ndarray,
            point_labels: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            bsz = point_coords.shape[0]
            logits = np.full((bsz, 3, 32, 32), -4.0, dtype=np.float32)
            ious = np.full((bsz, 3), 0.1, dtype=np.float32)
            logits[:, 0, 8:24, 8:24] = 5.0
            ious[:, 0] = 0.85
            return logits, ious

        real_resize = cv2.resize

        def spy_resize(src: np.ndarray, dsize: tuple[int, int], **kwargs: object) -> np.ndarray:
            seen_logit_bases.append(src.base)
            return real_resize(src, dsize, **kwargs)

        with mock.patch(
            "foundationpose_perception_pipeline.inference.cad_seg.amg.cv2.resize",
            side_effect=spy_resize,
        ):
            proposals = generate_scene_proposals(
                tracking_decoder, image_height=80, image_width=100, grid_size=2, batch_size=4
            )
        self.assertEqual(proposals.masks.shape, (1, 80, 100))
        self.assertEqual(seen_logit_bases, [None])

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

    def test_consensus_rescue_recovers_repeated_low_contrast_mask_and_rejects_noise(self) -> None:
        self.assertEqual(DEFAULT_CONSENSUS_MIN_HITS, 6)
        self.assertAlmostEqual(DEFAULT_CONSENSUS_IOU_FLOOR, 0.52)
        self.assertAlmostEqual(DEFAULT_CONSENSUS_MAX_AREA_FRAC, 0.75)
        self.assertEqual(DEFAULT_CONSENSUS_MAX_MASKS, 8)
        img_h, img_w = 128, 128

        def consensus_decoder(
            point_coords: np.ndarray,
            point_labels: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            del point_labels
            bsz = point_coords.shape[0]
            logits = np.full((bsz, 3, 64, 64), -3.0, dtype=np.float32)
            ious = np.full((bsz, 3), 0.01, dtype=np.float32)

            for i in range(bsz):
                px = float(point_coords[i, 0, 0])
                py = float(point_coords[i, 0, 1])

                # Channel 0: repeated large low-contrast container mask (y=8..44, x=8..44, ~31.6% area)
                # emitted by 9 >= 6 distinct grid points with shallow logits (core 1.2, border 0.4 ->
                # stability ~0.28 < 0.65) and low pred_iou (0.05..0.35 < 0.60).
                if px < 700.0 and py < 700.0:
                    jitter = i % 2
                    logits[i, 0, 8 + jitter : 44, 8 : 44 - jitter] = 0.4
                    logits[i, 0, 14:38, 14:38] = 1.2
                    ious[i, 0] = 0.05 + 0.03 * (i % 6)

                # Channel 1: large (~82% > 75%) table/plate background mask -> MUST NOT rescue.
                logits[i, 1, 3:61, 3:61] = 1.5
                ious[i, 1] = 0.35

                # Channel 2: standard high-confidence small mask in bottom-right -> standard pass.
                if px > 700.0 and py > 700.0:
                    logits[i, 2, 46:58, 46:58] = 5.0
                    ious[i, 2] = 0.91

            # Inject a single-hit noisy large mask (only 1 grid point!) -> MUST NOT rescue.
            if bsz > 0 and float(point_coords[0, 0, 0]) < 200.0 and float(point_coords[0, 0, 1]) < 200.0:
                logits[0, 2, 4:32, 34:60] = 1.3
                ious[0, 2] = 0.45

            return logits, ious

        proposals = generate_scene_proposals(
            consensus_decoder,
            image_height=img_h,
            image_width=img_w,
            encoder_size=1024,
            grid_size=4,
            batch_size=16,
            pred_iou_thresh=0.6,
            stability_thresh=0.65,
            nms_iou_thresh=0.7,
            min_mask_pixels=64,
        )

        # Expect exactly 2 masks: 1 standard high-IoU small mask + 1 rescued consensus container mask.
        # Full-frame (>90%) mask and single-hit noisy mask must both be excluded.
        self.assertEqual(proposals.masks.shape, (2, img_h, img_w))
        areas = proposals.masks.sum(axis=(1, 2))
        large_idx = int(np.argmax(areas))
        small_idx = 1 - large_idx

        # Standard small mask keeps its ~0.91 pred_iou.
        self.assertAlmostEqual(float(proposals.iou_scores[small_idx]), 0.91, places=3)
        # Rescued large mask receives calibrated iou_prior >= DEFAULT_CONSENSUS_IOU_FLOOR (0.65)
        # and accurately covers the expected container footprint (~31% of 128x128).
        self.assertGreaterEqual(
            float(proposals.iou_scores[large_idx]), float(np.float32(DEFAULT_CONSENSUS_IOU_FLOOR))
        )
        area_frac = float(areas[large_idx]) / float(img_h * img_w)
        self.assertGreater(area_frac, 0.25)
        self.assertLess(area_frac, 0.40)

        # Disabling consensus rescue (consensus_min_hits=0) leaves only the 1 standard mask.
        proposals_no_cons = generate_scene_proposals(
            consensus_decoder,
            image_height=img_h,
            image_width=img_w,
            encoder_size=1024,
            grid_size=4,
            batch_size=16,
            pred_iou_thresh=0.6,
            stability_thresh=0.65,
            consensus_min_hits=0,
        )
        self.assertEqual(proposals_no_cons.masks.shape, (1, img_h, img_w))
        self.assertAlmostEqual(float(proposals_no_cons.iou_scores[0]), 0.91, places=3)

    def test_consensus_rescue_requires_distinct_grid_points(self) -> None:
        # 1 point emitting the same large mask on all 3 channels (3 masks, only 1 distinct point)
        # must NOT meet consensus_min_hits=2.
        def same_point_multi_channel_decoder(
            point_coords: np.ndarray,
            point_labels: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            del point_labels
            bsz = point_coords.shape[0]
            logits = np.full((bsz, 3, 64, 64), -3.0, dtype=np.float32)
            ious = np.full((bsz, 3), 0.01, dtype=np.float32)
            logits[0, :, 12:44, 12:44] = 1.2
            ious[0, :] = 0.25
            return logits, ious

        proposals = generate_scene_proposals(
            same_point_multi_channel_decoder,
            image_height=64,
            image_width=64,
            grid_size=2,
            batch_size=4,
            consensus_min_hits=2,
        )
        self.assertEqual(proposals.masks.shape, (0, 64, 64))

    def test_consensus_rescue_hit_count_aware_iou_prior_scaling(self) -> None:
        # 8x8 = 64 grid points:
        # - Mask A (top-left quadrant): emitted by exactly 6 distinct points (consensus_min_hits) -> floor 0.52.
        # - Mask B (top-right quadrant): emitted by 15 distinct points (min_hits + 9, half ramp) -> ~0.66.
        # - Mask C (bottom half): emitted by 30 distinct points (>= min_hits + 18) -> ceil 0.80.
        point_counter = 0

        def hit_scaling_decoder(
            point_coords: np.ndarray,
            point_labels: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            nonlocal point_counter
            del point_labels
            bsz = point_coords.shape[0]
            logits = np.full((bsz, 3, 64, 64), -3.0, dtype=np.float32)
            ious = np.full((bsz, 3), 0.01, dtype=np.float32)

            for i in range(bsz):
                gid = point_counter
                point_counter += 1
                if gid < 6:
                    logits[i, 0, 2:24, 2:24] = 1.2
                    ious[i, 0] = 0.20
                elif gid < 21:
                    logits[i, 1, 2:24, 36:58] = 1.2
                    ious[i, 1] = 0.20
                elif gid < 51:
                    logits[i, 2, 34:60, 12:52] = 1.2
                    ious[i, 2] = 0.20

            return logits, ious

        proposals = generate_scene_proposals(
            hit_scaling_decoder,
            image_height=64,
            image_width=64,
            grid_size=8,
            batch_size=32,
            pred_iou_thresh=0.6,
            stability_thresh=0.65,
        )
        self.assertEqual(proposals.masks.shape, (3, 64, 64))
        # Ordered descending by rescued iou_prior: Mask C (0.80) > Mask B (0.66) > Mask A (0.52).
        self.assertAlmostEqual(float(proposals.iou_scores[0]), 0.80, places=4)
        self.assertAlmostEqual(float(proposals.iou_scores[1]), 0.66, places=4)
        self.assertAlmostEqual(float(proposals.iou_scores[2]), 0.52, places=4)
        self.assertTrue(bool(proposals.masks[0, 45, 30]))
        self.assertTrue(bool(proposals.masks[1, 10, 45]))
        self.assertTrue(bool(proposals.masks[2, 10, 10]))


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
        # Matching mask is kept with high geo score; all-NaN depth hole mask is kept at neutral 0.5.
        np.testing.assert_array_equal(keep, np.array([1, 3], dtype=np.int64))
        self.assertGreater(float(geo_scores[0]), 0.85)
        self.assertAlmostEqual(float(geo_scores[1]), 0.5, places=6)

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

    def test_prefilter_tilted_45deg_plate_preserves_pca_extent(self) -> None:
        height, width = 240, 320
        fx = fy = 600.0
        cx, cy = 160.0, 120.0
        k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

        # Render a 0.10m x 0.05m thin plate tilted 45 degrees around the X axis at z0 = 1.0m.
        # Local coordinates (u in [-0.025, 0.025], v in [-0.05, 0.05]) map to:
        #   X = u, Y = v * cos(45), Z = 1.0 + v * sin(45).
        depth_m = np.full((height, width), np.nan, dtype=np.float32)
        mask = np.zeros((height, width), dtype=bool)
        cos45 = math.cos(math.radians(45.0))
        sin45 = math.sin(math.radians(45.0))

        # Inverse-map every pixel to the plane Z - Y = 1.0 (since tan(45) = 1) for exact coverage.
        yy, xx = np.mgrid[0:height, 0:width]
        xn = (xx - cx) / fx
        yn = (yy - cy) / fy
        denom = 1.0 - yn
        z_plane = 1.0 / denom
        x_3d = xn * z_plane
        y_3d = yn * z_plane
        v_local = y_3d / cos45
        inside = (np.abs(x_3d) <= 0.025) & (np.abs(v_local) <= 0.05) & (z_plane > 0.0)
        # Verify z_plane matches 1.0 + v_local * sin45 identically.
        np.testing.assert_allclose(z_plane[inside], 1.0 + v_local[inside] * sin45, atol=1e-5)

        mask[inside] = True
        depth_m[inside] = z_plane[inside].astype(np.float32)

        cad_extents = np.array([0.004, 0.05, 0.10], dtype=np.float32)
        cad_diameter = math.sqrt(0.004**2 + 0.05**2 + 0.10**2)
        keep, geo_scores = prefilter_by_3d_extent(
            mask[None],
            depth_m=depth_m,
            camera_matrix=k_mat,
            cad_extents_m=cad_extents,
            cad_diameter_m=cad_diameter,
        )
        np.testing.assert_array_equal(keep, np.array([0], dtype=np.int64))
        self.assertGreater(float(geo_scores[0]), 0.85)

        # Adding sparse background-bleed outlier pixels (3.0m wall) must still keep S_geo > 0.85.
        depth_bleed = depth_m.copy()
        mask_bleed = mask.copy()
        mask_bleed[0:2, 0:5] = True
        depth_bleed[0:2, 0:5] = 3.0
        keep_b, geo_b = prefilter_by_3d_extent(
            mask_bleed[None],
            depth_m=depth_bleed,
            camera_matrix=k_mat,
            cad_extents_m=cad_extents,
            cad_diameter_m=cad_diameter,
        )
        np.testing.assert_array_equal(keep_b, np.array([0], dtype=np.int64))
        self.assertGreater(float(geo_b[0]), 0.85)

    def test_prefilter_keeps_masks_with_fewer_than_three_valid_depth_pixels(self) -> None:
        height, width = 64, 64
        k_mat = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        depth_m = np.full((height, width), np.nan, dtype=np.float32)
        depth_m[10, 10] = 1.0  # 1 valid pixel in mask_one
        depth_m[30, 30] = 1.0  # 2 valid pixels in mask_two
        depth_m[30, 31] = 1.0

        mask_zero = np.zeros((height, width), dtype=bool)
        mask_zero[45:55, 45:55] = True
        mask_one = np.zeros((height, width), dtype=bool)
        mask_one[8:18, 8:18] = True
        mask_two = np.zeros((height, width), dtype=bool)
        mask_two[28:38, 28:38] = True

        masks = np.stack([mask_zero, mask_one, mask_two], axis=0)
        keep, geo_scores = prefilter_by_3d_extent(
            masks,
            depth_m=depth_m,
            camera_matrix=k_mat,
            cad_extents_m=np.array([0.05, 0.05, 0.10], dtype=np.float32),
            cad_diameter_m=0.12,
        )
        np.testing.assert_array_equal(keep, np.array([0, 1, 2], dtype=np.int64))
        np.testing.assert_allclose(geo_scores, np.array([0.5, 0.5, 0.5], dtype=np.float32))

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

    def test_score_single_mask_for_cad_parity_and_default_top_k(self) -> None:
        self.assertEqual(DEFAULT_TOP_K, 16)
        score_sig = inspect.signature(score_proposals_for_cad)
        self.assertEqual(score_sig.parameters["top_k"].default, 16)

        cube_v, cube_f = _make_box_mesh_mm(100.0, 100.0, 100.0)
        cube_colors = np.tile(np.array([[220, 40, 40]], dtype=np.uint8), (cube_v.shape[0], 1))
        cube_bank = build_or_load_template_bank(
            "red_cube",
            cube_v,
            cube_f,
            _deterministic_crop_encoder,
            vertex_colors=cube_colors,
            num_views=12,
        )
        cube_rgb, cube_mask, _, _ = render_cad_templates(
            cube_v, cube_f, vertex_colors=cube_colors, num_views=1, image_size=64
        )
        scene_h, scene_w = 240, 320
        scene_rgb = np.full((scene_h, scene_w, 3), 120, dtype=np.uint8)
        depth_m = np.full((scene_h, scene_w), 1.0, dtype=np.float32)
        k_mat = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        m_cube = np.zeros((scene_h, scene_w), dtype=bool)
        m_cube[80:144, 30:94] = cube_mask[0]
        scene_rgb[80:144, 30:94][cube_mask[0]] = cube_rgb[0][cube_mask[0]]
        ys, xs = np.nonzero(m_cube)
        box_cube = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)

        single_props = SceneProposals(
            masks=m_cube[None],
            boxes_xyxy=box_cube[None],
            iou_scores=np.array([0.82], dtype=np.float32),
            stability_scores=np.array([0.9], dtype=np.float32),
        )
        _, batch_scores_depth, _ = score_proposals_for_cad(
            single_props,
            scene_rgb,
            cube_bank,
            _deterministic_crop_encoder,
            depth_m=depth_m,
            camera_matrix=k_mat,
            confidence_threshold=0.0,
            top_k=1,
        )
        single_score_depth = score_single_mask_for_cad(
            m_cube,
            box_cube,
            0.82,
            scene_rgb,
            cube_bank,
            _deterministic_crop_encoder,
            depth_m=depth_m,
            camera_matrix=k_mat,
        )
        self.assertAlmostEqual(single_score_depth, float(batch_scores_depth[0]), places=6)

        _, batch_scores_nodepth, _ = score_proposals_for_cad(
            single_props,
            scene_rgb,
            cube_bank,
            _deterministic_crop_encoder,
            confidence_threshold=0.0,
            top_k=1,
        )
        single_score_nodepth = score_single_mask_for_cad(
            m_cube,
            box_cube,
            0.82,
            scene_rgb,
            cube_bank,
            _deterministic_crop_encoder,
        )
        self.assertAlmostEqual(single_score_nodepth, float(batch_scores_nodepth[0]), places=6)

        # Edge cases: empty mask, NaN IoU, and 3D-extent-rejected background mask all score 0.0.
        self.assertEqual(
            score_single_mask_for_cad(
                np.zeros((scene_h, scene_w), dtype=bool),
                box_cube,
                0.9,
                scene_rgb,
                cube_bank,
                _deterministic_crop_encoder,
            ),
            0.0,
        )
        self.assertEqual(
            score_single_mask_for_cad(
                m_cube,
                box_cube,
                float("nan"),
                scene_rgb,
                cube_bank,
                _deterministic_crop_encoder,
            ),
            0.0,
        )
        self.assertEqual(
            score_single_mask_for_cad(
                np.ones((scene_h, scene_w), dtype=bool),
                np.array([0.0, 0.0, float(scene_w), float(scene_h)], dtype=np.float32),
                0.95,
                scene_rgb,
                cube_bank,
                _deterministic_crop_encoder,
                depth_m=depth_m,
                camera_matrix=k_mat,
            ),
            0.0,
        )

    def test_roll_max_pooling_selects_distinct_base_viewpoints(self) -> None:
        # 6 base 3D viewpoints x 4 in-plane rolls = 24 templates.
        # Base view 0 has ALL 4 rolled copies matching feature e0; base views 1..5 match feature e1
        # only at roll=2 (and orthogonal at other rolls).
        num_base = 6
        num_rolls = 4
        total_v = num_base * num_rolls
        dim = 8
        num_patches = 16

        tmpl_cls = np.zeros((total_v, dim), dtype=np.float32)
        tmpl_patches = np.zeros((total_v, num_patches, dim), dtype=np.float32)
        tmpl_fg = np.ones((total_v, num_patches), dtype=bool)
        for r in range(num_rolls):
            # Base view 0: all 4 rolls match e0.
            tmpl_cls[r * num_base + 0, 0] = 1.0
            tmpl_patches[r * num_base + 0, :, 0] = 1.0
            for b in range(1, num_base):
                if r == 2:
                    # Winning roll=2 matches e1 cleanly at cos ~ 0.85 (with orthogonal residual).
                    tmpl_cls[r * num_base + b, 1] = 0.85
                    tmpl_cls[r * num_base + b, 2] = math.sqrt(1.0 - 0.85**2)
                    tmpl_patches[r * num_base + b, :, 1] = 1.0
                else:
                    # Non-winning rolls are orthogonal so we verify the winning roll index is routed to S_app.
                    tmpl_cls[r * num_base + b, 3] = 1.0
                    tmpl_patches[r * num_base + b, :, 3] = 1.0

        bank = CadTemplateBank(
            cad_sha256="roll_test",
            cls_tokens=tmpl_cls,
            patch_tokens=tmpl_patches,
            patch_fg_masks=tmpl_fg,
            extents_m=np.array([0.05, 0.05, 0.15], dtype=np.float32),
            diameter_m=0.16,
            template_areas=np.full((total_v,), 0.25, dtype=np.float32),
            template_aspect_ratios=np.full((total_v,), 1.0, dtype=np.float32),
            template_fill_ratios=np.full((total_v,), 1.0, dtype=np.float32),
            template_proj_extents_m=np.tile(np.array([[0.05, 0.15]], dtype=np.float32), (total_v, 1)),
            num_inplane_rotations=num_rolls,
        )

        # Two identical square masks: Proposal 0 encodes as e0 (matches 1 base view x 4 rolls),
        # Proposal 1 encodes as e1 (matches 5 distinct base views at roll=2).
        m0 = np.zeros((64, 64), dtype=bool)
        m0[10:30, 10:30] = True
        m1 = np.zeros((64, 64), dtype=bool)
        m1[10:30, 34:54] = True
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[m0] = [255, 0, 0]
        rgb[m1] = [0, 255, 0]
        proposals = SceneProposals(
            masks=np.stack([m0, m1], axis=0),
            boxes_xyxy=np.array([[10, 10, 30, 30], [34, 10, 54, 30]], dtype=np.float32),
            iou_scores=np.array([0.90, 0.90], dtype=np.float32),
            stability_scores=np.array([0.90, 0.90], dtype=np.float32),
        )

        def fake_encoder(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            cls_out = np.zeros((crops.shape[0], dim), dtype=np.float32)
            patch_out = np.zeros((crops.shape[0], num_patches, dim), dtype=np.float32)
            for idx in range(crops.shape[0]):
                if float(crops[idx, 0].mean()) > float(crops[idx, 1].mean()):
                    cls_out[idx, 0] = 1.0
                    patch_out[idx, :, 0] = 1.0
                else:
                    cls_out[idx, 1] = 1.0
                    patch_out[idx, :, 1] = 1.0
            return cls_out, patch_out

        _, scores, masks = score_proposals_for_cad(
            proposals,
            rgb,
            bank,
            fake_encoder,
            confidence_threshold=0.0,
            top_k=2,
        )
        self.assertEqual(scores.shape, (2,))
        # Proposal 1 (5 distinct base views @ 0.85 + roll=2 patch match @ 1.0) must clearly beat
        # Proposal 0 (4 rolled copies of 1 base view -> only 1/5 distinct views = S_sem 0.20).
        self.assertTrue(np.array_equal(masks[0], m1))
        self.assertGreater(float(scores[0]), float(scores[1]) + 0.20)
        # Proposal 1 must also achieve high total score (confirming roll=2 patch match was used).
        self.assertGreater(float(scores[0]), 0.85)

    def test_view_coupled_2d_shape_and_3d_geo_penalize_mismatched_rib_and_sliver(self) -> None:
        # 1. Direct check: a thin rib [7.9, 16.6, 69.7]mm matched to top-down SSD views
        # ([70, 100]mm) must get low view-coupled S_geo (not 0.884 from orthogonal edge plane).
        rib_obs = np.array([0.0079, 0.0166, 0.0697], dtype=np.float64)
        top_views_proj = np.array([[0.070, 0.100], [0.068, 0.099]], dtype=np.float32)
        ssd_obs = np.array([0.007, 0.070, 0.100], dtype=np.float64)
        rib_geo = _view_coupled_geometric_consistency_score(rib_obs, top_views_proj)
        ssd_geo = _view_coupled_geometric_consistency_score(ssd_obs, top_views_proj)
        self.assertLess(rib_geo, 0.25)
        self.assertGreater(ssd_geo, 0.95)

        # 2. End-to-end RGB-D & RGB-only scoring: SSD-like object (100x70x7mm) with 5 top views
        # (area=0.35, ar=0.70, proj=[0.07, 0.10]) and 1 razor-thin edge sliver (area=0.05, ar=0.10,
        # proj=[0.007, 0.07]).
        dim = 8
        num_patches = 16
        tmpl_cls = np.zeros((6, dim), dtype=np.float32)
        tmpl_cls[:5, 0] = 1.0  # Top views -> feature e0
        tmpl_cls[5, 1] = 1.0   # Edge sliver -> feature e1
        tmpl_patches = np.zeros((6, num_patches, dim), dtype=np.float32)
        tmpl_patches[:5, :, 0] = 1.0
        tmpl_patches[5, :, 1] = 1.0
        tmpl_fg = np.ones((6, num_patches), dtype=bool)
        tmpl_areas = np.array([0.35, 0.35, 0.35, 0.35, 0.35, 0.05], dtype=np.float32)
        tmpl_ar = np.array([0.70, 0.70, 0.70, 0.70, 0.70, 0.10], dtype=np.float32)
        tmpl_fill = np.ones((6,), dtype=np.float32)
        tmpl_proj = np.array(
            [
                [0.070, 0.100],
                [0.070, 0.100],
                [0.070, 0.100],
                [0.070, 0.100],
                [0.070, 0.100],
                [0.007, 0.070],
            ],
            dtype=np.float32,
        )
        bank = CadTemplateBank(
            cad_sha256="view_coupled_test",
            cls_tokens=tmpl_cls,
            patch_tokens=tmpl_patches,
            patch_fg_masks=tmpl_fg,
            extents_m=np.array([0.007, 0.070, 0.100], dtype=np.float32),
            diameter_m=math.sqrt(0.007**2 + 0.070**2 + 0.100**2),
            template_areas=tmpl_areas,
            template_aspect_ratios=tmpl_ar,
            template_fill_ratios=tmpl_fill,
            template_proj_extents_m=tmpl_proj,
            num_inplane_rotations=1,
        )

        # Scene at z=1.0m, f=500px -> 1px = 2mm.
        # m_ssd: 50x35 px -> 100x70 mm, ar=0.70 (true top-down SSD, matches e0).
        # m_rib: 35x8 px -> 70x16 mm, ar=0.23 (thin rib spuriously matching top-down e0).
        # m_sliver: 35x4 px -> 70x8 mm, ar=0.11 (thin border strip matching edge sliver e1).
        scene_h, scene_w = 200, 240
        k_mat = np.array([[500.0, 0.0, 120.0], [0.0, 500.0, 100.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        depth_m = np.full((scene_h, scene_w), 1.0, dtype=np.float32)
        rgb = np.zeros((scene_h, scene_w, 3), dtype=np.uint8)

        m_ssd = np.zeros((scene_h, scene_w), dtype=bool)
        m_ssd[60:95, 40:90] = True
        rgb[m_ssd] = [240, 20, 20]

        m_rib = np.zeros((scene_h, scene_w), dtype=bool)
        m_rib[120:128, 40:75] = True
        rgb[m_rib] = [240, 20, 20]

        m_sliver = np.zeros((scene_h, scene_w), dtype=bool)
        m_sliver[60:95, 160:164] = True
        rgb[m_sliver] = [20, 20, 240]

        def _box(m: np.ndarray) -> np.ndarray:
            ys, xs = np.nonzero(m)
            return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)

        proposals = SceneProposals(
            masks=np.stack([m_rib, m_sliver, m_ssd], axis=0),
            boxes_xyxy=np.stack([_box(m_rib), _box(m_sliver), _box(m_ssd)], axis=0),
            iou_scores=np.array([0.90, 0.90, 0.90], dtype=np.float32),
            stability_scores=np.array([0.90, 0.90, 0.90], dtype=np.float32),
        )

        def color_encoder(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            cls_out = np.zeros((crops.shape[0], dim), dtype=np.float32)
            patch_out = np.zeros((crops.shape[0], num_patches, dim), dtype=np.float32)
            for idx in range(crops.shape[0]):
                if float(crops[idx, 0].mean()) > float(crops[idx, 2].mean()):
                    cls_out[idx, 0] = 1.0
                    patch_out[idx, :, 0] = 1.0
                else:
                    cls_out[idx, 1] = 1.0
                    patch_out[idx, :, 1] = 1.0
            return cls_out, patch_out

        # RGB-D: true top-down SSD must rank #1 over both the thin rib and razor-thin sliver.
        _, scores_rgbd, masks_rgbd = score_proposals_for_cad(
            proposals,
            rgb,
            bank,
            color_encoder,
            depth_m=depth_m,
            camera_matrix=k_mat,
            confidence_threshold=0.0,
            top_k=3,
        )
        self.assertEqual(scores_rgbd.shape, (3,))
        self.assertTrue(np.array_equal(masks_rgbd[0], m_ssd))
        self.assertGreater(float(scores_rgbd[0]), float(scores_rgbd[1]) + 0.15)

        # RGB-only: true SSD must still rank #1 over both rib (2D shape mismatch) and sliver (vis damping).
        _, scores_rgb, masks_rgb = score_proposals_for_cad(
            proposals,
            rgb,
            bank,
            color_encoder,
            confidence_threshold=0.0,
            top_k=3,
        )
        self.assertEqual(scores_rgb.shape, (3,))
        self.assertTrue(np.array_equal(masks_rgb[0], m_ssd))
        self.assertGreater(float(scores_rgb[0]), float(scores_rgb[1]) + 0.15)

        # Border-clipped mask relaxes 2D shape penalty vs identical-aspect interior mask.
        m_border_rib = np.zeros((scene_h, scene_w), dtype=bool)
        m_border_rib[0:8, 40:75] = True  # Touches y=0 border
        rgb_clip = rgb.copy()
        rgb_clip[m_border_rib] = [240, 20, 20]
        score_interior = score_single_mask_for_cad(
            m_rib, _box(m_rib), 0.90, rgb_clip, bank, color_encoder
        )
        score_border = score_single_mask_for_cad(
            m_border_rib, _box(m_border_rib), 0.90, rgb_clip, bank, color_encoder
        )
        self.assertGreater(score_border, score_interior)

    def test_trimmed_patch_matching_tolerates_30_percent_occlusion(self) -> None:
        dim = 8
        num_patches = 24
        tmpl_patches = np.zeros((1, num_patches, dim), dtype=np.float32)
        tmpl_fg = np.zeros((1, num_patches), dtype=bool)
        # 20 distinct foreground patches on the template (e0..e3 repeated cleanly).
        tmpl_fg[0, :20] = True
        tmpl_patches[0, :20, 0] = 1.0

        # Proposal A: 14/20 patches (70%) match e0 identically, 6/20 (30%) are occluded (orthogonal e1).
        prop_30_occ = np.zeros((1, num_patches, dim), dtype=np.float32)
        prop_30_occ[0, :14, 0] = 1.0
        prop_30_occ[0, 14:20, 1] = 1.0
        prop_fg = tmpl_fg.copy()

        # Make template patches have 6 distinct occluded patches too (e2 on template, e1 on proposal)
        # so both p2t and t2p have 30% zero-similarity entries.
        tmpl_patches[0, 14:20, 0] = 0.0
        tmpl_patches[0, 14:20, 2] = 1.0

        top_views = np.zeros((1, 1), dtype=np.int64)
        s_app_30 = _compute_appearance_scores(prop_30_occ, prop_fg, tmpl_patches, tmpl_fg, top_views)
        # Top-70% trimmed mean drops the 30% occluded patches -> stays ~1.0.
        self.assertGreater(float(s_app_30[0]), 0.99)

        # Proposal B: 50% occluded (10/20 matching, 10/20 orthogonal) must drop noticeably.
        prop_50_occ = np.zeros((1, num_patches, dim), dtype=np.float32)
        prop_50_occ[0, :10, 0] = 1.0
        prop_50_occ[0, 10:20, 1] = 1.0
        tmpl_50 = tmpl_patches.copy()
        tmpl_50[0, 10:20, 0] = 0.0
        tmpl_50[0, 10:20, 2] = 1.0
        s_app_50 = _compute_appearance_scores(prop_50_occ, prop_fg, tmpl_50, tmpl_fg, top_views)
        self.assertLess(float(s_app_50[0]), 0.75)

        # Small patch count (< 8): uses full mean (4/6 matching -> 2/3).
        small_fg = np.zeros((1, num_patches), dtype=bool)
        small_fg[0, :6] = True
        small_p = np.zeros((1, num_patches, dim), dtype=np.float32)
        small_p[0, :4, 0] = 1.0
        small_p[0, 4:6, 1] = 1.0
        small_t = np.zeros((1, num_patches, dim), dtype=np.float32)
        small_t[0, :4, 0] = 1.0
        small_t[0, 4:6, 2] = 1.0
        s_app_small = _compute_appearance_scores(small_p, small_fg, small_t, small_fg, top_views)
        self.assertAlmostEqual(float(s_app_small[0]), 4.0 / 6.0, places=5)


if __name__ == "__main__":
    unittest.main()
