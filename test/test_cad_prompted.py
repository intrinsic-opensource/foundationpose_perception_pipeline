#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract and regression tests for CAD-prompted rendering, caching, scoring, and Pass 2 refinement."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from foundationpose_perception_pipeline.geometry import ensure_rgb_uint8
from foundationpose_perception_pipeline.inference.cad_prompted.backend import CadPromptedConfig
from foundationpose_perception_pipeline.inference.cad_prompted.detector import CadPromptedDetector
from foundationpose_perception_pipeline.inference.cad_prompted.renderer import (
    TemplateRenderSpec,
    _apply_monotonic_dark_albedo_lift,
    _extract_submesh,
    _look_at_rotation,
    _make_confined_resolver,
    _rasterize_view_zbuf,
    _RenderSubmesh,
    render_cad_templates,
)
from foundationpose_perception_pipeline.inference.cad_prompted.scoring import (
    _appearance_scores,
    score_proposals_for_cad,
)
from foundationpose_perception_pipeline.inference.cad_prompted.templates import (
    CadTemplateBank,
    _try_load_cached_bank,
    build_or_load_template_bank,
    cache_file_path,
    mesh_sidecar_paths,
)
from foundationpose_perception_pipeline.inference.config import (
    DetectionConfig,
    InferenceConfig,
    PoseConfig,
    RefinementConfig,
    SelectionConfig,
)
from foundationpose_perception_pipeline.inference.detect import base_text_state_from_prompt_state
from foundationpose_perception_pipeline.inference.engine import PoseEstimator
from foundationpose_perception_pipeline.inference.refine import apply_sam3_refinement
from foundationpose_perception_pipeline.inference.sam2.proposals import SceneProposals
from foundationpose_perception_pipeline.inference.select import mark_selected_filter_results, select_proposals
from foundationpose_perception_pipeline.pose import PoseFilterResult, PoseRenderer


def _box_mesh_mm(sx: float, sy: float, sz: float) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    verts = np.array(
        [
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return verts, faces


def _crop_mean_descriptor(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = crops.shape[0]
    if n == 0:
        return np.zeros((0, 8), dtype=np.float32), np.zeros((0, 16, 8), dtype=np.float32)
    feat = np.concatenate(
        [crops.mean(axis=(2, 3)) + 2.0, crops.std(axis=(2, 3)) + 0.5, np.ones((n, 2), dtype=np.float32)],
        axis=1,
    )
    feat /= np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-6)
    return feat.astype(np.float32), np.repeat(feat[:, None, :], 16, axis=1).astype(np.float32)


class RendererAndScoringTest(unittest.TestCase):
    def test_zbuffer_keeps_offset_label_visible_at_oblique_angle(self) -> None:
        body_v, body_f = _box_mesh_mm(120.0, 80.0, 20.0)
        lbl_v = np.array(
            [[-40.0, -25.0, 10.2], [40.0, -25.0, 10.2], [40.0, 25.0, 10.2], [-40.0, 25.0, 10.2]],
            dtype=np.float32,
        )
        lbl_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        subs = [
            _RenderSubmesh(body_v * 0.001, body_f, solid_color=np.array([40.0, 40.0, 40.0], dtype=np.float32)),
            _RenderSubmesh(lbl_v * 0.001, lbl_f, solid_color=np.array([245.0, 245.0, 245.0], dtype=np.float32), cull_backfaces=False),
        ]
        vp = np.array([0.8, 0.3, 0.52], dtype=np.float32)
        rgb, mask, _ = _rasterize_view_zbuf(subs, _look_at_rotation(vp / float(np.linalg.norm(vp))), 0.25, 260.0, 128)
        self.assertGreater(int(np.count_nonzero((rgb.mean(axis=2) > 130) & mask)), 200)

    def test_thin_plate_produces_zero_empty_views(self) -> None:
        verts, faces = _box_mesh_mm(100.0, 100.0, 0.4)
        _, masks, _ = render_cad_templates(
            verts, faces, spec=TemplateRenderSpec(num_views=42, num_inplane_rotations=1, image_size=128)
        )
        self.assertTrue(np.all(masks.reshape(42, -1).sum(axis=1) > 0))

    def test_confined_resolver_blocks_traversal_and_network_uris(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "ok.png").write_bytes(b"ok")
            resolver = _make_confined_resolver(base, SimpleNamespace())
            self.assertEqual(resolver.get("ok.png"), b"ok")
            for bad in ("../etc/passwd", "/etc/passwd", "http://example.com/a.png", "file:///etc/passwd"):
                with self.assertRaises(ValueError):
                    resolver.get(bad)

    def test_empty_template_views_cannot_score_blank_distractors(self) -> None:
        bank = CadTemplateBank(
            cad_sha256="a" * 64,
            cls_tokens=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
            patch_tokens=np.array([[[0.0, 1.0]] * 4, [[1.0, 0.0]] * 4], dtype=np.float32),
            patch_fg_masks=np.array([[True] * 4, [False] * 4], dtype=bool),
            extents_m=np.array([0.05, 0.05, 0.05], dtype=np.float32),
            diameter_m=0.08,
            template_areas=np.array([400.0, 0.0], dtype=np.float32),
            template_aspect_ratios=np.array([1.0, 0.0], dtype=np.float32),
            template_fill_ratios=np.array([1.0, 0.0], dtype=np.float32),
            template_proj_extents_m=np.array([[0.05, 0.05], [0.0, 0.0]], dtype=np.float32),
        )
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:24, 8:24] = True
        props = SceneProposals(
            boxes_xyxy=np.array([[8.0, 8.0, 24.0, 24.0]], dtype=np.float32),
            masks=mask[None],
            iou_preds=np.array([0.9], dtype=np.float32),
            image_height=32,
            image_width=32,
        )
        boxes, scores, _ = score_proposals_for_cad(
            np.full((32, 32, 3), 120, dtype=np.uint8),
            props,
            bank,
            lambda _: (np.array([[1.0, 0.0]], dtype=np.float32), np.array([[[1.0, 0.0]] * 4], dtype=np.float32)),
            crop_size=16,
            patch_grid=2,
            confidence_threshold=0.2,
        )
        self.assertEqual((len(boxes), len(scores)), (0, 0))

    def test_content_addressed_cache_hit_and_nan_rejection(self) -> None:
        verts, faces = _box_mesh_mm(50.0, 50.0, 50.0)
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            calls = 0

            def _enc(crops: np.ndarray):
                nonlocal calls
                calls += 1
                return _crop_mean_descriptor(crops)

            spec = TemplateRenderSpec(num_views=4, num_inplane_rotations=1, image_size=64, crop_size=64)
            kw = dict(descriptor_id="d1", spec=spec, cache_dir=cache_dir, patch_grid=4)
            bank1 = build_or_load_template_bank(verts, faces, _enc, **kw)
            bank2 = build_or_load_template_bank(verts, faces, _enc, **kw)
            self.assertEqual((calls, bank1.cad_sha256), (1, bank2.cad_sha256))

            cache_path = cache_file_path(cache_dir, bank1.cad_sha256)
            with np.load(cache_path, allow_pickle=False) as d:
                payload = {k: d[k] for k in d.files}
            payload["extents_m"] = np.array([float("nan"), 0.05, 0.05], dtype=np.float32)
            np.savez(cache_path, **payload)
            build_or_load_template_bank(verts, faces, _enc, **kw)
            self.assertEqual(calls, 2)

            cache_path.write_bytes(b"corrupt")
            build_or_load_template_bank(verts, faces, _enc, **kw)
            self.assertEqual(calls, 3)

    def test_trimmed_patch_matching_tolerates_partial_occlusion(self) -> None:
        tmpl = np.zeros((1, 10, 4), dtype=np.float32)
        tmpl[0, :, 0] = 1.0
        prop_occ = tmpl.copy()
        prop_occ[0, :3, 0], prop_occ[0, :3, 1] = 0.0, 1.0
        prop_wrong = np.zeros_like(tmpl)
        prop_wrong[0, :, 2] = 1.0
        fg, top_v, vis = np.ones((1, 10), dtype=bool), np.zeros((1, 1), dtype=np.int64), np.ones((1,), dtype=np.float32)
        self.assertGreater(float(_appearance_scores(prop_occ, fg, tmpl, fg, top_v, vis, 0.65)[0]), 0.99)
        self.assertAlmostEqual(float(_appearance_scores(prop_wrong, fg, tmpl, fg, top_v, vis, 0.65)[0]), 0.0, places=5)

    def test_dark_albedo_lift_preserves_cull_backfaces_and_sidecar_matching(self) -> None:
        v, f = _box_mesh_mm(10.0, 10.0, 10.0)
        sub = _RenderSubmesh(v, f, solid_color=np.array([5.0, 5.0, 5.0], dtype=np.float32), cull_backfaces=True)
        lifted = _apply_monotonic_dark_albedo_lift([sub], 48.0)
        self.assertTrue(lifted[0].cull_backfaces)
        self.assertGreaterEqual(float(lifted[0].solid_color[0]), 48.0)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for name in ("obj_000001.ply", "obj_000001.png", "obj_000001_tex.png", "obj_000001.base.png", "obj_0000010.png", "obj_000001.glb"):
                (d / name).write_bytes(b"x")
            self.assertEqual(
                [p.name for p in mesh_sidecar_paths(d / "obj_000001.ply")],
                ["obj_000001.base.png", "obj_000001.png", "obj_000001_tex.png"],
            )
            models_dir = d / "ds" / "models"
            models_dir.mkdir(parents=True)
            (models_dir / "obj_000001.glb").write_bytes(b"glb")
            (models_dir / "obj_000001.ply").write_bytes(b"ply")
            self.assertEqual(PoseRenderer(d, "models").mesh_path("ds", 1).name, "obj_000001.ply")

    def test_subdirectory_referenced_sidecars_and_traversal_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "outside.png").write_bytes(b"secret")
            asset = root / "part"
            (asset / "textures" / "nested").mkdir(parents=True)
            (asset / "mats").mkdir()
            (asset / "textures" / "albedo.png").write_bytes(b"a")
            (asset / "textures" / "nested" / "diff.png").write_bytes(b"d")
            (asset / "textures" / "unused.png").write_bytes(b"u")
            (asset / "buf.bin").write_bytes(b"b")

            gltf = asset / "model.gltf"
            gltf.write_text(
                json.dumps({
                    "images": [{"uri": "textures/albedo.png"}, {"uri": "../outside.png"}, {"uri": "data:image/png;base64,AA"}],
                    "buffers": [{"uri": "buf.bin"}],
                }),
                encoding="utf-8",
            )
            self.assertEqual(
                [p.relative_to(asset).as_posix() for p in mesh_sidecar_paths(gltf)],
                ["buf.bin", "textures/albedo.png"],
            )

            (asset / "mats" / "part.mtl").write_text(
                "map_Kd -s 1 1 ../textures/nested/diff.png\nbump ../../outside.png\n",
                encoding="utf-8",
            )
            obj = asset / "part.obj"
            obj.write_text("mtllib mats/part.mtl\n", encoding="utf-8")
            self.assertEqual(
                [p.relative_to(asset).as_posix() for p in mesh_sidecar_paths(obj)],
                ["mats/part.mtl", "textures/nested/diff.png"],
            )

    def test_sidecar_symlink_security_resolver_namespace_and_cache_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "outside.png").write_bytes(b"secret")
            asset = root / "part"
            (asset / "mats").mkdir(parents=True)
            (asset / "textures").mkdir()
            (asset / "textures" / "my albedo.png").write_bytes(b"a")
            (asset / "secret.txt").write_bytes(b"nope")
            (asset / "obj.ply").write_bytes(b"ply")
            os.symlink(root / "outside.png", asset / "obj_escape.png")
            os.symlink(asset / "secret.txt", asset / "obj_wrongext.png")
            os.symlink(asset / "obj_loop.png", asset / "obj_loop.png")
            self.assertEqual(mesh_sidecar_paths(asset / "obj.ply"), [])

            gltf = asset / "model.gltf"
            gltf.write_text(
                json.dumps({
                    "images": [
                        {"uri": "textures/my%20albedo.png"},
                        {"uri": "..%2Foutside.png"},
                        {"uri": "textures/bad\x00.png"},
                    ],
                }),
                encoding="utf-8",
            )
            self.assertEqual(
                [p.relative_to(asset).as_posix() for p in mesh_sidecar_paths(gltf)],
                ["textures/my albedo.png"],
            )

            resolver = _make_confined_resolver(asset, SimpleNamespace())
            self.assertNotIn("obj_escape.png", resolver.keys())
            self.assertEqual(resolver.namespaced("mats").get("../textures/my albedo.png"), b"a")
            with self.assertRaises(ValueError):
                resolver.namespaced("mats").get("../../outside.png")

            self.assertIsNone(_extract_submesh(SimpleNamespace(vertices=np.zeros((3, 3)), faces=None), np.eye(4), max_texture_side=64))
            self.assertIsNone(_extract_submesh(SimpleNamespace(vertices=None, faces=np.zeros((1, 3))), np.eye(4), max_texture_side=64))

            for bad_sha in ("../evil", "short", "G" * 32, "a" * 31 + "/"):
                with self.assertRaises(ValueError):
                    cache_file_path(asset, bad_sha)

            npy_path = asset / "raw.npy"
            np.save(npy_path, np.zeros((2,), dtype=np.float32))
            self.assertIsNone(_try_load_cached_bank(npy_path, "a" * 64, num_views=1, num_inplane_rotations=1, patch_grid=1))


class EndToEndPass2RefinementTest(unittest.TestCase):
    def test_pass1_and_nonzero_pass2_rescoring_and_scene_isolation(self) -> None:
        verts, faces = _box_mesh_mm(100.0, 100.0, 100.0)
        h, w = 128, 128
        k = np.array([[500.0, 0.0, 64.0], [0.0, 500.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        depth = np.full((h, w), 1.0, dtype=np.float32)
        rgb = np.full((h, w, 3), 180, dtype=np.uint8)
        good_mask = np.zeros((h, w), dtype=bool)
        good_mask[39:89, 39:89] = True
        box = np.array([[39.0, 39.0, 89.0, 89.0]], dtype=np.float32)
        encode_calls = 0

        def _enc(crops: np.ndarray):
            nonlocal encode_calls
            encode_calls += 1
            return _crop_mean_descriptor(crops)

        mask_gen = SimpleNamespace(
            box_mask=good_mask,
            encode_image=lambda im: ({"image_embed": np.zeros((1, 2, 4, 4), np.float32)}, ensure_rgb_uint8(im), h, w),
            generate_proposals_from_boxes=lambda bb, bx, sc, **kw: SceneProposals(
                box, good_mask[None], np.array([0.9], np.float32), h, w
            ),
            decode_box=lambda bb, b, **kw: ([mask_gen.box_mask], [0.95]),
            release=lambda: None,
        )
        descriptor = SimpleNamespace(crop_size=64, patch_grid=4, descriptor_dim=8, descriptor_id="fake", encode_crops=_enc, release=lambda: None)
        proposer = SimpleNamespace(propose_boxes=lambda im, **kw: (box, np.array([0.6], np.float32)), release=lambda: None)
        det_cfg = DetectionConfig.from_preset("cad_prompted")
        detector = CadPromptedDetector(
            mask_gen,
            descriptor,
            box_proposer=proposer,
            config=CadPromptedConfig(num_views=4, num_inplane_rotations=1, template_image_size=64, no_template_cache=True),
            confidence_threshold=det_cfg.confidence_threshold,
        )
        renderer = SimpleNamespace(
            mesh=lambda ds, oid: (verts, faces),
            mesh_path=lambda ds, oid: Path("/nonexistent/obj_000001.ply"),
            mesh_extents_mm=lambda ds, oid: (100.0, 100.0, 100.0),
            render_mask_from_pose=lambda *a: good_mask,
        )
        estimator = PoseEstimator(
            processor=detector,
            pose_registry=SimpleNamespace(close=lambda: None, get=lambda *a: object()),
            pose_renderer=renderer,
            dataset_root=Path("."),
            run_foundationpose_for_proposals=lambda *, masks, **kw: [
                PoseFilterResult(i, False, -5.0, 0.01, 0.5, 0.8, [1, 0, 0, 0.0, 0, 1, 0, 0.0, 0, 0, 1, 1.0, 0, 0, 0, 1], [39.0, 39.0, 89.0, 89.0], None)
                for i in range(len(masks))
            ],
            apply_sam3_refinement=apply_sam3_refinement,
            select_proposals=select_proposals,
            mark_selected_filter_results=mark_selected_filter_results,
            base_text_state_from_prompt_state=base_text_state_from_prompt_state,
            no_refinement_policy="none",
        )
        target = SimpleNamespace(dataset="demo", obj_id=1)
        state = estimator.begin_scene(rgb, (w, h), depth_m=depth, camera_matrix=k)
        raw_boxes, raw_scores, raw_masks, base_state = estimator.propose("unused", state, target=target)
        self.assertEqual(len(raw_boxes), 1)
        self.assertGreater(float(raw_scores[0]), 0.5)

        calls_before_p2 = encode_calls
        inf_cfg = InferenceConfig(
            detection=det_cfg,
            pose=PoseConfig(n_refine=1, n_hypotheses=1),
            refinement=RefinementConfig(policy="replace_mid_nms06", low_miou=0.2, high_miou=0.8, nms_threshold=0.6),
            selection=SelectionConfig(policy="soft_global_v1", cutoff=2.0, fp_score_divisor=30.0, pose_nms_mm=10.0),
        )
        out = estimator.run_target(
            config=inf_cfg, target=target, image=rgb, camera_matrix=k, depth_result={"depth_m": depth, "camera_matrix": k},
            pose_image_np=rgb, depth_image_size=(w, h), raw_boxes=raw_boxes, raw_scores=raw_scores, raw_masks=raw_masks, base_text_state=base_state,
        )
        self.assertGreater(encode_calls, calls_before_p2)
        self.assertEqual(out.sam3_refinement_summary["replaced_count"], 1)
        self.assertGreater(float(out.sam3_refinement_candidates[0]["refined_score"]), 0.5)

        # Oversized Pass 2 mask (0.512 m at z=2.0 m) is 3D-rejected.
        mask_gen.box_mask = np.ones((h, w), dtype=bool)
        rej = detector.add_geometric_prompt([0.5, 0.5, 0.8, 0.8], True, {**base_state, "depth_m": np.full((h, w), 2.0, np.float32)})
        self.assertEqual(len(rej["boxes"]), 0)

        # Reusing state clears stale cad_template_bank; public eviction removes the bank once.
        reused = dict(base_state)
        detector.set_image(rgb, state=reused, depth_m=depth, camera_matrix=k)
        self.assertNotIn("cad_template_bank", reused)
        self.assertTrue(detector.evict_template_bank("demo:1"))
        self.assertFalse(detector.evict_template_bank("demo:1"))

        # set_image failure clears original_height/original_width/scene_token too.
        failing_state = dict(state)
        proposer.propose_boxes = lambda im, **kw: (_ for _ in ()).throw(RuntimeError("boom"))
        with self.assertRaisesRegex(RuntimeError, "boom"):
            detector.set_image(rgb, state=failing_state)
        for key in ("original_height", "original_width", "scene_token", "backbone_out", "scene_proposals"):
            self.assertNotIn(key, failing_state)

    def test_backward_compatible_with_plain_sam3_processor(self) -> None:
        h, w = 64, 64
        rgb = np.full((h, w, 3), 120, dtype=np.uint8)
        seen: dict[str, object] = {}
        plain = SimpleNamespace(
            set_image=lambda im: seen.setdefault("set", True) and {"image": im, "backbone_out": {}, "original_height": h, "original_width": w},
            set_text_prompt=lambda prompt, state: seen.setdefault("prompt", prompt) and {
                **state,
                "boxes": np.array([[4.0, 4.0, 20.0, 20.0]], np.float32),
                "scores": np.array([0.85], np.float32),
                "masks": np.ones((1, 1, h, w), bool),
            },
            add_geometric_prompt=lambda box, label, st: st,
        )
        estimator = PoseEstimator(
            processor=plain, pose_registry=SimpleNamespace(close=lambda: None), pose_renderer=SimpleNamespace(),
            dataset_root=Path("."), run_foundationpose_for_proposals=lambda **_: [],
            apply_sam3_refinement=apply_sam3_refinement, select_proposals=select_proposals,
            mark_selected_filter_results=mark_selected_filter_results,
            base_text_state_from_prompt_state=base_text_state_from_prompt_state, no_refinement_policy="none",
        )
        st = estimator.begin_scene(rgb, (w, h), depth_m=np.ones((h, w), np.float32), camera_matrix=np.eye(3, dtype=np.float32))
        boxes, scores, masks, _ = estimator.propose("metal bracket", st, target=SimpleNamespace(dataset="d", obj_id=1))
        self.assertEqual((seen.get("prompt"), len(boxes), masks.shape), ("metal bracket", 1, (1, h, w)))
        self.assertAlmostEqual(float(scores[0]), 0.85, places=5)


if __name__ == "__main__":
    unittest.main()
