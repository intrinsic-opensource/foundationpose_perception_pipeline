#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for `CadGuidedTrtProcessor`, `detect` factory, and `PoseEstimator` wiring."""

from __future__ import annotations

import argparse
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from foundationpose_perception_pipeline.config import defaults_only_settings
from foundationpose_perception_pipeline.inference.cad_seg import trt_processor as cad_trt_mod
from foundationpose_perception_pipeline.inference.cad_seg.scoring import score_single_mask_for_cad
from foundationpose_perception_pipeline.inference.cad_seg.trt_processor import (
    CAD_SEG_CROP_SIZE,
    CAD_SEG_ENCODER_SIZE,
    DEFAULT_GRID_SIZE,
    DEFAULT_PRED_IOU_THRESH,
    DEFAULT_STABILITY_THRESH,
    DEFAULT_TOP_K,
    CadGuidedTrtProcessor,
)
from foundationpose_perception_pipeline.inference.config import DetectionConfig
from foundationpose_perception_pipeline.inference.detect import (
    SEGMENTATION_BACKENDS,
    base_text_state_from_prompt_state,
    create_segmentation_processor,
    resolve_segmentation_backend,
)
from foundationpose_perception_pipeline.inference.engine import PoseEstimator
from foundationpose_perception_pipeline.inference.models import CAD_SEG_MODELS, SAM3_MODELS
from foundationpose_perception_pipeline.inference.refine import best_refined_candidate
from foundationpose_perception_pipeline.inference.trt import DeviceTensor
from foundationpose_perception_pipeline.pose import PoseRenderer

_PIPELINE_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str):
    """Load a CLI script module from ``script/`` without polluting ``sys.path``."""
    script_path = _PIPELINE_ROOT / "script" / script_name
    spec = importlib.util.spec_from_file_location(f"_test_{script_path.stem}", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeEngine:
    """Mimics TRTEngine generation invalidation for borrowed `DeviceTensor` views."""

    def __init__(self, input_names: list[str], fn) -> None:
        self.input_names = input_names
        self._fn = fn
        self._generation = 0
        self.device_id = 0
        self.released = False
        self.calls: int = 0
        self.last_feed: dict = {}

    def infer(self, feed: dict, *, device_outputs: bool = False) -> dict:
        self._generation += 1
        self.calls += 1
        for val in feed.values():
            if isinstance(val, DeviceTensor):
                val.validate()
        self.last_feed = dict(feed)
        raw = self._fn(feed)
        if not device_outputs:
            return {k: np.array(v, copy=True) for k, v in raw.items()}
        return {
            k: DeviceTensor(
                ptr=2000 + idx,
                shape=v.shape,
                dtype=v.dtype,
                owner=self,
                generation=self._generation,
            )
            for idx, (k, v) in enumerate(raw.items())
        }

    def release(self) -> None:
        self._generation += 1
        self.released = True


def _unit_cube_mesh_mm(size_mm: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """Return vertices (mm) and triangular faces for a centered cube."""
    half = size_mm / 2.0
    vertices = np.array(
        [
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [2, 6, 7],
            [2, 7, 3],
            [0, 3, 7],
            [0, 7, 4],
            [1, 5, 6],
            [1, 6, 2],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _make_cad_processor(
    *,
    backend_name: str = "cad_sam21_tiny",
    confidence_threshold: float = 0.0,
    grid_size: int = 4,
    batch_size: int = 8,
    top_k: int = 16,
    pred_iou_thresh: float = DEFAULT_PRED_IOU_THRESH,
    stability_thresh: float = DEFAULT_STABILITY_THRESH,
    cache_dir: Path | None = None,
) -> CadGuidedTrtProcessor:
    """Build a CPU-only `CadGuidedTrtProcessor` wired with fake TensorRT engines."""
    proc = object.__new__(CadGuidedTrtProcessor)
    proc.backend_name = backend_name
    proc.device = "cuda"
    proc.device_id = 0
    proc.confidence_threshold = confidence_threshold
    proc.precision = "fp16"
    proc.grid_size = grid_size
    proc.batch_size = batch_size
    proc.top_k = top_k
    proc.pred_iou_thresh = pred_iou_thresh
    proc.stability_thresh = stability_thresh
    proc.min_depth_m = None
    proc.max_depth_m = None
    proc.template_cache_dir = cache_dir
    proc._descriptor_id = "dinov2_vits14:fake"
    proc._template_banks = {}

    encoder_out_spec = {
        "image_embed": np.zeros((1, 256, 64, 64), dtype=np.float32),
        "high_res_0": np.zeros((1, 32, 256, 256), dtype=np.float32),
        "high_res_1": np.zeros((1, 64, 128, 128), dtype=np.float32),
    }
    decoder_inputs = ["image_embed", "high_res_0", "high_res_1", "point_coords", "point_labels"]

    proc.encoder_engine = _FakeEngine(["image"], lambda _f: encoder_out_spec)

    def _decode(feed: dict) -> dict[str, np.ndarray]:
        coords = np.asarray(feed["point_coords"], dtype=np.float32)
        labels = np.asarray(feed["point_labels"], dtype=np.int32)
        bsz, n_pts, _ = coords.shape
        if not (1 <= bsz <= batch_size and 1 <= n_pts <= 2):
            raise AssertionError(f"decoder shape {(bsz, n_pts)} outside profile max {(batch_size, 2)}")
        h_m, w_m = 64, 64
        logits = np.full((bsz, 3, h_m, w_m), -6.0, dtype=np.float32)
        ious = np.zeros((bsz, 3), dtype=np.float32)
        ys, xs = np.mgrid[0:h_m, 0:w_m]

        for b in range(bsz):
            if n_pts == 2 and labels[b, 0] == 2 and labels[b, 1] == 3:
                # Box prompt: paint mask channel 1 tightly inside the requested box.
                x0 = coords[b, 0, 0] * (w_m / CAD_SEG_ENCODER_SIZE)
                y0 = coords[b, 0, 1] * (h_m / CAD_SEG_ENCODER_SIZE)
                x1 = coords[b, 1, 0] * (w_m / CAD_SEG_ENCODER_SIZE)
                y1 = coords[b, 1, 1] * (h_m / CAD_SEG_ENCODER_SIZE)
                inside = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
                logits[b, 0] = -4.0
                logits[b, 1] = np.where(inside, 6.0, -6.0)
                logits[b, 2] = -4.0
                ious[b] = [0.40, 0.92, 0.55]
            else:
                # Point prompt: produce a crisp square centered around the point.
                cx = coords[b, 0, 0] * (w_m / CAD_SEG_ENCODER_SIZE)
                cy = coords[b, 0, 1] * (h_m / CAD_SEG_ENCODER_SIZE)
                # Place a single strong proposal in the upper-left quadrant and one in lower-right.
                if cx < w_m / 2.0 and cy < h_m / 2.0:
                    inside = (xs >= 8) & (xs < 24) & (ys >= 8) & (ys < 24)
                    logits[b, 0] = np.where(inside, 6.0, -6.0)
                    ious[b] = [0.91, 0.50, 0.45]
                else:
                    inside = (xs >= 36) & (xs < 56) & (ys >= 36) & (ys < 56)
                    logits[b, 0] = np.where(inside, 6.0, -6.0)
                    ious[b] = [0.89, 0.45, 0.40]
        return {"mask_logits": logits, "iou_preds": ious}

    proc.decoder_engine = _FakeEngine(decoder_inputs, _decode)

    def _describe(feed: dict) -> dict[str, np.ndarray]:
        crops = np.asarray(feed["crops"], dtype=np.float32)
        bsz = crops.shape[0]
        if not (1 <= bsz <= batch_size):
            raise AssertionError(f"descriptor batch {bsz} outside profile [1, {batch_size}]")
        if crops.shape[1:] != (3, CAD_SEG_CROP_SIZE, CAD_SEG_CROP_SIZE):
            raise AssertionError(f"unexpected crop shape {crops.shape}")
        # Deterministic L2-normalized features derived from crop channel means.
        cls = np.zeros((bsz, 384), dtype=np.float32)
        cls[:, 0] = 1.0
        patches = np.zeros((bsz, 256, 384), dtype=np.float32)
        patches[:, :, 0] = 1.0
        return {"cls_token": cls, "patch_tokens": patches}

    proc.descriptor_engine = _FakeEngine(["crops"], _describe)
    return proc


class CadGuidedTrtProcessorTest(unittest.TestCase):
    def test_constructor_validation_and_engine_profiles(self) -> None:
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(backend_name="unknown_backend")
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(device="cpu")
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(precision="int8")
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(grid_size=0)
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(batch_size=0)
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(top_k=0)
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(pred_iou_thresh=-0.1)
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(pred_iou_thresh=1.1)
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(stability_thresh=-0.1)
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(stability_thresh=1.1)
        with self.assertRaises(ValueError):
            CadGuidedTrtProcessor(consensus_min_hits=-1)

        self.assertEqual(DEFAULT_GRID_SIZE, 24)
        self.assertEqual(DEFAULT_TOP_K, 16)
        self.assertAlmostEqual(DEFAULT_PRED_IOU_THRESH, 0.6)
        self.assertAlmostEqual(DEFAULT_STABILITY_THRESH, 0.65)
        backend_name = "cad_sam21_tiny"
        recorded_calls: list[dict] = []

        def _fake_trt_ctor(
            path,
            device_id=0,
            *,
            models_dir=None,
            profiles=None,
            precision="fp32",
        ):
            recorded_calls.append(
                {
                    "path": Path(path),
                    "device_id": device_id,
                    "models_dir": Path(models_dir) if models_dir is not None else None,
                    "profiles": profiles,
                    "precision": precision,
                }
            )
            return _FakeEngine(["image"], lambda _f: {})

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(cad_trt_mod, "TRTEngine", side_effect=_fake_trt_ctor),
        ):
            proc = CadGuidedTrtProcessor(
                backend_name=backend_name,
                models_dir=tmpdir,
                device="cuda:1",
                precision="fp16",
                batch_size=64,
            )
            self.assertEqual(proc.grid_size, 24)
            self.assertEqual(proc.top_k, 16)
            self.assertAlmostEqual(proc.pred_iou_thresh, 0.6)
            self.assertAlmostEqual(proc.stability_thresh, 0.65)
            self.assertEqual(proc.template_cache_dir, Path(tmpdir).resolve() / "template_cache")
            self.assertEqual(len(recorded_calls), 3)
            expected_models = CAD_SEG_MODELS[backend_name]
            self.assertEqual(recorded_calls[0]["path"].stem, expected_models["encoder"])
            self.assertEqual(recorded_calls[1]["path"].stem, expected_models["decoder"])
            self.assertEqual(recorded_calls[2]["path"].stem, expected_models["descriptor"])
            for call in recorded_calls:
                self.assertEqual(call["device_id"], 1)
                self.assertEqual(call["precision"], "fp16")

            self.assertEqual(
                recorded_calls[0]["profiles"],
                {
                    "image": (
                        (1, 3, CAD_SEG_ENCODER_SIZE, CAD_SEG_ENCODER_SIZE),
                        (1, 3, CAD_SEG_ENCODER_SIZE, CAD_SEG_ENCODER_SIZE),
                        (1, 3, CAD_SEG_ENCODER_SIZE, CAD_SEG_ENCODER_SIZE),
                    )
                },
            )
            self.assertEqual(
                recorded_calls[1]["profiles"],
                {
                    "point_coords": ((1, 1, 2), (64, 1, 2), (64, 2, 2)),
                    "point_labels": ((1, 1), (64, 1), (64, 2)),
                },
            )
            self.assertEqual(
                recorded_calls[2]["profiles"],
                {
                    "crops": (
                        (1, 3, CAD_SEG_CROP_SIZE, CAD_SEG_CROP_SIZE),
                        (32, 3, CAD_SEG_CROP_SIZE, CAD_SEG_CROP_SIZE),
                        (64, 3, CAD_SEG_CROP_SIZE, CAD_SEG_CROP_SIZE),
                    )
                },
            )
            proc.release()

            # Explicit None disables disk caching; custom path overrides default cache dir.
            proc_nocache = CadGuidedTrtProcessor(
                backend_name=backend_name,
                models_dir=tmpdir,
                template_cache_dir=None,
            )
            self.assertIsNone(proc_nocache.template_cache_dir)
            proc_nocache.release()

            custom_cache = Path(tmpdir) / "custom_templates"
            proc_custom = CadGuidedTrtProcessor(
                backend_name=backend_name,
                models_dir=tmpdir,
                template_cache_dir=custom_cache,
            )
            self.assertEqual(proc_custom.template_cache_dir, custom_cache.resolve())
            proc_custom.release()

            # Descriptor fingerprint changes when descriptor model bytes change.
            desc_onnx = Path(tmpdir) / f"{expected_models['descriptor']}.onnx"
            desc_onnx.write_bytes(b"dinov2-weights-v1")
            proc_v1 = CadGuidedTrtProcessor(backend_name=backend_name, models_dir=tmpdir)
            desc_id_v1 = proc_v1._descriptor_id
            proc_v1.release()

            desc_onnx.write_bytes(b"dinov2-weights-v2")
            proc_v2 = CadGuidedTrtProcessor(backend_name=backend_name, models_dir=tmpdir)
            desc_id_v2 = proc_v2._descriptor_id
            proc_v2.release()
            self.assertNotEqual(desc_id_v1, desc_id_v2)

    def test_constructor_releases_partial_engines_on_failure(self) -> None:
        created: list[_FakeEngine] = []

        def _failing_ctor(*_args, **_kwargs):
            if len(created) == 2:
                raise RuntimeError("descriptor failed to load")
            eng = _FakeEngine(["image"], lambda _f: {})
            created.append(eng)
            return eng

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(cad_trt_mod, "TRTEngine", side_effect=_failing_ctor),
            self.assertRaises(RuntimeError),
        ):
            CadGuidedTrtProcessor(backend_name="cad_sam21_tiny", models_dir=tmpdir)

        self.assertEqual(len(created), 2)
        self.assertTrue(all(eng.released for eng in created))

    def test_set_image_set_cad_prompt_and_feature_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = _make_cad_processor(cache_dir=Path(tmpdir) / "template_cache")
            height, width = 128, 160
            rgb = np.full((height, width, 3), 120, dtype=np.uint8)
            depth_m = np.full((height, width), 0.8, dtype=np.float32)
            camera_matrix = np.array(
                [[200.0, 0.0, width / 2.0], [0.0, 200.0, height / 2.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )

            image_state = proc.set_image(
                Image.fromarray(rgb),
                depth_m=depth_m,
                camera_matrix=camera_matrix,
            )
            self.assertEqual(image_state["original_height"], height)
            self.assertEqual(image_state["original_width"], width)
            self.assertIn("backbone_out", image_state)
            self.assertIn("scene_proposals", image_state)
            self.assertGreater(len(image_state["scene_proposals"].masks), 0)
            self.assertEqual(
                proc.encoder_engine.last_feed["image"].shape,
                (1, 3, CAD_SEG_ENCODER_SIZE, CAD_SEG_ENCODER_SIZE),
            )
            self.assertEqual(proc.encoder_engine.last_feed["image"].dtype, np.float32)

            vertices, faces = _unit_cube_mesh_mm(120.0)
            prompt_state = proc.set_cad_prompt("demo:1", vertices, faces, dict(image_state))
            self.assertEqual(prompt_state["boxes"].ndim, 2)
            self.assertEqual(prompt_state["boxes"].shape[1], 4)
            self.assertEqual(prompt_state["scores"].ndim, 1)
            self.assertEqual(prompt_state["masks"].ndim, 4)
            self.assertEqual(prompt_state["masks"].shape[1:], (1, height, width))
            self.assertEqual(prompt_state["masks"].dtype, bool)
            self.assertGreater(len(prompt_state["scores"]), 0)
            self.assertGreater(len(image_state["feature_cache"]), 0)

            # Second target with same cad_key hits in-memory template cache AND proposal feature_cache.
            calls_after_first = proc.descriptor_engine.calls
            prompt_state_2 = proc.set_cad_prompt("demo:1", vertices, faces, dict(image_state))
            self.assertEqual(proc.descriptor_engine.calls, calls_after_first)
            np.testing.assert_allclose(prompt_state_2["scores"], prompt_state["scores"])

            # Disk template cache file was created and preserves v3 view metadata across reload.
            cache_files = list((Path(tmpdir) / "template_cache").glob("*.npz"))
            self.assertEqual(len(cache_files), 1)
            bank_1 = prompt_state["cad_template_bank"]
            self.assertEqual(bank_1.num_inplane_rotations, 4)
            self.assertIsNotNone(bank_1.template_aspect_ratios)
            self.assertIsNotNone(bank_1.template_fill_ratios)
            self.assertIsNotNone(bank_1.template_proj_extents_m)
            assert bank_1.template_aspect_ratios is not None
            assert bank_1.template_fill_ratios is not None
            assert bank_1.template_proj_extents_m is not None
            self.assertEqual(bank_1.template_aspect_ratios.shape, (168,))
            self.assertEqual(bank_1.template_fill_ratios.shape, (168,))
            self.assertEqual(bank_1.template_proj_extents_m.shape, (168, 2))

            proc_reload = _make_cad_processor(cache_dir=Path(tmpdir) / "template_cache")
            reload_state = proc_reload.set_cad_prompt("demo:1", vertices, faces, dict(image_state))
            self.assertEqual(proc_reload.descriptor_engine.calls, 0)
            bank_reloaded = reload_state["cad_template_bank"]
            self.assertEqual(bank_reloaded.num_inplane_rotations, 4)
            np.testing.assert_allclose(
                bank_reloaded.template_aspect_ratios, bank_1.template_aspect_ratios
            )
            np.testing.assert_allclose(
                bank_reloaded.template_fill_ratios, bank_1.template_fill_ratios
            )
            np.testing.assert_allclose(
                bank_reloaded.template_proj_extents_m, bank_1.template_proj_extents_m
            )

    def test_add_geometric_prompt_pass2_and_device_tensor_invalidation(self) -> None:
        proc = _make_cad_processor(backend_name="cad_sam21_tiny")
        height, width = 100, 200
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image_state = proc.set_image(image)

        # Normalized [cx, cy, w, h] matching refine.py / xyxy_to_norm_cxcywh.
        box_norm = [0.5, 0.5, 0.4, 0.5]
        base_state = base_text_state_from_prompt_state(image_state)
        refined = proc.add_geometric_prompt(box_norm, True, dict(base_state))

        self.assertEqual(refined["boxes"].shape, (1, 4))
        self.assertEqual(refined["scores"].shape, (1,))
        self.assertAlmostEqual(float(refined["scores"][0]), 0.92, places=4)
        self.assertEqual(refined["masks"].shape, (1, 1, height, width))
        self.assertEqual(refined["masks"].dtype, bool)
        self.assertTrue(bool(refined["masks"][0, 0, 50, 100]))
        self.assertFalse(bool(refined["masks"][0, 0, 0, 0]))

        # Verify exact SAM box two-point prompt contract fed to the decoder.
        expected_coords = np.array(
            [[[0.3 * 1024.0, 0.25 * 1024.0], [0.7 * 1024.0, 0.75 * 1024.0]]],
            dtype=np.float32,
        )
        np.testing.assert_allclose(
            proc.decoder_engine.last_feed["point_coords"], expected_coords, atol=1e-4
        )
        np.testing.assert_array_equal(
            proc.decoder_engine.last_feed["point_labels"],
            np.array([[2, 3]], dtype=np.int32),
        )

        # Works seamlessly through refine.best_refined_candidate.
        rendered_mask = np.zeros((height, width), dtype=bool)
        rendered_mask[25:75, 60:140] = True
        candidate = best_refined_candidate(
            processor=proc,
            image=image,
            base_text_state=base_state,
            render_box_xyxy=[60.0, 25.0, 140.0, 75.0],
            rendered_mask=rendered_mask,
        )
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertEqual(candidate["candidate_count"], 1)
        self.assertGreater(candidate["render_mask_iou"], 0.8)

        # A new set_image call invalidates previous image's DeviceTensor backbone outputs.
        proc.set_image(image)
        with self.assertRaises(ValueError):
            proc.add_geometric_prompt(box_norm, True, dict(base_state))

    def test_error_before_set_image_and_release_drains_all_engines(self) -> None:
        proc = _make_cad_processor()
        vertices, faces = _unit_cube_mesh_mm()
        with self.assertRaises(ValueError):
            proc.set_cad_prompt("demo:1", vertices, faces, {})
        with self.assertRaises(ValueError):
            proc.add_geometric_prompt([0.5, 0.5, 0.2, 0.2], True, {})

        # Verify release drains all engines even if the first one raises.
        def _boom() -> None:
            proc.encoder_engine.released = True
            raise RuntimeError("encoder release boom")

        proc.encoder_engine.release = _boom
        with self.assertRaises(RuntimeError):
            proc.release()
        self.assertTrue(proc.encoder_engine.released)
        self.assertTrue(proc.decoder_engine.released)
        self.assertTrue(proc.descriptor_engine.released)

    def test_float_01_rgb_converted_without_blackout(self) -> None:
        proc = _make_cad_processor()
        rgb_float = np.full((64, 80, 3), 0.5, dtype=np.float32)
        state = proc.set_image(rgb_float)
        self.assertEqual(state["rgb"].dtype, np.uint8)
        self.assertEqual(state["rgb"].shape, (64, 80, 3))
        # 0.5 * 255 -> 128 (must not truncate to 0 / all-black).
        self.assertGreaterEqual(int(state["rgb"].min()), 127)
        self.assertLessEqual(int(state["rgb"].max()), 128)

        with self.assertRaises(ValueError):
            proc.set_image(np.zeros((64, 80), dtype=np.uint8))

    def test_native_resolution_depth_preserved_and_shape_validation(self) -> None:
        proc = _make_cad_processor()
        rgb = np.full((128, 160, 3), 100, dtype=np.uint8)
        # Native depth differs from RGB resolution: must NOT be resized to RGB (128, 160).
        native_depth = np.full((64, 80), 0.75, dtype=np.float32)
        state = proc.set_image(rgb, depth_m=native_depth)
        self.assertIsNotNone(state["depth_m"])
        self.assertEqual(state["depth_m"].shape, (64, 80))

        # Singleton trailing channel (Hd, Wd, 1) is squeezed to (Hd, Wd).
        state_sq = proc.set_image(rgb, depth_m=native_depth[:, :, None])
        self.assertIsNotNone(state_sq["depth_m"])
        self.assertEqual(state_sq["depth_m"].shape, (64, 80))

        # Non-2D depth arrays raise ValueError instead of being silently ignored.
        with self.assertRaises(ValueError):
            proc.set_image(rgb, depth_m=np.zeros((64, 80, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            proc.set_image(rgb, depth_m=np.zeros((80,), dtype=np.float32))

    def test_in_memory_template_cache_keyed_by_sha256_and_nocache_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = _make_cad_processor(cache_dir=None)
            rgb = np.full((128, 160, 3), 120, dtype=np.uint8)
            image_state = proc.set_image(rgb)

            verts_a, faces = _unit_cube_mesh_mm(100.0)
            verts_b, _ = _unit_cube_mesh_mm(200.0)

            state_1 = proc.set_cad_prompt("demo:1", verts_a, faces, dict(image_state))
            calls_after_1 = proc.descriptor_engine.calls
            sha_1 = state_1["cad_template_bank"].cad_sha256

            # Identical mesh hits in-memory cache (0 extra descriptor calls).
            state_2 = proc.set_cad_prompt("demo:1", verts_a, faces, dict(image_state))
            self.assertEqual(proc.descriptor_engine.calls, calls_after_1)
            self.assertEqual(state_2["cad_template_bank"].cad_sha256, sha_1)

            # Modified mesh with the SAME cad_key must NOT serve stale templates.
            state_3 = proc.set_cad_prompt("demo:1", verts_b, faces, dict(image_state))
            self.assertGreater(proc.descriptor_engine.calls, calls_after_1)
            self.assertNotEqual(state_3["cad_template_bank"].cad_sha256, sha_1)
            calls_after_3 = proc.descriptor_engine.calls

            # Adding vertex colors with the SAME cad_key and geometry also invalidates cache.
            colors = np.full((verts_b.shape[0], 3), 180, dtype=np.uint8)
            state_4 = proc.set_cad_prompt(
                "demo:1", verts_b, faces, dict(image_state), vertex_colors=colors
            )
            self.assertGreater(proc.descriptor_engine.calls, calls_after_3)
            self.assertNotEqual(
                state_4["cad_template_bank"].cad_sha256,
                state_3["cad_template_bank"].cad_sha256,
            )

            # With cache_dir=None, nothing was written to disk.
            self.assertEqual(list(Path(tmpdir).glob("*.npz")), [])

            # Passing mesh_path invalidates cache when the referenced CAD file bytes change.
            cad_file = Path(tmpdir) / "obj.glb"
            cad_file.write_bytes(b"mesh-v1")
            calls_before_mesh = proc.descriptor_engine.calls
            state_5 = proc.set_cad_prompt(
                "demo:1", verts_b, faces, dict(image_state), mesh_path=cad_file
            )
            self.assertGreater(proc.descriptor_engine.calls, calls_before_mesh)
            self.assertEqual(state_5["cad_template_bank"].cls_tokens.shape[0], 168)
            sha_mesh_v1 = state_5["cad_template_bank"].cad_sha256

            cad_file.write_bytes(b"mesh-v2")
            calls_before_mesh_v2 = proc.descriptor_engine.calls
            state_6 = proc.set_cad_prompt(
                "demo:1", verts_b, faces, dict(image_state), mesh_path=cad_file
            )
            self.assertGreater(proc.descriptor_engine.calls, calls_before_mesh_v2)
            self.assertNotEqual(state_6["cad_template_bank"].cad_sha256, sha_mesh_v1)

    def test_add_geometric_prompt_nan_and_empty_mask_handling(self) -> None:
        height, width = 80, 100
        image = np.full((height, width, 3), 100, dtype=np.uint8)

        # Case 1: channel 0 is NaN, channel 2 has higher IoU (0.95) but empty mask,
        # channel 1 has finite IoU (0.85) with a non-empty mask -> channel 1 must win.
        proc = _make_cad_processor()
        image_state = proc.set_image(image)
        base_state = base_text_state_from_prompt_state(image_state)

        def _nan_and_empty_decode(_feed: dict) -> dict[str, np.ndarray]:
            logits = np.full((1, 3, 64, 64), -6.0, dtype=np.float32)
            logits[0, 1, 16:48, 16:48] = 6.0  # only channel 1 is non-empty
            ious = np.array([[np.nan, 0.85, 0.95]], dtype=np.float32)
            return {"mask_logits": logits, "iou_preds": ious}

        proc.decoder_engine = _FakeEngine(proc.decoder_engine.input_names, _nan_and_empty_decode)
        refined = proc.add_geometric_prompt([0.5, 0.5, 0.4, 0.4], True, dict(base_state))
        self.assertEqual(refined["boxes"].shape, (1, 4))
        self.assertAlmostEqual(float(refined["scores"][0]), 0.85, places=4)
        self.assertTrue(bool(refined["masks"][0, 0].any()))

        # Case 2: all channels are NaN or empty -> return empty arrays so refine.py keeps Pass 1.
        for mode in ("all_nan", "all_empty"):
            proc_empty = _make_cad_processor()
            st = proc_empty.set_image(image)
            b_st = base_text_state_from_prompt_state(st)

            def _empty_decode(_feed: dict, _mode: str = mode) -> dict[str, np.ndarray]:
                logits = np.full((1, 3, 64, 64), -6.0, dtype=np.float32)
                if _mode == "all_nan":
                    logits[0, 0, 10:30, 10:30] = 6.0
                    ious = np.array([[np.nan, np.nan, np.inf]], dtype=np.float32)
                else:
                    ious = np.array([[0.9, 0.8, 0.7]], dtype=np.float32)
                return {"mask_logits": logits, "iou_preds": ious}

            proc_empty.decoder_engine = _FakeEngine(
                proc_empty.decoder_engine.input_names, _empty_decode
            )
            out = proc_empty.add_geometric_prompt([0.5, 0.5, 0.4, 0.4], True, dict(b_st))
            self.assertEqual(out["boxes"].shape, (0, 4))
            self.assertEqual(out["scores"].shape, (0,))
            self.assertEqual(out["masks"].shape, (0, 1, height, width))
            self.assertEqual(out["masks"].dtype, bool)

            cand = best_refined_candidate(
                processor=proc_empty,
                image=image,
                base_text_state=b_st,
                render_box_xyxy=[20.0, 20.0, 80.0, 60.0],
                rendered_mask=np.ones((height, width), dtype=bool),
            )
            self.assertIsNone(cand)

    def test_add_geometric_prompt_cad_rescoring_through_best_refined_candidate(self) -> None:
        proc = _make_cad_processor()
        height, width = 100, 200
        rgb = np.full((height, width, 3), 120, dtype=np.uint8)
        depth_m = np.full((height, width), 0.8, dtype=np.float32)
        camera_matrix = np.array(
            [[200.0, 0.0, width / 2.0], [0.0, 200.0, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        image_state = proc.set_image(rgb, depth_m=depth_m, camera_matrix=camera_matrix)
        vertices, faces = _unit_cube_mesh_mm(120.0)
        prompt_state = proc.set_cad_prompt("demo:1", vertices, faces, dict(image_state))

        # base_text_state_from_prompt_state preserves CAD rescoring context without stale outputs.
        base_state = base_text_state_from_prompt_state(prompt_state)
        for key in ("original_height", "original_width", "backbone_out", "cad_template_bank", "rgb", "depth_m", "camera_matrix"):
            self.assertIn(key, base_state)
        for stale_key in ("boxes", "scores", "masks", "scene_proposals", "feature_cache"):
            self.assertNotIn(stale_key, base_state)

        # SAM3-style state without CAD keys stays strictly 3 keys.
        sam3_base = base_text_state_from_prompt_state(
            {"original_height": 10, "original_width": 20, "backbone_out": {}, "boxes": np.zeros((0, 4))}
        )
        self.assertEqual(set(sam3_base.keys()), {"original_height", "original_width", "backbone_out"})

        # Run refinement through refine.best_refined_candidate and verify Pass 2 score uses
        # score_single_mask_for_cad (same scale as Pass 1, not raw SAM IoU 0.92).
        base_keys_before = set(base_state.keys())
        rendered_mask = np.zeros((height, width), dtype=bool)
        rendered_mask[25:75, 60:140] = True
        candidate = best_refined_candidate(
            processor=proc,
            image=rgb,
            base_text_state=base_state,
            render_box_xyxy=[60.0, 25.0, 140.0, 75.0],
            rendered_mask=rendered_mask,
        )
        self.assertEqual(set(base_state.keys()), base_keys_before)
        self.assertIsNotNone(candidate)
        assert candidate is not None
        expected_score = score_single_mask_for_cad(
            candidate["mask"],
            candidate["box"].astype(np.float32),
            0.92,
            rgb,
            prompt_state["cad_template_bank"],
            proc._encode_crops,
            depth_m=depth_m,
            camera_matrix=camera_matrix,
        )
        self.assertAlmostEqual(candidate["score"], expected_score, places=5)
        self.assertNotAlmostEqual(candidate["score"], 0.92, places=2)


class DetectFactoryAndPoseEstimatorTest(unittest.TestCase):
    def test_resolve_segmentation_backend_auto(self) -> None:
        self.assertEqual(SEGMENTATION_BACKENDS, ("auto", "sam3", "cad_sam21_tiny"))
        self.assertEqual(resolve_segmentation_backend("sam3"), "sam3")
        self.assertEqual(resolve_segmentation_backend("cad_sam21_tiny"), "cad_sam21_tiny")
        with self.assertRaises(ValueError):
            resolve_segmentation_backend("not_a_backend")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # Neither backend staged -> FileNotFoundError listing missing files for both.
            with self.assertRaises(FileNotFoundError) as ctx:
                resolve_segmentation_backend("auto", models_dir=root)
            msg = str(ctx.exception)
            self.assertIn("sam3 missing", msg)
            self.assertIn("cad_sam21_tiny missing", msg)
            self.assertIn("bpe_simple_vocab_16e6.txt.gz", msg)

            # Stage only CAD-guided models -> resolves to cad_sam21_tiny.
            for name in CAD_SEG_MODELS["cad_sam21_tiny"].values():
                (root / f"{name}.onnx").write_bytes(b"stub")
            self.assertEqual(resolve_segmentation_backend("auto", models_dir=root), "cad_sam21_tiny")

            # Stage SAM3 models without BPE vocab -> still falls back to cad_sam21_tiny.
            for name in SAM3_MODELS.values():
                (root / f"{name}.onnx").write_bytes(b"stub")
            self.assertEqual(resolve_segmentation_backend("auto", models_dir=root), "cad_sam21_tiny")

            # Add BPE vocab -> prefers sam3.
            (root / "bpe_simple_vocab_16e6.txt.gz").write_bytes(b"vocab")
            self.assertEqual(resolve_segmentation_backend("auto", models_dir=root), "sam3")

    def test_create_segmentation_processor_routing(self) -> None:
        self.assertEqual(SEGMENTATION_BACKENDS, ("auto", "sam3", "cad_sam21_tiny"))
        with self.assertRaises(ValueError):
            create_segmentation_processor("not_a_backend")

        with patch(
            "foundationpose_perception_pipeline.inference.sam3.trt_processor.Sam3TrtProcessor"
        ) as sam3_cls:
            create_segmentation_processor(
                "sam3", models_dir="/tmp/models", device="cuda", confidence_threshold=0.25
            )
            sam3_cls.assert_called_once_with(
                models_dir="/tmp/models",
                resolution=1008,
                device="cuda",
                confidence_threshold=0.25,
            )

        with patch(
            "foundationpose_perception_pipeline.inference.cad_seg.trt_processor.CadGuidedTrtProcessor"
        ) as cad_cls:
            create_segmentation_processor(
                "cad_sam21_tiny",
                models_dir="/tmp/cad",
                device="cuda:0",
                confidence_threshold=0.3,
                precision="fp16",
                grid_size=12,
                batch_size=32,
                pred_iou_thresh=0.55,
                stability_thresh=0.62,
                min_depth_m=0.4,
                max_depth_m=1.5,
                template_cache_dir="/tmp/cache",
            )
            cad_cls.assert_called_once_with(
                backend_name="cad_sam21_tiny",
                models_dir="/tmp/cad",
                device="cuda:0",
                confidence_threshold=0.3,
                precision="fp16",
                grid_size=12,
                batch_size=32,
                top_k=16,
                pred_iou_thresh=0.55,
                stability_thresh=0.62,
                min_depth_m=0.4,
                max_depth_m=1.5,
                template_cache_dir="/tmp/cache",
            )

        # Auto-resolution routes to cad_sam21_tiny when only CAD models exist.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for name in CAD_SEG_MODELS["cad_sam21_tiny"].values():
                (root / f"{name}.onnx").write_bytes(b"stub")
            with patch(
                "foundationpose_perception_pipeline.inference.cad_seg.trt_processor.CadGuidedTrtProcessor"
            ) as cad_cls:
                create_segmentation_processor("auto", models_dir=root, template_cache_dir=None)
                cad_cls.assert_called_once_with(
                    backend_name="cad_sam21_tiny",
                    models_dir=root,
                    device="cuda",
                    confidence_threshold=0.2,
                    precision="fp16",
                    grid_size=24,
                    batch_size=64,
                    top_k=16,
                    pred_iou_thresh=0.6,
                    stability_thresh=0.65,
                    min_depth_m=None,
                    max_depth_m=None,
                    template_cache_dir=None,
                )

    def test_pose_estimator_with_cad_guided_processor_and_renderer_stub(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = _make_cad_processor(cache_dir=Path(tmpdir) / "template_cache")
            vertices, faces = _unit_cube_mesh_mm(120.0)
            mesh_requests: list[tuple[str, int]] = []

            class _StubRenderer:
                def mesh(self, dataset: str, obj_id: int) -> tuple[np.ndarray, np.ndarray]:
                    mesh_requests.append((dataset, obj_id))
                    return vertices, faces

            registry = SimpleNamespace(close=lambda: None, get=lambda *a, **kw: object())
            estimator = PoseEstimator(
                processor=proc,
                pose_registry=registry,
                pose_renderer=_StubRenderer(),
                dataset_root=Path(tmpdir),
                run_foundationpose_for_proposals=lambda **_: [],
                apply_sam3_refinement=lambda **kw: (
                    kw["raw_boxes"],
                    kw["raw_masks"],
                    kw["raw_scores"],
                    list(range(len(kw["raw_boxes"]))),
                    {},
                    [],
                ),
                select_proposals=lambda **_: ([], [], {}),
                mark_selected_filter_results=lambda results, kept: [],
                base_text_state_from_prompt_state=base_text_state_from_prompt_state,
                no_refinement_policy="none",
            )

            height, width = 128, 160
            rgb = np.full((height, width, 3), 100, dtype=np.uint8)
            depth_m = np.full((height, width), 0.85, dtype=np.float32)
            camera_matrix = np.array(
                [[200.0, 0.0, width / 2.0], [0.0, 200.0, height / 2.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )

            image_state = estimator.begin_scene(
                rgb,
                (width, height),
                depth_m=depth_m,
                camera_matrix=camera_matrix,
            )
            self.assertIsNotNone(image_state["depth_m"])
            self.assertIsNotNone(image_state["camera_matrix"])

            target = SimpleNamespace(dataset="tless", obj_id=7)
            boxes, scores, masks, base_state = estimator.propose("unused text", image_state, target=target)
            self.assertEqual(mesh_requests, [("tless", 7)])
            self.assertEqual(boxes.ndim, 2)
            self.assertEqual(scores.ndim, 1)
            self.assertEqual(masks.ndim, 3)
            self.assertEqual(masks.shape[1:], (height, width))
            self.assertEqual(masks.dtype, bool)
            self.assertIn("backbone_out", base_state)

            # Missing target raises a clear ValueError for CAD-only processor.
            with self.assertRaises(ValueError):
                estimator.propose("unused text", image_state)

            # Pass 2 refinement on the returned base_state works directly.
            refined = proc.add_geometric_prompt([0.5, 0.5, 0.4, 0.4], True, dict(base_state))
            self.assertEqual(refined["masks"].shape, (1, 1, height, width))

    def test_pose_renderer_mesh_path_and_pose_estimator_forwards_mesh_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            renderer = PoseRenderer(root, models_subdir="models_eval")
            expected_path = root / "ycbv" / "models_eval" / "obj_000007.ply"
            self.assertEqual(renderer.mesh_path("ycbv", 7), expected_path)

            vertices, faces = _unit_cube_mesh_mm(100.0)
            captured_calls: list[dict] = []

            class _PathRenderer:
                def mesh(self, dataset: str, obj_id: int) -> tuple[np.ndarray, np.ndarray]:
                    return vertices, faces

                def mesh_path(self, dataset: str, obj_id: int) -> Path:
                    return root / f"{dataset}_{obj_id}.glb"

            class _CadProcSpy:
                def set_image(self, image, *, depth_m=None, camera_matrix=None):
                    return {"original_height": 16, "original_width": 16, "backbone_out": {}}

                def set_cad_prompt(
                    self,
                    cad_key: str,
                    verts: np.ndarray,
                    tris: np.ndarray,
                    state: dict,
                    *,
                    mesh_path: Path | None = None,
                ) -> dict:
                    captured_calls.append({"cad_key": cad_key, "mesh_path": mesh_path})
                    state["boxes"] = np.zeros((0, 4), dtype=np.float32)
                    state["scores"] = np.zeros((0,), dtype=np.float32)
                    state["masks"] = np.zeros((0, 1, 16, 16), dtype=bool)
                    return state

            estimator = PoseEstimator(
                processor=_CadProcSpy(),
                pose_registry=SimpleNamespace(close=lambda: None),
                pose_renderer=_PathRenderer(),
                dataset_root=root,
                run_foundationpose_for_proposals=lambda **_: [],
                apply_sam3_refinement=lambda **kw: (kw["raw_boxes"], kw["raw_masks"], kw["raw_scores"], [], {}, []),
                select_proposals=lambda **_: ([], [], {}),
                mark_selected_filter_results=lambda results, kept: [],
                base_text_state_from_prompt_state=base_text_state_from_prompt_state,
                no_refinement_policy="none",
            )
            state = estimator.begin_scene(np.zeros((16, 16, 3), dtype=np.uint8), (16, 16))
            estimator.propose("unused", state, target=SimpleNamespace(dataset="sample_ds", obj_id=3))
            self.assertEqual(len(captured_calls), 1)
            self.assertEqual(captured_calls[0]["cad_key"], "sample_ds:3")
            self.assertEqual(captured_calls[0]["mesh_path"], root / "sample_ds_3.glb")

    def test_pose_estimator_backward_compat_with_sam3_style_processor(self) -> None:
        calls: dict[str, object] = {}

        class _Sam3Stub:
            def set_image(self, image):
                calls["set_image"] = image
                return {"original_height": 10, "original_width": 20, "backbone_out": {"k": 1}}

            def set_text_prompt(self, *, prompt: str, state: dict):
                calls["prompt"] = prompt
                state["boxes"] = np.zeros((1, 4), dtype=np.float32)
                state["scores"] = np.array([0.8], dtype=np.float32)
                state["masks"] = np.ones((1, 1, 10, 20), dtype=bool)
                return state

        estimator = PoseEstimator(
            processor=_Sam3Stub(),
            pose_registry=SimpleNamespace(close=lambda: None),
            pose_renderer=None,
            dataset_root=Path("."),
            run_foundationpose_for_proposals=lambda **_: [],
            apply_sam3_refinement=lambda **kw: (kw["raw_boxes"], kw["raw_masks"], kw["raw_scores"], [], {}, []),
            select_proposals=lambda **_: ([], [], {}),
            mark_selected_filter_results=lambda results, kept: [],
            base_text_state_from_prompt_state=base_text_state_from_prompt_state,
            no_refinement_policy="none",
        )
        state = estimator.begin_scene(
            "img",
            (20, 10),
            depth_m=np.ones((10, 20), dtype=np.float32),
            camera_matrix=np.eye(3, dtype=np.float32),
        )
        self.assertEqual(calls["set_image"], "img")
        boxes, scores, masks, _ = estimator.propose(
            "bracket", state, target=SimpleNamespace(dataset="d", obj_id=1)
        )
        self.assertEqual(calls["prompt"], "bracket")
        self.assertEqual(boxes.shape, (1, 4))
        self.assertEqual(scores.shape, (1,))
        self.assertEqual(masks.shape, (1, 10, 20))

    def test_detection_config_from_args_defaults_and_overrides(self) -> None:
        legacy_ns = argparse.Namespace(confidence_threshold=0.25)
        cfg_legacy = DetectionConfig.from_args(legacy_ns)
        self.assertEqual(cfg_legacy.confidence_threshold, 0.25)
        self.assertEqual(cfg_legacy.segmentation_backend, "auto")
        self.assertEqual(cfg_legacy.cad_grid_size, 24)
        self.assertEqual(cfg_legacy.cad_top_k, 16)
        self.assertAlmostEqual(cfg_legacy.cad_pred_iou_thresh, 0.6)
        self.assertAlmostEqual(cfg_legacy.cad_stability_thresh, 0.65)
        self.assertIsNone(cfg_legacy.cad_min_depth_m)
        self.assertIsNone(cfg_legacy.cad_max_depth_m)
        self.assertIsNone(cfg_legacy.cad_template_cache_dir)
        self.assertFalse(cfg_legacy.no_cad_template_cache)
        self.assertEqual(cfg_legacy.trt_precision, "fp16")

        cad_ns = argparse.Namespace(
            confidence_threshold=0.3,
            segmentation_backend="cad_sam21_tiny",
            cad_grid_size=12,
            cad_top_k=8,
            cad_pred_iou_thresh=0.55,
            cad_stability_thresh=0.62,
            cad_min_depth_m=0.3,
            cad_max_depth_m=1.8,
            cad_template_cache_dir="/tmp/templates",
            no_cad_template_cache=True,
            trt_precision="bf16",
        )
        cfg_cad = DetectionConfig.from_args(cad_ns)
        self.assertEqual(cfg_cad.segmentation_backend, "cad_sam21_tiny")
        self.assertEqual(cfg_cad.cad_grid_size, 12)
        self.assertEqual(cfg_cad.cad_top_k, 8)
        self.assertAlmostEqual(cfg_cad.cad_pred_iou_thresh, 0.55)
        self.assertAlmostEqual(cfg_cad.cad_stability_thresh, 0.62)
        self.assertAlmostEqual(cfg_cad.cad_min_depth_m or 0.0, 0.3)
        self.assertAlmostEqual(cfg_cad.cad_max_depth_m or 0.0, 1.8)
        self.assertEqual(cfg_cad.cad_template_cache_dir, Path("/tmp/templates"))
        self.assertTrue(cfg_cad.no_cad_template_cache)
        self.assertEqual(cfg_cad.trt_precision, "bf16")

    def test_cli_flags_in_infer_and_run_pipeline(self) -> None:
        defaults = defaults_only_settings()
        with patch("foundationpose_perception_pipeline.pose.inject_external_paths"):
            infer_mod = _load_script_module("infer.py")
            run_mod = _load_script_module("run_pipeline.py")

        with (
            patch.object(infer_mod, "settings_from_argv", return_value=defaults),
            patch.object(run_mod, "settings_from_argv", return_value=defaults),
        ):
            infer_defaults = infer_mod.parse_args(
                ["--dataset", "demo", "--output-dir", "/tmp/out"]
            )
            run_defaults = run_mod.parse_args(["--dataset", "demo"])

            for ns in (infer_defaults, run_defaults):
                self.assertEqual(ns.segmentation_backend, "auto")
                self.assertEqual(ns.cad_grid_size, 24)
                self.assertEqual(ns.cad_top_k, 16)
                self.assertAlmostEqual(ns.cad_pred_iou_thresh, 0.6)
                self.assertAlmostEqual(ns.cad_stability_thresh, 0.65)
                self.assertIsNone(ns.cad_min_depth_m)
                self.assertIsNone(ns.cad_max_depth_m)
                self.assertIsNone(ns.cad_template_cache_dir)
                self.assertFalse(ns.no_cad_template_cache)

            extra_flags = [
                "--segmentation-backend",
                "cad_sam21_tiny",
                "--cad-grid-size",
                "20",
                "--cad-top-k",
                "12",
                "--cad-pred-iou-thresh",
                "0.55",
                "--cad-stability-thresh",
                "0.62",
                "--cad-min-depth-m",
                "0.35",
                "--cad-max-depth-m",
                "1.9",
                "--cad-template-cache-dir",
                "/tmp/my_cache",
                "--no-cad-template-cache",
            ]
            infer_custom = infer_mod.parse_args(
                ["--dataset", "demo", "--output-dir", "/tmp/out", *extra_flags]
            )
            run_custom = run_mod.parse_args(["--dataset", "demo", *extra_flags])

            for ns in (infer_custom, run_custom):
                self.assertEqual(ns.segmentation_backend, "cad_sam21_tiny")
                self.assertEqual(ns.cad_grid_size, 20)
                self.assertEqual(ns.cad_top_k, 12)
                self.assertAlmostEqual(ns.cad_pred_iou_thresh, 0.55)
                self.assertAlmostEqual(ns.cad_stability_thresh, 0.62)
                self.assertAlmostEqual(ns.cad_min_depth_m, 0.35)
                self.assertAlmostEqual(ns.cad_max_depth_m, 1.9)
                self.assertEqual(ns.cad_template_cache_dir, Path("/tmp/my_cache"))
                self.assertTrue(ns.no_cad_template_cache)

    def test_infer_decouples_amg_depth_from_stereo_working_volume(self) -> None:
        defaults = defaults_only_settings()
        with patch("foundationpose_perception_pipeline.pose.inject_external_paths"):
            infer_mod = _load_script_module("infer.py")

        captured: dict[str, object] = {}

        def _fake_create_proc(backend: str, **kwargs):
            captured["backend"] = backend
            captured["kwargs"] = kwargs
            return SimpleNamespace(release=lambda: None)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_dir = root / "demo"
            (dataset_dir / "test").mkdir(parents=True)
            out_dir = root / "out"
            models_dir = root / "models"
            models_dir.mkdir()
            for name in CAD_SEG_MODELS["cad_sam21_tiny"].values():
                (models_dir / f"{name}.onnx").write_bytes(b"stub")

            with patch.object(infer_mod, "settings_from_argv", return_value=defaults):
                args = infer_mod.parse_args(
                    [
                        "--dataset",
                        "demo",
                        "--dataset-root",
                        str(root),
                        "--output-dir",
                        str(out_dir),
                        "--cad-models-dir",
                        str(models_dir),
                        "--min-working-distance-m",
                        "0.4",
                        "--max-working-distance-m",
                        "1.2",
                    ]
                )

            fake_source = SimpleNamespace(uses_depth_backend=False)
            with (
                patch.object(infer_mod, "settings_from_argv", return_value=defaults),
                patch.object(infer_mod, "dataset_scene_ids", return_value=[]),
                patch.object(infer_mod, "registered_sources", return_value={args.depth_source: fake_source}),
                patch.object(infer_mod, "ensure_foundationpose_paths", return_value=(None, Path("r"), Path("s"))),
                patch.object(infer_mod, "PoseRenderer"),
                patch.object(
                    infer_mod,
                    "FoundationPoseRegistry",
                    return_value=SimpleNamespace(close=lambda: None),
                ),
                patch.object(infer_mod, "create_segmentation_processor", side_effect=_fake_create_proc),
            ):
                infer_mod.run_inference(args)

            self.assertEqual(captured["backend"], "cad_sam21_tiny")
            kwargs = captured["kwargs"]
            assert isinstance(kwargs, dict)
            # Stereo working volume [0.4, 1.2] must NOT leak into AMG depth bounds.
            self.assertIsNone(kwargs["min_depth_m"])
            self.assertIsNone(kwargs["max_depth_m"])
            self.assertEqual(kwargs["grid_size"], 24)
            self.assertEqual(kwargs["top_k"], 16)
            self.assertAlmostEqual(kwargs["pred_iou_thresh"], 0.6)
            self.assertAlmostEqual(kwargs["stability_thresh"], 0.65)


if __name__ == "__main__":
    unittest.main()
