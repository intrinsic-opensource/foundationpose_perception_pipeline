#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for `CadGuidedTrtProcessor`, `detect` factory, and `PoseEstimator` wiring."""

from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from foundationpose_perception_pipeline.inference.cad_seg import trt_processor as cad_trt_mod
from foundationpose_perception_pipeline.inference.cad_seg.trt_processor import (
    CAD_SEG_CROP_SIZE,
    CAD_SEG_ENCODER_SIZE,
    DEFAULT_TOP_K,
    CadGuidedTrtProcessor,
)
from foundationpose_perception_pipeline.inference.config import DetectionConfig
from foundationpose_perception_pipeline.inference.detect import (
    SEGMENTATION_BACKENDS,
    base_text_state_from_prompt_state,
    create_segmentation_processor,
)
from foundationpose_perception_pipeline.inference.engine import PoseEstimator
from foundationpose_perception_pipeline.inference.models import CAD_SEG_MODELS
from foundationpose_perception_pipeline.inference.refine import best_refined_candidate
from foundationpose_perception_pipeline.inference.trt import DeviceTensor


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
    top_k: int = 5,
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
    proc.min_depth_m = None
    proc.max_depth_m = None
    proc.template_cache_dir = cache_dir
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

        self.assertEqual(DEFAULT_TOP_K, 5)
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
            self.assertEqual(proc.top_k, 5)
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

            # Disk template cache file was created.
            cache_files = list((Path(tmpdir) / "template_cache").glob("*.npz"))
            self.assertEqual(len(cache_files), 1)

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


class DetectFactoryAndPoseEstimatorTest(unittest.TestCase):
    def test_create_segmentation_processor_routing(self) -> None:
        self.assertEqual(SEGMENTATION_BACKENDS, ("sam3", "cad_sam21_tiny"))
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
                min_depth_m=0.4,
                max_depth_m=1.5,
            )
            cad_cls.assert_called_once_with(
                backend_name="cad_sam21_tiny",
                models_dir="/tmp/cad",
                device="cuda:0",
                confidence_threshold=0.3,
                precision="fp16",
                grid_size=12,
                batch_size=32,
                top_k=5,
                min_depth_m=0.4,
                max_depth_m=1.5,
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
        self.assertEqual(cfg_legacy.segmentation_backend, "sam3")
        self.assertEqual(cfg_legacy.cad_grid_size, 16)
        self.assertEqual(cfg_legacy.cad_top_k, 5)
        self.assertEqual(cfg_legacy.trt_precision, "fp16")

        cad_ns = argparse.Namespace(
            confidence_threshold=0.3,
            segmentation_backend="cad_sam21_tiny",
            cad_grid_size=12,
            cad_top_k=8,
            trt_precision="bf16",
        )
        cfg_cad = DetectionConfig.from_args(cad_ns)
        self.assertEqual(cfg_cad.segmentation_backend, "cad_sam21_tiny")
        self.assertEqual(cfg_cad.cad_grid_size, 12)
        self.assertEqual(cfg_cad.cad_top_k, 8)
        self.assertEqual(cfg_cad.trt_precision, "bf16")


if __name__ == "__main__":
    unittest.main()
