#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for YAML presets/overrides, config validation, backend resolution, CLI roundtrip, and 3D pose NMS."""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from foundationpose_perception_pipeline.config import (
    DEFAULT_CUTOFFS,
    DEFAULT_RERANK_CUTOFF,
    ConfigError,
    DetectionSettings,
    _reject_unknown_overrides,
    load_settings,
    preparse_config,
)
from foundationpose_perception_pipeline.inference import detect as detect_mod
from foundationpose_perception_pipeline.inference.cad_prompted.backend import CadPromptedConfig
from foundationpose_perception_pipeline.inference.config import (
    DetectionConfig,
    InferenceConfig,
    PoseConfig,
    RefinementConfig,
    SelectionConfig,
)
from foundationpose_perception_pipeline.inference.detect import (
    TrackExplicitAction,
    add_detection_arguments,
    add_rerank_arguments,
    detection_forwarded_flags,
    effective_preset_defaults,
    explicit_args_from_namespace,
    missing_backend_files,
    preparse_detection_preset,
    resolve_detection_backend,
    resolve_inference_config,
)
from foundationpose_perception_pipeline.inference.models import (
    DetectionPreset,
    Dinov2Variant,
    Sam2Variant,
    SegmentationBackend,
)
from foundationpose_perception_pipeline.inference.refine import apply_mask_nms_with_indices
from foundationpose_perception_pipeline.inference.select import apply_pose_nms, select_proposals
from foundationpose_perception_pipeline.pose import PoseFilterResult


class ConfigAndBackendTest(unittest.TestCase):
    def test_config_validation_rejects_invalid_values(self) -> None:
        for fn in (
            lambda: DetectionConfig(confidence_threshold=float("nan")),
            lambda: DetectionConfig(confidence_threshold=0.2, backend=""),
            lambda: CadPromptedConfig(top_k=0),
            lambda: CadPromptedConfig(gdino_box_thresh=1.5),
            lambda: CadPromptedConfig(template_cache_dir=Path("/tmp/c"), no_template_cache=True),
            lambda: CadPromptedConfig(sam2_variant="invalid"),  # type: ignore[arg-type]
        ):
            with self.assertRaises(ValueError):
                fn()

    def test_unknown_override_rejection_and_preset_switch(self) -> None:
        defaults = {"detection": {"preset": "cad_prompted", "presets": {"cad_prompted": {"top_k": 32}}}}
        with self.assertRaises(ConfigError):
            _reject_unknown_overrides({"detection": {"presets": {"cad_prompted": {"typo_key": 1}}}}, defaults, Path("p.yaml"))

        with tempfile.TemporaryDirectory() as td:
            prof = Path(td) / "prof.yaml"
            prof.write_text("dataset:\n  name: demo\n  root: .\n", encoding="utf-8")
            load_settings.cache_clear()
            s_def = load_settings(prof)
            self.assertEqual(s_def.detection.preset, DetectionPreset.TEXT_PROMPTED)
            self.assertEqual(DetectionSettings(0.2).preset, DetectionPreset.TEXT_PROMPTED)
            self.assertEqual(DetectionConfig(confidence_threshold=0.2).backend, SegmentationBackend.SAM3)
            self.assertAlmostEqual(s_def.rerank.cutoff, 4.19446449798917)
            self.assertAlmostEqual(s_def.rerank.pose_nms_mm, 0.0)
            self.assertIn("fp_score / 100", s_def.rerank.formula)
            self.assertIn(4.35, DEFAULT_CUTOFFS)
            self.assertTrue({4.19446449798917, 4.35} <= set(s_def.validation.cutoffs))

            prof_cad = Path(td) / "prof_cad.yaml"
            prof_cad.write_text("dataset:\n  name: demo\n  root: .\noverrides:\n  detection:\n    preset: cad_prompted\n", encoding="utf-8")
            load_settings.cache_clear()
            s_cad = load_settings(prof_cad)
            self.assertEqual(s_cad.detection.preset, DetectionPreset.CAD_PROMPTED)
            self.assertAlmostEqual(s_cad.rerank.cutoff, 4.35)
            self.assertAlmostEqual(s_cad.rerank.pose_nms_mm, 10.0)
            self.assertIn("fp_score / 30", s_cad.rerank.formula)

            for bad in ("top_m_views: 2.9", "max_cached_banks: true", "crop_padding: true"):
                prof_bad = Path(td) / "prof_bad.yaml"
                prof_bad.write_text(f"dataset:\n  name: demo\n  root: .\noverrides:\n  cad_prompted:\n    {bad}\n", encoding="utf-8")
                load_settings.cache_clear()
                with self.assertRaises(ConfigError):
                    load_settings(prof_bad)

    def test_backend_resolution_and_plan_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sam3_files = ("bpe_simple_vocab_16e6.txt.gz", "sam3_vision_encoder.onnx", "sam3_text_encoder.onnx", "sam3_mask_decoder.onnx")
            for name in sam3_files:
                (root / name).write_bytes(b"")
            self.assertTrue(missing_backend_files(SegmentationBackend.SAM3, root))

            for name in sam3_files:
                (root / name).write_bytes(b"ok")
            self.assertEqual(missing_backend_files(SegmentationBackend.SAM3, root, require_box_decoder=False), [])
            self.assertTrue(missing_backend_files(SegmentationBackend.SAM3, root, require_box_decoder=True))
            self.assertEqual(
                resolve_detection_backend(SegmentationBackend.AUTO, default_models_dir=root),
                (SegmentationBackend.SAM3.value, root.resolve()),
            )

            cache = root / "engine_cache"
            cache.mkdir()
            for stem in ("sam21_large_image_encoder", "sam21_large_mask_decoder", "dinov2_vitl14"):
                (cache / f"{stem}.plan").write_bytes(b"plan")
            opts = {"sam2_variant": Sam2Variant.LARGE, "dinov2_variant": Dinov2Variant.LARGE}
            self.assertEqual(missing_backend_files(SegmentationBackend.CAD_PROMPTED, root, options=opts), ["grounding_dino_base.onnx"])
            (cache / "grounding_dino_base.plan").write_bytes(b"plan")
            self.assertEqual(missing_backend_files(SegmentationBackend.CAD_PROMPTED, root, options=opts), [])

        # `auto` checks each candidate with that backend's own preset options and prefers cad_prompted.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("bpe_simple_vocab_16e6.txt.gz", "sam3_vision_encoder.onnx", "sam3_text_encoder.onnx", "sam3_mask_decoder.onnx"):
                (root / name).write_bytes(b"ok")
            for name in ("grounding_dino_tiny", "sam21_tiny_image_encoder", "sam21_tiny_mask_decoder", "dinov2_vits14"):
                (root / f"{name}.onnx").write_bytes(b"ok")
            presets = {
                "text_prompted": {"backend": "sam3", "trt_precision": "fp32"},
                "cad_prompted": {"backend": "cad_prompted", "gdino_variant": "tiny", "sam2_variant": "tiny", "dinov2_variant": "small"},
            }
            self.assertEqual(
                resolve_detection_backend(SegmentationBackend.AUTO, default_models_dir=root, presets=presets, options={})[0],
                SegmentationBackend.CAD_PROMPTED.value,
            )
            self.assertEqual(
                resolve_detection_backend(
                    SegmentationBackend.AUTO, default_models_dir=root, presets=presets, options={"sam2_variant": "large"}
                )[0],
                SegmentationBackend.SAM3.value,
            )

        # Failed built-in backend import leaves _BUILTINS_LOADED[0] False so a retry succeeds.
        import builtins

        real_import = builtins.__import__

        def _fail_sam3(name: str, *args: object, **kwargs: object) -> object:
            if name == "foundationpose_perception_pipeline.inference.sam3":
                raise ImportError("transient sam3")
            return real_import(name, *args, **kwargs)

        with patch.object(detect_mod, "_BUILTINS_LOADED", [False]):
            with patch.object(builtins, "__import__", side_effect=_fail_sam3), self.assertRaises(ImportError):
                detect_mod._ensure_builtin_backends()
            self.assertFalse(detect_mod._BUILTINS_LOADED[0])
            detect_mod._ensure_builtin_backends()
            self.assertTrue(detect_mod._BUILTINS_LOADED[0])

    def test_selection_defaults_and_tight_mask_nms(self) -> None:
        sel = SelectionConfig(policy="soft_global_v1", cutoff=4.0)
        self.assertEqual((sel.fp_score_divisor, sel.pose_nms_mm), (100.0, 0.0))
        ns = SimpleNamespace(
            proposal_selection_policy="soft_global_v1",
            rerank_cutoff=4.0,
            rerank_weight_sam_score=2.0,
            rerank_weight_render_mask_iou=4.0,
            rerank_weight_render_box_iou=1.0,
            rerank_fp_score_divisor=100.0,
        )
        self.assertEqual(SelectionConfig.from_args(ns).pose_nms_mm, 0.0)

        masks = np.zeros((3, 40, 40), dtype=bool)
        masks[:2, 10:30, 10:30] = True
        masks[2, 0:5, 0:5] = True
        for bad in ([35.0, 35.0, 39.0, 39.0], [float("nan")] * 4, [10.0, 10.0, 10.0, 30.0]):
            keep, *_ = apply_mask_nms_with_indices(
                boxes=np.array([[10.0, 10.0, 30.0, 30.0], bad, [0.0, 0.0, 5.0, 5.0]]),
                masks=masks,
                scores=np.array([0.9, 0.8, 0.7]),
                threshold=0.6,
            )
            self.assertEqual(keep, [0, 2])

    def test_adaptive_3d_pose_nms(self) -> None:
        def _res(idx: int, tx_m: float) -> PoseFilterResult:
            return PoseFilterResult(idx, False, -30.0, 0.01, 0.9, 0.9, [1, 0, 0, tx_m, 0, 1, 0, 0.0, 0, 0, 1, 0.8, 0, 0, 0, 1], [0.0, 0.0, 10.0, 10.0], None)

        kept, rows, summary = select_proposals(
            scores=np.array([0.8, 0.6, 0.7], dtype=np.float32),
            filter_results=[_res(0, 0.000), _res(1, 0.003), _res(2, 0.020)],
            config=SelectionConfig(policy="soft_global_v1", cutoff=4.0, fp_score_divisor=30.0, pose_nms_mm=10.0),
            mesh_extents_mm=(12.0, 40.0, 60.0),
        )
        self.assertEqual(kept, [0, 2])
        self.assertAlmostEqual(summary["effective_pose_nms_mm"], 6.0)
        self.assertTrue(rows[1].get("suppressed_by_pose_nms"))

        # Finite scores below -1e9 rank strictly ahead of None and NaN.
        raw_rows = [{"rerank_score": None}, {"rerank_score": float("nan")}, {"rerank_score": -1e12}]
        surviving, _ = apply_pose_nms(
            [0, 1, 2],
            raw_rows,
            [_res(0, 0.0), _res(1, 0.0), _res(2, 0.0)],
            pose_nms_mm=10.0,
            mesh_extents_mm=(12.0, 40.0, 60.0),
        )
        self.assertEqual(surviving, [2])

    def test_detection_cli_flags_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof = Path(td) / "prof.yaml"
            prof.write_text("dataset:\n  name: demo\n  root: .\n", encoding="utf-8")
            load_settings.cache_clear()
            settings = load_settings(prof)
            argv = [
                "--detection-preset", "cad_prompted", "--segmentation-backend", "cad_prompted",
                "--sam2-variant", "large", "--dinov2-variant", "large", "--trt-precision", "fp16",
                "--cad-models-dir", td, "--gdino-box-thresh", "0.15", "--cad-top-k", "32",
                "--cad-num-views", "42", "--cad-num-inplane-rotations", "4", "--no-cad-template-cache", "--pose-nms-mm", "10.0",
            ]
            preset_name, preset_defaults = effective_preset_defaults(settings, argv)
            parser = argparse.ArgumentParser()
            add_detection_arguments(parser, preset_name=preset_name, preset_defaults=preset_defaults)
            add_rerank_arguments(parser, preset_defaults)
            re_parsed = parser.parse_args(detection_forwarded_flags(parser.parse_args(argv)))
            self.assertEqual((re_parsed.detection_preset, re_parsed.cad_top_k, re_parsed.cad_num_inplane_rotations), ("cad_prompted", 32, 4))
            self.assertAlmostEqual(re_parsed.gdino_box_thresh, 0.15)
            self.assertTrue(re_parsed.no_cad_template_cache)
            self.assertEqual(re_parsed.cad_models_dir, Path(td).resolve())

            # Auto mode withholds un-explicit pose_nms_mm, but forwards explicit values.
            auto_default = parser.parse_args(["--detection-preset", "auto"])
            self.assertNotIn("--pose-nms-mm", detection_forwarded_flags(auto_default))
            auto_explicit = parser.parse_args(["--detection-preset", "auto", "--pose-nms-mm", "7.5"])
            self.assertIn("--pose-nms-mm", detection_forwarded_flags(auto_explicit))

    def test_preparse_last_wins_and_precedence_rules(self) -> None:
        self.assertEqual(
            preparse_detection_preset(["--detection-preset", "text_prompted", "--detection-preset=cad_prompted"]),
            "cad_prompted",
        )
        self.assertEqual(
            preparse_detection_preset(["--detection-preset", "text_prompted", "--", "--detection-preset", "auto"]),
            "text_prompted",
        )
        self.assertEqual(
            preparse_config(["--config", "a.yaml", "--config=b.yaml", "--", "--config", "c.yaml"]),
            "b.yaml",
        )

        load_settings.cache_clear()
        s_tless = load_settings("tless")
        load_settings.cache_clear()
        s_tless_cad = load_settings("tless_cad_prompted")

        # Auto on tless.yaml resolving to cad_prompted must NOT inherit tless.yaml's negative sam_score override.
        base_inf = InferenceConfig(
            detection=DetectionConfig.from_preset("auto", presets=s_tless.detection.presets),
            pose=PoseConfig(1, 1),
            refinement=RefinementConfig("none", 0.2, 0.8, 0.6),
            selection=SelectionConfig("soft_global_v1", 6.0, -1.93, 4.0, 5.95, 18.03, 0.0),
        )
        res_cad = resolve_inference_config(base_inf, s_tless, resolved_backend="cad_prompted")
        self.assertAlmostEqual(res_cad.detection.confidence_threshold, 0.35)
        self.assertAlmostEqual(res_cad.selection.cutoff, 4.35)
        self.assertAlmostEqual(res_cad.selection.weight_sam_score, 2.0)
        self.assertAlmostEqual(res_cad.selection.fp_score_divisor, 30.0)
        self.assertAlmostEqual(res_cad.selection.pose_nms_mm, 10.0)
        self.assertEqual(res_cad.detection.options["trt_precision"], "fp16")

        # Auto on tless.yaml resolving to sam3 preserves tless.yaml's SAM3-fitted overrides.
        res_sam = resolve_inference_config(base_inf, s_tless, resolved_backend="sam3")
        self.assertAlmostEqual(res_sam.detection.confidence_threshold, 0.2)
        self.assertAlmostEqual(res_sam.selection.cutoff, 6.0)
        self.assertAlmostEqual(res_sam.selection.weight_sam_score, -1.93)
        self.assertAlmostEqual(res_sam.selection.pose_nms_mm, 0.0)
        self.assertEqual(res_sam.detection.options["trt_precision"], "fp32")

        # Explicit CLI override beats preset default.
        p = argparse.ArgumentParser()
        p.add_argument("--confidence-threshold", type=float, default=0.35, action=TrackExplicitAction)
        ns = p.parse_args(["--confidence-threshold", "0.5"])
        res_exp = resolve_inference_config(
            replace(base_inf, detection=replace(base_inf.detection, confidence_threshold=ns.confidence_threshold)),
            s_tless_cad,
            resolved_backend="sam3",
            explicit_args=explicit_args_from_namespace(ns),
        )
        self.assertAlmostEqual(res_exp.detection.confidence_threshold, 0.5)
        self.assertAlmostEqual(res_exp.selection.cutoff, 4.19446449798917)

        # --segmentation-backend switches preset defaults & from_preset raw table cleanly.
        _, d_cad = effective_preset_defaults(s_tless, ["--segmentation-backend", "cad_prompted"])
        self.assertAlmostEqual(d_cad["confidence_threshold"], 0.35)
        self.assertAlmostEqual(d_cad["rerank_cutoff"], 4.35)
        self.assertEqual(DetectionConfig.from_preset("text_prompted", backend="cad_prompted").options["trt_precision"], "fp16")
        _, d_sam = effective_preset_defaults(s_tless_cad, ["--segmentation-backend", "sam3"])
        self.assertAlmostEqual(d_sam["confidence_threshold"], 0.2)
        self.assertAlmostEqual(d_sam["pose_nms_mm"], 0.0)
        self.assertAlmostEqual(d_sam["rerank_weights"]["fp_score_divisor"], 100.0)
        self.assertEqual(DetectionConfig.from_preset("cad_prompted", backend="sam3").options["trt_precision"], "fp32")

        # overrides.detection.sam3_confidence_threshold must not leak into cad_prompted.
        with tempfile.TemporaryDirectory() as td:
            prof = Path(td) / "p.yaml"
            prof.write_text(
                "dataset:\n  name: demo\n  root: .\noverrides:\n  detection:\n    sam3_confidence_threshold: 0.77\n",
                encoding="utf-8",
            )
            load_settings.cache_clear()
            s_leak = load_settings(prof)
            self.assertAlmostEqual(effective_preset_defaults(s_leak, [])[1]["confidence_threshold"], 0.77)
            self.assertAlmostEqual(
                effective_preset_defaults(s_leak, ["--detection-preset", "cad_prompted"])[1]["confidence_threshold"],
                0.35,
            )

    def test_lazy_imports_without_gpu_or_tokenizer_deps(self) -> None:
        code = (
            "import sys\n"
            "for m in ('tensorrt', 'cuda', 'cuda.bindings', 'ftfy', 'regex', 'torch', 'trimesh'):\n"
            "    sys.modules[m] = None\n"
            "from types import SimpleNamespace\n"
            "from foundationpose_perception_pipeline.inference import grounding_dino, sam3\n"
            "from foundationpose_perception_pipeline.inference.sam2 import SceneProposals, Sam2PromptLabel\n"
            "from foundationpose_perception_pipeline.inference.dinov2 import DEFAULT_DINOV2_CROP_SIZE\n"
            "from foundationpose_perception_pipeline.inference.cad_prompted import CadPromptedDetector, score_proposals_for_cad\n"
            "from foundationpose_perception_pipeline.inference.detect import registered_detection_backends\n"
            "assert {'sam3', 'cad_prompted'} <= set(registered_detection_backends())\n"
            "assert 'GroundingDinoTrtProcessor' in grounding_dino.__all__ and 'Sam3TrtProcessor' in sam3.__all__\n"
            "noop = SimpleNamespace(release=lambda: None)\n"
            "CadPromptedDetector(noop, noop, box_proposer=noop).release()\n"
        )
        repo_root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(repo_root / "src"))
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_grounding_dino_propose_boxes_and_static_profile(self) -> None:
        from foundationpose_perception_pipeline.inference.grounding_dino.trt_processor import (
            GroundingDinoTrtProcessor,
        )

        captured: dict[str, object] = {}

        class _FakeGdinoEngine:
            def infer(self, feed: dict) -> dict[str, np.ndarray]:
                captured["shape"] = feed["pixel_values"].shape
                return {
                    "scores": np.array([[0.10, 0.40, 0.85, float("nan"), 0.90]], dtype=np.float32),
                    "pred_boxes": np.array(
                        [[[0.5, 0.5, 0.2, 0.2], [0.25, 0.5, 0.5, 0.5], [0.95, 0.95, 0.4, 0.4], [0.5, 0.5, 0.2, 0.2], [0.5, 0.5, float("inf"), 0.5]]],
                        dtype=np.float32,
                    ),
                }

        def _fake_trt(*args, **kwargs):
            captured.update(kwargs)
            return _FakeGdinoEngine()

        with patch("foundationpose_perception_pipeline.inference.grounding_dino.trt_processor.TRTEngine", side_effect=_fake_trt):
            proc = GroundingDinoTrtProcessor(models_dir=Path("/tmp"), device="cuda:0", input_hw=(100, 200))
        self.assertIn("input_shapes", captured)
        self.assertNotIn("profiles", captured)
        self.assertEqual(captured["input_shapes"], {"pixel_values": (1, 3, 100, 200)})

        boxes, scores = proc.propose_boxes(np.zeros((50, 100, 3), dtype=np.uint8), box_threshold=0.2)
        self.assertEqual(captured["shape"], (1, 3, 100, 200))
        np.testing.assert_allclose(scores, [0.85, 0.40], atol=1e-5)
        np.testing.assert_allclose(boxes[0], [75.0, 37.5, 100.0, 50.0], atol=1e-4)
        np.testing.assert_allclose(boxes[1], [0.0, 12.5, 50.0, 37.5], atol=1e-4)

    def test_evaluate_rerank_cutoff_applies_3d_pose_nms(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root / "script") not in sys.path:
            sys.path.insert(0, str(repo_root / "script"))
        import evaluate as eval_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "ds" / "models"
            models_dir.mkdir(parents=True)
            # Minimal binary little-endian PLY box with 12x40x60 mm extents (0.5 * min_ext = 6 mm).
            verts = [(-6, -20, -30), (6, -20, -30), (6, 20, -30), (-6, 20, -30), (-6, -20, 30), (6, -20, 30), (6, 20, 30), (-6, 20, 30)]
            header = (
                "ply\nformat binary_little_endian 1.0\nelement vertex 8\n"
                "property float x\nproperty float y\nproperty float z\n"
                "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
            ).encode("ascii")
            body = b"".join(struct.pack("<fff", *v) for v in verts) + struct.pack("<Biii", 3, 0, 1, 2)
            (models_dir / "obj_000001.ply").write_bytes(header + body)

            run_dir = root / "run"
            run_dir.mkdir()
            (run_dir / "inference_config.json").write_text(json.dumps({"pose_nms_mm": 10.0, "rerank_formula": "2 * sam_score + 4 * render_mask_iou + 1 * render_box_iou - fp_score / 30"}), encoding="utf-8")
            masks = np.ones((3, 16, 16), dtype=np.uint8)
            np.savez_compressed(run_dir / "m.npz", masks=masks)

            def _pose(tx: float) -> list[float]:
                return [1, 0, 0, tx, 0, 1, 0, 0.0, 0, 0, 1, 0.5, 0, 0, 0, 1]

            rec = {
                "target_key": "ds:000000:000000:000001", "dataset": "ds", "scene_id": 0, "im_id": 0, "obj_id": 1,
                "object_name": "part", "prompt": "part", "image_size_wh": [16, 16],
                "raw_mask_path": str(run_dir / "m.npz"), "pose_input_mask_path": str(run_dir / "m.npz"),
                "boxes_xyxy": [[0, 0, 16, 16]] * 3, "pose_input_boxes_xyxy": [[0, 0, 16, 16]] * 3,
                "pose_input_source_indices": [0, 1, 2], "kept_indices": [0, 2],
                "proposals": [
                    {"pose_input_index": 0, "rerank_score": 6.0, "pose_row_major": _pose(0.0)},
                    {"pose_input_index": 1, "rerank_score": 5.0, "pose_row_major": _pose(0.003)},
                    {"pose_input_index": 2, "rerank_score": 5.5, "pose_row_major": _pose(0.020)},
                ],
            }
            (run_dir / "predictions.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
            args = SimpleNamespace(
                run=run_dir, dataset="ds", dataset_root=root, output_dir=run_dir,
                iou_thresholds=[0.5], pose_match_threshold=0.5, min_visible_fraction=0.1,
                pose_min_visible_fraction=[0.0], gt_cache_root=root / "gt", no_gt_cache=True,
                models_subdir="models", models_eval_subdir="models", split="test",
                max_vertex_error_threshold_mm=5.0, max_vertex_error_required_rate=0.9,
                collected_depth_filename="d.png", collected_root=None, no_depth_metrics=True,
                rerank_cutoff=4.35, pose_nms_mm=None,
            )
            fake_settings = load_settings("tless_cad_prompted")
            fake_summary = {"pose_summary": {"overall": {"matched_predictions": 0, "max_vertex_error_within_threshold_rate": 0.0, "max_vertex_error_mm_median": 0.0}}}
            with (
                patch.object(eval_mod, "settings_from_argv", return_value=fake_settings),
                patch.object(eval_mod, "render_target_gt", return_value=([], np.zeros((0, 16, 16), bool), np.zeros((0, 4)), np.eye(3), [])),
                patch.object(eval_mod, "score_matched_poses", return_value=[]),
                patch.object(eval_mod, "write_pipeline_outputs", return_value=fake_summary) as write_mock,
            ):
                eval_mod.run_evaluation(args)
                row_nms = json.loads((run_dir / "evaluations.jsonl").read_text(encoding="utf-8").splitlines()[0])
                self.assertEqual(row_nms["scored_kept_indices"], [0, 2])
                cfg_arg = write_mock.call_args.kwargs.get("config") or write_mock.call_args.args[0]
                self.assertAlmostEqual(cfg_arg.confidence_threshold, 0.35)

                (run_dir / "inference_config.json").write_text(
                    json.dumps({"confidence_threshold": None, "pose_nms_mm": 10.0}),
                    encoding="utf-8",
                )
                args.pose_nms_mm = 0.0
                eval_mod.run_evaluation(args)
                row_off = json.loads((run_dir / "evaluations.jsonl").read_text(encoding="utf-8").splitlines()[0])
                self.assertEqual(row_off["scored_kept_indices"], [0, 1, 2])
                cfg_arg2 = write_mock.call_args.kwargs.get("config") or write_mock.call_args.args[0]
                self.assertAlmostEqual(cfg_arg2.confidence_threshold, 0.35)

    def test_run_batch_eval_forwards_config_and_handles_auto_flags(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root / "script") not in sys.path:
            sys.path.insert(0, str(repo_root / "script"))
        import ast

        import run_batch_eval as batch_mod

        with (
            patch.object(sys, "argv", ["run_batch_eval.py", "--config", "tless", "--detection-pre", "cad_prompted"]),
            patch.object(sys, "stderr"),
            self.assertRaises(SystemExit),
        ):
            batch_mod.parse_args()
        for script_name in ("infer.py", "run_pipeline.py", "run_batch_eval.py"):
            tree = ast.parse((repo_root / "script" / script_name).read_text(encoding="utf-8"))
            parse_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_args")
            calls = [
                n for n in ast.walk(parse_fn)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "ArgumentParser"
            ]
            self.assertTrue(
                calls and any(kw.arg == "allow_abbrev" and isinstance(kw.value, ast.Constant) and kw.value.value is False for c in calls for kw in c.keywords),
                msg=f"{script_name} parse_args() must pass allow_abbrev=False",
            )

        seen_cmds: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td) / "out"
            base = dict(
                config="tless_cad_prompted", dataset_root=Path(td), collected_root=None,
                pipeline_script=repo_root / "script" / "run_pipeline.py", output_root=out_root,
                depth_source=batch_mod.depth_source_choices()[0], confidence_threshold=0.35, resolution=1008,
                sam3_refinement_policy="none", proposal_selection_policy="soft_global_v1",
                fp_prepare_batch=64, fp_n_hypotheses=64, fp_n_refine=3, overwrite_datasets=True,
                max_scenes=None, gt_cache_root=None, no_gt_cache=True, no_depth_metrics=True,
                pose_min_visible_fraction=[0.0], foundation_stereo_max_width=800,
                foundation_stereo_fixed_height=None, foundation_stereo_model=None,
                depth_backend="auto", segmentation_backend=None, pose_nms_mm=10.0,
            )
            with patch.object(batch_mod.subprocess, "run", side_effect=_fake_run):
                batch_mod.run_dataset(SimpleNamespace(**base, detection_preset="auto"), "tless", out_root / "cache")
                batch_mod.run_dataset(SimpleNamespace(**base, detection_preset="auto", _explicit_args={"confidence_threshold", "pose_nms_mm"}), "tless", out_root / "cache")
                batch_mod.run_dataset(SimpleNamespace(**base, detection_preset="cad_prompted"), "tless", out_root / "cache")
        for cmd in seen_cmds:
            self.assertIn("--config", cmd)
            self.assertTrue(cmd[cmd.index("--config") + 1].endswith("tless_cad_prompted.yaml"))
        self.assertNotIn("--confidence-threshold", seen_cmds[0])
        self.assertNotIn("--pose-nms-mm", seen_cmds[0])
        self.assertIn("--confidence-threshold", seen_cmds[1])
        self.assertIn("--pose-nms-mm", seen_cmds[1])
        self.assertIn("--confidence-threshold", seen_cmds[2])
        self.assertIn("--pose-nms-mm", seen_cmds[2])

    def test_sweep_applies_recorded_pose_nms_and_cutoff(self) -> None:
        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import sweep_rerank_cutoff as sweep

        def _pose(tx: float) -> list[float]:
            return [1, 0, 0, tx, 0, 1, 0, 0.0, 0, 0, 1, 0.5, 0, 0, 0, 1]

        rec = {
            "obj_id": 1,
            "scene_id": 0,
            "pose_input_boxes_xyxy": [[0, 0, 16, 16]] * 3,
            "proposals": [
                {"pose_input_index": i, "rerank_score": s, "pose_row_major": _pose(x)}
                for i, (s, x) in enumerate(((6.0, 0.0), (5.0, 0.003), (5.5, 0.020)))
            ],
        }
        verts = np.array([[0.0, 0.0, 0.0], [12.0, 40.0, 60.0]])
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "ds"
            run.mkdir()
            (run / "predictions.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
            args = SimpleNamespace(results_root=Path(td), dataset_root=Path(td), models_subdir="models", cutoffs=[4.35], iou_threshold=0.5)
            with (
                patch.object(sweep, "read_binary_little_endian_ply", return_value=(verts, np.zeros((0, 3)))),
                patch.object(sweep, "gt_boxes_for_scene", return_value=np.array([[0.0, 0.0, 16.0, 16.0]])),
            ):
                self.assertEqual(sweep.recorded_selection(run), (DEFAULT_RERANK_CUTOFF, 0.0))
                self.assertEqual(sweep.sweep_dataset("ds", args)["rows"][0]["predictions"], 3)
                (run / "inference_config.json").write_text("[]", encoding="utf-8")
                self.assertEqual(sweep.recorded_selection(run), (DEFAULT_RERANK_CUTOFF, 0.0))
                (run / "inference_config.json").write_text(json.dumps({"rerank_cutoff": 5.3, "pose_nms_mm": 10.0}), encoding="utf-8")
                self.assertEqual(sweep.recorded_selection(run), (5.3, 10.0))
                self.assertEqual(sweep.sweep_dataset("ds", args)["rows"][0]["predictions"], 2)


if __name__ == "__main__":
    unittest.main()
