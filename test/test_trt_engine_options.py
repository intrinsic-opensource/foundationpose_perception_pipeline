#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for ``TRTEngine`` build options, ``CAD_SEG_MODELS``, and ONNX exporter helpers.

Runs without network or GPU via ``PYTHONPATH=src python -m unittest test/test_trt_engine_options.py``.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from foundationpose_perception_pipeline.inference import trt as trt_mod
from foundationpose_perception_pipeline.inference.models import (
    CAD_SEG_MODELS,
    SAM3_MODELS,
    STEREO_MODEL,
    ModelPaths,
)
from foundationpose_perception_pipeline.inference.trt import TRTEngine
from foundationpose_perception_pipeline.inference.trt_build import DEFAULT_PRECISION

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORTER_PATH = REPO_ROOT / "tools" / "export_cad_seg_to_onnx.py"


def _load_exporter_module() -> types.ModuleType:
    """Import ``tools/export_cad_seg_to_onnx.py`` without mutating ``sys.path`` globally."""
    spec = importlib.util.spec_from_file_location("export_cad_seg_to_onnx", EXPORTER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load exporter module from {EXPORTER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


exporter = _load_exporter_module()


def _make_fake_runtime_and_cuda() -> tuple[types.SimpleNamespace, types.SimpleNamespace, dict[str, Any]]:
    """Build minimal fake ``tensorrt`` and ``cudart`` objects for ``TRTEngine.__init__`` tests."""
    state: dict[str, Any] = {"deserialized_bytes": None, "devices": [], "streams": 0}

    class _FakeLogger:
        WARNING = 1

        def __init__(self, level: int) -> None:
            self.level = level

    class _FakeIOMode:
        INPUT = "INPUT"
        OUTPUT = "OUTPUT"

    class _FakeContext:
        pass

    class _FakeEngine:
        num_io_tensors = 2

        def get_tensor_name(self, index: int) -> str:
            return "point_coords" if index == 0 else "mask_logits"

        def get_tensor_mode(self, name: str) -> str:
            return _FakeIOMode.INPUT if name == "point_coords" else _FakeIOMode.OUTPUT

        def create_execution_context(self) -> _FakeContext:
            return _FakeContext()

    class _FakeRuntime:
        def __init__(self, _logger: object) -> None:
            pass

        def deserialize_cuda_engine(self, payload: bytes) -> _FakeEngine:
            state["deserialized_bytes"] = payload
            return _FakeEngine()

    class _FakeCudaErr:
        cudaSuccess = 0

    def _set_device(device_id: int) -> tuple[int]:
        state["devices"].append(device_id)
        return (_FakeCudaErr.cudaSuccess,)

    def _stream_create() -> tuple[int, int]:
        state["streams"] += 1
        return (_FakeCudaErr.cudaSuccess, 42)

    def _ok(*_args: Any) -> tuple[int]:
        return (_FakeCudaErr.cudaSuccess,)

    fake_trt = types.SimpleNamespace(
        Logger=_FakeLogger,
        Runtime=_FakeRuntime,
        TensorIOMode=_FakeIOMode,
        init_libnvinfer_plugins=lambda _logger, _ns: True,
    )
    fake_cudart = types.SimpleNamespace(
        cudaError_t=_FakeCudaErr,
        cudaSetDevice=_set_device,
        cudaStreamCreate=_stream_create,
        cudaStreamDestroy=_ok,
        cudaFree=_ok,
    )
    return fake_trt, fake_cudart, state


class _FakeTensor:
    """Minimal NumPy-backed tensor shim to exercise PyTorch export wrappers without torch."""

    def __init__(self, array: np.ndarray) -> None:
        self._arr = np.asarray(array)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def float(self) -> _FakeTensor:
        return _FakeTensor(self._arr.astype(np.float32))

    def permute(self, *dims: int) -> _FakeTensor:
        return _FakeTensor(np.transpose(self._arr, dims))

    def reshape(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self._arr.reshape(*shape))

    def unsqueeze(self, dim: int) -> _FakeTensor:
        return _FakeTensor(np.expand_dims(self._arr, axis=dim))

    def __add__(self, other: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(self._arr + other._arr)

    def __getitem__(self, item: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[item])

    def numpy(self) -> np.ndarray:
        return self._arr


def _make_fake_torch() -> types.SimpleNamespace:
    """Construct a minimal fake ``torch`` module for testing wrapper forward passes on CPU."""

    class _FakeModule:
        def eval(self) -> _FakeModule:
            return self

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self.forward(*args, **kwargs)

    def _l2_normalize(tensor: _FakeTensor, p: int = 2, dim: int = -1, eps: float = 1e-12) -> _FakeTensor:
        if p != 2:
            raise ValueError(f"Only p=2 supported in fake normalize, got {p}")
        arr = tensor.numpy().astype(np.float32)
        norms = np.maximum(np.linalg.norm(arr, axis=dim, keepdims=True), eps)
        return _FakeTensor(arr / norms)

    functional = types.SimpleNamespace(normalize=_l2_normalize)
    nn = types.SimpleNamespace(Module=_FakeModule, functional=functional)
    return types.SimpleNamespace(nn=nn)


class TrtEngineOptionsTest(unittest.TestCase):
    """Tests for ``TRTEngine.__init__`` forwarding of ``profiles`` and ``precision``."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_forwards_profiles_and_precision_to_build_cached_engine(self) -> None:
        onnx_path = self.root / "sam21_tiny_mask_decoder.onnx"
        onnx_path.write_bytes(b"fake-onnx")
        built_plan = self.root / "engine_cache" / "sam21_tiny_mask_decoder__abc.plan"
        built_plan.parent.mkdir(parents=True)
        built_plan.write_bytes(b"SERIALIZED-PLAN")

        profiles = {
            "point_coords": ((1, 1, 2), (64, 1, 2), (64, 2, 2)),
            "point_labels": ((1, 1), (64, 1), (64, 2)),
        }
        fake_trt, fake_cudart, state = _make_fake_runtime_and_cuda()
        build_mock = MagicMock(return_value=built_plan)

        with (
            patch.object(trt_mod, "trt", fake_trt),
            patch.object(trt_mod, "cudart", fake_cudart),
            patch.object(trt_mod, "build_cached_engine", build_mock),
        ):
            engine = TRTEngine(
                onnx_path,
                device_id=1,
                profiles=profiles,
                precision="fp16",
                models_dir=self.root,
            )
            self.assertEqual(engine.engine_path, built_plan)
            self.assertEqual(engine.input_names, ["point_coords"])
            self.assertEqual(engine.output_names, ["mask_logits"])
            self.assertEqual(state["deserialized_bytes"], b"SERIALIZED-PLAN")
            self.assertEqual(state["devices"], [1])
            build_mock.assert_called_once_with(
                onnx_path.resolve(),
                input_shapes=None,
                profiles=profiles,
                precision="fp16",
                device_id=1,
                models_dir=self.root,
            )
            engine.release()

    def test_defaults_preserve_backward_compatibility(self) -> None:
        onnx_path = self.root / "sam3_vision_encoder.onnx"
        onnx_path.write_bytes(b"fake-onnx")
        built_plan = self.root / "engine_cache" / "sam3_vision_encoder__def.plan"
        built_plan.parent.mkdir(parents=True)
        built_plan.write_bytes(b"PLAN-FP32")

        fake_trt, fake_cudart, _ = _make_fake_runtime_and_cuda()
        build_mock = MagicMock(return_value=built_plan)
        static_shapes = {"image": (1, 3, 1008, 1008)}

        with (
            patch.object(trt_mod, "trt", fake_trt),
            patch.object(trt_mod, "cudart", fake_cudart),
            patch.object(trt_mod, "build_cached_engine", build_mock),
        ):
            engine = TRTEngine(onnx_path, input_shapes=static_shapes, models_dir=self.root)
            build_mock.assert_called_once_with(
                onnx_path.resolve(),
                input_shapes=static_shapes,
                profiles=None,
                precision=DEFAULT_PRECISION,
                device_id=0,
                models_dir=self.root,
            )
            engine.release()

    def test_precompiled_plan_skips_build_cached_engine(self) -> None:
        plan_path = self.root / "dinov2_vits14.plan"
        plan_path.write_bytes(b"PRECOMPILED-PLAN")
        fake_trt, fake_cudart, state = _make_fake_runtime_and_cuda()
        build_mock = MagicMock(side_effect=AssertionError("should not build when given .plan"))

        with (
            patch.object(trt_mod, "trt", fake_trt),
            patch.object(trt_mod, "cudart", fake_cudart),
            patch.object(trt_mod, "build_cached_engine", build_mock),
        ):
            engine = TRTEngine(
                plan_path,
                profiles={"crops": ((1, 3, 224, 224), (32, 3, 224, 224), (64, 3, 224, 224))},
                precision="fp16",
            )
            self.assertEqual(state["deserialized_bytes"], b"PRECOMPILED-PLAN")
            engine.release()

    def test_mutually_exclusive_profiles_and_input_shapes_raises(self) -> None:
        onnx_path = self.root / "decoder.onnx"
        onnx_path.write_bytes(b"fake-onnx")
        fake_trt, fake_cudart, _ = _make_fake_runtime_and_cuda()

        with (
            patch.object(trt_mod, "trt", fake_trt),
            patch.object(trt_mod, "cudart", fake_cudart),
            self.assertRaises(ValueError),
        ):
            TRTEngine(
                onnx_path,
                input_shapes={"point_coords": (1, 1, 2)},
                profiles={"point_coords": ((1, 1, 2), (4, 1, 2), (8, 2, 2))},
                models_dir=self.root,
            )


class CadSegModelsCatalogTest(unittest.TestCase):
    """Tests for ``CAD_SEG_MODELS`` and backward compatibility of ``models.py``."""

    def test_existing_model_constants_intact(self) -> None:
        self.assertEqual(STEREO_MODEL, "deployable_foundation_stereo_s_dynamic_v2.0")
        self.assertEqual(
            SAM3_MODELS,
            {
                "vision": "sam3_vision_encoder",
                "text": "sam3_text_encoder",
                "decoder": "sam3_mask_decoder",
                "box_decoder": "sam3_box_decoder",
            },
        )

    def test_cad_seg_models_entries_and_model_paths(self) -> None:
        self.assertEqual(
            CAD_SEG_MODELS,
            {
                "cad_sam21_tiny": {
                    "encoder": "sam21_tiny_image_encoder",
                    "decoder": "sam21_tiny_mask_decoder",
                    "descriptor": "dinov2_vits14",
                },
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = ModelPaths.configured(tmp)
            for components in CAD_SEG_MODELS.values():
                for stem in components.values():
                    self.assertIn(stem, exporter.EXPORT_CONTRACTS)
                    self.assertEqual(paths.onnx(stem), Path(tmp).resolve() / f"{stem}.onnx")
                    self.assertEqual(paths.preferred(stem), paths.onnx(stem))


class CadSegExporterHelpersTest(unittest.TestCase):
    """CPU-only unit tests for ``tools/export_cad_seg_to_onnx.py`` CLI, IO, ORT, and wrappers."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_argument_parsing_defaults_and_flags(self) -> None:
        parser = exporter.build_arg_parser(["--output-dir", str(self.root)])
        args = parser.parse_args(["--output-dir", str(self.root)])
        self.assertEqual(args.segmenter, "sam21_tiny")
        self.assertEqual(args.output_dir, self.root)
        self.assertEqual(args.device, "cpu")
        self.assertFalse(args.skip_existing)
        self.assertFalse(args.verify_ort)
        self.assertAlmostEqual(args.verify_atol, 1e-3)
        self.assertEqual(args.dinov2_source, "auto")
        self.assertEqual(args.dinov2_hf_revision, exporter.DEFAULT_DINOV2_HF_REVISION)
        self.assertFalse(args.skip_checksum)

        parsed = parser.parse_args(
            [
                "--segmenter",
                "sam21_tiny",
                "--output-dir",
                str(self.root / "out"),
                "--skip-existing",
                "--verify-ort",
                "--verify-atol",
                "5e-4",
                "--dinov2-source",
                "hf",
                "--dinov2-hf-revision",
                "0123456789abcdef0123456789abcdef01234567",
                "--skip-checksum",
            ]
        )
        self.assertEqual(parsed.segmenter, "sam21_tiny")
        self.assertTrue(parsed.skip_existing)
        self.assertTrue(parsed.verify_ort)
        self.assertAlmostEqual(parsed.verify_atol, 5e-4)
        self.assertEqual(parsed.dinov2_source, "hf")
        self.assertEqual(parsed.dinov2_hf_revision, "0123456789abcdef0123456789abcdef01234567")
        self.assertTrue(parsed.skip_checksum)

        with self.assertRaises(SystemExit):
            parser.parse_args(["--segmenter", "unknown_model"])

    def test_resolve_segmenters(self) -> None:
        self.assertEqual(exporter.resolve_segmenters("sam21_tiny"), ("sam21_tiny",))
        with self.assertRaises(ValueError):
            exporter.resolve_segmenters("sam3")

    def test_export_contracts_match_tensor_specs(self) -> None:
        self.assertEqual(
            set(exporter.EXPORT_CONTRACTS),
            {"sam21_tiny_image_encoder", "sam21_tiny_mask_decoder", "dinov2_vits14"},
        )
        sam21_enc = exporter.EXPORT_CONTRACTS["sam21_tiny_image_encoder"]
        self.assertEqual(sam21_enc.input_names, ("image",))
        self.assertEqual(sam21_enc.output_names, ("image_embed", "high_res_0", "high_res_1"))
        self.assertIsNone(sam21_enc.dynamic_axes)

        sam21_dec = exporter.EXPORT_CONTRACTS["sam21_tiny_mask_decoder"]
        self.assertEqual(
            sam21_dec.input_names,
            ("image_embed", "high_res_0", "high_res_1", "point_coords", "point_labels"),
        )
        self.assertEqual(sam21_dec.output_names, ("mask_logits", "iou_preds"))
        self.assertEqual(sam21_dec.dynamic_axes["point_coords"], {0: "num_prompts", 1: "num_points"})
        self.assertEqual(sam21_dec.dynamic_axes["point_labels"], {0: "num_prompts", 1: "num_points"})
        self.assertNotIn("image_embed", sam21_dec.dynamic_axes)
        self.assertNotIn("high_res_0", sam21_dec.dynamic_axes)
        self.assertNotIn("high_res_1", sam21_dec.dynamic_axes)

        dino = exporter.EXPORT_CONTRACTS["dinov2_vits14"]
        self.assertEqual(dino.input_names, ("crops",))
        self.assertEqual(dino.output_names, ("cls_token", "patch_tokens"))
        self.assertEqual(
            dino.dynamic_axes,
            {"crops": {0: "batch"}, "cls_token": {0: "batch"}, "patch_tokens": {0: "batch"}},
        )

    def test_download_file_atomic_reuses_existing_and_enforces_https(self) -> None:
        dest = self.root / "ckpts" / "model.pt"
        with self.assertRaises(ValueError):
            exporter.download_file("http://example.com/model.pt", dest)
        with self.assertRaises(ValueError):
            exporter.download_file("file:///etc/passwd", dest)

        fake_open = MagicMock(return_value=io.BytesIO(b"checkpoint-payload"))
        with patch.object(exporter.urllib.request, "urlopen", fake_open):
            out = exporter.download_file("https://example.com/model.pt", dest)
            self.assertEqual(out, dest.resolve())
            self.assertEqual(out.read_bytes(), b"checkpoint-payload")
            fake_open.assert_called_once()

            # Second call reuses existing non-empty file without hitting the network.
            out_cached = exporter.download_file("https://example.com/model.pt", dest)
            self.assertEqual(out_cached, out)
            fake_open.assert_called_once()

    def test_ensure_sam21_tiny_checkpoint_override(self) -> None:
        payload = b"sam21"
        payload_sha = hashlib.sha256(payload).hexdigest()
        local_pt = self.root / "sam2.1_hiera_tiny.pt"
        local_pt.write_bytes(payload)

        # Default verify_checksum=True rejects a mismatched local checkpoint.
        with self.assertRaises(ValueError):
            exporter.ensure_sam21_tiny_checkpoint(self.root / "cache", override=local_pt)

        # Matching SHA-256 succeeds.
        with patch.object(exporter, "SAM21_TINY_CHECKPOINT_SHA256", payload_sha):
            self.assertEqual(
                exporter.ensure_sam21_tiny_checkpoint(self.root / "cache", override=local_pt),
                local_pt.resolve(),
            )

        # Explicit opt-out bypasses checksum verification.
        self.assertEqual(
            exporter.ensure_sam21_tiny_checkpoint(
                self.root / "cache",
                override=local_pt,
                verify_checksum=False,
            ),
            local_pt.resolve(),
        )
        with self.assertRaises(FileNotFoundError):
            exporter.ensure_sam21_tiny_checkpoint(self.root / "cache", override=self.root / "nope.pt")

    def test_sam21_checkpoint_sha256_verified_on_download_and_cache(self) -> None:
        self.assertEqual(len(exporter.SAM21_TINY_CHECKPOINT_SHA256), 64)
        self.assertEqual(len(exporter.SAM2_PINNED_COMMIT), 40)
        self.assertEqual(len(exporter.DEFAULT_DINOV2_HF_REVISION), 40)
        self.assertEqual(len(exporter.DINOV2_TORCHHUB_COMMIT), 40)

        payload = b"verified-sam21-weights"
        good_sha = hashlib.sha256(payload).hexdigest()
        cache_dir = self.root / "sam21_cache"

        # 1. Newly downloaded payload with mismatched SHA-256 raises ValueError and writes nothing.
        bad_open = MagicMock(return_value=io.BytesIO(b"corrupted-download"))
        with (
            patch.object(exporter, "SAM21_TINY_CHECKPOINT_SHA256", good_sha),
            patch.object(exporter.urllib.request, "urlopen", bad_open),
            self.assertRaises(ValueError),
        ):
            exporter.ensure_sam21_tiny_checkpoint(cache_dir)
        target = cache_dir / exporter.SAM21_TINY_CHECKPOINT_NAME
        self.assertFalse(target.exists())
        self.assertEqual(list(cache_dir.glob("*.download.tmp")), [])

        # 2. Newly downloaded payload matching SHA-256 succeeds and persists.
        good_open = MagicMock(return_value=io.BytesIO(payload))
        with (
            patch.object(exporter, "SAM21_TINY_CHECKPOINT_SHA256", good_sha),
            patch.object(exporter.urllib.request, "urlopen", good_open),
        ):
            ckpt = exporter.ensure_sam21_tiny_checkpoint(cache_dir)
            self.assertEqual(ckpt, target.resolve())
            self.assertEqual(ckpt.read_bytes(), payload)
            good_open.assert_called_once()

            # 3. Cached file matching SHA-256 is reused without another network call.
            ckpt_cached = exporter.ensure_sam21_tiny_checkpoint(cache_dir)
            self.assertEqual(ckpt_cached, ckpt)
            good_open.assert_called_once()

        # 4. Tampered cached file raises ValueError before torch.load.
        target.write_bytes(b"tampered-cached-bytes")
        with (
            patch.object(exporter, "SAM21_TINY_CHECKPOINT_SHA256", good_sha),
            patch.object(exporter.urllib.request, "urlopen", MagicMock(side_effect=AssertionError("unexpected net"))),
            self.assertRaises(ValueError),
        ):
            exporter.ensure_sam21_tiny_checkpoint(cache_dir)

    def test_dinov2_loader_pinning_and_auto_skips_torchhub(self) -> None:
        class _FakeBackbone:
            def to(self, *, device: str) -> _FakeBackbone:
                self.device = device
                return self

            def float(self) -> _FakeBackbone:
                return self

            def eval(self) -> _FakeBackbone:
                return self

        hub_load = MagicMock(return_value=_FakeBackbone())
        fake_torch = types.SimpleNamespace(hub=types.SimpleNamespace(load=hub_load))

        # auto must NOT fall back to torchhub when both transformers and timm are unavailable.
        with (
            patch.object(exporter, "_require_torch", return_value=fake_torch),
            patch.dict(sys.modules, {"transformers": None, "timm": None}),
            self.assertRaises(SystemExit),
        ):
            exporter.load_dinov2_vits14_model("auto", "cpu")
        hub_load.assert_not_called()

        # Explicit torchhub pins facebookresearch/dinov2:<sha> and passes trust_repo=True.
        with patch.object(exporter, "_require_torch", return_value=fake_torch):
            _model, resolved = exporter.load_dinov2_vits14_model("torchhub", "cpu")
        self.assertEqual(resolved, "torchhub")
        hub_load.assert_called_once_with(
            f"{exporter.DINOV2_TORCHHUB_REPO}:{exporter.DINOV2_TORCHHUB_COMMIT}",
            exporter.DINOV2_TORCHHUB_MODEL,
            pretrained=True,
            trust_repo=True,
        )

        # hf passes the pinned DEFAULT_DINOV2_HF_REVISION (and respects custom revision override).
        from_pretrained = MagicMock(return_value=_FakeBackbone())
        fake_transformers = types.SimpleNamespace(
            AutoModel=types.SimpleNamespace(from_pretrained=from_pretrained)
        )
        with (
            patch.object(exporter, "_require_torch", return_value=fake_torch),
            patch.dict(sys.modules, {"transformers": fake_transformers}),
        ):
            _model, resolved = exporter.load_dinov2_vits14_model("hf", "cpu")
            self.assertEqual(resolved, "hf")
            from_pretrained.assert_called_once_with(
                exporter.DINOV2_HF_MODEL_ID,
                revision=exporter.DEFAULT_DINOV2_HF_REVISION,
            )

            custom_rev = "abcdef0123456789abcdef0123456789abcdef01"
            from_pretrained.reset_mock()
            _model, resolved = exporter.load_dinov2_vits14_model("auto", "cpu", hf_revision=custom_rev)
            self.assertEqual(resolved, "hf")
            from_pretrained.assert_called_once_with(
                exporter.DINOV2_HF_MODEL_ID,
                revision=custom_rev,
            )

    def test_sam21_wrappers_validate_expected_internal_hooks(self) -> None:
        fake_torch = _make_fake_torch()
        incomplete_model = types.SimpleNamespace(forward_image=lambda _img: {})
        with (
            patch.object(exporter, "_require_torch", return_value=fake_torch),
            self.assertRaises(RuntimeError) as ctx,
        ):
            exporter.build_sam21_wrappers(incomplete_model)
        self.assertIn("_prepare_backbone_features", str(ctx.exception))
        self.assertIn(exporter.SAM2_PINNED_COMMIT, str(ctx.exception))

    def test_export_onnx_graph_is_atomic_and_cleans_up_on_failure(self) -> None:
        contract = exporter.EXPORT_CONTRACTS["dinov2_vits14"]
        out_path = self.root / "dinov2_vits14.onnx"

        class _DummyWrapper:
            def eval(self) -> _DummyWrapper:
                return self

            def __call__(self, x: Any) -> tuple[Any, Any]:
                return x, x

        seen_export_targets: list[Path] = []

        def _failing_export(_wrapper: Any, _inputs: Any, target: str, **_kwargs: Any) -> None:
            tmp = Path(target)
            seen_export_targets.append(tmp)
            tmp.write_bytes(b"partial-corrupt-onnx")
            raise RuntimeError("simulated mid-export crash")

        fake_torch_fail = types.SimpleNamespace(
            inference_mode=contextlib.nullcontext,
            onnx=types.SimpleNamespace(export=_failing_export),
        )
        with (
            patch.object(exporter, "_require_torch", return_value=fake_torch_fail),
            self.assertRaisesRegex(RuntimeError, "simulated mid-export crash"),
        ):
            exporter.export_onnx_graph(_DummyWrapper(), (_FakeTensor(np.zeros((1, 2))),), out_path, contract)

        # Target must NOT exist and temporary file must have been removed.
        self.assertFalse(out_path.exists())
        self.assertEqual(len(seen_export_targets), 1)
        self.assertNotEqual(seen_export_targets[0], out_path)
        self.assertEqual(seen_export_targets[0].parent, out_path.parent)
        self.assertTrue(seen_export_targets[0].name.endswith(".onnx.tmp"))
        self.assertFalse(seen_export_targets[0].exists())
        self.assertEqual(list(self.root.glob("*.onnx.tmp")), [])

        # On success, export writes to temp file and atomically replaces out_path.
        def _succeeding_export(_wrapper: Any, _inputs: Any, target: str, **_kwargs: Any) -> None:
            tmp = Path(target)
            self.assertNotEqual(tmp, out_path)
            self.assertTrue(tmp.name.endswith(".onnx.tmp"))
            tmp.write_bytes(b"complete-valid-onnx")

        fake_torch_ok = types.SimpleNamespace(
            inference_mode=contextlib.nullcontext,
            onnx=types.SimpleNamespace(export=_succeeding_export),
        )
        with patch.object(exporter, "_require_torch", return_value=fake_torch_ok):
            exporter.export_onnx_graph(_DummyWrapper(), (_FakeTensor(np.zeros((1, 2))),), out_path, contract)

        self.assertTrue(out_path.is_file())
        self.assertEqual(out_path.read_bytes(), b"complete-valid-onnx")
        self.assertEqual(list(self.root.glob("*.onnx.tmp")), [])

    def test_export_cad_seg_models_dispatches_sam21_tiny_and_dinov2(self) -> None:
        sam21_paths = (
            self.root / "sam21_tiny_image_encoder.onnx",
            self.root / "sam21_tiny_mask_decoder.onnx",
        )
        dino_path = self.root / "dinov2_vits14.onnx"

        with (
            patch.object(exporter, "export_sam21_tiny", return_value=sam21_paths) as mock_sam21,
            patch.object(exporter, "export_dinov2_vits14", return_value=dino_path) as mock_dino,
        ):
            res_sam = exporter.export_cad_seg_models("sam21_tiny", self.root, skip_existing=True)
            self.assertEqual(res_sam, [*sam21_paths, dino_path])
            mock_sam21.assert_called_once()
            mock_dino.assert_called_once()

    def test_verify_onnx_outputs_with_real_onnxruntime(self) -> None:
        try:
            import onnx
            from onnx import TensorProto, helper
        except ImportError:
            self.skipTest("onnx package not installed")
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime package not installed")

        # Build a minimal opset-17 dynamic-batch ONNX graph: y = x + bias.
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4])
        bias = helper.make_tensor("bias", TensorProto.FLOAT, [1, 4], [1.0, 2.0, 3.0, 4.0])
        node = helper.make_node("Add", inputs=["x", "bias"], outputs=["y"])
        graph = helper.make_graph([node], "add_graph", [x], [y], initializer=[bias])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9
        onnx_path = self.root / "tiny_add.onnx"
        onnx.save(model, str(onnx_path))

        for batch in (1, 4):
            inp = np.arange(batch * 4, dtype=np.float32).reshape(batch, 4)
            expected = inp + np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
            diffs = exporter.verify_onnx_outputs(onnx_path, {"x": inp}, [expected], ["y"], atol=1e-5)
            self.assertLessEqual(diffs["y"], 1e-5)

        wrong = np.zeros((2, 4), dtype=np.float32)
        with self.assertRaises(RuntimeError):
            exporter.verify_onnx_outputs(
                onnx_path,
                {"x": np.ones((2, 4), dtype=np.float32)},
                [wrong],
                ["y"],
                atol=1e-3,
            )

        with self.assertRaises(RuntimeError):
            exporter.verify_onnx_outputs(
                onnx_path,
                {"x": np.ones((2, 4), dtype=np.float32)},
                [np.ones((3, 4), dtype=np.float32)],
                ["y"],
                atol=1e-3,
            )

    def test_sam21_and_dinov2_wrappers_contract(self) -> None:
        fake_torch = _make_fake_torch()
        with patch.object(exporter, "_require_torch", return_value=fake_torch):
            # --- SAM 2.1 Tiny encoder & decoder wrappers ---
            f0 = _FakeTensor(np.full((16, 1, 32), 1.0, dtype=np.float32))
            f1 = _FakeTensor(np.full((4, 1, 64), 2.0, dtype=np.float32))
            f2 = _FakeTensor(np.full((1, 1, 256), 3.0, dtype=np.float32))
            no_mem = _FakeTensor(np.full((1, 1, 256), 0.5, dtype=np.float32))

            class _FakeSam2PromptEncoder:
                def __call__(self, *, points: Any, boxes: Any, masks: Any) -> tuple[Any, Any]:
                    self.last_points = points
                    assert boxes is None and masks is None
                    return points[0], _FakeTensor(np.zeros((points[0].shape[0], 256, 1, 1), dtype=np.float32))

                def get_dense_pe(self) -> _FakeTensor:
                    return _FakeTensor(np.zeros((1, 256, 1, 1), dtype=np.float32))

            class _FakeSam2MaskDecoder:
                def __call__(self, **kwargs: Any) -> tuple[Any, ...]:
                    self.last_kwargs = kwargs
                    batch = kwargs["sparse_prompt_embeddings"].shape[0]
                    return (
                        _FakeTensor(np.ones((batch, 3, 256, 256), dtype=np.float32)),
                        _FakeTensor(np.full((batch, 3), 0.9, dtype=np.float32)),
                        None,
                        None,
                    )

            fake_sam2 = types.SimpleNamespace(
                directly_add_no_mem_embed=True,
                no_mem_embed=no_mem,
                forward_image=lambda _img: {"ok": True},
                _prepare_backbone_features=lambda _out: (_out, [f0, f1, f2], [], [(4, 4), (2, 2), (1, 1)]),
                sam_prompt_encoder=_FakeSam2PromptEncoder(),
                sam_mask_decoder=_FakeSam2MaskDecoder(),
            )
            sam2_enc, sam2_dec = exporter.build_sam21_wrappers(fake_sam2)
            image_embed, hr0, hr1 = sam2_enc(_FakeTensor(np.zeros((1, 3, 1024, 1024), dtype=np.float32)))
            self.assertEqual(image_embed.shape, (1, 256, 1, 1))
            self.assertEqual(hr0.shape, (1, 32, 4, 4))
            self.assertEqual(hr1.shape, (1, 64, 2, 2))
            np.testing.assert_allclose(image_embed.numpy(), 3.5)

            coords = _FakeTensor(np.zeros((2, 2, 2), dtype=np.float32))
            labels = _FakeTensor(np.array([[2, 3], [2, 3]], dtype=np.int32))
            logits, ious = sam2_dec(image_embed, hr0, hr1, coords, labels)
            self.assertEqual(logits.shape, (2, 3, 256, 256))
            self.assertEqual(ious.shape, (2, 3))
            self.assertTrue(fake_sam2.sam_mask_decoder.last_kwargs["multimask_output"])
            self.assertTrue(fake_sam2.sam_mask_decoder.last_kwargs["repeat_image"])
            self.assertEqual(len(fake_sam2.sam_mask_decoder.last_kwargs["high_res_features"]), 2)

            # --- DINOv2 ViT-S/14 wrapper across hf, timm, and torchhub sources ---
            rng = np.random.default_rng(7)
            raw_tokens = rng.normal(size=(2, 257, 384)).astype(np.float32) * 5.0
            crops = _FakeTensor(np.zeros((2, 3, 224, 224), dtype=np.float32))

            def _hf_model(*, pixel_values: Any) -> types.SimpleNamespace:
                del pixel_values
                return types.SimpleNamespace(last_hidden_state=_FakeTensor(raw_tokens))

            timm_model = types.SimpleNamespace(forward_features=lambda _x: _FakeTensor(raw_tokens))
            hub_model = types.SimpleNamespace(
                forward_features=lambda _x: {
                    "x_norm_clstoken": _FakeTensor(raw_tokens[:, 0, :]),
                    "x_norm_patchtokens": _FakeTensor(raw_tokens[:, 1:, :]),
                }
            )
            for src, stub in (("hf", _hf_model), ("timm", timm_model), ("torchhub", hub_model)):
                dino_wrap = exporter.build_dinov2_wrapper(stub, source=src)
                cls_tok, patch_toks = dino_wrap(crops)
                self.assertEqual(cls_tok.shape, (2, 384))
                self.assertEqual(patch_toks.shape, (2, 256, 384))
                np.testing.assert_allclose(np.linalg.norm(cls_tok.numpy(), axis=-1), 1.0, atol=1e-5)
                np.testing.assert_allclose(np.linalg.norm(patch_toks.numpy(), axis=-1), 1.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
