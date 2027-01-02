#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for ``TRTEngine`` options, ``DeviceBuffer``, ``build_cached_network``, and ``TrtPatchMatcher``."""

from __future__ import annotations

import ctypes
import errno
import importlib
import json
import stat as stat_mod
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from foundationpose_perception_pipeline.inference import trt_build
from foundationpose_perception_pipeline.inference.cad_prompted.scoring import _appearance_scores

_TRT_MOD = "foundationpose_perception_pipeline.inference.trt"
_PM_MOD = "foundationpose_perception_pipeline.inference.cad_prompted.patch_matcher"


def _make_fake_trt_and_cudart(*, fail_free_ptr: int | None = None) -> tuple[types.ModuleType, types.ModuleType, dict[str, Any]]:
    specs: dict[str, tuple[str, tuple[int, ...], str, tuple[tuple[int, ...], ...] | None]] = {
        "x": ("IN", (-1, 3), "FLOAT", ((1, 3), (4, 3), (8, 3))),
        "y": ("OUT", (-1, 3), "FLOAT", None),
    }
    state: dict[str, Any] = {
        "next_ptr": 0x10000, "mem": {}, "freed": [], "sync_copies": [], "async_copies": [],
        "syncs": 0, "deserialized": [], "builds": 0, "last_config": {}, "fail_profile": False,
    }

    def _base(addr: int) -> int:
        return next(b for b, buf in state["mem"].items() if b <= addr < b + len(buf))

    def _malloc(nbytes: int) -> tuple[int, int]:
        ptr = state["next_ptr"]
        state["next_ptr"] += max(int(nbytes), 1) + 64
        state["mem"][ptr] = bytearray(max(int(nbytes), 1))
        return 0, ptr

    def _free(ptr: int) -> tuple[int]:
        state["freed"].append(ptr)
        state["mem"].pop(ptr, None)
        return (11,) if ptr == fail_free_ptr else (0,)

    def _memcpy(dst: int, src: int, nbytes: int, kind: int) -> tuple[int]:
        state["sync_copies"].append((kind, nbytes))
        if kind == 1:
            db = _base(dst)
            state["mem"][db][dst - db : dst - db + nbytes] = bytes((ctypes.c_ubyte * nbytes).from_address(src))
        elif kind == 2:
            sb = _base(src)
            ctypes.memmove(dst, bytes(state["mem"][sb][src - sb : src - sb + nbytes]), nbytes)
        else:
            sb, db = _base(src), _base(dst)
            state["mem"][db][dst - db : dst - db + nbytes] = state["mem"][sb][src - sb : src - sb + nbytes]
        return (0,)

    def _memcpy_async(dst: int, src: int, nbytes: int, kind: int, stream: int) -> tuple[int]:
        state["async_copies"].append((kind, nbytes, stream))
        return _memcpy(dst, src, nbytes, kind)

    cudart = types.ModuleType("cuda.bindings.runtime")
    cudart.cudaError_t = types.SimpleNamespace(cudaSuccess=0, cudaErrorInvalidValue=11)
    cudart.cudaMemcpyKind = types.SimpleNamespace(cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2, cudaMemcpyDeviceToDevice=3)
    cudart.cudaSetDevice = lambda _d: (0,)
    cudart.cudaStreamCreate = lambda: (0, 0x555)
    cudart.cudaStreamDestroy = lambda _s: (0,)
    cudart.cudaMalloc, cudart.cudaFree = _malloc, _free
    cudart.cudaMemcpy, cudart.cudaMemcpyAsync = _memcpy, _memcpy_async
    cudart.cudaStreamSynchronize = lambda _s: (state.__setitem__("syncs", state["syncs"] + 1) or 0,)

    names = list(specs)

    class _Ctx:
        def __init__(self) -> None:
            self.shapes, self.addrs = {}, {}

        def set_input_shape(self, n: str, s: tuple[int, ...]) -> bool:
            self.shapes[n] = tuple(s)
            return True

        def set_tensor_address(self, n: str, p: int) -> bool:
            self.addrs[n] = int(p)
            return True

        def get_tensor_shape(self, n: str) -> tuple[int, ...]:
            b = self.shapes["x"][0]
            return tuple(b if d < 0 else d for d in specs[n][1])

        def execute_async_v3(self, _s: int) -> bool:
            n = int(np.prod(self.shapes["x"])) * 4
            state["mem"][self.addrs["y"]][:n] = state["mem"][self.addrs["x"]][:n]
            return True

    fake_engine = types.SimpleNamespace(
        num_io_tensors=len(names),
        get_tensor_name=lambda i: names[i],
        get_tensor_mode=lambda n: specs[n][0],
        get_tensor_shape=lambda n: specs[n][1],
        get_tensor_dtype=lambda n: specs[n][2],
        get_tensor_profile_shape=lambda n, _i: specs[n][3],
        create_execution_context=_Ctx,
    )

    class _Net:
        def __init__(self) -> None:
            self.inputs: list[Any] = []

        @property
        def num_inputs(self) -> int:
            return len(self.inputs)

        def get_input(self, i: int) -> Any:
            return self.inputs[i]

        def add_input(self, name: str, dtype: Any, shape: tuple[int, ...]) -> Any:
            t = types.SimpleNamespace(name=name, dtype=dtype, shape=shape)
            self.inputs.append(t)
            return t

    class _Cfg:
        def __init__(self) -> None:
            self.flags: set[int] = set()
            self.builder_optimization_level: int | None = None

        set_flag = lambda self, f: self.flags.add(f)  # noqa: E731
        clear_flag = lambda self, f: self.flags.discard(f)  # noqa: E731
        set_memory_pool_limit = lambda self, _p, _l: None  # noqa: E731
        add_optimization_profile = lambda self, _p: (-1 if state["fail_profile"] else 0)  # noqa: E731

    def _build_ser(_net: Any, cfg: _Cfg) -> bytes:
        state["builds"] += 1
        state["last_config"] = {"optimization_level": cfg.builder_optimization_level, "flags": set(cfg.flags)}
        return b"BUILT-PLAN"

    trt_mod = types.ModuleType("tensorrt")
    trt_mod.__version__ = "10.16.1.11"
    trt_mod.Logger = type("_Log", (), {"WARNING": 1, "__init__": lambda self, _l: None})
    trt_mod.TensorIOMode = types.SimpleNamespace(INPUT="IN", OUTPUT="OUT")
    trt_mod.DataType = types.SimpleNamespace(BF16="BF16", FLOAT="FLOAT")
    trt_mod.NetworkDefinitionCreationFlag = types.SimpleNamespace(EXPLICIT_BATCH=0)
    trt_mod.BuilderFlag = types.SimpleNamespace(FP16=1, BF16=2, TF32=3)
    trt_mod.MemoryPoolType = types.SimpleNamespace(WORKSPACE=1)
    trt_mod.Runtime = lambda _l: types.SimpleNamespace(
        deserialize_cuda_engine=lambda b: (state["deserialized"].append(bytes(b)) or fake_engine)
    )
    trt_mod.Builder = lambda _l: types.SimpleNamespace(
        create_network=lambda _f: _Net(),
        create_builder_config=_Cfg,
        create_optimization_profile=lambda: types.SimpleNamespace(set_shape=lambda *_a: None),
        build_serialized_network=_build_ser,
    )
    trt_mod.init_libnvinfer_plugins = lambda _l, _n: True
    trt_mod.nptype = lambda dt: {"FLOAT": np.float32}[dt]
    trt_mod.float32 = "FLOAT"
    return trt_mod, cudart, state


@contextmanager
def _patched_trt_env(*, fail_free_ptr: int | None = None):
    fake_trt, fake_cudart, state = _make_fake_trt_and_cudart(fail_free_ptr=fail_free_ptr)
    bindings = types.ModuleType("cuda.bindings")
    bindings.runtime = fake_cudart
    cuda = types.ModuleType("cuda")
    cuda.bindings = bindings
    injected = {"tensorrt": fake_trt, "cuda": cuda, "cuda.bindings": bindings, "cuda.bindings.runtime": fake_cudart}
    with patch.dict(sys.modules, injected):
        mod = sys.modules.get(_TRT_MOD) or importlib.import_module(_TRT_MOD)
        with patch.object(mod, "trt", fake_trt), patch.object(mod, "cudart", fake_cudart):
            yield mod, fake_trt, state


class TrtEngineAndDeviceBufferTest(unittest.TestCase):
    def test_options_validation_raw_bytes_and_precision_warning(self) -> None:
        with _patched_trt_env() as (mod, _, state), tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                mod.TRTEngine(b"abc", input_shapes={"x": (1, 3)}, profiles={"x": ((1, 3),) * 3})
            with self.assertRaises(ValueError):
                mod.TRTEngine(b"abc", precision="int4")

            eng = mod.TRTEngine(b"RAW-PLAN", input_shapes={"x": (2, 3)}, precision="fp16")
            self.assertIsNone(eng.engine_path)
            self.assertEqual(state["deserialized"], [b"RAW-PLAN"])
            self.assertEqual(eng.tensor_shape("x"), (-1, 3))
            eng.release()
            with self.assertRaises(RuntimeError):
                eng.tensor_shape("x")

            for bad_kw in (
                {"input_shapes": {"x": (16, 3)}},
                {"input_shapes": {"missing": (1, 3)}},
                {"profiles": {"x": ((1, 3, 1), (2, 3, 1), (4, 3, 1))}},
                {"profiles": {"x": ((1, 3), (4, 3), (9, 3))}},
            ):
                with self.assertRaises(ValueError):
                    mod.TRTEngine(b"RAW-PLAN", **bad_kw)

            plan = Path(td) / "m.plan"
            plan.write_bytes(b"PLAN")
            st = plan.stat()
            with self.assertNoLogs(mod.logger, level="WARNING"):
                eng_p = mod.TRTEngine(plan, precision="fp16")
                self.assertEqual(eng_p.source_digest, f"stat:{plan.name}:{st.st_size}:{st.st_mtime_ns}")
                eng_p.release()
            plan.with_suffix(".plan.json").write_text(
                json.dumps(
                    {
                        "precision": "fp32",
                        "model_sha256": "abc123",
                        "plan_size": st.st_size,
                        "plan_mtime_ns": st.st_mtime_ns,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertLogs(mod.logger, level="WARNING"):
                eng_p2 = mod.TRTEngine(plan, precision="fp16")
                self.assertEqual(eng_p2.source_digest, "abc123")
                eng_p2.release()

            # ONNX load captures sidecar digest matching the opened plan stat, even if ONNX mutates.
            onnx = Path(td) / "m.onnx"
            onnx.write_bytes(b"v1")
            with patch.object(mod, "build_cached_engine", return_value=plan):
                eng_o = mod.TRTEngine(onnx, precision="fp32")
            self.assertEqual(eng_o.source_digest, "abc123")
            eng_o.release()
            plan.with_suffix(".plan.json").write_text(json.dumps({"model_sha256": "abc123"}), encoding="utf-8")
            with patch.object(mod, "build_cached_engine", return_value=plan):
                eng_legacy = mod.TRTEngine(onnx, precision="fp32")
            self.assertEqual(eng_legacy.source_digest, f"stat:{plan.name}:{st.st_size}:{st.st_mtime_ns}")
            eng_legacy.release()

            # Missing plan or deserialize failure calls release() and raises the right exception.
            with (
                patch.object(mod.TRTEngine, "release", autospec=True, wraps=mod.TRTEngine.release) as rel_spy,
                self.assertRaises(mod.PlanLoadError),
            ):
                mod.TRTEngine(Path(td) / "missing.plan")
            self.assertEqual(rel_spy.call_count, 1)

            bad_rt = lambda _l: types.SimpleNamespace(  # noqa: E731
                deserialize_cuda_engine=lambda _b: (_ for _ in ()).throw(RuntimeError("deserialize boom"))
            )
            with (
                patch.object(mod.trt, "Runtime", bad_rt),
                patch.object(mod.TRTEngine, "release", autospec=True, wraps=mod.TRTEngine.release) as rel_spy,
                self.assertRaisesRegex(RuntimeError, "deserialize boom"),
            ):
                mod.TRTEngine(plan)
            self.assertEqual(rel_spy.call_count, 1)

    def test_source_digest_swap_during_deserialize_and_mismatch(self) -> None:
        with _patched_trt_env() as (mod, fake_trt, state), tempfile.TemporaryDirectory() as td:
            onnx = Path(td) / "m.onnx"
            onnx.write_bytes(b"onnx-v1")
            plan = Path(td) / "m.plan"
            sidecar = plan.with_suffix(".plan.json")
            plan.write_bytes(b"PLAN-V1")
            st_v1 = plan.stat()
            sidecar.write_text(
                json.dumps(
                    {
                        "precision": "fp32",
                        "model_sha256": "digest-v1",
                        "plan_size": st_v1.st_size,
                        "plan_mtime_ns": st_v1.st_mtime_ns,
                    }
                ),
                encoding="utf-8",
            )

            base_runtime = fake_trt.Runtime

            def _swapping_runtime(logger: Any) -> Any:
                rt = base_runtime(logger)
                orig_deserialize = rt.deserialize_cuda_engine

                def _deserialize(buf: bytes) -> Any:
                    tmp_plan = Path(td) / "m.plan.tmp"
                    tmp_plan.write_bytes(b"PLAN-V2-LONGER")
                    tmp_plan.replace(plan)
                    st_v2 = plan.stat()
                    sidecar.write_text(
                        json.dumps(
                            {
                                "precision": "fp32",
                                "model_sha256": "digest-v2",
                                "plan_size": st_v2.st_size,
                                "plan_mtime_ns": st_v2.st_mtime_ns,
                            }
                        ),
                        encoding="utf-8",
                    )
                    return orig_deserialize(buf)

                return types.SimpleNamespace(deserialize_cuda_engine=_deserialize)

            with (
                patch.object(mod, "build_cached_engine", return_value=plan),
                patch.object(mod.trt, "Runtime", _swapping_runtime),
            ):
                eng_swapped = mod.TRTEngine(onnx, precision="fp32")
            self.assertEqual(state["deserialized"], [b"PLAN-V1"])
            self.assertEqual(eng_swapped.source_digest, "digest-v1")
            self.assertEqual(json.loads(sidecar.read_text(encoding="utf-8"))["model_sha256"], "digest-v2")
            eng_swapped.release()

            # Sidecar already mismatched before deserialization falls back to loaded plan stat.
            st_cur = plan.stat()
            sidecar.write_text(
                json.dumps(
                    {
                        "precision": "fp32",
                        "model_sha256": "digest-v3",
                        "plan_size": st_cur.st_size + 1,
                        "plan_mtime_ns": st_cur.st_mtime_ns,
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(mod, "build_cached_engine", return_value=plan):
                eng_mismatch = mod.TRTEngine(onnx, precision="fp32")
            self.assertEqual(
                eng_mismatch.source_digest,
                f"stat:{plan.name}:{st_cur.st_size}:{st_cur.st_mtime_ns}",
            )
            eng_mismatch.release()

    def test_device_buffer_lifecycle_and_sync_infer(self) -> None:
        with _patched_trt_env() as (mod, _, state):
            with self.assertRaises(ValueError):
                mod.DeviceBuffer(16, np.float32, shape=(100, 3))
            with self.assertRaises(ValueError):
                mod.DeviceBuffer(16, np.float32, shape=(-1, 3))

            z_buf = mod.DeviceBuffer(0, np.float32)
            z_buf.upload(np.zeros((0,), dtype=np.float32), shape=(0,))
            z_buf.release()
            with self.assertRaises(RuntimeError):
                z_buf.upload(np.zeros((0,), dtype=np.float32), shape=(0,))

            bf_buf = mod.DeviceBuffer(8, mod.BF16_DTYPE_TAG, shape=(4,))
            bf_buf.upload(np.array([1.0, -2.0, 0.5, 0.0], dtype=np.float32))
            bf_buf.release()

            buf = mod.DeviceBuffer(4 * 3 * 4, np.float32, shape=(2, 3))
            first_ptr = buf.ptr
            arr = np.arange(6, dtype=np.float32).reshape(2, 3)
            buf.upload(arr, stream=0x555)
            with self.assertRaises(ValueError):
                buf.upload(arr, byte_offset=40)
            with self.assertRaises(ValueError):
                buf.upload(arr, shape=(100, 3))
            with self.assertRaises(ValueError):
                buf.grow(64, copy_bytes=-1)
            with self.assertRaises(ValueError):
                buf.grow(64, copy_bytes=buf.capacity_bytes + 1)
            buf.grow(8 * 3 * 4, copy_bytes=arr.nbytes, stream=0x555)
            self.assertIn(first_ptr, state["freed"])

            eng = mod.TRTEngine(b"PLAN")
            n_before = len(state["sync_copies"])
            np.testing.assert_allclose(eng.infer({"x": buf})["y"], arr)
            self.assertEqual([k for k, _ in state["sync_copies"][n_before:]], [2])
            self.assertEqual(state["async_copies"], [])
            self.assertGreaterEqual(state["syncs"], 1)

            buf.shape = (100, 3)
            with self.assertRaises(ValueError):
                eng.infer({"x": buf})

            dev_out = eng.infer({"x": arr}, device_outputs=True)["y"]
            eng.infer({"x": arr})
            with self.assertRaises(ValueError):
                eng.infer({"x": dev_out})

            for bad_inputs, bad_bs in (
                ({}, 2),
                ({"x": np.zeros((0, 3), np.float32)}, 2),
                ({"x": arr}, 0),
                ({"x": arr}, True),
                ({"x": arr, "x2": arr[:1]}, 2),
            ):
                with self.assertRaises(ValueError):
                    mod.infer_batched(eng, bad_inputs, max_batch_size=bad_bs)

            buf.release()
            with self.assertRaises(ValueError):
                buf.validate()
            eng.release()

        with _patched_trt_env(fail_free_ptr=0x10000) as (mod2, _, _):
            bad = mod2.DeviceBuffer(16, np.float32)
            with self.assertRaises(RuntimeError):
                bad.release()

        with _patched_trt_env() as (mod3, _, state3):
            kept = mod3.DeviceBuffer(16, np.float32)
            ptr = kept.ptr
            with patch.object(mod3.cudart, "cudaSetDevice", lambda _d: (11,)), self.assertRaises(RuntimeError):
                kept.release()
            self.assertEqual((kept.ptr, kept._released, state3["freed"]), (ptr, False, []))
            kept.release()
            self.assertEqual((kept.ptr, kept._released, state3["freed"]), (0, True, [ptr]))

    def test_release_resources_drains_all_before_raising(self) -> None:
        seen: list[str] = []

        def _obj(name: str, fail: bool = False) -> Any:
            def _rel() -> None:
                seen.append(name)
                if fail:
                    raise RuntimeError(f"boom-{name}")

            return types.SimpleNamespace(release=_rel)

        with _patched_trt_env() as (mod, _, _), self.assertRaisesRegex(RuntimeError, "boom-a"):
            mod.release_resources(None, _obj("a", fail=True), _obj("b", fail=True), _obj("c"))
        self.assertEqual(seen, ["a", "b", "c"])


class BuildCachedNetworkTest(unittest.TestCase):
    def test_cache_hit_force_memory_and_readonly_fallback(self) -> None:
        profiles = {"x": ((1, 3), (2, 3), (4, 3))}
        pop = lambda net, trt: net.add_input("x", trt.float32, (-1, 3))  # noqa: E731
        with (
            _patched_trt_env() as (_, fake_trt, state),
            patch.object(trt_build, "_environment", return_value=("10.16.1.11", "TestGPU")),
            tempfile.TemporaryDirectory() as td,
        ):
            root = Path(td)
            for bad_name in ("", "../bad", "a/b", "a\\b", ".", ".."):
                with self.assertRaises(ValueError):
                    trt_build.build_cached_network(bad_name, pop, profiles=profiles, models_dir=root)
            self.assertEqual(
                trt_build.build_cached_network("pm", pop, profiles=profiles, precision="fp16", models_dir=None),
                b"BUILT-PLAN",
            )
            self.assertIn(fake_trt.BuilderFlag.FP16, state["last_config"]["flags"])
            plan = trt_build.build_cached_network(
                "pm", pop, profiles=profiles, precision="fp16", workspace_mb=1024, optimization_level=1, schema="v2", models_dir=root
            )
            assert isinstance(plan, Path)
            self.assertEqual((state["builds"], state["last_config"]["optimization_level"]), (2, 1))
            self.assertEqual(stat_mod.S_IMODE(plan.stat().st_mode), 0o600)
            self.assertTrue(plan.with_suffix(".plan.json").is_file())
            self.assertEqual(
                trt_build.build_cached_network(
                    "pm", pop, profiles=profiles, precision="fp16", workspace_mb=1024, optimization_level=1, schema="v2", models_dir=root
                ),
                plan,
            )
            self.assertEqual(state["builds"], 2)
            trt_build.build_cached_network(
                "pm", pop, profiles=profiles, precision="fp16", workspace_mb=1024, optimization_level=1, schema="v2", models_dir=root, force=True
            )
            self.assertEqual(state["builds"], 3)
            self.assertNotEqual(
                trt_build.build_cached_network("pm", pop, profiles=profiles, precision="fp32", schema="v2", models_dir=root),
                plan,
            )
            self.assertNotIn(fake_trt.BuilderFlag.FP16, state["last_config"]["flags"])
            state["fail_profile"] = True
            with self.assertRaises(ValueError):
                trt_build.build_cached_network("pm", pop, profiles=profiles, precision="fp16", models_dir=None)
            state["fail_profile"] = False

            real_open = Path.open
            with patch.object(
                Path, "open",
                lambda p, *a, **kw: (_ for _ in ()).throw(OSError(errno.EROFS, "ro")) if p.suffix == ".lock" else real_open(p, *a, **kw),
            ):
                self.assertEqual(
                    trt_build.build_cached_network(
                        "pm", pop, profiles=profiles, precision="fp16", workspace_mb=1024, optimization_level=1, schema="v2", models_dir=root
                    ),
                    plan,
                )
                self.assertEqual(
                    trt_build.build_cached_network("pm", pop, profiles=profiles, precision="fp16", schema="v99", models_dir=root),
                    b"BUILT-PLAN",
                )


class TrtPatchMatcherTest(unittest.TestCase):
    def test_rebuild_on_deserialize_failure_and_parity_with_cpu(self) -> None:
        build_calls: list[dict[str, Any]] = []
        attempts = {"n": 0}
        released_bufs: list[int] = []

        class _FakeBuf:
            def __init__(self, cap: int, dtype: Any, *, shape: tuple[int, ...] = (), device_id: int = 0) -> None:
                self.dtype, self.shape, self.device_id = np.dtype(dtype), shape, device_id
                self.data, self.fail_release = bytearray(max(cap, 1)), False

            def upload(self, arr: np.ndarray, *, byte_offset: int = 0, stream: int = 0, shape: tuple[int, ...] | None = None) -> None:
                raw = np.ascontiguousarray(arr, dtype=self.dtype).tobytes()
                self.data[byte_offset : byte_offset + len(raw)] = raw
                if shape is not None:
                    self.shape = shape

            def grow(self, new_cap: int, *, copy_bytes: int = 0, stream: int = 0) -> None:
                nxt = bytearray(new_cap)
                nxt[:copy_bytes] = self.data[:copy_bytes]
                self.data = nxt

            def release(self) -> None:
                released_bufs.append(id(self))
                if self.fail_release:
                    raise RuntimeError("buf-release-boom")

        class _FakeMatcherEngine:
            fail_cls: type[Exception] | None = None

            def __init__(self, plan: Any, **kwargs: Any) -> None:
                attempts["n"] += 1
                if attempts["n"] == 1 and self.fail_cls is not None:
                    raise self.fail_cls("corrupt plan")
                self.plan, self.precision, self.stream, self.context, self.released = plan, kwargs["precision"], 1, object(), False

            def infer(self, feed: dict[str, Any]) -> dict[str, np.ndarray]:
                pb, tb = feed["props"], feed["tmpls"]
                props = np.frombuffer(pb.data, np.float32, int(np.prod(pb.shape))).reshape(pb.shape)
                tmpls = np.frombuffer(tb.data, np.float32, int(np.prod(tb.shape))).reshape(tb.shape)
                sim = np.einsum("bpd,bqd->bpq", props[feed["p_idx"]], tmpls[feed["t_idx"]])
                return {"p2t": sim.max(axis=2).astype(np.float16), "t2p": sim.max(axis=1).astype(np.float16)}

            def release(self) -> None:
                self.released = True

        with _patched_trt_env() as (trt_mod, _, _), tempfile.TemporaryDirectory() as td:
            pm_mod = importlib.import_module(_PM_MOD)
            _FakeMatcherEngine.fail_cls = trt_mod.PlanLoadError
            plan_path = Path(td) / "pm.plan"
            plan_path.write_bytes(b"ok")
            with (
                patch.object(pm_mod, "build_cached_network", side_effect=lambda name, _p, **kw: build_calls.append(kw) or plan_path),
                patch.object(pm_mod, "TRTEngine", side_effect=_FakeMatcherEngine),
                patch.object(pm_mod, "DeviceBuffer", _FakeBuf),
                patch.object(Path, "unlink", side_effect=AssertionError("must not unlink plan outside lock")),
            ):
                matcher = pm_mod.TrtPatchMatcher(
                    num_patches=6, dim=4, precision="fp32", max_pairs=2, max_cached_banks=1, max_views=2, models_dir=Path(td)
                )
                self.assertEqual([bool(c.get("force")) for c in build_calls], [False, True])
                self.assertEqual(build_calls[0]["precision"], "fp32")

                rng = np.random.default_rng(7)
                p_patches = rng.uniform(0.0, 1.0, size=(3, 6, 4)).astype(np.float32)
                p_fg = np.array([[1, 1, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=bool)
                t_patches = rng.uniform(0.0, 1.0, size=(2, 6, 4)).astype(np.float32)
                t_fg = np.array([[1, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=bool)
                top_views = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.int64)
                vis = np.array([0.8, 0.0], dtype=np.float32)

                with self.assertRaises(ValueError):
                    matcher.upload_scene_proposals(1, [0, 1], p_patches, p_fg[:2])
                with self.assertRaises(ValueError):
                    matcher.upload_scene_proposals(1, [0, 1], p_patches[:2], p_fg)

                # Duplicate prop_indices occupy only one slot.
                self.assertTrue(matcher.upload_scene_proposals(99, [0, 0, 1], p_patches, p_fg))
                self.assertEqual(len(matcher._scene_slot_map), 2)

                self.assertTrue(matcher.upload_scene_proposals(1, [0, 1, 2], p_patches, p_fg))
                # Empty proposals / no valid pairs do not upload the template bank.
                empty_s = matcher.appearance_scores(1, np.array([], dtype=np.int64), "bank-skip", t_patches, t_fg, top_views[:0], vis, 0.6)
                assert empty_s is not None and empty_s.shape == (0,)
                zero_s = matcher.appearance_scores(1, np.array([1]), "bank-skip", t_patches, t_fg, top_views[1:2], vis, 0.6)
                assert zero_s is not None and float(zero_s[0]) == 0.0
                self.assertEqual(len(matcher._bank_cache), 0)

                # None fallbacks: wrong scene token, missing prop, too many views, wrong dim.
                self.assertIsNone(matcher.appearance_scores(2, np.array([0]), "bank-a", t_patches, t_fg, top_views[:1], vis, 0.6))
                self.assertIsNone(matcher.appearance_scores(1, np.array([9]), "bank-a", t_patches, t_fg, top_views[:1], vis, 0.6))
                self.assertIsNone(matcher.appearance_scores(1, np.array([0]), "bank-a", np.zeros((3, 6, 4), np.float32), t_fg, top_views[:1], vis, 0.6))
                self.assertIsNone(matcher.appearance_scores(1, np.array([0]), "bank-a", np.zeros((2, 6, 5), np.float32), t_fg, top_views[:1], vis, 0.6))

                gpu = matcher.appearance_scores(1, np.array([0, 1, 2]), "bank-a", t_patches, t_fg, top_views, vis, 0.6)
                cpu = _appearance_scores(p_patches, p_fg, t_patches, t_fg, top_views, vis, 0.6)
                assert gpu is not None
                np.testing.assert_allclose(gpu, cpu, atol=2e-3)

                before = len(released_bufs)
                matcher.appearance_scores(1, np.array([0]), "bank-b", t_patches, t_fg, top_views[:1], vis, 0.6)
                self.assertEqual(len(released_bufs), before + 1)

                next(iter(matcher._bank_cache.values()))[0].fail_release = True
                eng_ref = matcher._engine
                with self.assertRaisesRegex(RuntimeError, "buf-release-boom"):
                    matcher.release()
                self.assertTrue(eng_ref.released)

                # Non-PlanLoadError RuntimeError is not retried.
                build_calls.clear()
                attempts["n"] = 0
                _FakeMatcherEngine.fail_cls = RuntimeError
                with self.assertRaisesRegex(RuntimeError, "corrupt plan"):
                    pm_mod.TrtPatchMatcher(num_patches=6, dim=4, models_dir=Path(td))
                self.assertEqual(len(build_calls), 1)


if __name__ == "__main__":
    unittest.main()
