#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sequential TensorRT execution with host or borrowed device tensors."""

from __future__ import annotations

import logging
import math
import os
import stat
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart

from foundationpose_perception_pipeline.inference.models import release_resources as release_resources
from foundationpose_perception_pipeline.inference.trt_build import (
    DEFAULT_PRECISION,
    SUPPORTED_PRECISIONS,
    Profiles,
    build_cached_engine,
    read_sidecar,
)

logger = logging.getLogger(__name__)

DEFAULT_DEVICE_ID: int = 0
DEFAULT_OPT_BATCH: int = 32
MIN_ALLOCATION_BYTES: int = 1
BF16_DTYPE_TAG: str = "bfloat16"
BF16_ITEMSIZE: int = 2


def _fp32_to_bf16(arr: np.ndarray) -> np.ndarray:
    """Convert a float32-compatible array to IEEE bfloat16 bit patterns (round-to-nearest-even)."""
    bits = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    rounding = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = np.where(is_nan, bits | np.uint32(0x00400000), bits + rounding)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def _bf16_to_fp32(bits: np.ndarray) -> np.ndarray:
    """Promote uint16 bfloat16 bit patterns back to float32."""
    return (np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _tensor_dtype_spec(trt_dtype: Any) -> tuple[np.dtype | str, int, bool]:
    """Return `(dtype_token, itemsize, is_bf16)` without failing in `trt.nptype` on BF16."""
    if trt_dtype == trt.DataType.BF16:
        return BF16_DTYPE_TAG, BF16_ITEMSIZE, True
    np_dtype = np.dtype(trt.nptype(trt_dtype))
    return np_dtype, np_dtype.itemsize, False


class PlanLoadError(RuntimeError):
    """Raised when TensorRT fails to deserialize a plan file or byte buffer."""


def _cuda_check(result: tuple[Any, ...]) -> Any:
    """CUDA Python returns status codes rather than raising on runtime failures."""
    status, *values = result
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA runtime call failed: {status}")
    return values[0] if values else None


@dataclass(frozen=True)
class DeviceTensor:
    """Borrowed contiguous engine output, ready on return from infer().

    Keeps its producer alive. Valid only until that producer's next inference or
    release; consumers bind the allocation directly and never own or free it.
    """

    ptr: int
    shape: tuple[int, ...]
    dtype: np.dtype | str
    owner: TRTEngine
    generation: int

    @property
    def device_id(self) -> int:
        return self.owner.device_id

    def validate(self) -> None:
        if self.generation != self.owner._generation:
            raise ValueError("DeviceTensor expired after its producer ran again or was released")


def _validate_buffer_shape(shape: tuple[int, ...], itemsize: int, capacity_bytes: int, label: str) -> None:
    if any(dim < 0 for dim in shape):
        raise ValueError(f"{label} shape must have non-negative dimensions, got {shape}")
    required = math.prod(shape) * itemsize
    if required > capacity_bytes:
        raise ValueError(f"{label} shape {shape} requires {required} bytes, exceeding capacity {capacity_bytes}")


class DeviceBuffer:
    """Owned contiguous CUDA device allocation accepted directly by ``TRTEngine.infer``."""

    def __init__(
        self,
        capacity_bytes: int,
        dtype: np.dtype | str | type,
        *,
        shape: tuple[int, ...] = (),
        device_id: int = DEFAULT_DEVICE_ID,
    ) -> None:
        self.device_id = int(device_id)
        if dtype == BF16_DTYPE_TAG:
            self.dtype: np.dtype | str = BF16_DTYPE_TAG
            self._itemsize = BF16_ITEMSIZE
        else:
            np_dtype = np.dtype(dtype)
            self.dtype = np_dtype
            self._itemsize = np_dtype.itemsize
        self.shape = tuple(int(d) for d in shape)
        self.capacity_bytes = max(int(capacity_bytes), 0)
        if self.shape:
            _validate_buffer_shape(self.shape, self._itemsize, self.capacity_bytes, "DeviceBuffer")
        self._released = False
        self.ptr: int = 0
        if self.capacity_bytes > 0:
            _cuda_check(cudart.cudaSetDevice(self.device_id))
            self.ptr = int(_cuda_check(cudart.cudaMalloc(self.capacity_bytes)))

    def validate(self) -> None:
        if self._released or not self.ptr:
            raise ValueError("DeviceBuffer is empty or has been released")

    def upload(self, arr: np.ndarray, *, byte_offset: int = 0, stream: int = 0, shape: tuple[int, ...] | None = None) -> None:
        """Synchronously copy ``arr`` into this buffer at ``byte_offset`` and optionally update ``shape``."""
        del stream
        if self._released:
            raise RuntimeError("DeviceBuffer has been released")
        host = _fp32_to_bf16(arr) if self.dtype == BF16_DTYPE_TAG else np.ascontiguousarray(arr, dtype=self.dtype)
        if byte_offset < 0 or byte_offset + host.nbytes > self.capacity_bytes:
            raise ValueError(f"Upload of {host.nbytes} bytes at offset {byte_offset} exceeds capacity {self.capacity_bytes}")
        new_shape = tuple(int(d) for d in shape) if shape is not None else None
        if new_shape is not None:
            _validate_buffer_shape(new_shape, self._itemsize, self.capacity_bytes, "DeviceBuffer")
        if host.nbytes > 0:
            _cuda_check(cudart.cudaSetDevice(self.device_id))
            _cuda_check(
                cudart.cudaMemcpy(
                    self.ptr + byte_offset, host.ctypes.data, host.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
                )
            )
        if new_shape is not None:
            self.shape = new_shape

    def grow(self, new_capacity_bytes: int, *, copy_bytes: int = 0, stream: int = 0) -> None:
        """Grow the allocation to ``new_capacity_bytes``, preserving ``copy_bytes`` of prefix data."""
        del stream
        if self._released:
            raise RuntimeError("DeviceBuffer has been released")
        if copy_bytes < 0 or copy_bytes > self.capacity_bytes:
            raise ValueError(f"copy_bytes={copy_bytes} out of range [0, {self.capacity_bytes}]")
        if new_capacity_bytes <= self.capacity_bytes:
            return
        _cuda_check(cudart.cudaSetDevice(self.device_id))
        new_ptr = int(_cuda_check(cudart.cudaMalloc(int(new_capacity_bytes))))
        try:
            if self.ptr and copy_bytes > 0:
                _cuda_check(
                    cudart.cudaMemcpy(new_ptr, self.ptr, copy_bytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice)
                )
        except Exception:
            with suppress(Exception):
                _cuda_check(cudart.cudaFree(new_ptr))
            raise
        old_ptr, self.ptr, self.capacity_bytes = self.ptr, new_ptr, int(new_capacity_bytes)
        if old_ptr:
            _cuda_check(cudart.cudaFree(old_ptr))

    def release(self) -> None:
        if self.ptr:
            _cuda_check(cudart.cudaSetDevice(self.device_id))
        self._released = True
        ptr, self.ptr, self.capacity_bytes = self.ptr, 0, 0
        if ptr:
            _cuda_check(cudart.cudaFree(ptr))

    def __del__(self) -> None:
        with suppress(Exception):
            self.release()


DeviceInput = DeviceTensor | DeviceBuffer


class TRTEngine:
    """Sequential TensorRT executor with cached buffers and optional device outputs.

    Calls synchronize before returning, including device outputs, so another engine
    can consume them on its own stream. Instances are not safe for concurrent calls.
    """

    def __init__(
        self,
        engine_path: Path | str | bytes | bytearray | memoryview,
        device_id: int = DEFAULT_DEVICE_ID,
        *,
        input_shapes: dict[str, tuple[int, ...]] | None = None,
        profiles: Profiles | None = None,
        precision: str = DEFAULT_PRECISION,
        models_dir: Path | str | None = None,
    ):
        self._buffers: dict[str, tuple[int, int]] = {}
        self._generation = 0
        self.stream = 0
        self.engine: trt.ICudaEngine | None = None
        self.context: trt.IExecutionContext | None = None
        self._runtime: trt.Runtime | None = None
        self.source_digest: str | None = None

        if input_shapes is not None and profiles is not None:
            raise ValueError("Pass either `input_shapes` or `profiles`, not both.")
        if precision not in SUPPORTED_PRECISIONS:
            raise ValueError(
                f"Unsupported TensorRT precision: {precision!r} (expected one of {SUPPORTED_PRECISIONS})"
            )

        raw_plan: bytes | None = None
        if isinstance(engine_path, (bytes, bytearray, memoryview)):
            self.engine_path: Path | None = None
            self._label = "<memory>"
            raw_plan = bytes(engine_path)
            is_onnx = False
        else:
            self.engine_path = Path(engine_path).expanduser().resolve()
            self._label = str(self.engine_path)
            is_onnx = self.engine_path.suffix.lower() == ".onnx"

        self.precision = str(precision)
        self.device_id = device_id
        _cuda_check(cudart.cudaSetDevice(device_id))
        self._logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self._logger, "")
        self._runtime = trt.Runtime(self._logger)

        try:
            if is_onnx:
                assert self.engine_path is not None
                self.engine_path = build_cached_engine(
                    self.engine_path,
                    input_shapes=input_shapes,
                    profiles=profiles,
                    precision=precision,
                    device_id=device_id,
                    models_dir=models_dir,
                )
                self._label = str(self.engine_path)
            elif self.engine_path is not None:
                sidecar = read_sidecar(self.engine_path)
                if sidecar is not None and "precision" in sidecar and str(sidecar["precision"]) != precision:
                    logger.warning(
                        "Precompiled TensorRT plan %s was built with precision=%r; ignoring requested precision=%r",
                        self.engine_path,
                        sidecar["precision"],
                        precision,
                    )
                elif sidecar is None and precision != DEFAULT_PRECISION:
                    logger.debug(
                        "Using precompiled TensorRT plan %s; requested precision=%r only applies when building from ONNX",
                        self.engine_path,
                        precision,
                    )

            if raw_plan is not None:
                if raw_plan:
                    self.engine = self._runtime.deserialize_cuda_engine(raw_plan)
            elif self.engine_path is not None:
                plan_bytes: bytes | None = None
                plan_stat: os.stat_result | None = None
                with suppress(OSError), self.engine_path.open("rb") as fh:
                    st = os.fstat(fh.fileno())
                    if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                        plan_bytes = fh.read()
                        plan_stat = st
                if plan_bytes:
                    assert plan_stat is not None
                    self.engine = self._runtime.deserialize_cuda_engine(plan_bytes)
                    if self.engine is not None:
                        plan_sidecar = read_sidecar(self.engine_path)
                        digest = plan_sidecar.get("model_sha256") if plan_sidecar is not None else None
                        if (
                            plan_sidecar is not None
                            and isinstance(digest, str)
                            and digest
                            and plan_sidecar.get("plan_size") == plan_stat.st_size
                            and plan_sidecar.get("plan_mtime_ns") == plan_stat.st_mtime_ns
                        ):
                            self.source_digest = digest
                        elif not is_onnx:
                            self.source_digest = (
                                f"stat:{self.engine_path.name}:{plan_stat.st_size}:{plan_stat.st_mtime_ns}"
                            )

            if self.engine is None:
                raise PlanLoadError(
                    f"Failed to load TensorRT plan: {self._label}. "
                    "Supply a compatible plan or an ONNX source for automatic compilation."
                )

            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError(f"Failed to create execution context: {self._label}")
            self.input_names: list[str] = []
            self.output_names: list[str] = []
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)

            expected_profiles = profiles
            if expected_profiles is None and input_shapes is not None:
                expected_profiles = {name: (shape, shape, shape) for name, shape in input_shapes.items()}
            if not is_onnx and expected_profiles is not None:
                self._validate_plan_profiles(expected_profiles)

            self.stream = _cuda_check(cudart.cudaStreamCreate())
        except Exception:
            self.release()
            raise

    def tensor_shape(self, name: str) -> tuple[int, ...]:
        """Return the declared engine tensor shape (dynamic dims are ``-1``)."""
        if self.engine is None:
            raise RuntimeError("TensorRT engine has been released")
        return tuple(int(dim) for dim in self.engine.get_tensor_shape(name))

    def _validate_plan_profiles(self, profiles: Profiles) -> None:
        """Verify a precompiled ``.plan`` covers every requested optimization profile bound."""
        assert self.engine is not None
        for name, (req_min, _req_opt, req_max) in profiles.items():
            if name not in self.input_names:
                raise ValueError(f"Precompiled plan {self._label} is missing input {name!r}")
            declared = self.tensor_shape(name)
            if any(dim < 0 for dim in declared):
                plan_min, _plan_opt, plan_max = (
                    tuple(int(d) for d in shape)
                    for shape in self.engine.get_tensor_profile_shape(name, 0)
                )
            else:
                plan_min = plan_max = declared
            if (
                len(plan_min) != len(req_min)
                or any(a > b for a, b in zip(plan_min, req_min, strict=True))
                or any(a < b for a, b in zip(plan_max, req_max, strict=True))
            ):
                raise ValueError(
                    f"Precompiled plan {self._label} input {name!r} profile "
                    f"[{plan_min}, {plan_max}] does not cover requested [{req_min}, {req_max}]"
                )

    def _get_buffer(self, name: str, nbytes: int) -> int:
        if name in self._buffers:
            ptr, cap = self._buffers[name]
            if cap >= nbytes:
                return ptr
            _cuda_check(cudart.cudaFree(ptr))
            del self._buffers[name]
        ptr = _cuda_check(cudart.cudaMalloc(max(nbytes, MIN_ALLOCATION_BYTES)))
        self._buffers[name] = (ptr, nbytes)
        return ptr

    def infer(
        self, feed_dict: dict[str, np.ndarray | DeviceInput], *, device_outputs: bool = False
    ) -> dict[str, np.ndarray | DeviceTensor]:
        if self.engine is None or self.context is None:
            raise RuntimeError("TensorRT engine has been released")
        _cuda_check(cudart.cudaSetDevice(self.device_id))
        missing = set(self.input_names) - feed_dict.keys()
        if missing:
            raise ValueError(f"Missing engine inputs: {sorted(missing)}")
        # Invalidate earlier views before any buffer can be overwritten or resized.
        self._generation += 1
        for name in self.input_names:
            value = feed_dict[name]
            dtype, itemsize, is_bf16 = _tensor_dtype_spec(self.engine.get_tensor_dtype(name))
            if isinstance(value, (DeviceTensor, DeviceBuffer)):
                value.validate()
                if value.device_id != self.device_id:
                    raise ValueError("Device tensor belongs to a different GPU")
                if value.dtype != dtype:
                    raise ValueError(f"Input {name} expects {dtype}, got device tensor {value.dtype}")
                shape, d_buf = value.shape, value.ptr
            else:
                arr = _fp32_to_bf16(value) if is_bf16 else np.ascontiguousarray(value, dtype=dtype)
                shape = arr.shape
                d_buf = self._get_buffer(name, arr.nbytes)
                if arr.nbytes > 0:
                    _cuda_check(cudart.cudaMemcpy(
                        d_buf, arr.ctypes.data, arr.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
                    ))
            if not self.context.set_input_shape(name, shape):
                raise ValueError(f"Unsupported shape for {name}: {shape}")
            if isinstance(value, DeviceBuffer):
                _validate_buffer_shape(shape, itemsize, value.capacity_bytes, f"DeviceBuffer for input {name!r}")
            if not self.context.set_tensor_address(name, d_buf):
                raise RuntimeError(f"Failed to bind input {name}")

        outputs: dict[str, np.ndarray | DeviceTensor] = {}
        bf16_outputs: set[str] = set()
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            if any(dim < 0 for dim in shape):
                raise ValueError(f"Unresolved output shape for {name}: {shape}")
            dtype, itemsize, is_bf16 = _tensor_dtype_spec(self.engine.get_tensor_dtype(name))
            d_buf = self._get_buffer(name, math.prod(shape) * itemsize)
            if not self.context.set_tensor_address(name, d_buf):
                raise RuntimeError(f"Failed to bind output {name}")
            if device_outputs:
                outputs[name] = DeviceTensor(d_buf, shape, dtype, self, self._generation)
            elif is_bf16:
                outputs[name] = np.empty(shape, dtype=np.uint16)
                bf16_outputs.add(name)
            else:
                outputs[name] = np.empty(shape, dtype=dtype)

        if not self.context.execute_async_v3(self.stream):
            raise RuntimeError(f"TensorRT execution failed: {self._label}")
        # Complete the producer stream before host reads or another engine's bindings.
        _cuda_check(cudart.cudaStreamSynchronize(self.stream))

        if not device_outputs:
            for name, out_arr in outputs.items():
                if out_arr.nbytes > 0:
                    _cuda_check(cudart.cudaMemcpy(
                        out_arr.ctypes.data, self._buffers[name][0], out_arr.nbytes,
                        cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    ))
                if name in bf16_outputs:
                    outputs[name] = _bf16_to_fp32(out_arr)  # type: ignore[arg-type]

        return outputs

    def release(self) -> None:
        self._generation += 1
        first_error: Exception | None = None

        def _capture(fn: Any, *args: Any) -> None:
            nonlocal first_error
            try:
                _cuda_check(fn(*args))
            except Exception as exc:  # noqa: BLE001 -- drain every CUDA resource before re-raising
                if first_error is None:
                    first_error = exc

        buffers = list(self._buffers.values())
        self._buffers.clear()
        stream = getattr(self, "stream", 0)
        self.stream = 0
        try:
            if buffers or stream:
                _capture(cudart.cudaSetDevice, self.device_id)
            for ptr, _ in buffers:
                _capture(cudart.cudaFree, ptr)
            if stream:
                _capture(cudart.cudaStreamDestroy, stream)
        finally:
            self.context = None
            self.engine = None
            self._runtime = None

        if first_error is not None:
            raise first_error

    def __del__(self) -> None:
        # Explicit release reports errors; destructors may run during CUDA teardown.
        with suppress(Exception):
            self.release()


def infer_batched(
    engine: TRTEngine,
    batched_inputs: dict[str, np.ndarray],
    *,
    max_batch_size: int,
    static_inputs: dict[str, np.ndarray | DeviceInput] | None = None,
    output_names: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Run ``engine.infer`` in axis-0 chunks of at most ``max_batch_size`` and concatenate outputs."""
    if not batched_inputs:
        raise ValueError("batched_inputs must be non-empty")
    if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or max_batch_size <= 0:
        raise ValueError(f"max_batch_size must be a positive integer, got {max_batch_size!r}")
    counts = {name: int(arr.shape[0]) for name, arr in batched_inputs.items()}
    count = next(iter(counts.values()))
    if count <= 0:
        raise ValueError(f"batched_inputs batch size must be positive, got {count}")
    if any(c != count for c in counts.values()):
        raise ValueError(f"Mismatched batch sizes across batched_inputs: {counts}")
    base_feed: dict[str, np.ndarray | DeviceInput] = dict(static_inputs or {})
    chunks: dict[str, list[np.ndarray]] = {}
    for start in range(0, count, max_batch_size):
        end = start + max_batch_size
        feed = {
            **base_feed,
            **{name: np.ascontiguousarray(arr[start:end]) for name, arr in batched_inputs.items()},
        }
        out = engine.infer(feed)
        names = output_names if output_names is not None else tuple(out)
        for name in names:
            chunks.setdefault(name, []).append(np.asarray(out[name]))
    return {
        name: (parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0))
        for name, parts in chunks.items()
    }
