#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared atomic ONNX export, verification, and CLI helpers for ``tools/export_*.py``."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from foundationpose_perception_pipeline.config import (
    CONFIG_ENV_VAR,
    add_config_argument,
    available_profiles,
    models_dir_default,
    preparse_config,
    settings_from_argv,
)
from foundationpose_perception_pipeline.io.files import atomic_write_path, non_empty_file

DEFAULT_OPSET_VERSION: int = 17
DEFAULT_VERIFY_ATOL: float = 1e-3


def default_export_file_mode() -> int:
    """Return ``0o666 & ~umask`` from ``/proc/self/status`` when readable, else ``0o644``."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            if line.startswith("Umask:"):
                return 0o666 & ~int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    return 0o644


@dataclass(frozen=True)
class HfModelSpec:
    """Pinned Hugging Face Hub repository identifier and commit revision."""

    repo_id: str
    revision: str


@contextlib.contextmanager
def disable_tf32() -> Iterator[None]:
    """Ensure PyTorch reference outputs use strict IEEE FP32 when verifying against CPU ORT."""
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


def verify_onnx_outputs(
    path: Path,
    cases: list[tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]],
    input_names: Sequence[str],
    output_names: Sequence[str],
    *,
    atol: float = DEFAULT_VERIFY_ATOL,
) -> None:
    """Verify ONNX outputs (exact shapes, dtypes, bool equality, and finite tolerance) with one ORT session."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(
            "--verify requires onnxruntime (not a core dependency); install it into the export "
            "environment or omit --verify."
        ) from exc

    available = set(ort.get_available_providers())
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    session = ort.InferenceSession(str(path), providers=providers)
    out_list = list(output_names)
    for case_idx, (inputs, expected) in enumerate(cases):
        feed = {name: t.detach().cpu().numpy() for name, t in zip(input_names, inputs, strict=True)}
        actual = session.run(out_list, feed)
        for name, ref_t, got in zip(out_list, expected, actual, strict=True):
            ref = ref_t.detach().cpu().numpy()
            if got.shape != ref.shape:
                raise RuntimeError(
                    f"ONNX shape mismatch in {path.name}:{name} (case {case_idx}): {got.shape} != {ref.shape}"
                )
            if got.dtype != ref.dtype:
                raise RuntimeError(
                    f"ONNX dtype mismatch in {path.name}:{name} (case {case_idx}): {got.dtype} != {ref.dtype}"
                )
            if ref.size == 0:
                print(f"[verify] {path.name}:{name} case={case_idx} shape={ref.shape} (empty)")
                continue
            if ref.dtype == np.bool_:
                if not np.array_equal(ref, got):
                    raise RuntimeError(
                        f"ONNX verification mismatch in {path.name}:{name} (case {case_idx}: bool outputs differ)"
                    )
                continue
            max_diff = float(np.max(np.abs(ref.astype(np.float64) - got.astype(np.float64))))
            if not (math.isfinite(max_diff) and max_diff <= atol):
                raise RuntimeError(
                    f"ONNX mismatch in {path.name}:{name} (case {case_idx}): {max_diff:.6g} vs atol {atol}"
                )
            print(f"[verify] {path.name}:{name} case={case_idx} max_abs_diff={max_diff:.3e} <= {atol}")


def export_onnx_atomic(
    wrapper: nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    dest_path: Path,
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    verify_inputs: list[tuple[torch.Tensor, ...]] | None = None,
    skip_existing: bool = False,
    verify: bool = False,
    verify_atol: float = DEFAULT_VERIFY_ATOL,
) -> tuple[torch.Tensor, ...]:
    """Export to a temporary file, verify BEFORE replacing ``dest_path``, and apply umask-filtered mode."""
    wrapper.eval()
    with disable_tf32(), torch.inference_mode():
        sample_out = wrapper(*sample_inputs)

        def _verify(target: Path) -> None:
            cases = (
                [(inp, wrapper(*inp)) for inp in verify_inputs]
                if verify_inputs is not None
                else [(sample_inputs, sample_out)]
            )
            verify_onnx_outputs(target, cases, input_names, output_names, atol=verify_atol)

        if skip_existing and non_empty_file(dest_path):
            if verify:
                _verify(dest_path)
            return sample_out

        with atomic_write_path(dest_path, suffix=".onnx", mode=default_export_file_mode()) as tmp_path:
            torch.onnx.export(
                wrapper,
                sample_inputs,
                str(tmp_path),
                input_names=list(input_names),
                output_names=list(output_names),
                dynamic_axes=dynamic_axes,
                opset_version=DEFAULT_OPSET_VERSION,
                dynamo=False,
                do_constant_folding=True,
            )
            if verify:
                _verify(tmp_path)
    return sample_out


def resolve_default_output_dir(argv: list[str] | None = None) -> Path:
    """Resolve the default ONNX output directory from CLI ``--config``, env, or ``defaults.yaml``."""
    if preparse_config(argv) or os.environ.get(CONFIG_ENV_VAR) or len(available_profiles()) == 1:
        return settings_from_argv(argv).models_dir
    return models_dir_default()


def resolve_output_dir(output_dir: Path | None, argv: list[str] | None = None) -> Path:
    """Resolve an explicit ``--output-dir`` or fall back to :func:`resolve_default_output_dir`."""
    return output_dir.expanduser().resolve() if output_dir is not None else resolve_default_output_dir(argv)


def add_common_export_args(parser: argparse.ArgumentParser, *, include_device: bool = True) -> None:
    """Register shared config, output, skip, and verification flags for ONNX export scripts."""
    add_config_argument(parser)
    parser.add_argument("--output-dir", type=Path, default=None)
    if include_device:
        parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--skip-existing", action="store_true", help="Skip re-exporting existing ONNX files.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify each exported ONNX graph numerically against PyTorch using onnxruntime.",
    )
    parser.add_argument(
        "--verify-atol",
        type=float,
        default=DEFAULT_VERIFY_ATOL,
        help=f"Maximum absolute tolerance used with --verify (default: {DEFAULT_VERIFY_ATOL}).",
    )
