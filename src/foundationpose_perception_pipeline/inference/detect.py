#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Detection: text-prompted (SAM3) or CAD-guided segmentation proposals.

This module owns the detector-factory seam so the rest of the inference pipeline stays agnostic
to whether proposals come from text-prompted SAM3 or CAD-guided SAM 2.1 Tiny + DINOv2.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from foundationpose_perception_pipeline.config import DEFAULT_SAM3_RESOLUTION
from foundationpose_perception_pipeline.inference.models import (
    CAD_SEG_MODELS,
    SAM3_MODELS,
    ModelPaths,
)

SEGMENTATION_BACKENDS: tuple[str, ...] = ("auto", "sam3", "cad_sam21_tiny")
DEFAULT_CAD_GRID_SIZE: int = 24
DEFAULT_CAD_TOP_K: int = 16
DEFAULT_CAD_PRED_IOU_THRESH: float = 0.6
DEFAULT_CAD_STABILITY_THRESH: float = 0.65

_SAM3_BPE_VOCAB_FILENAME: str = "bpe_simple_vocab_16e6.txt.gz"
_OPTIONAL_CAD_STATE_KEYS: tuple[str, ...] = (
    "cad_template_bank",
    "rgb",
    "depth_m",
    "camera_matrix",
)
_UNSET: Any = object()


def _missing_sam3_files(paths: ModelPaths) -> list[str]:
    """Return human-readable descriptions of SAM3 model files missing under ``paths``."""
    missing = [
        f"{name}.onnx (or engine_cache/{name}.plan)"
        for name in SAM3_MODELS.values()
        if not paths.preferred(name).is_file()
    ]
    if not (paths.root / _SAM3_BPE_VOCAB_FILENAME).is_file():
        missing.append(_SAM3_BPE_VOCAB_FILENAME)
    return missing


def _missing_cad_seg_files(paths: ModelPaths, backend: str = "cad_sam21_tiny") -> list[str]:
    """Return human-readable descriptions of CAD-guided model files missing under ``paths``."""
    return [
        f"{name}.onnx (or engine_cache/{name}.plan)"
        for name in CAD_SEG_MODELS[backend].values()
        if not paths.preferred(name).is_file()
    ]


def resolve_segmentation_backend(
    backend: str,
    *,
    models_dir: Path | str | None = None,
) -> str:
    """Resolve ``"auto"`` to an available segmentation backend, or validate an explicit choice.

    When ``backend == "auto"``, selects ``"sam3"`` if all SAM3 ONNX/TensorRT models and the BPE
    vocabulary are staged under ``models_dir``, otherwise selects ``"cad_sam21_tiny"`` if its
    ONNX/TensorRT models are staged. Raises ``FileNotFoundError`` listing the missing files for
    both backends if neither is complete.
    """
    if backend not in SEGMENTATION_BACKENDS:
        raise ValueError(
            f"Unsupported segmentation backend: {backend!r}. Expected one of {SEGMENTATION_BACKENDS}."
        )
    if backend != "auto":
        return backend

    paths = ModelPaths.configured(models_dir)
    missing_sam3 = _missing_sam3_files(paths)
    if not missing_sam3:
        return "sam3"

    missing_cad = _missing_cad_seg_files(paths, "cad_sam21_tiny")
    if not missing_cad:
        return "cad_sam21_tiny"

    raise FileNotFoundError(
        f"No complete segmentation backend found under {paths.root}.\n"
        f"  sam3 missing: {', '.join(missing_sam3)}\n"
        f"  cad_sam21_tiny missing: {', '.join(missing_cad)}\n"
        "Export SAM3 models (tools/export_sam3_to_onnx.py) or ungated CAD-guided models "
        "(tools/export_cad_seg_to_onnx.py), or pass --segmentation-backend explicitly."
    )


def add_segmentation_arguments(parser: argparse.ArgumentParser) -> None:
    """Register shared segmentation backend and CAD-guided tuning flags on a CLI parser."""
    parser.add_argument(
        "--sam3-models-dir",
        type=Path,
        default=None,
        help="Directory containing exported SAM3 engines and vocabulary.",
    )
    parser.add_argument(
        "--segmentation-backend",
        choices=list(SEGMENTATION_BACKENDS),
        default="auto",
        help=(
            "Segmentation backend for proposal generation ('auto', 'sam3', or 'cad_sam21_tiny'). "
            "'auto' uses 'sam3' if staged, otherwise falls back to 'cad_sam21_tiny'."
        ),
    )
    parser.add_argument(
        "--cad-models-dir",
        type=Path,
        default=None,
        help="Directory containing exported CAD-guided segmentation ONNX/TensorRT models.",
    )
    parser.add_argument(
        "--cad-grid-size",
        type=int,
        default=DEFAULT_CAD_GRID_SIZE,
        help="AMG prompt grid resolution (N x N points) for CAD-guided segmentation.",
    )
    parser.add_argument(
        "--cad-top-k",
        type=int,
        default=DEFAULT_CAD_TOP_K,
        help="Maximum proposals per target kept by CAD-guided segmentation.",
    )
    parser.add_argument(
        "--cad-pred-iou-thresh",
        type=float,
        default=DEFAULT_CAD_PRED_IOU_THRESH,
        help="Minimum SAM predicted IoU threshold for AMG proposals in CAD-guided segmentation.",
    )
    parser.add_argument(
        "--cad-stability-thresh",
        type=float,
        default=DEFAULT_CAD_STABILITY_THRESH,
        help="Minimum SAM logit stability threshold for AMG proposals in CAD-guided segmentation.",
    )
    parser.add_argument(
        "--cad-min-depth-m",
        type=float,
        default=None,
        help="Optional minimum valid depth (meters) for AMG point filtering in CAD-guided segmentation.",
    )
    parser.add_argument(
        "--cad-max-depth-m",
        type=float,
        default=None,
        help="Optional maximum valid depth (meters) for AMG point filtering in CAD-guided segmentation.",
    )
    parser.add_argument(
        "--cad-template-cache-dir",
        type=Path,
        default=None,
        help="Directory for cached CAD template banks (defaults to <models_dir>/template_cache).",
    )
    parser.add_argument(
        "--no-cad-template-cache",
        action="store_true",
        help="Disable on-disk caching of rendered CAD template banks.",
    )
    parser.add_argument(
        "--trt-precision",
        choices=["fp16", "bf16", "fp32"],
        default="fp16",
        help="TensorRT precision for CAD-guided segmentation engines.",
    )


def create_segmentation_processor(
    backend: str = "auto",
    *,
    models_dir: Path | str | None = None,
    device: str = "cuda",
    confidence_threshold: float = 0.2,
    resolution: int = DEFAULT_SAM3_RESOLUTION,
    precision: str = "fp16",
    grid_size: int = DEFAULT_CAD_GRID_SIZE,
    batch_size: int = 64,
    top_k: int = DEFAULT_CAD_TOP_K,
    pred_iou_thresh: float = DEFAULT_CAD_PRED_IOU_THRESH,
    stability_thresh: float = DEFAULT_CAD_STABILITY_THRESH,
    min_depth_m: float | None = None,
    max_depth_m: float | None = None,
    template_cache_dir: Path | str | None = _UNSET,
) -> Any:
    """Instantiate a TensorRT segmentation processor for ``backend`` via lazy import.

    Args:
        backend: One of ``SEGMENTATION_BACKENDS`` (``"auto"``, ``"sam3"``, or ``"cad_sam21_tiny"``).
        models_dir: Root directory containing ONNX sources and cached TensorRT plans.
        device: CUDA device selector (``"cuda"`` or ``"cuda:<index>"``).
        confidence_threshold: Minimum proposal confidence score to keep.
        resolution: Fixed input size for SAM3 (ignored by CAD-guided backends).
        precision: TensorRT precision for CAD-guided backends (``"fp16"``, ``"bf16"``, ``"fp32"``).
        grid_size: AMG prompt grid size ``N`` (``N x N`` points) for CAD-guided backends.
        batch_size: Maximum decoder/descriptor batch size for CAD-guided backends.
        top_k: Maximum proposals per target kept by CAD-guided backends.
        pred_iou_thresh: Minimum SAM predicted IoU threshold for AMG proposals.
        stability_thresh: Minimum SAM logit stability threshold for AMG proposals.
        min_depth_m: Optional minimum valid depth in meters for AMG point filtering.
        max_depth_m: Optional maximum valid depth in meters for AMG point filtering.
        template_cache_dir: Optional directory for cached CAD template banks; pass ``None`` to
            disable disk caching or omit to use ``<models_dir>/template_cache``.

    Returns:
        A configured ``Sam3TrtProcessor`` or ``CadGuidedTrtProcessor`` instance.
    """
    resolved_backend = resolve_segmentation_backend(backend, models_dir=models_dir)
    if resolved_backend == "sam3":
        from foundationpose_perception_pipeline.inference.sam3.trt_processor import Sam3TrtProcessor

        return Sam3TrtProcessor(
            models_dir=models_dir,
            resolution=resolution,
            device=device,
            confidence_threshold=confidence_threshold,
        )

    from foundationpose_perception_pipeline.inference.cad_seg.trt_processor import (
        CadGuidedTrtProcessor,
    )

    cad_kwargs: dict[str, Any] = {
        "backend_name": resolved_backend,
        "models_dir": models_dir,
        "device": device,
        "confidence_threshold": confidence_threshold,
        "precision": precision,
        "grid_size": grid_size,
        "batch_size": batch_size,
        "top_k": top_k,
        "pred_iou_thresh": pred_iou_thresh,
        "stability_thresh": stability_thresh,
        "min_depth_m": min_depth_m,
        "max_depth_m": max_depth_m,
    }
    if template_cache_dir is not _UNSET:
        cad_kwargs["template_cache_dir"] = template_cache_dir
    return CadGuidedTrtProcessor(**cad_kwargs)


def base_text_state_from_prompt_state(prompt_state: dict[str, Any]) -> dict[str, Any]:
    """Extract the reusable prompt state needed for Pass 2 box refinements."""
    base: dict[str, Any] = {
        "original_height": prompt_state["original_height"],
        "original_width": prompt_state["original_width"],
        "backbone_out": prompt_state["backbone_out"],
    }
    for key in _OPTIONAL_CAD_STATE_KEYS:
        if key in prompt_state:
            base[key] = prompt_state[key]
    return base
