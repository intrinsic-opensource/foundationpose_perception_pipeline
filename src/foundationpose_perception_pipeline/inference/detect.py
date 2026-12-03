#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Detection: text-prompted (SAM3) or CAD-guided segmentation proposals.

This module owns the detector-factory seam so the rest of the inference pipeline stays agnostic
to whether proposals come from text-prompted SAM3 or CAD-guided SAM 2.1 Tiny + DINOv2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from foundationpose_perception_pipeline.config import DEFAULT_SAM3_RESOLUTION

SEGMENTATION_BACKENDS: tuple[str, ...] = ("sam3", "cad_sam21_tiny")


def create_segmentation_processor(
    backend: str = "sam3",
    *,
    models_dir: Path | str | None = None,
    device: str = "cuda",
    confidence_threshold: float = 0.2,
    resolution: int = DEFAULT_SAM3_RESOLUTION,
    precision: str = "fp16",
    grid_size: int = 16,
    batch_size: int = 64,
    top_k: int = 5,
    min_depth_m: float | None = None,
    max_depth_m: float | None = None,
) -> Any:
    """Instantiate a TensorRT segmentation processor for ``backend`` via lazy import.

    Args:
        backend: One of ``SEGMENTATION_BACKENDS`` (``"sam3"`` or ``"cad_sam21_tiny"``).
        models_dir: Root directory containing ONNX sources and cached TensorRT plans.
        device: CUDA device selector (``"cuda"`` or ``"cuda:<index>"``).
        confidence_threshold: Minimum proposal confidence score to keep.
        resolution: Fixed input size for SAM3 (ignored by CAD-guided backends).
        precision: TensorRT precision for CAD-guided backends (``"fp16"``, ``"bf16"``, ``"fp32"``).
        grid_size: AMG prompt grid size ``N`` (``N x N`` points) for CAD-guided backends.
        batch_size: Maximum decoder/descriptor batch size for CAD-guided backends.
        top_k: Maximum proposals per target kept by CAD-guided backends.
        min_depth_m: Optional minimum valid depth in meters for AMG point filtering.
        max_depth_m: Optional maximum valid depth in meters for AMG point filtering.

    Returns:
        A configured ``Sam3TrtProcessor`` or ``CadGuidedTrtProcessor`` instance.
    """
    if backend not in SEGMENTATION_BACKENDS:
        raise ValueError(
            f"Unsupported segmentation backend: {backend!r}. Expected one of {SEGMENTATION_BACKENDS}."
        )
    if backend == "sam3":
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

    return CadGuidedTrtProcessor(
        backend_name=backend,
        models_dir=models_dir,
        device=device,
        confidence_threshold=confidence_threshold,
        precision=precision,
        grid_size=grid_size,
        batch_size=batch_size,
        top_k=top_k,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
    )


def base_text_state_from_prompt_state(prompt_state: dict[str, Any]) -> dict[str, Any]:
    """Extract the reusable prompt state needed for Pass 2 box refinements."""
    return {
        "original_height": prompt_state["original_height"],
        "original_width": prompt_state["original_width"],
        "backbone_out": prompt_state["backbone_out"],
    }
