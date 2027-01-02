#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SAM 3 detection backend registration and ``SceneDetector`` adapter."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from foundationpose_perception_pipeline.config import DEFAULT_SAM3_RESOLUTION, Settings
from foundationpose_perception_pipeline.inference.detect import (
    DetectionBackend,
    SceneDetector,
    as_scene_detector,
    register_detection_backend,
)
from foundationpose_perception_pipeline.inference.models import (
    BPE_VOCAB_FILENAME,
    SAM3_MODELS,
    ModelPaths,
    SegmentationBackend,
    non_empty_file,
)

logger = logging.getLogger(__name__)


def _missing_sam3_files(
    models_dir: Path,
    options: Mapping[str, Any],
    *,
    require_box_decoder: bool = False,
) -> list[str]:
    del options
    paths = ModelPaths.configured(models_dir)
    missing: list[str] = []
    if not non_empty_file(paths.root / BPE_VOCAB_FILENAME):
        missing.append(BPE_VOCAB_FILENAME)
    keys = ("vision", "text", "decoder", "box_decoder") if require_box_decoder else ("vision", "text", "decoder")
    for key in keys:
        name = SAM3_MODELS[key]
        if not non_empty_file(paths.preferred(name)):
            missing.append(f"{name}.onnx")
    return missing


def _create_sam3_detector(
    config: Any,
    *,
    models_dir: Path,
    device: str = "cuda",
    settings: Settings | None = None,
    require_box_decoder: bool = False,
) -> SceneDetector:
    del settings, require_box_decoder
    from foundationpose_perception_pipeline.inference.sam3.trt_processor import Sam3TrtProcessor

    opts = getattr(config, "options", None) or {}
    req_precision = opts.get("trt_precision")
    if req_precision is not None and str(req_precision) != "fp32":
        logger.warning(
            "SAM3 backend ignores trt_precision=%r (only fp32 is supported by Sam3TrtProcessor)",
            req_precision,
        )

    processor = Sam3TrtProcessor(
        models_dir=models_dir,
        resolution=int(getattr(config, "resolution", DEFAULT_SAM3_RESOLUTION)),
        device=device,
        confidence_threshold=float(config.confidence_threshold),
    )
    return as_scene_detector(processor)


def _add_sam3_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sam3-models-dir",
        type=Path,
        default=None,
        help="Directory containing exported SAM3 engines and vocabulary.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        choices=[DEFAULT_SAM3_RESOLUTION],
        default=DEFAULT_SAM3_RESOLUTION,
        help=f"Fixed SAM3 ONNX input size ({DEFAULT_SAM3_RESOLUTION}x{DEFAULT_SAM3_RESOLUTION}); retained for CLI compatibility.",
    )


def _sam3_models_dir(args: argparse.Namespace) -> Path | None:
    return getattr(args, "sam3_models_dir", None)


def _sam3_forwarded_flags(args: argparse.Namespace) -> dict[str, Any]:
    raw = getattr(args, "sam3_models_dir", None)
    return {"--sam3-models-dir": Path(raw).expanduser().resolve() if raw is not None else None}


def _sam3_provenance(config: Any, detector: Any) -> dict[str, Any]:
    del detector
    return {"resolution": int(getattr(config, "resolution", DEFAULT_SAM3_RESOLUTION))}


register_detection_backend(
    DetectionBackend(
        name=SegmentationBackend.SAM3.value,
        missing_files=_missing_sam3_files,
        create=_create_sam3_detector,
        describe="text-prompted SAM3 TensorRT detector",
        priority=20,
        add_arguments=_add_sam3_arguments,
        models_dir_from_args=_sam3_models_dir,
        forwarded_flags=_sam3_forwarded_flags,
        provenance=_sam3_provenance,
    )
)
