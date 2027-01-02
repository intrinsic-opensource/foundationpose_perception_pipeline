#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone TensorRT Grounding-DINO class-agnostic box proposer (frozen ``"objects."`` prompt)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from foundationpose_perception_pipeline.config import DEFAULT_DETECTION_PRESETS, parse_cuda_device_id
from foundationpose_perception_pipeline.geometry import (
    ensure_rgb_uint8,
    imagenet_normalize_chw,
    norm_cxcywh_to_xyxy,
)
from foundationpose_perception_pipeline.inference.config import check_pos_int
from foundationpose_perception_pipeline.inference.models import (
    GROUNDING_DINO_INPUT_HW,
    GROUNDING_DINO_IO,
    GROUNDING_DINO_MODELS,
    DetectionPreset,
    GroundingDinoVariant,
    ModelPaths,
    TrtPrecision,
)
from foundationpose_perception_pipeline.inference.trt import TRTEngine, release_resources

_DEFAULT_BOX_THRESHOLD: float = float(
    DEFAULT_DETECTION_PRESETS[DetectionPreset.CAD_PROMPTED]["gdino_box_thresh"]
)


class GroundingDinoTrtProcessor:
    """Run a BERT-free Grounding-DINO TensorRT engine to produce class-agnostic ``xyxy`` boxes."""

    def __init__(
        self,
        *,
        variant: GroundingDinoVariant | str = GroundingDinoVariant.BASE,
        models_dir: Path | str | None = None,
        device: str = "cuda",
        precision: TrtPrecision | str = TrtPrecision.FP16,
        input_hw: tuple[int, int] = GROUNDING_DINO_INPUT_HW,
    ) -> None:
        self.variant = GroundingDinoVariant(variant)
        self.precision = TrtPrecision(precision)
        self.device = device
        self.device_id = parse_cuda_device_id(device)
        self.paths = ModelPaths.configured(models_dir)
        check_pos_int("input_hw[0]", input_hw[0])
        check_pos_int("input_hw[1]", input_hw[1])
        in_h, in_w = int(input_hw[0]), int(input_hw[1])
        self.input_hw = (in_h, in_w)

        source_path = self.paths.preferred(GROUNDING_DINO_MODELS[self.variant])
        self.engine = TRTEngine(
            source_path,
            device_id=self.device_id,
            models_dir=self.paths.root,
            input_shapes={GROUNDING_DINO_IO.inputs[0]: (1, 3, in_h, in_w)},
            precision=str(self.precision),
        )

    def propose_boxes(
        self,
        image: Any,
        *,
        box_threshold: float = _DEFAULT_BOX_THRESHOLD,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(boxes_xyxy [N, 4], scores [N])`` in original pixel coordinates above ``box_threshold``."""
        rgb = ensure_rgb_uint8(image)
        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
        in_h, in_w = self.input_hw

        resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        pixel_values = imagenet_normalize_chw(resized)

        outputs = self.engine.infer({GROUNDING_DINO_IO.inputs[0]: pixel_values})
        scores_raw = np.asarray(outputs[GROUNDING_DINO_IO.outputs[0]], dtype=np.float32).reshape(-1)
        boxes_raw = np.asarray(outputs[GROUNDING_DINO_IO.outputs[1]], dtype=np.float32).reshape(-1, 4)

        keep = np.isfinite(scores_raw) & (scores_raw >= float(box_threshold)) & np.all(np.isfinite(boxes_raw), axis=1)
        if not np.any(keep):
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        scores = scores_raw[keep]
        xyxy = norm_cxcywh_to_xyxy(boxes_raw[keep], orig_w, orig_h, clip=True)
        valid = np.all(np.isfinite(xyxy), axis=1) & (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
        if not np.any(valid):
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        boxes_xyxy = xyxy[valid]
        scores_out = scores[valid].astype(np.float32)
        order = np.argsort(-scores_out)
        return np.ascontiguousarray(boxes_xyxy[order]), np.ascontiguousarray(scores_out[order])

    def release(self) -> None:
        """Release the underlying TensorRT engine."""
        release_resources(getattr(self, "engine", None))
