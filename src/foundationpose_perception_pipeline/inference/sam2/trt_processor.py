#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone TensorRT SAM 2.1 image-encoder and mask-decoder backend."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from foundationpose_perception_pipeline.config import parse_cuda_device_id
from foundationpose_perception_pipeline.geometry import (
    ensure_rgb_uint8,
    imagenet_normalize_chw,
    norm_cxcywh_to_xyxy,
)
from foundationpose_perception_pipeline.inference.config import check_pos_int
from foundationpose_perception_pipeline.inference.models import (
    SAM2_DECODER_IO,
    SAM2_ENCODER_IO,
    SAM2_ENCODER_SIZE,
    SAM2_MODELS,
    ModelPaths,
    Sam2Variant,
    TrtPrecision,
)
from foundationpose_perception_pipeline.inference.sam2.proposals import (
    Sam2PromptLabel,
    SceneProposals,
    generate_proposals_from_boxes,
)
from foundationpose_perception_pipeline.inference.trt import (
    DEFAULT_OPT_BATCH,
    TRTEngine,
    infer_batched,
    release_resources,
)

_MAX_PROMPT_POINTS: int = 2

logger = logging.getLogger(__name__)


class Sam2TrtProcessor:
    """TensorRT executor for SAM 2.1 image encoding and batched box decoding."""

    def __init__(
        self,
        *,
        variant: Sam2Variant | str = Sam2Variant.LARGE,
        models_dir: Path | str | None = None,
        device: str = "cuda",
        precision: TrtPrecision | str = TrtPrecision.FP16,
        max_batch_size: int = 64,
    ) -> None:
        self.variant = Sam2Variant(variant)
        self.precision = TrtPrecision(precision)
        check_pos_int("max_batch_size", max_batch_size)
        self.max_batch_size = int(max_batch_size)
        self.device = device
        self.device_id = parse_cuda_device_id(device)
        self.paths = ModelPaths.configured(models_dir)

        model_names = SAM2_MODELS[self.variant]
        opt_batch = min(DEFAULT_OPT_BATCH, self.max_batch_size)
        decoder_profiles = {
            "point_coords": ((1, 1, 2), (opt_batch, _MAX_PROMPT_POINTS, 2), (self.max_batch_size, _MAX_PROMPT_POINTS, 2)),
            "point_labels": ((1, 1), (opt_batch, _MAX_PROMPT_POINTS), (self.max_batch_size, _MAX_PROMPT_POINTS)),
        }

        loaded: list[TRTEngine] = []
        try:
            self.encoder_engine = TRTEngine(
                self.paths.preferred(model_names["encoder"]),
                device_id=self.device_id,
                models_dir=self.paths.root,
                input_shapes={SAM2_ENCODER_IO.inputs[0]: (1, 3, SAM2_ENCODER_SIZE, SAM2_ENCODER_SIZE)},
                precision=str(self.precision),
            )
            loaded.append(self.encoder_engine)
            self.decoder_engine = TRTEngine(
                self.paths.preferred(model_names["decoder"]),
                device_id=self.device_id,
                models_dir=self.paths.root,
                profiles=decoder_profiles,
                precision=str(self.precision),
            )
            loaded.append(self.decoder_engine)
        except Exception:
            try:
                release_resources(*loaded)
            except Exception as rel_exc:  # noqa: BLE001 -- preserve root constructor error
                logger.warning("Failed to release SAM 2.1 engine during rollback: %s", rel_exc)
            raise

    def encode_image(self, image: Image.Image | np.ndarray) -> tuple[dict[str, Any], np.ndarray, int, int]:
        """Encode one RGB image into cached ``DeviceTensor`` features."""
        rgb = ensure_rgb_uint8(image)
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        # Match upstream SAM2Transforms antialiased bilinear downscaling (and Sam3TrtProcessor).
        resized = Image.fromarray(rgb).resize(
            (SAM2_ENCODER_SIZE, SAM2_ENCODER_SIZE), Image.Resampling.BILINEAR
        )
        tensor = imagenet_normalize_chw(np.asarray(resized))
        backbone_out = self.encoder_engine.infer({SAM2_ENCODER_IO.inputs[0]: tensor}, device_outputs=True)
        return backbone_out, rgb, height, width

    def decode_points(
        self,
        backbone_out: dict[str, Any],
        point_coords: np.ndarray,
        point_labels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode one batch of point or box prompts against cached encoder ``DeviceTensor``s."""
        coords = np.ascontiguousarray(point_coords, dtype=np.float32)
        labels = np.ascontiguousarray(point_labels, dtype=np.int32)
        if int(coords.shape[0]) == 0:
            return np.zeros((0, 0, 0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.float32)

        base_feed = {
            name: backbone_out[name]
            for name in self.decoder_engine.input_names
            if name in backbone_out
        }
        out = infer_batched(
            self.decoder_engine,
            {"point_coords": coords, "point_labels": labels},
            max_batch_size=self.max_batch_size,
            static_inputs=base_feed,
            output_names=SAM2_DECODER_IO.outputs,
        )
        return (
            np.asarray(out[SAM2_DECODER_IO.outputs[0]], dtype=np.float32),
            np.asarray(out[SAM2_DECODER_IO.outputs[1]], dtype=np.float32),
        )

    def generate_proposals_from_boxes(
        self,
        backbone_out: dict[str, Any],
        boxes_xyxy: np.ndarray,
        box_scores: np.ndarray,
        *,
        image_height: int,
        image_width: int,
        pred_iou_thresh: float = 0.5,
        nms_iou_thresh: float = 0.7,
        min_mask_pixels: int = 64,
    ) -> SceneProposals:
        """Decode pixel-space ``xyxy`` boxes in a batched TRT call using channel 0."""
        return generate_proposals_from_boxes(
            lambda coords, labels: self.decode_points(backbone_out, coords, labels),
            boxes_xyxy,
            box_scores,
            image_height=image_height,
            image_width=image_width,
            encoder_size=SAM2_ENCODER_SIZE,
            pred_iou_thresh=pred_iou_thresh,
            nms_iou_thresh=nms_iou_thresh,
            min_mask_pixels=min_mask_pixels,
            box_top_left_label=int(Sam2PromptLabel.BOX_TOP_LEFT),
            box_bottom_right_label=int(Sam2PromptLabel.BOX_BOTTOM_RIGHT),
        )

    def decode_box(
        self,
        backbone_out: dict[str, Any],
        box_norm_cxcywh: list[float] | np.ndarray,
        *,
        image_height: int,
        image_width: int,
        label: bool = True,
    ) -> tuple[list[np.ndarray], list[float]]:
        """Decode one normalized ``[cx, cy, w, h]`` positive box prompt into candidate masks and IoUs."""
        if not label:
            raise ValueError("SAM 2.1 box prompting only supports positive boxes (label=True)")
        box_arr = np.asarray(box_norm_cxcywh, dtype=np.float64).reshape(-1)
        if box_arr.size != 4 or not np.all(np.isfinite(box_arr)):
            raise ValueError(f"Expected 4 finite box values [cx, cy, w, h], got {box_norm_cxcywh!r}")
        _, _, bw, bh = (float(box_arr[0]), float(box_arr[1]), float(box_arr[2]), float(box_arr[3]))
        if bw <= 0.0 or bh <= 0.0:
            raise ValueError(f"Box width and height must be positive, got bw={bw}, bh={bh}")

        nx0, ny0, nx1, ny1 = (float(v) for v in norm_cxcywh_to_xyxy(box_arr, clip=True))
        if nx1 <= nx0 or ny1 <= ny0:
            return [], []

        coords = np.array(
            [[[nx0 * SAM2_ENCODER_SIZE, ny0 * SAM2_ENCODER_SIZE], [nx1 * SAM2_ENCODER_SIZE, ny1 * SAM2_ENCODER_SIZE]]],
            dtype=np.float32,
        )
        labels = np.array([[int(Sam2PromptLabel.BOX_TOP_LEFT), int(Sam2PromptLabel.BOX_BOTTOM_RIGHT)]], dtype=np.int32)
        mask_logits, iou_preds = self.decode_points(backbone_out, coords, labels)
        logits_one = np.asarray(mask_logits[0], dtype=np.float32)
        ious_one = np.asarray(iou_preds[0], dtype=np.float32)

        num_channels = int(logits_one.shape[0])
        # Prefer SAM 2.1's dedicated single-mask box token (channel 0), followed by multimasks.
        start_ch = 1 if num_channels == 4 else 0
        order = sorted(
            (i for i in range(start_ch, num_channels) if math.isfinite(float(ious_one[i]))),
            key=lambda i: float(ious_one[i]),
            reverse=True,
        )
        if num_channels == 4 and math.isfinite(float(ious_one[0])):
            order.insert(0, 0)

        masks: list[np.ndarray] = []
        ious: list[float] = []
        for ch_idx in order:
            upsampled = cv2.resize(logits_one[ch_idx], (image_width, image_height), interpolation=cv2.INTER_LINEAR)
            cand_mask = upsampled > 0.0
            if np.any(cand_mask):
                masks.append(cand_mask)
                ious.append(float(np.clip(ious_one[ch_idx], 0.0, 1.0)))
        return masks, ious

    def release(self) -> None:
        """Release encoder and decoder TensorRT engines, draining both even if one fails."""
        release_resources(getattr(self, "encoder_engine", None), getattr(self, "decoder_engine", None))
