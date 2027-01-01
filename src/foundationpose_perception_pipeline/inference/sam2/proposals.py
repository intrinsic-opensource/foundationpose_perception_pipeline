#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batched box-prompted SAM 2.1 mask proposal extraction."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

import cv2
import numpy as np

from foundationpose_perception_pipeline.geometry import bbox_from_mask_or_none
from foundationpose_perception_pipeline.inference.models import SAM2_ENCODER_SIZE

DecodePointsFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


class Sam2PromptLabel(IntEnum):
    """SAM 2.1 prompt-encoder point and box corner labels."""

    BACKGROUND = 0
    FOREGROUND = 1
    BOX_TOP_LEFT = 2
    BOX_BOTTOM_RIGHT = 3


@dataclass(frozen=True)
class SceneProposals:
    """Class-agnostic mask proposals extracted once per scene."""

    boxes_xyxy: np.ndarray
    masks: np.ndarray
    iou_preds: np.ndarray
    image_height: int
    image_width: int

    @classmethod
    def empty(cls, image_height: int, image_width: int) -> SceneProposals:
        return cls(
            boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
            masks=np.zeros((0, image_height, image_width), dtype=bool),
            iou_preds=np.zeros((0,), dtype=np.float32),
            image_height=int(image_height),
            image_width=int(image_width),
        )

    def __len__(self) -> int:
        return int(self.boxes_xyxy.shape[0])


def _mask_iou_with_box_prefilter(
    mask_a: np.ndarray,
    box_a: np.ndarray,
    area_a: int,
    mask_b: np.ndarray,
    box_b: np.ndarray,
    area_b: int,
    thresh: float,
) -> float:
    ix0 = max(int(box_a[0]), int(box_b[0]))
    iy0 = max(int(box_a[1]), int(box_b[1]))
    ix1 = min(int(box_a[2]), int(box_b[2]))
    iy1 = min(int(box_a[3]), int(box_b[3]))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    max_possible = min(area_a, area_b) / float(max(area_a, area_b, 1))
    if max_possible <= thresh:
        return 0.0
    inter = int(np.count_nonzero(mask_a[iy0:iy1, ix0:ix1] & mask_b[iy0:iy1, ix0:ix1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def generate_proposals_from_boxes(
    decode_points_fn: DecodePointsFn,
    boxes_xyxy: np.ndarray,
    box_scores: np.ndarray,
    *,
    image_height: int,
    image_width: int,
    encoder_size: int = SAM2_ENCODER_SIZE,
    pred_iou_thresh: float = 0.5,
    nms_iou_thresh: float = 0.7,
    min_mask_pixels: int = 64,
    box_top_left_label: int = Sam2PromptLabel.BOX_TOP_LEFT,
    box_bottom_right_label: int = Sam2PromptLabel.BOX_BOTTOM_RIGHT,
) -> SceneProposals:
    """Decode ``N`` pixel-space ``xyxy`` boxes in a batched SAM 2.1 decoder call (channel 0)."""
    empty = SceneProposals.empty(image_height, image_width)
    boxes_arr = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    scores_arr = np.asarray(box_scores, dtype=np.float32).reshape(-1)
    if len(boxes_arr) != len(scores_arr):
        raise ValueError(f"boxes_xyxy length ({len(boxes_arr)}) does not match box_scores length ({len(scores_arr)})")
    if len(boxes_arr) == 0:
        return empty

    sx_enc = encoder_size / float(image_width)
    sy_enc = encoder_size / float(image_height)
    coords = np.empty((len(boxes_arr), 2, 2), dtype=np.float32)
    coords[:, 0, 0] = np.clip(boxes_arr[:, 0] * sx_enc, 0.0, float(encoder_size))
    coords[:, 0, 1] = np.clip(boxes_arr[:, 1] * sy_enc, 0.0, float(encoder_size))
    coords[:, 1, 0] = np.clip(boxes_arr[:, 2] * sx_enc, 0.0, float(encoder_size))
    coords[:, 1, 1] = np.clip(boxes_arr[:, 3] * sy_enc, 0.0, float(encoder_size))
    labels = np.broadcast_to(
        np.array([[box_top_left_label, box_bottom_right_label]], dtype=np.int32),
        (len(boxes_arr), 2),
    ).copy()

    logits_b, ious_b = decode_points_fn(coords, labels)
    logits_arr = np.asarray(logits_b, dtype=np.float32)
    ious_arr = np.asarray(ious_b, dtype=np.float32)
    if logits_arr.ndim == 4:
        # 4-channel SAM 2.1 exports place the dedicated single-mask box token at channel 0.
        logits_arr = logits_arr[:, 0]
        ious_arr = ious_arr[:, 0]

    lo_h, lo_w = int(logits_arr.shape[-2]), int(logits_arr.shape[-1])
    sx = image_width / float(lo_w)
    sy = image_height / float(lo_h)
    inv_sx = lo_w / float(image_width)
    inv_sy = lo_h / float(image_height)

    rank = scores_arr * np.clip(ious_arr, 0.0, 1.0)
    order = np.argsort(-rank)
    kept_lo: list[tuple[np.ndarray, np.ndarray, int]] = []
    final_rois: list[tuple[int, int, int, int, np.ndarray]] = []
    final_boxes: list[np.ndarray] = []
    final_ious: list[float] = []

    for idx in order.tolist():
        iou_val = float(ious_arr[idx])
        if not math.isfinite(iou_val) or iou_val < pred_iou_thresh:
            continue
        m_lo = logits_arr[idx] > 0.0
        b_lo = bbox_from_mask_or_none(m_lo)
        if b_lo is None:
            continue
        area_lo = int(np.count_nonzero(m_lo[int(b_lo[1]) : int(b_lo[3]), int(b_lo[0]) : int(b_lo[2])]))
        b_lo_f = b_lo.astype(np.float32)
        if any(
            _mask_iou_with_box_prefilter(m_lo, b_lo_f, area_lo, pm, pb, pa, nms_iou_thresh) > nms_iou_thresh
            for pm, pb, pa in kept_lo
        ):
            continue

        if (lo_h, lo_w) == (image_height, image_width):
            if area_lo < min_mask_pixels:
                continue
            hx0, hy0, hx1, hy1 = int(b_lo[0]), int(b_lo[1]), int(b_lo[2]), int(b_lo[3])
            roi_mask = m_lo[hy0:hy1, hx0:hx1]
            box_hi = b_lo_f
        else:
            hx0 = max(0, math.floor((float(b_lo[0]) - 2.0) * sx))
            hy0 = max(0, math.floor((float(b_lo[1]) - 2.0) * sy))
            hx1 = min(image_width, math.ceil((float(b_lo[2]) + 2.0) * sx))
            hy1 = min(image_height, math.ceil((float(b_lo[3]) + 2.0) * sy))
            if hx1 <= hx0 or hy1 <= hy0:
                continue
            m_inv = np.array(
                [
                    [inv_sx, 0.0, (hx0 + 0.5) * inv_sx - 0.5],
                    [0.0, inv_sy, (hy0 + 0.5) * inv_sy - 0.5],
                ],
                dtype=np.float32,
            )
            roi_mask = (
                cv2.warpAffine(
                    logits_arr[idx],
                    m_inv,
                    (hx1 - hx0, hy1 - hy0),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                > 0.0
            )
            if int(np.count_nonzero(roi_mask)) < min_mask_pixels:
                continue
            br = bbox_from_mask_or_none(roi_mask)
            if br is None:
                continue
            box_hi = np.array([br[0] + hx0, br[1] + hy0, br[2] + hx0, br[3] + hy0], dtype=np.float32)

        kept_lo.append((m_lo, b_lo_f, area_lo))
        final_rois.append((hy0, hy1, hx0, hx1, roi_mask))
        final_boxes.append(box_hi)
        final_ious.append(iou_val)

    if not final_rois:
        return empty

    masks_out = np.zeros((len(final_rois), image_height, image_width), dtype=bool)
    for k, (hy0, hy1, hx0, hx1, roi_mask) in enumerate(final_rois):
        masks_out[k, hy0:hy1, hx0:hx1] = roi_mask

    return SceneProposals(
        boxes_xyxy=np.asarray(final_boxes, dtype=np.float32),
        masks=masks_out,
        iou_preds=np.asarray(final_ious, dtype=np.float32),
        image_height=image_height,
        image_width=image_width,
    )
