#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Depth-filtered Automatic Mask Generation (AMG) over a SAM-style point decoder.

Samples a regular point grid over the scene image, optionally drops points whose valid depth
lies outside ``[min_depth_m, max_depth_m]`` (while preserving depth-hole seeds), queries a batched
point-prompt mask decoder, computes SAM stability scores, filters low-quality or tiny masks, and
deduplicates overlapping proposals via exact score-ordered mask NMS.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_STABILITY_OFFSET: float = 1.0
DEFAULT_CONSENSUS_MIN_HITS: int = 6
DEFAULT_CONSENSUS_MIN_AREA_FRAC: float = 0.02
DEFAULT_CONSENSUS_MAX_AREA_FRAC: float = 0.75
DEFAULT_CONSENSUS_MIN_IOU: float = 0.02
DEFAULT_CONSENSUS_MIN_STABILITY: float = 0.01
DEFAULT_CONSENSUS_CLUSTER_IOU_THRESH: float = 0.70
DEFAULT_CONSENSUS_IOU_FLOOR: float = 0.52
DEFAULT_CONSENSUS_MAX_MASKS: int = 8
_CONSENSUS_IOU_CEIL: float = 0.80
_CONSENSUS_HIT_RAMP: float = 18.0
_CONSENSUS_MAX_POOL_SIZE: int = 1024


@dataclass(frozen=True)
class SceneProposals:
    """Class-agnostic scene mask proposals produced by AMG.

    Attributes:
        masks: Binary masks at original image resolution, shape ``(M, H, W)``, bool.
        boxes_xyxy: Tight pixel bounding boxes ``[x0, y0, x1, y1]``, shape ``(M, 4)``, float32.
        iou_scores: Decoder predicted IoU scores, shape ``(M,)``, float32.
        stability_scores: SAM logit stability scores in ``[0, 1]``, shape ``(M,)``, float32.
    """

    masks: np.ndarray
    boxes_xyxy: np.ndarray
    iou_scores: np.ndarray
    stability_scores: np.ndarray


def sample_depth_filtered_grid(
    height: int,
    width: int,
    *,
    grid_size: int = 24,
    depth_m: np.ndarray | None = None,
    min_depth_m: float | None = None,
    max_depth_m: float | None = None,
) -> np.ndarray:
    """Sample a uniform ``grid_size x grid_size`` point grid, optionally filtered by depth bounds.

    Points are placed at the centers of ``grid_size x grid_size`` uniform cells in original image
    pixel coordinates ``(x, y)``. When ``depth_m`` is provided, points whose sampled depth is
    finite and positive (``> 0``) and outside ``[min_depth_m, max_depth_m]`` are dropped; points
    on missing-depth holes (``<= 0`` or non-finite/``NaN``) are kept so reflective or dark stereo
    holes still receive AMG seeds. If filtering removes every point, the unfiltered full grid is
    returned as a fallback.

    Args:
        height: Original RGB image height in pixels.
        width: Original RGB image width in pixels.
        grid_size: Number of grid points along each image axis.
        depth_m: Optional depth map in meters of shape ``(Hd, Wd)`` (may differ from RGB shape).
        min_depth_m: Optional minimum valid depth in meters (inclusive).
        max_depth_m: Optional maximum valid depth in meters (inclusive).

    Returns:
        Array of shape ``(K, 2)``, float32, with ``(x, y)`` coordinates in original image space.

    Raises:
        ValueError: If ``height``, ``width``, or ``grid_size`` is not positive.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, got {grid_size}")

    xs = (np.arange(grid_size, dtype=np.float32) + 0.5) * (float(width) / float(grid_size))
    ys = (np.arange(grid_size, dtype=np.float32) + 0.5) * (float(height) / float(grid_size))
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32, copy=False)

    if depth_m is None:
        return points

    depth_arr = np.asarray(depth_m)
    if depth_arr.ndim != 2 or depth_arr.shape[0] == 0 or depth_arr.shape[1] == 0:
        return points

    dh, dw = depth_arr.shape
    dx = np.clip(np.floor(points[:, 0] * (float(dw) / float(width))).astype(np.int64), 0, dw - 1)
    dy = np.clip(np.floor(points[:, 1] * (float(dh) / float(height))).astype(np.int64), 0, dh - 1)
    sampled_depth = depth_arr[dy, dx]

    has_valid_depth = np.isfinite(sampled_depth) & (sampled_depth > 0.0)
    out_of_range = np.zeros(points.shape[0], dtype=bool)
    if min_depth_m is not None:
        out_of_range |= has_valid_depth & (sampled_depth < float(min_depth_m))
    if max_depth_m is not None:
        out_of_range |= has_valid_depth & (sampled_depth > float(max_depth_m))

    filtered = points[~out_of_range]
    if filtered.shape[0] == 0:
        return points
    return np.ascontiguousarray(filtered, dtype=np.float32)


def _compute_stability_scores(
    mask_logits: np.ndarray,
    *,
    mask_threshold: float = 0.0,
    offset: float = DEFAULT_STABILITY_OFFSET,
) -> np.ndarray:
    """Compute SAM stability score ``IoU(logits > thr + offset, logits > thr - offset)``."""
    lead_shape = mask_logits.shape[:-2]
    flat = mask_logits.reshape(-1, mask_logits.shape[-2] * mask_logits.shape[-1])
    inter = np.count_nonzero(flat > (mask_threshold + offset), axis=1)
    union = np.count_nonzero(flat > (mask_threshold - offset), axis=1)
    scores = np.zeros(flat.shape[0], dtype=np.float32)
    nonzero = union > 0
    scores[nonzero] = (inter[nonzero] / union[nonzero]).astype(np.float32)
    return scores.reshape(lead_shape)


def _bbox_from_binary_mask(mask: np.ndarray) -> np.ndarray | None:
    """Compute tight ``[x0, y0, x1, y1]`` float32 bounding box for a binary mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return np.array([cols[0], rows[0], cols[-1] + 1, rows[-1] + 1], dtype=np.float32)


def _mask_nms(
    masks: list[np.ndarray],
    boxes: np.ndarray,
    areas: np.ndarray,
    iou_scores: np.ndarray,
    stability_scores: np.ndarray,
    nms_iou_thresh: float,
) -> list[int]:
    """Apply exact score-ordered binary mask NMS using vectorized box/area fast rejection."""
    num_masks = len(masks)
    if num_masks <= 1:
        return list(range(num_masks))

    # Order by predicted IoU descending, breaking ties by stability score descending.
    order = np.lexsort((-stability_scores, -iou_scores))
    suppressed = np.zeros(num_masks, dtype=bool)
    areas_f = areas.astype(np.float32, copy=False)
    x0s, y0s, x1s, y1s = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    keep: list[int] = []

    for pos in range(num_masks):
        i = int(order[pos])
        if suppressed[i]:
            continue
        keep.append(i)
        if nms_iou_thresh >= 1.0 or pos + 1 >= num_masks:
            continue

        rem = order[pos + 1 :]
        rem = rem[~suppressed[rem]]
        if rem.size == 0:
            continue

        area_i = float(areas_f[i])
        rem_areas = areas_f[rem]
        # O(1) vectorized area-ratio bound: IoU <= min(A_i, A_j) / max(A_i, A_j).
        area_bound = np.minimum(area_i, rem_areas) / np.maximum(np.maximum(area_i, rem_areas), 1.0)
        ix0 = np.maximum(x0s[i], x0s[rem])
        iy0 = np.maximum(y0s[i], y0s[rem])
        ix1 = np.minimum(x1s[i], x1s[rem])
        iy1 = np.minimum(y1s[i], y1s[rem])
        overlaps = (area_bound > nms_iou_thresh) & (ix1 > ix0) & (iy1 > iy0)
        if not np.any(overlaps):
            continue

        mask_i = masks[i]
        cand_js = rem[overlaps]
        cand_ix0 = ix0[overlaps].astype(np.int64)
        cand_iy0 = iy0[overlaps].astype(np.int64)
        cand_ix1 = ix1[overlaps].astype(np.int64)
        cand_iy1 = iy1[overlaps].astype(np.int64)
        for idx_pos, j in enumerate(cand_js.tolist()):
            bx0 = int(cand_ix0[idx_pos])
            by0 = int(cand_iy0[idx_pos])
            bx1 = int(cand_ix1[idx_pos])
            by1 = int(cand_iy1[idx_pos])
            inter = int(np.count_nonzero(mask_i[by0:by1, bx0:bx1] & masks[j][by0:by1, bx0:bx1]))
            union = area_i + float(areas_f[j]) - float(inter)
            if union > 0.0 and (float(inter) / union) > nms_iou_thresh:
                suppressed[j] = True

    return keep


def _mask_iou_pair(
    mask_a: np.ndarray,
    box_a: np.ndarray,
    area_a: int,
    mask_b: np.ndarray,
    box_b: np.ndarray,
    area_b: int,
    min_iou_bound: float,
) -> float:
    """Compute exact binary mask IoU with O(1) area-ratio and bbox fast rejection."""
    if area_a <= 0 or area_b <= 0:
        return 0.0
    max_area = max(area_a, area_b)
    min_area = min(area_a, area_b)
    if (float(min_area) / float(max_area)) < min_iou_bound:
        return 0.0

    ix0 = max(int(box_a[0]), int(box_b[0]))
    iy0 = max(int(box_a[1]), int(box_b[1]))
    ix1 = min(int(box_a[2]), int(box_b[2]))
    iy1 = min(int(box_a[3]), int(box_b[3]))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0

    bbox_inter = (ix1 - ix0) * (iy1 - iy0)
    union_lb = area_a + area_b - bbox_inter
    if union_lb > 0 and (float(bbox_inter) / float(union_lb)) < min_iou_bound:
        return 0.0

    inter = int(np.count_nonzero(mask_a[iy0:iy1, ix0:ix1] & mask_b[iy0:iy1, ix0:ix1]))
    if inter == 0:
        return 0.0
    union = area_a + area_b - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _rescue_consensus_masks(
    cons_logits: list[np.ndarray],
    cons_masks: list[np.ndarray],
    cons_boxes: list[np.ndarray],
    cons_areas: list[int],
    cons_ious: list[float],
    cons_stabs: list[float],
    cons_point_ids: list[int],
    *,
    existing_masks: list[np.ndarray],
    existing_boxes: list[np.ndarray],
    existing_areas: list[int],
    consensus_min_hits: int,
    consensus_min_area_frac: float,
    consensus_max_area_frac: float,
    consensus_cluster_iou_thresh: float,
    consensus_iou_floor: float,
    consensus_max_masks: int,
    nms_iou_thresh: float,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[int],
    list[float],
    list[float],
]:
    """Cluster rejected large masks by spatial agreement and rescue multi-hit consensus masks."""
    if len(cons_masks) < consensus_min_hits or consensus_max_masks <= 0:
        return [], [], [], [], [], []

    ious_np = np.asarray(cons_ious, dtype=np.float32)
    stabs_np = np.asarray(cons_stabs, dtype=np.float32)
    order = np.lexsort((-stabs_np, -ious_np))
    if order.size > _CONSENSUS_MAX_POOL_SIZE:
        order = order[:_CONSENSUS_MAX_POOL_SIZE]

    clusters: list[dict[str, object]] = []
    for idx in order.tolist():
        mask_i = cons_masks[idx]
        box_i = cons_boxes[idx]
        area_i = cons_areas[idx]
        pid_i = cons_point_ids[idx]
        iou_i = cons_ious[idx]
        stab_i = cons_stabs[idx]

        best_cl: dict[str, object] | None = None
        best_iou = 0.0
        for cl in clusters:
            rep_idx = int(cl["rep_idx"])  # type: ignore[arg-type]
            pair_iou = _mask_iou_pair(
                mask_i,
                box_i,
                area_i,
                cons_masks[rep_idx],
                cons_boxes[rep_idx],
                cons_areas[rep_idx],
                consensus_cluster_iou_thresh,
            )
            if pair_iou >= consensus_cluster_iou_thresh and pair_iou > best_iou:
                best_iou = pair_iou
                best_cl = cl

        if best_cl is not None:
            best_by_pt: dict[int, int] = best_cl["best_by_point"]  # type: ignore[assignment]
            if pid_i not in best_by_pt:
                best_by_pt[pid_i] = idx
            if iou_i > float(best_cl["max_iou"]):  # type: ignore[arg-type]
                best_cl["max_iou"] = iou_i
            if stab_i > float(best_cl["max_stab"]):  # type: ignore[arg-type]
                best_cl["max_stab"] = stab_i
        else:
            clusters.append(
                {
                    "rep_idx": idx,
                    "best_by_point": {pid_i: idx},
                    "max_iou": iou_i,
                    "max_stab": stab_i,
                }
            )

    qualifying = [
        cl
        for cl in clusters
        if len(cl["best_by_point"]) >= consensus_min_hits  # type: ignore[arg-type]
    ]
    if not qualifying:
        return [], [], [], [], [], []

    qualifying.sort(
        key=lambda cl: (
            len(cl["best_by_point"]),  # type: ignore[arg-type]
            float(cl["max_iou"]),  # type: ignore[arg-type]
            float(cl["max_stab"]),  # type: ignore[arg-type]
        ),
        reverse=True,
    )

    accepted_masks = list(existing_masks)
    accepted_boxes = list(existing_boxes)
    accepted_areas = list(existing_areas)

    rescued_logits: list[np.ndarray] = []
    rescued_masks: list[np.ndarray] = []
    rescued_boxes: list[np.ndarray] = []
    rescued_areas: list[int] = []
    rescued_ious: list[float] = []
    rescued_stabs: list[float] = []

    for cl in qualifying:
        if len(rescued_masks) >= consensus_max_masks:
            break
        member_indices = list(cl["best_by_point"].values())  # type: ignore[attr-defined]
        first_logits = cons_logits[member_indices[0]]
        hm, wm = first_logits.shape
        total_low_px = hm * wm
        min_area_low = max(1, math.ceil(consensus_min_area_frac * total_low_px))
        max_area_low = math.floor(consensus_max_area_frac * total_low_px)

        fused_logits = np.zeros((hm, wm), dtype=np.float32)
        for m_idx in member_indices:
            fused_logits += cons_logits[m_idx]
        fused_logits /= float(len(member_indices))

        fused_mask = fused_logits > 0.0
        fused_area = int(np.count_nonzero(fused_mask))
        if fused_area < min_area_low or fused_area > max_area_low:
            continue
        fused_box = _bbox_from_binary_mask(fused_mask)
        if fused_box is None:
            continue

        already_covered = False
        for ex_mask, ex_box, ex_area in zip(
            accepted_masks, accepted_boxes, accepted_areas, strict=True
        ):
            if (
                _mask_iou_pair(
                    fused_mask,
                    fused_box,
                    fused_area,
                    ex_mask,
                    ex_box,
                    ex_area,
                    nms_iou_thresh,
                )
                > nms_iou_thresh
            ):
                already_covered = True
                break
        if already_covered:
            continue

        fused_stab = float(_compute_stability_scores(fused_logits))
        # Scale rescued iou_prior smoothly with distinct agreeing prompt count from
        # consensus_iou_floor (at consensus_min_hits) up to _CONSENSUS_IOU_CEIL
        # (at consensus_min_hits + _CONSENSUS_HIT_RAMP) so strongly agreed objects are not
        # penalized relative to standard masks while low-hit background clusters stay low.
        num_hits = len(member_indices)
        consensus_iou_ceil = max(consensus_iou_floor, _CONSENSUS_IOU_CEIL)
        hit_frac = min(1.0, max(0.0, float(num_hits - consensus_min_hits)) / _CONSENSUS_HIT_RAMP)
        effective_floor = consensus_iou_floor + (consensus_iou_ceil - consensus_iou_floor) * hit_frac
        rescued_iou = float(
            np.clip(max(float(cl["max_iou"]), effective_floor), 0.0, 1.0)  # type: ignore[arg-type]
        )
        rescued_stab = float(
            np.clip(max(float(cl["max_stab"]), fused_stab), 0.0, 1.0)  # type: ignore[arg-type]
        )

        rescued_logits.append(fused_logits)
        rescued_masks.append(fused_mask)
        rescued_boxes.append(fused_box)
        rescued_areas.append(fused_area)
        rescued_ious.append(rescued_iou)
        rescued_stabs.append(rescued_stab)
        accepted_masks.append(fused_mask)
        accepted_boxes.append(fused_box)
        accepted_areas.append(fused_area)

    return (
        rescued_logits,
        rescued_masks,
        rescued_boxes,
        rescued_areas,
        rescued_ious,
        rescued_stabs,
    )


def generate_scene_proposals(
    decode_points_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    image_height: int,
    image_width: int,
    encoder_size: int = 1024,
    grid_size: int = 24,
    batch_size: int = 64,
    depth_m: np.ndarray | None = None,
    min_depth_m: float | None = None,
    max_depth_m: float | None = None,
    pred_iou_thresh: float = 0.6,
    stability_thresh: float = 0.65,
    nms_iou_thresh: float = 0.7,
    min_mask_pixels: int = 64,
    consensus_min_hits: int = DEFAULT_CONSENSUS_MIN_HITS,
    consensus_min_area_frac: float = DEFAULT_CONSENSUS_MIN_AREA_FRAC,
    consensus_max_area_frac: float = DEFAULT_CONSENSUS_MAX_AREA_FRAC,
    consensus_min_iou: float = DEFAULT_CONSENSUS_MIN_IOU,
    consensus_iou_floor: float = DEFAULT_CONSENSUS_IOU_FLOOR,
    consensus_max_masks: int = DEFAULT_CONSENSUS_MAX_MASKS,
) -> SceneProposals:
    """Run depth-filtered point-grid AMG and return deduplicated scene mask proposals.

    Scales grid points from ``(image_width, image_height)`` to ``encoder_size x encoder_size``,
    invokes ``decode_points_fn`` in chunks of ``batch_size``, retains all multimasks meeting
    ``pred_iou_thresh`` and ``stability_thresh``, optionally rescues low-contrast whole-object
    masks supported by at least ``consensus_min_hits`` agreeing grid points via logit averaging,
    applies score-ordered exact mask NMS at the native decoder mask resolution ``(Hm, Wm)``, and
    only upsamples the post-NMS surviving logits bilinearly to ``(image_height, image_width)``
    while enforcing ``min_mask_pixels`` on the final full-resolution masks.

    Args:
        decode_points_fn: Callable accepting ``(point_coords [B, 1, 2] float32,
            point_labels [B, 1] int32)`` and returning
            ``(mask_logits [B, C, Hm, Wm] float32, iou_preds [B, C] float32)``.
        image_height: Target original RGB image height in pixels.
        image_width: Target original RGB image width in pixels.
        encoder_size: Square input resolution expected by the SAM image encoder / point prompts.
        grid_size: Number of grid points per axis.
        batch_size: Maximum number of point prompts per ``decode_points_fn`` invocation.
        depth_m: Optional depth map in meters used to drop invalid/out-of-range grid points.
        min_depth_m: Optional minimum valid depth in meters.
        max_depth_m: Optional maximum valid depth in meters.
        pred_iou_thresh: Minimum predicted IoU score to keep a mask.
        stability_thresh: Minimum SAM stability score to keep a mask.
        nms_iou_thresh: Mask IoU threshold above which lower-scoring duplicates are suppressed.
        min_mask_pixels: Minimum foreground pixel count at original image resolution.
        consensus_min_hits: Minimum distinct grid points agreeing on a rejected large mask to
            rescue it via logit fusion (pass ``0`` to disable consensus rescue).
        consensus_min_area_frac: Minimum native mask area fraction for consensus candidates.
        consensus_max_area_frac: Maximum native mask area fraction for consensus candidates.
        consensus_min_iou: Minimum predicted IoU for rejected masks to enter consensus clustering.
        consensus_iou_floor: Floor applied to rescued consensus masks' ``iou_scores`` prior.
        consensus_max_masks: Maximum number of consensus masks rescued per scene.

    Returns:
        ``SceneProposals`` ordered by descending predicted IoU.

    Raises:
        ValueError: If ``batch_size`` or ``encoder_size`` is not positive, or if
            ``consensus_min_hits`` / ``consensus_max_masks`` is negative.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if encoder_size <= 0:
        raise ValueError(f"encoder_size must be positive, got {encoder_size}")
    if consensus_min_hits < 0:
        raise ValueError(f"consensus_min_hits must be >= 0, got {consensus_min_hits}")
    if consensus_max_masks < 0:
        raise ValueError(f"consensus_max_masks must be >= 0, got {consensus_max_masks}")

    empty_proposals = SceneProposals(
        masks=np.zeros((0, image_height, image_width), dtype=bool),
        boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
        iou_scores=np.zeros((0,), dtype=np.float32),
        stability_scores=np.zeros((0,), dtype=np.float32),
    )

    points = sample_depth_filtered_grid(
        image_height,
        image_width,
        grid_size=grid_size,
        depth_m=depth_m,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
    )

    sx = float(encoder_size) / float(image_width)
    sy = float(encoder_size) / float(image_height)
    scaled_points = np.empty_like(points, dtype=np.float32)
    scaled_points[:, 0] = points[:, 0] * sx
    scaled_points[:, 1] = points[:, 1] * sy

    cand_logits_low: list[np.ndarray] = []
    cand_masks_low: list[np.ndarray] = []
    cand_boxes_low: list[np.ndarray] = []
    cand_areas_low: list[int] = []
    cand_ious: list[float] = []
    cand_stabilities: list[float] = []

    consensus_enabled = consensus_min_hits > 0 and consensus_max_masks > 0
    cons_logits_low: list[np.ndarray] = []
    cons_masks_low: list[np.ndarray] = []
    cons_boxes_low: list[np.ndarray] = []
    cons_areas_low: list[int] = []
    cons_ious: list[float] = []
    cons_stabilities: list[float] = []
    cons_point_ids: list[int] = []

    num_points = scaled_points.shape[0]
    for start in range(0, num_points, batch_size):
        chunk = scaled_points[start : start + batch_size]
        cur_batch = chunk.shape[0]
        point_coords = np.ascontiguousarray(chunk[:, None, :], dtype=np.float32)
        point_labels = np.ones((cur_batch, 1), dtype=np.int32)

        mask_logits_raw, iou_preds_raw = decode_points_fn(point_coords, point_labels)
        mask_logits = np.asarray(mask_logits_raw, dtype=np.float32)
        iou_preds = np.asarray(iou_preds_raw, dtype=np.float32)
        if mask_logits.ndim == 3:
            mask_logits = mask_logits[:, None, :, :]
        if iou_preds.ndim == 1:
            iou_preds = iou_preds[:, None]

        num_channels = int(mask_logits.shape[1])
        logits_flat = mask_logits.reshape(-1, mask_logits.shape[-2], mask_logits.shape[-1])
        ious_flat = iou_preds.reshape(-1)

        pass_std_mask = np.zeros(logits_flat.shape[0], dtype=bool)
        iou_idx = np.flatnonzero(ious_flat >= pred_iou_thresh)
        if iou_idx.size > 0:
            # Avoid copying the full logit batch when most channels pass the IoU threshold.
            if iou_idx.size * 2 < logits_flat.shape[0]:
                sel_logits = logits_flat[iou_idx]
                sel_ious = ious_flat[iou_idx]
                sel_stab = _compute_stability_scores(sel_logits)
                keep_local = np.flatnonzero(sel_stab >= stability_thresh)
                for k in keep_local.tolist():
                    pass_std_mask[int(iou_idx[k])] = True
                    logits_hw = sel_logits[k]
                    mask_low = logits_hw > 0.0
                    area_low = int(np.count_nonzero(mask_low))
                    if area_low == 0:
                        continue
                    box_low = _bbox_from_binary_mask(mask_low)
                    if box_low is None:
                        continue
                    cand_logits_low.append(logits_hw.copy())
                    cand_masks_low.append(mask_low)
                    cand_boxes_low.append(box_low)
                    cand_areas_low.append(area_low)
                    cand_ious.append(float(sel_ious[k]))
                    cand_stabilities.append(float(sel_stab[k]))
            else:
                sel_stab = _compute_stability_scores(logits_flat)
                keep_flat = iou_idx[sel_stab[iou_idx] >= stability_thresh]
                for flat_k in keep_flat.tolist():
                    pass_std_mask[flat_k] = True
                    logits_hw = logits_flat[flat_k]
                    mask_low = logits_hw > 0.0
                    area_low = int(np.count_nonzero(mask_low))
                    if area_low == 0:
                        continue
                    box_low = _bbox_from_binary_mask(mask_low)
                    if box_low is None:
                        continue
                    cand_logits_low.append(logits_hw.copy())
                    cand_masks_low.append(mask_low)
                    cand_boxes_low.append(box_low)
                    cand_areas_low.append(area_low)
                    cand_ious.append(float(ious_flat[flat_k]))
                    cand_stabilities.append(float(sel_stab[flat_k]))

        if consensus_enabled:
            elig_idx = np.flatnonzero((~pass_std_mask) & (ious_flat >= consensus_min_iou))
            if elig_idx.size > 0:
                hm, wm = logits_flat.shape[-2], logits_flat.shape[-1]
                total_low_px = hm * wm
                min_area_low = max(1, math.ceil(consensus_min_area_frac * total_low_px))
                max_area_low = math.floor(consensus_max_area_frac * total_low_px)
                elig_logits = logits_flat[elig_idx]
                elig_masks = elig_logits > 0.0
                elig_areas = np.count_nonzero(elig_masks, axis=(1, 2))
                area_ok = np.flatnonzero((elig_areas >= min_area_low) & (elig_areas <= max_area_low))
                if area_ok.size > 0:
                    large_logits = elig_logits[area_ok]
                    large_stabs = _compute_stability_scores(large_logits)
                    stab_ok = np.flatnonzero(large_stabs >= DEFAULT_CONSENSUS_MIN_STABILITY)
                    for s_pos in stab_ok.tolist():
                        a_pos = int(area_ok[s_pos])
                        flat_k = int(elig_idx[a_pos])
                        mask_low = elig_masks[a_pos]
                        box_low = _bbox_from_binary_mask(mask_low)
                        if box_low is None:
                            continue
                        cons_logits_low.append(large_logits[s_pos].copy())
                        cons_masks_low.append(mask_low.copy())
                        cons_boxes_low.append(box_low)
                        cons_areas_low.append(int(elig_areas[a_pos]))
                        cons_ious.append(float(ious_flat[flat_k]))
                        cons_stabilities.append(float(large_stabs[s_pos]))
                        cons_point_ids.append(start + (flat_k // num_channels))

    if cand_masks_low:
        boxes_low_arr = np.asarray(cand_boxes_low, dtype=np.float32)
        areas_low_arr = np.asarray(cand_areas_low, dtype=np.int64)
        ious_arr = np.asarray(cand_ious, dtype=np.float32)
        stabs_arr = np.asarray(cand_stabilities, dtype=np.float32)
        std_keep = _mask_nms(
            cand_masks_low,
            boxes_low_arr,
            areas_low_arr,
            ious_arr,
            stabs_arr,
            nms_iou_thresh=nms_iou_thresh,
        )
        cand_logits_low = [cand_logits_low[i] for i in std_keep]
        cand_masks_low = [cand_masks_low[i] for i in std_keep]
        cand_boxes_low = [cand_boxes_low[i] for i in std_keep]
        cand_areas_low = [cand_areas_low[i] for i in std_keep]
        cand_ious = [cand_ious[i] for i in std_keep]
        cand_stabilities = [cand_stabilities[i] for i in std_keep]

    if consensus_enabled and cons_masks_low:
        (
            r_logits,
            r_masks,
            r_boxes,
            r_areas,
            r_ious,
            r_stabs,
        ) = _rescue_consensus_masks(
            cons_logits_low,
            cons_masks_low,
            cons_boxes_low,
            cons_areas_low,
            cons_ious,
            cons_stabilities,
            cons_point_ids,
            existing_masks=cand_masks_low,
            existing_boxes=cand_boxes_low,
            existing_areas=cand_areas_low,
            consensus_min_hits=consensus_min_hits,
            consensus_min_area_frac=consensus_min_area_frac,
            consensus_max_area_frac=consensus_max_area_frac,
            consensus_cluster_iou_thresh=DEFAULT_CONSENSUS_CLUSTER_IOU_THRESH,
            consensus_iou_floor=consensus_iou_floor,
            consensus_max_masks=consensus_max_masks,
            nms_iou_thresh=nms_iou_thresh,
        )
        if r_masks:
            cand_logits_low.extend(r_logits)
            cand_masks_low.extend(r_masks)
            cand_boxes_low.extend(r_boxes)
            cand_areas_low.extend(r_areas)
            cand_ious.extend(r_ious)
            cand_stabilities.extend(r_stabs)

    if not cand_masks_low:
        return empty_proposals

    boxes_low_arr = np.asarray(cand_boxes_low, dtype=np.float32)
    areas_low_arr = np.asarray(cand_areas_low, dtype=np.int64)
    ious_arr = np.asarray(cand_ious, dtype=np.float32)
    stabs_arr = np.asarray(cand_stabilities, dtype=np.float32)

    # Deduplicate overlapping proposals at native decoder resolution before upsampling.
    keep_indices = _mask_nms(
        cand_masks_low,
        boxes_low_arr,
        areas_low_arr,
        ious_arr,
        stabs_arr,
        nms_iou_thresh=nms_iou_thresh,
    )

    max_kept = len(keep_indices)
    final_masks = np.empty((max_kept, image_height, image_width), dtype=bool)
    final_boxes = np.empty((max_kept, 4), dtype=np.float32)
    final_ious = np.empty((max_kept,), dtype=np.float32)
    final_stabs = np.empty((max_kept,), dtype=np.float32)
    out_count = 0

    for idx in keep_indices:
        logits_hw = cand_logits_low[idx]
        if logits_hw.shape == (image_height, image_width):
            mask_bin = cand_masks_low[idx]
            area = cand_areas_low[idx]
            box = boxes_low_arr[idx]
        else:
            upsampled = cv2.resize(
                logits_hw,
                (image_width, image_height),
                interpolation=cv2.INTER_LINEAR,
            )
            mask_bin = upsampled > 0.0
            area = int(np.count_nonzero(mask_bin))
            if area < min_mask_pixels or area == 0:
                continue
            box_opt = _bbox_from_binary_mask(mask_bin)
            if box_opt is None:
                continue
            box = box_opt

        if area < min_mask_pixels or area == 0:
            continue

        final_masks[out_count] = mask_bin
        final_boxes[out_count] = box
        final_ious[out_count] = cand_ious[idx]
        final_stabs[out_count] = cand_stabilities[idx]
        out_count += 1

    if out_count == 0:
        return empty_proposals

    return SceneProposals(
        masks=final_masks[:out_count],
        boxes_xyxy=final_boxes[:out_count],
        iou_scores=final_ious[:out_count],
        stability_scores=final_stabs[:out_count],
    )
