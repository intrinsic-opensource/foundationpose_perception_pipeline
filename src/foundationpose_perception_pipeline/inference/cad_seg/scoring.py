#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""3D geometric pre-filtering, masked crop preparation, and SAM-6D ISM + MUSE proposal scoring.

Scores class-agnostic scene mask proposals against a ``CadTemplateBank`` using three complementary
cues weighted by the proposal mask quality prior:
- Semantic similarity ``S_sem``: top-m CLS-token cosine similarity against CAD templates.
- Appearance similarity ``S_app``: bidirectional foreground patch matching against top-m views.
- Geometric consistency ``S_geo``: 3D PCA extent consistency from back-projected depth pixels.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np

from foundationpose_perception_pipeline.inference.cad_seg.amg import SceneProposals
from foundationpose_perception_pipeline.inference.cad_seg.templates import (
    CadTemplateBank,
    compute_mask_shape_stats,
    crop_and_normalize_masked_rgb,
    l2_normalize,
)

# Multi-cue score weights: iou_prior^ALPHA * shape_gate * (W_SEM * S_sem + W_APP * S_app + W_GEO * S_geo).
SCORE_IOU_ALPHA: float = 0.25
SCORE_WEIGHT_SEM: float = 0.425
SCORE_WEIGHT_APP: float = 0.425
SCORE_WEIGHT_GEO: float = 0.15
TOP_TEMPLATE_VIEWS: int = 5
DEFAULT_TOP_K: int = 16

_MAX_DEPTH_SAMPLE_POINTS: int = 4096
_MIN_DEPTH_POINTS: int = 3
_DEPTH_MAD_OUTLIER_SIGMAS: float = 4.0
_DEPTH_MAD_FLOOR_M: float = 0.05
# 5th-to-95th percentile covers 90% of a uniform linear span; dividing corrects the bias.
_PERCENTILE_SPAN_FACTOR: float = 0.90
_GEO_LOG_SIGMA: float = 0.50
_SHAPE_AR_SIGMA: float = 0.55
_SHAPE_FILL_SIGMA: float = 0.65
_SHAPE_BORDER_RELAX_FACTOR: float = 2.0
_VIS_AREA_RATIO_FLOOR: float = 0.25
_VIS_AREA_EXPONENT: float = 0.20
_TRIMMED_PATCH_MIN_COUNT: int = 8
_TRIMMED_PATCH_KEEP_FRAC: float = 0.70


def _compute_3d_pca_extents(
    ys: np.ndarray,
    xs: np.ndarray,
    depth_vals: np.ndarray,
    camera_matrix: np.ndarray,
) -> np.ndarray | None:
    """Back-project masked depth pixels and return robust 5th-95th percentile PCA 3D spans."""
    if depth_vals.size < _MIN_DEPTH_POINTS:
        return None

    if depth_vals.size > _MAX_DEPTH_SAMPLE_POINTS:
        idx = np.linspace(0, depth_vals.size - 1, _MAX_DEPTH_SAMPLE_POINTS, dtype=np.int64)
        ys = ys[idx]
        xs = xs[idx]
        depth_vals = depth_vals[idx]

    # Reject only extreme depth outliers (e.g. mask bleed onto a distant background wall) via a
    # wide MAD gate so tilted surfaces are not shaved prior to PCA.
    z_med = float(np.median(depth_vals))
    abs_dev = np.abs(depth_vals - z_med)
    mad = float(np.median(abs_dev))
    outlier_thresh = max(_DEPTH_MAD_OUTLIER_SIGMAS * mad, _DEPTH_MAD_FLOOR_M)
    inlier = abs_dev <= outlier_thresh
    if int(np.count_nonzero(inlier)) >= _MIN_DEPTH_POINTS:
        ys = ys[inlier]
        xs = xs[inlier]
        depth_vals = depth_vals[inlier]

    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])
    cx = float(camera_matrix[0, 2])
    cy = float(camera_matrix[1, 2])
    if abs(fx) < 1e-9 or abs(fy) < 1e-9:
        return None

    z = depth_vals.astype(np.float64, copy=False)
    x = (xs.astype(np.float64) - cx) * z / fx
    y = (ys.astype(np.float64) - cy) * z / fy
    pts = np.stack([x, y, z], axis=-1)

    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, pts.shape[0])
    _, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs

    pca_lo, pca_hi = np.percentile(proj, (5.0, 95.0), axis=0)
    pca_spans = np.sort(np.maximum((pca_hi - pca_lo) / _PERCENTILE_SPAN_FACTOR, 0.0))

    axis_lo, axis_hi = np.percentile(centered, (5.0, 95.0), axis=0)
    axis_spans = np.sort(np.maximum((axis_hi - axis_lo) / _PERCENTILE_SPAN_FACTOR, 0.0))

    # Compare 3D bounding volumes so tilted objects keep their tight PCA extents while degenerate
    # axis-aligned squares avoid arbitrary 45-degree in-plane eigenvector bloat.
    pca_vol = float(np.prod(np.maximum(pca_spans, 1e-6)))
    axis_vol = float(np.prod(np.maximum(axis_spans, 1e-6)))
    return (pca_spans if pca_vol <= axis_vol else axis_spans).astype(np.float64)


def _geometric_consistency_score(
    obs_extents: np.ndarray,
    cad_extents: np.ndarray,
) -> float:
    """Score consistency of 2.5D observed extents against the best matching CAD principal plane."""
    obs_mid = float(obs_extents[1])
    obs_max = float(obs_extents[2])
    e0, e1, e2 = (float(cad_extents[0]), float(cad_extents[1]), float(cad_extents[2]))

    candidate_pairs = [(e0, e1), (e0, e2), (e1, e2)]
    best_err: float | None = None
    for a, b in candidate_pairs:
        if b <= 1e-6:
            continue
        if a > 1e-6 and obs_mid > 1e-6:
            err = 0.5 * (
                abs(math.log(obs_mid / a)) + abs(math.log(max(obs_max, 1e-6) / b))
            )
        else:
            err = abs(math.log(max(obs_max, 1e-6) / b))
        if best_err is None or err < best_err:
            best_err = err

    if best_err is None:
        return 0.5
    return float(np.clip(math.exp(-best_err / _GEO_LOG_SIGMA), 0.0, 1.0))


def _view_coupled_geometric_consistency_score(
    obs_extents: np.ndarray,
    view_proj_extents: np.ndarray,
) -> float:
    """Score consistency of observed 2.5D extents against matched views' camera-XY projections."""
    obs_mid = float(obs_extents[1])
    obs_max = float(obs_extents[2])
    best_err: float | None = None
    for row in view_proj_extents:
        a = float(row[0])
        b = float(row[1])
        if a > b:
            a, b = b, a
        if b <= 1e-6:
            continue
        if a > 1e-6 and obs_mid > 1e-6:
            err = 0.5 * (
                abs(math.log(obs_mid / a)) + abs(math.log(max(obs_max, 1e-6) / b))
            )
        else:
            err = abs(math.log(max(obs_max, 1e-6) / b))
        if best_err is None or err < best_err:
            best_err = err

    if best_err is None:
        return 0.5
    return float(np.clip(math.exp(-best_err / _GEO_LOG_SIGMA), 0.0, 1.0))


def _prefilter_by_3d_extent_with_obs(
    masks: np.ndarray,
    *,
    depth_m: np.ndarray | None,
    camera_matrix: np.ndarray | None,
    cad_extents_m: np.ndarray,
    cad_diameter_m: float,
    min_scale: float = 0.35,
    max_scale: float = 1.65,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray | None]]:
    """Run 3D extent pre-filtering and also return per-survivor observed 3D PCA extents."""
    masks_arr = np.asarray(masks, dtype=bool)
    num_masks = masks_arr.shape[0]
    if num_masks == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32), []

    cad_ext = np.sort(np.asarray(cad_extents_m, dtype=np.float64).reshape(3))
    cad_max = float(cad_ext[2])
    cad_mid = float(cad_ext[1]) if cad_ext[1] > 1e-6 else cad_max
    cad_diam = float(cad_diameter_m)

    if depth_m is None or camera_matrix is None or cad_max <= 1e-6 or cad_diam <= 1e-6:
        return (
            np.arange(num_masks, dtype=np.int64),
            np.full((num_masks,), 0.5, dtype=np.float32),
            [None] * num_masks,
        )

    depth_arr = np.asarray(depth_m, dtype=np.float32)
    k_mat = np.asarray(camera_matrix, dtype=np.float64)
    if depth_arr.ndim != 2 or k_mat.shape != (3, 3):
        return (
            np.arange(num_masks, dtype=np.int64),
            np.full((num_masks,), 0.5, dtype=np.float32),
            [None] * num_masks,
        )

    dh, dw = depth_arr.shape
    mh, mw = masks_arr.shape[1], masks_arr.shape[2]
    needs_resize = (mh, mw) != (dh, dw)

    keep_indices: list[int] = []
    geo_scores: list[float] = []
    obs_extents: list[np.ndarray | None] = []

    for idx in range(num_masks):
        mask_i = masks_arr[idx]
        if needs_resize:
            mask_d = cv2.resize(mask_i.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
        else:
            mask_d = mask_i

        ys, xs = np.nonzero(mask_d)
        if ys.size < _MIN_DEPTH_POINTS:
            keep_indices.append(idx)
            geo_scores.append(0.5)
            obs_extents.append(None)
            continue
        z_vals = depth_arr[ys, xs]
        valid = np.isfinite(z_vals) & (z_vals > 0.0)
        ys = ys[valid]
        xs = xs[valid]
        z_vals = z_vals[valid]

        obs_ext = _compute_3d_pca_extents(ys, xs, z_vals, k_mat)
        if obs_ext is None:
            keep_indices.append(idx)
            geo_scores.append(0.5)
            obs_extents.append(None)
            continue

        obs_max = float(obs_ext[2])
        obs_diag = float(np.linalg.norm(obs_ext))

        if obs_max < min_scale * cad_mid:
            continue
        if obs_max > max_scale * cad_max or obs_diag > max_scale * cad_diam:
            continue

        keep_indices.append(idx)
        geo_scores.append(_geometric_consistency_score(obs_ext, cad_ext))
        obs_extents.append(obs_ext)

    return (
        np.asarray(keep_indices, dtype=np.int64),
        np.asarray(geo_scores, dtype=np.float32),
        obs_extents,
    )


def prefilter_by_3d_extent(
    masks: np.ndarray,
    *,
    depth_m: np.ndarray | None,
    camera_matrix: np.ndarray | None,
    cad_extents_m: np.ndarray,
    cad_diameter_m: float,
    min_scale: float = 0.35,
    max_scale: float = 1.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter proposals whose back-projected 3D extent grossly disagrees with the CAD model.

    Back-projects valid depth pixels inside each mask via ``camera_matrix``, estimates robust
    5th-95th percentile 3D spans along PCA axes, rejects masks whose visible scale falls outside
    ``[min_scale, max_scale]`` relative to the CAD extents/diameter, and computes a geometric
    consistency score in ``[0, 1]``.

    When ``depth_m`` or ``camera_matrix`` is ``None`` (or CAD dimensions are degenerate), all
    masks are retained with a neutral ``0.5`` geometric score.

    Args:
        masks: Candidate binary masks of shape ``(M, H, W)``.
        depth_m: Optional scene depth map in meters, shape ``(Hd, Wd)``.
        camera_matrix: Optional 3x3 pinhole camera intrinsics matching ``depth_m``.
        cad_extents_m: Ascending CAD principal extents ``(min, mid, max)`` in meters, shape ``(3,)``.
        cad_diameter_m: Maximum 3D diameter of the CAD mesh in meters.
        min_scale: Minimum tolerated ratio of observed extent to CAD reference extent.
        max_scale: Maximum tolerated ratio of observed extent to CAD reference extent.

    Returns:
        Tuple ``(keep_indices [K] int64, geo_scores [K] float32)``.
    """
    keep_indices, geo_scores, _ = _prefilter_by_3d_extent_with_obs(
        masks,
        depth_m=depth_m,
        camera_matrix=camera_matrix,
        cad_extents_m=cad_extents_m,
        cad_diameter_m=cad_diameter_m,
        min_scale=min_scale,
        max_scale=max_scale,
    )
    return keep_indices, geo_scores


def prepare_masked_crops(
    rgb: np.ndarray,
    masks: np.ndarray,
    boxes_xyxy: np.ndarray,
    *,
    crop_size: int = 224,
    patch_grid: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ImageNet-normalized masked square crops and patch foreground masks for proposals.

    Args:
        rgb: Scene RGB image of shape ``(H, W, 3)``.
        masks: Proposal binary masks of shape ``(K, H, W)``.
        boxes_xyxy: Proposal pixel bounding boxes ``[x0, y0, x1, y1]``, shape ``(K, 4)``.
        crop_size: Output crop spatial resolution.
        patch_grid: Side length of the patch token grid.

    Returns:
        Tuple of ``(crops_nchw [K, 3, crop_size, crop_size] float32,
        patch_fg_masks [K, patch_grid * patch_grid] bool)``.
    """
    masks_arr = np.asarray(masks, dtype=bool)
    boxes_arr = np.asarray(boxes_xyxy, dtype=np.float32)
    num_crops = masks_arr.shape[0]
    if num_crops == 0:
        return (
            np.zeros((0, 3, crop_size, crop_size), dtype=np.float32),
            np.zeros((0, patch_grid * patch_grid), dtype=bool),
        )

    crops = np.empty((num_crops, 3, crop_size, crop_size), dtype=np.float32)
    patch_fg_masks = np.empty((num_crops, patch_grid * patch_grid), dtype=bool)
    for idx in range(num_crops):
        crop_chw, fg_mask = crop_and_normalize_masked_rgb(
            rgb,
            masks_arr[idx],
            boxes_arr[idx],
            crop_size=crop_size,
            patch_grid=patch_grid,
        )
        crops[idx] = crop_chw
        patch_fg_masks[idx] = fg_mask
    return crops, patch_fg_masks


def _trimmed_top_mean(vals: np.ndarray) -> float:
    """Compute the top-70% trimmed mean when ``N >= 8`` (else full mean) for occlusion tolerance."""
    count = int(vals.size)
    if count == 0:
        return 0.0
    if count < _TRIMMED_PATCH_MIN_COUNT:
        return float(vals.mean())
    keep_n = max(1, math.ceil(_TRIMMED_PATCH_KEEP_FRAC * count))
    if keep_n >= count:
        return float(vals.mean())
    drop_n = count - keep_n
    return float(np.partition(vals, drop_n)[drop_n:].mean())


def _compute_template_visibility_factors(
    template_areas: np.ndarray | None,
    num_views: int,
) -> np.ndarray:
    """Compute gentle visibility damping ``clip(area / max_area, 0.25, 1.0) ** 0.20`` per view."""
    if template_areas is None or template_areas.shape != (num_views,) or num_views == 0:
        return np.ones((num_views,), dtype=np.float32)
    areas = np.asarray(template_areas, dtype=np.float32)
    max_area = float(areas.max())
    if max_area <= 1e-6:
        return np.ones((num_views,), dtype=np.float32)
    ratio = np.clip(areas / max_area, _VIS_AREA_RATIO_FLOOR, 1.0)
    return np.power(ratio, _VIS_AREA_EXPONENT).astype(np.float32)


def _compute_2d_shape_consistency(
    prop_ar: np.ndarray,
    prop_fill: np.ndarray,
    border_clipped: np.ndarray,
    tmpl_ar: np.ndarray,
    tmpl_fill: np.ndarray,
) -> np.ndarray:
    """Compute smooth log-ratio Gaussian 2D shape consistency ``(K, B)`` in ``[0, 1]``."""
    sigma_ar = np.where(
        border_clipped,
        _SHAPE_AR_SIGMA * _SHAPE_BORDER_RELAX_FACTOR,
        _SHAPE_AR_SIGMA,
    ).astype(np.float32)[:, None]
    sigma_fill = np.where(
        border_clipped,
        _SHAPE_FILL_SIGMA * _SHAPE_BORDER_RELAX_FACTOR,
        _SHAPE_FILL_SIGMA,
    ).astype(np.float32)[:, None]

    log_ar_err = np.log(np.maximum(prop_ar[:, None], 1e-4) / np.maximum(tmpl_ar, 1e-4))
    log_fill_err = np.log(np.maximum(prop_fill[:, None], 1e-4) / np.maximum(tmpl_fill, 1e-4))
    ar_sim = np.exp(-0.5 * (log_ar_err / sigma_ar) ** 2)
    fill_sim = np.exp(-0.5 * (log_fill_err / sigma_fill) ** 2)
    shape_sim = np.sqrt(ar_sim * fill_sim).astype(np.float32)

    valid_pair = (
        (prop_ar[:, None] > 0.0)
        & (prop_fill[:, None] > 0.0)
        & (tmpl_ar > 0.0)
        & (tmpl_fill > 0.0)
    )
    return np.where(valid_pair, np.clip(shape_sim, 0.0, 1.0), 0.5).astype(np.float32)


def _compute_appearance_scores(
    prop_patches: np.ndarray,
    prop_fg_masks: np.ndarray,
    tmpl_patches: np.ndarray,
    tmpl_fg_masks: np.ndarray,
    top_view_indices: np.ndarray,
    *,
    vis_factors: np.ndarray | None = None,
) -> np.ndarray:
    """Compute occlusion-tolerant trimmed bidirectional foreground patch similarity over top-m views."""
    num_props = prop_patches.shape[0]
    s_app = np.zeros((num_props,), dtype=np.float32)

    for k in range(num_props):
        p_fg = prop_fg_masks[k]
        if not np.any(p_fg):
            continue
        p_feats = prop_patches[k, p_fg]  # (Np, D)

        best_view_sim = 0.0
        for view_idx in top_view_indices[k].tolist():
            t_fg = tmpl_fg_masks[view_idx]
            if not np.any(t_fg):
                continue
            t_feats = tmpl_patches[view_idx, t_fg]  # (Nt, D)
            sim_mat = p_feats @ t_feats.T  # (Np, Nt)
            p2t = _trimmed_top_mean(sim_mat.max(axis=1))
            t2p = _trimmed_top_mean(sim_mat.max(axis=0))
            view_sim = 0.5 * (p2t + t2p)
            if vis_factors is not None:
                view_sim *= float(vis_factors[view_idx])
            if view_sim > best_view_sim:
                best_view_sim = view_sim

        s_app[k] = float(np.clip(best_view_sim, 0.0, 1.0))

    return s_app


def score_proposals_for_cad(
    proposals: SceneProposals,
    rgb: np.ndarray,
    template_bank: CadTemplateBank,
    encode_crops_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    depth_m: np.ndarray | None = None,
    camera_matrix: np.ndarray | None = None,
    confidence_threshold: float = 0.2,
    top_k: int = DEFAULT_TOP_K,
    feature_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score scene proposals against a CAD template bank with SAM-6D ISM + MUSE cues.

    Runs 3D extent pre-filtering, encodes surviving proposal crops via ``encode_crops_fn`` (reusing
    entries already present in ``feature_cache`` across multi-target prompts on the same scene),
    combines semantic CLS similarity, dense foreground patch appearance similarity, 3D geometric
    consistency, and mask IoU prior, then filters by ``confidence_threshold`` and returns up to
    ``top_k`` proposals sorted by descending score.

    Args:
        proposals: Class-agnostic ``SceneProposals`` for the current scene image.
        rgb: Scene RGB image of shape ``(H, W, 3)``.
        template_bank: Target object's ``CadTemplateBank``.
        encode_crops_fn: Callable mapping ``float32[B, 3, 224, 224]`` to
            ``(cls_tokens [B, D], patch_tokens [B, P, D])``.
        depth_m: Optional depth map in meters, shape ``(Hd, Wd)``.
        camera_matrix: Optional 3x3 camera intrinsics matching ``depth_m``.
        confidence_threshold: Minimum combined score to retain a proposal.
        top_k: Maximum number of proposals to return.
        feature_cache: Optional dict keyed by proposal index storing
            ``(cls_token [D], patch_tokens [P, D], patch_fg_mask [P])`` so repeated calls on the
            same scene encode each proposal only once.
        batch_size: Maximum batch size passed to ``encode_crops_fn``.

    Returns:
        Tuple ``(boxes_xyxy [N, 4] float32, scores [N] float32, masks [N, H, W] bool)`` sorted
        descending by score.

    Raises:
        ValueError: If ``batch_size`` is not positive.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    img_h, img_w = proposals.masks.shape[1], proposals.masks.shape[2]
    empty_result = (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0, img_h, img_w), dtype=bool),
    )

    num_total = proposals.masks.shape[0]
    if num_total == 0 or top_k <= 0 or template_bank.cls_tokens.shape[0] == 0:
        return empty_result

    keep_indices, geo_scores, obs_extents = _prefilter_by_3d_extent_with_obs(
        proposals.masks,
        depth_m=depth_m,
        camera_matrix=camera_matrix,
        cad_extents_m=template_bank.extents_m,
        cad_diameter_m=template_bank.diameter_m,
    )
    if keep_indices.size == 0:
        return empty_result

    num_patches = template_bank.patch_fg_masks.shape[1]
    patch_grid = round(math.sqrt(num_patches))
    if patch_grid * patch_grid != num_patches:
        raise ValueError(f"template_bank patch count {num_patches} is not a perfect square")

    # Determine which surviving proposals still need DINOv2 feature extraction.
    if feature_cache is not None:
        missing_indices = np.array(
            [int(i) for i in keep_indices if int(i) not in feature_cache],
            dtype=np.int64,
        )
    else:
        missing_indices = keep_indices

    computed: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if missing_indices.size > 0:
        crops_nchw, fg_masks = prepare_masked_crops(
            rgb,
            proposals.masks[missing_indices],
            proposals.boxes_xyxy[missing_indices],
            crop_size=224,
            patch_grid=patch_grid,
        )
        cls_chunks: list[np.ndarray] = []
        patch_chunks: list[np.ndarray] = []
        for start in range(0, missing_indices.size, batch_size):
            batch = np.ascontiguousarray(crops_nchw[start : start + batch_size], dtype=np.float32)
            cls_b, patch_b = encode_crops_fn(batch)
            cls_chunks.append(np.asarray(cls_b, dtype=np.float32))
            patch_chunks.append(np.asarray(patch_b, dtype=np.float32))

        cls_all = l2_normalize(np.concatenate(cls_chunks, axis=0), axis=-1)
        patch_all = l2_normalize(np.concatenate(patch_chunks, axis=0), axis=-1)

        for local_i, prop_idx in enumerate(missing_indices.tolist()):
            entry = (cls_all[local_i], patch_all[local_i], fg_masks[local_i])
            if feature_cache is not None:
                feature_cache[prop_idx] = entry
            else:
                computed[prop_idx] = entry

    source = feature_cache if feature_cache is not None else computed
    prop_cls = np.stack([source[int(i)][0] for i in keep_indices], axis=0)
    prop_patches = np.stack([source[int(i)][1] for i in keep_indices], axis=0)
    prop_fg_masks = np.stack([source[int(i)][2] for i in keep_indices], axis=0)

    tmpl_cls = l2_normalize(template_bank.cls_tokens, axis=-1)
    tmpl_patches = l2_normalize(template_bank.patch_tokens, axis=-1)
    num_kept = int(keep_indices.size)
    num_views = int(tmpl_cls.shape[0])

    # Semantic CLS similarity against every rendered template view.
    cls_sim = prop_cls @ tmpl_cls.T  # (K, V)
    row_arange = np.arange(num_kept)[:, None]

    # Per-base-viewpoint roll max-pooling: collapse in-plane roll copies of the same 3D viewpoint
    # before selecting top-m distinct viewpoints so 1 spurious rolled view cannot fill top-m slots.
    num_rolls = max(1, int(getattr(template_bank, "num_inplane_rotations", 1)))
    if num_rolls > 1 and num_views % num_rolls == 0:
        num_base_views = num_views // num_rolls
        cls_sim_3d = cls_sim.reshape(num_kept, num_rolls, num_base_views)
        best_roll = np.argmax(cls_sim_3d, axis=1)  # (K, B)
        base_arange = np.arange(num_base_views, dtype=np.int64)[None, :]
        base_cls_sim = cls_sim_3d[row_arange, best_roll, base_arange]  # (K, B)
        best_view_idx_per_base = best_roll * num_base_views + base_arange  # (K, B)
    else:
        num_base_views = num_views
        base_cls_sim = cls_sim
        best_view_idx_per_base = np.broadcast_to(
            np.arange(num_base_views, dtype=np.int64)[None, :],
            (num_kept, num_base_views),
        )

    top_m = min(TOP_TEMPLATE_VIEWS, num_base_views)
    vis_factors = _compute_template_visibility_factors(template_bank.template_areas, num_views)
    base_vis_factor = vis_factors[best_view_idx_per_base]  # (K, B)

    # View-coupled 2D shape consistency (active in both RGB-only and RGB-D).
    tmpl_ar_all = template_bank.template_aspect_ratios
    tmpl_fill_all = template_bank.template_fill_ratios
    has_shape_2d = (
        tmpl_ar_all is not None
        and tmpl_fill_all is not None
        and tmpl_ar_all.shape == (num_views,)
        and tmpl_fill_all.shape == (num_views,)
    )
    if has_shape_2d:
        assert tmpl_ar_all is not None and tmpl_fill_all is not None
        prop_ar = np.empty((num_kept,), dtype=np.float32)
        prop_fill = np.empty((num_kept,), dtype=np.float32)
        border_clipped = np.empty((num_kept,), dtype=bool)
        for local_i, prop_idx in enumerate(keep_indices.tolist()):
            ar_i, fill_i, clipped_i = compute_mask_shape_stats(
                proposals.masks[prop_idx],
                proposals.boxes_xyxy[prop_idx],
            )
            prop_ar[local_i] = ar_i
            prop_fill[local_i] = fill_i
            border_clipped[local_i] = clipped_i
        base_shape_2d = _compute_2d_shape_consistency(
            prop_ar,
            prop_fill,
            border_clipped,
            tmpl_ar_all[best_view_idx_per_base],
            tmpl_fill_all[best_view_idx_per_base],
        )
    else:
        base_shape_2d = np.ones((num_kept, num_base_views), dtype=np.float32)

    base_view_rank_score = (
        np.clip(base_cls_sim, 0.0, 1.0) * (0.75 + 0.25 * base_shape_2d) * base_vis_factor
    )
    top_base_indices = np.argsort(-base_view_rank_score, axis=1, kind="mergesort")[:, :top_m]
    top_view_indices = best_view_idx_per_base[row_arange, top_base_indices]  # (K, top_m)

    # Semantic cue: mean visibility-damped CLS cosine similarity over top-m distinct base views.
    top_cls = np.clip(base_cls_sim[row_arange, top_base_indices], 0.0, 1.0)
    top_vis = base_vis_factor[row_arange, top_base_indices]
    s_sem = np.clip((top_cls * top_vis).mean(axis=1), 0.0, 1.0).astype(np.float32)
    s_shape_2d = np.clip(base_shape_2d[row_arange, top_base_indices].mean(axis=1), 0.0, 1.0).astype(
        np.float32
    )

    # Appearance cue: occlusion-tolerant trimmed bidirectional foreground patch matching.
    s_app = _compute_appearance_scores(
        prop_patches,
        prop_fg_masks,
        tmpl_patches,
        template_bank.patch_fg_masks,
        top_view_indices,
        vis_factors=vis_factors,
    )

    # View-coupled 3D geometric consistency when depth observations and per-view projections exist.
    proj_extents = template_bank.template_proj_extents_m
    if proj_extents is not None and proj_extents.shape == (num_views, 2):
        for local_i, obs_ext in enumerate(obs_extents):
            if obs_ext is not None:
                geo_scores[local_i] = _view_coupled_geometric_consistency_score(
                    obs_ext,
                    proj_extents[top_view_indices[local_i]],
                )

    has_3d_geo = np.array([ext is not None for ext in obs_extents], dtype=bool)
    if has_shape_2d:
        geo_or_shape = np.where(has_3d_geo, geo_scores, s_shape_2d)
        shape_gate = np.where(has_3d_geo, 0.85 + 0.15 * s_shape_2d, 0.90 + 0.10 * s_shape_2d)
    else:
        geo_or_shape = geo_scores
        shape_gate = np.ones((num_kept,), dtype=np.float32)

    iou_prior = np.clip(proposals.iou_scores[keep_indices], 0.0, 1.0).astype(np.float32)
    combined = (
        np.power(iou_prior, SCORE_IOU_ALPHA)
        * shape_gate
        * (
            SCORE_WEIGHT_SEM * s_sem
            + SCORE_WEIGHT_APP * s_app
            + SCORE_WEIGHT_GEO * geo_or_shape
        )
    ).astype(np.float32)

    passing = np.nonzero(combined >= confidence_threshold)[0]
    if passing.size == 0:
        return empty_result

    sorted_local = passing[np.argsort(-combined[passing], kind="mergesort")][:top_k]
    selected_prop_indices = keep_indices[sorted_local]

    return (
        np.ascontiguousarray(proposals.boxes_xyxy[selected_prop_indices], dtype=np.float32),
        np.ascontiguousarray(combined[sorted_local], dtype=np.float32),
        np.ascontiguousarray(proposals.masks[selected_prop_indices], dtype=bool),
    )


def score_single_mask_for_cad(
    mask: np.ndarray,
    box_xyxy: np.ndarray,
    iou_score: float,
    rgb: np.ndarray,
    template_bank: CadTemplateBank,
    encode_crops_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    depth_m: np.ndarray | None = None,
    camera_matrix: np.ndarray | None = None,
) -> float:
    """Score a single binary mask against a CAD template bank on the same scale as Pass 1.

    Delegates directly to :func:`score_proposals_for_cad` so refined masks use the exact same
    multi-cue semantic, appearance, geometric, and IoU-prior scoring formula.

    Args:
        mask: Binary mask of shape ``(H, W)``.
        box_xyxy: Bounding box ``[x0, y0, x1, y1]`` in pixel coordinates.
        iou_score: Decoder predicted IoU score for the mask.
        rgb: Scene RGB image of shape ``(H, W, 3)``.
        template_bank: Target object's ``CadTemplateBank``.
        encode_crops_fn: Callable mapping ``float32[B, 3, 224, 224]`` to
            ``(cls_tokens [B, D], patch_tokens [B, P, D])``.
        depth_m: Optional depth map in meters, shape ``(Hd, Wd)``.
        camera_matrix: Optional 3x3 camera intrinsics matching ``depth_m``.

    Returns:
        Combined multi-cue CAD score in ``[0, 1]`` (``0.0`` if empty, non-finite IoU, or rejected
        by 3D extent pre-filtering).

    Raises:
        ValueError: If ``mask`` is not 2D.
    """
    mask_2d = np.asarray(mask, dtype=bool)
    if mask_2d.ndim != 2:
        raise ValueError(f"Expected 2D mask of shape (H, W), got {mask_2d.shape}")

    iou_val = float(iou_score)
    if (
        not np.any(mask_2d)
        or not math.isfinite(iou_val)
        or template_bank.cls_tokens.shape[0] == 0
    ):
        return 0.0

    box_arr = np.asarray(box_xyxy, dtype=np.float32).reshape(1, 4)
    single_proposal = SceneProposals(
        masks=mask_2d[None, :, :],
        boxes_xyxy=box_arr,
        iou_scores=np.array([iou_val], dtype=np.float32),
        stability_scores=np.array([1.0], dtype=np.float32),
    )
    _, scores, _ = score_proposals_for_cad(
        single_proposal,
        rgb,
        template_bank,
        encode_crops_fn,
        depth_m=depth_m,
        camera_matrix=camera_matrix,
        confidence_threshold=0.0,
        top_k=1,
    )
    return float(scores[0]) if scores.size > 0 else 0.0
