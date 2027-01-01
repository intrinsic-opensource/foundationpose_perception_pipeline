#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAD template scoring: symmetric 2D camera-XY geometry, 2D shape, and DINOv2 patch appearance."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from foundationpose_perception_pipeline.config import DEFAULT_CAD_PROMPTED, CadPromptedSettings
from foundationpose_perception_pipeline.geometry import (
    ensure_rgb_uint8,
    l2_normalize,
    min_area_rect_extents,
    roi_subsample_step,
)
from foundationpose_perception_pipeline.inference.cad_prompted.templates import (
    CadTemplateBank,
    EncodeCropsFn,
    clamp_box_xyxy,
    compute_mask_shape_stats,
    crop_and_normalize_masked_rgb,
)
from foundationpose_perception_pipeline.inference.pose import resize_mask_nearest, scale_box_xyxy
from foundationpose_perception_pipeline.inference.sam2.proposals import SceneProposals

_MIN_DEPTH_POINTS = 3
_GEO_MIN_REL_FLOOR = 1e-3


def _observed_camera_xy_extents(
    mask_bool: np.ndarray,
    box_xyxy: np.ndarray | None,
    depth_m: np.ndarray,
    camera_matrix: np.ndarray,
    cfg: CadPromptedSettings,
) -> tuple[np.ndarray, float] | None:
    """Compute observed 2D camera-XY ``minAreaRect`` extents ``(short_m, long_m)`` and 3D max span."""
    dh, dw = depth_m.shape
    mh, mw = mask_bool.shape
    if dh <= 0 or dw <= 0 or mh <= 0 or mw <= 0:
        return None
    box_arr = np.asarray(box_xyxy, dtype=np.float64).reshape(-1) if box_xyxy is not None else None
    has_finite_box = box_arr is not None and box_arr.size == 4 and bool(np.all(np.isfinite(box_arr)))
    if (mh, mw) == (dh, dw):
        if has_finite_box:
            clamped = clamp_box_xyxy(box_arr, dw, dh)
            if clamped is None:
                return None
            x0, y0, x1, y1 = clamped
        else:
            x0, y0, x1, y1 = 0, 0, dw, dh
        roi_mask = mask_bool[y0:y1, x0:x1]
    elif has_finite_box:
        src_clamped = clamp_box_xyxy(box_arr, mw, mh)
        if src_clamped is None:
            return None
        sx0, sy0, sx1, sy1 = src_clamped
        scaled = scale_box_xyxy(
            [float(sx0), float(sy0), float(sx1), float(sy1)],
            src_size_wh=(mw, mh),
            dst_size_wh=(dw, dh),
        )
        dst_clamped = clamp_box_xyxy(np.asarray(scaled, dtype=np.float64), dw, dh)
        if dst_clamped is None:
            return None
        x0, y0, x1, y1 = dst_clamped
        roi_mask = resize_mask_nearest(mask_bool[sy0:sy1, sx0:sx1], (x1 - x0, y1 - y0))
    else:
        x0, y0, x1, y1 = 0, 0, dw, dh
        roi_mask = resize_mask_nearest(mask_bool, (dw, dh))

    step = roi_subsample_step(y1 - y0, x1 - x0)
    sub_mask = roi_mask[::step, ::step]
    sub_depth = depth_m[y0:y1:step, x0:x1:step]
    ry, rx = np.nonzero(sub_mask & np.isfinite(sub_depth) & (sub_depth > 0.0))
    ys, xs = ry * step + y0, rx * step + x0
    z_vals = sub_depth[ry, rx]

    if z_vals.size < _MIN_DEPTH_POINTS:
        return None

    z_med = float(np.median(z_vals))
    abs_dev = np.abs(z_vals - z_med)
    mad = float(np.median(abs_dev))
    thresh = max(cfg.depth_mad_sigmas * mad, cfg.depth_mad_floor_m)
    inlier = abs_dev <= thresh
    if int(np.count_nonzero(inlier)) < _MIN_DEPTH_POINTS:
        return None
    ys, xs, z_vals = ys[inlier], xs[inlier], z_vals[inlier]

    fx, fy = float(camera_matrix[0, 0]), float(camera_matrix[1, 1])
    cx, cy = float(camera_matrix[0, 2]), float(camera_matrix[1, 2])
    if not (
        math.isfinite(fx)
        and math.isfinite(fy)
        and math.isfinite(cx)
        and math.isfinite(cy)
        and abs(fx) > 1e-9
        and abs(fy) > 1e-9
    ):
        return None

    z = z_vals.astype(np.float64, copy=False)
    x = (xs.astype(np.float64) - cx) * z / fx
    y = (ys.astype(np.float64) - cy) * z / fy
    xy_f32 = np.stack([x, y], axis=-1).astype(np.float32)
    if not np.all(np.isfinite(xy_f32)) or float(np.max(np.abs(xy_f32))) >= 1e18:
        return None
    # Match renderer's exact 2D camera-XY minAreaRect estimator so tilted plates and non-rectangular
    # shapes compare apples-to-apples without 3D-PCA vs 2D-XY bias.
    short_m, long_m = min_area_rect_extents(xy_f32)
    p5, p95 = np.percentile(z, (5.0, 95.0))
    z_span = float(p95 - p5) / 0.90
    max_3d_span = max(long_m, z_span)
    return np.array([short_m, long_m], dtype=np.float64), max_3d_span


def _view_coupled_geo_score(
    obs_xy: np.ndarray,
    view_proj_extents: np.ndarray,
    *,
    log_sigma: float,
) -> float:
    """Smooth log-ratio similarity between observed and template 2D camera-XY extents."""
    obs_short, obs_long = float(obs_xy[0]), float(obs_xy[1])
    best_err: float | None = None
    for row in view_proj_extents:
        a, b = float(row[0]), float(row[1])
        if a > b:
            a, b = b, a
        if not (math.isfinite(a) and math.isfinite(b)) or b <= 1e-6:
            continue
        long_err = abs(math.log(max(obs_long, _GEO_MIN_REL_FLOOR * b) / b))
        if a <= 1e-6 and obs_short <= 1e-6:
            err = long_err
        else:
            floor = max(_GEO_MIN_REL_FLOOR * b, 1e-6)
            short_err = abs(math.log(max(obs_short, floor) / max(a, floor)))
            err = 0.5 * (short_err + long_err)
        if best_err is None or err < best_err:
            best_err = err
    if best_err is None:
        return 0.5
    return float(np.clip(math.exp(-best_err / max(log_sigma, 1e-6)), 0.0, 1.0))


def _prefilter_proposals_by_extent(
    masks: np.ndarray,
    boxes_xyxy: np.ndarray | None,
    *,
    cad_extents_m: np.ndarray,
    cad_diameter_m: float,
    depth_m: np.ndarray | None,
    camera_matrix: np.ndarray | None,
    cfg: CadPromptedSettings,
    geometry_cache: dict[int, tuple[np.ndarray, float] | None] | None = None,
) -> tuple[np.ndarray, list[np.ndarray | None]]:
    """Reject physically impossible proposals using coarse 3D scale bounds; return observed XY extents."""
    num_masks = int(masks.shape[0])
    if num_masks == 0:
        return np.zeros((0,), dtype=np.int64), []

    cad_max = float(np.max(cad_extents_m)) if cad_extents_m.size else 0.0
    if (
        depth_m is None
        or camera_matrix is None
        or not math.isfinite(cad_max)
        or not math.isfinite(cad_diameter_m)
        or cad_max <= 1e-6
        or cad_diameter_m <= 1e-6
    ):
        return np.arange(num_masks, dtype=np.int64), [None] * num_masks

    depth_arr = np.asarray(depth_m, dtype=np.float32)
    if depth_arr.ndim != 2 or depth_arr.shape[0] <= 0 or depth_arr.shape[1] <= 0:
        return np.arange(num_masks, dtype=np.int64), [None] * num_masks
    cam_arr = np.asarray(camera_matrix, dtype=np.float64)
    if cam_arr.shape != (3, 3):
        return np.arange(num_masks, dtype=np.int64), [None] * num_masks

    cad_min_vis = max(float(cad_extents_m[1]) if cad_extents_m.size >= 2 else cad_max, 1e-6)
    lo_bound = cfg.min_scale * cad_min_vis * 0.5
    hi_bound = cfg.max_scale * max(cad_max, cad_diameter_m)

    keep: list[int] = []
    obs_list: list[np.ndarray | None] = []
    for idx in range(num_masks):
        if geometry_cache is not None and idx in geometry_cache:
            obs = geometry_cache[idx]
        else:
            box_i = boxes_xyxy[idx] if boxes_xyxy is not None else None
            obs = _observed_camera_xy_extents(masks[idx], box_i, depth_arr, cam_arr, cfg)
            if geometry_cache is not None:
                geometry_cache[idx] = obs
        if obs is None:
            keep.append(idx)
            obs_list.append(None)
            continue
        obs_xy, max_span = obs
        if max_span < lo_bound or obs_xy[1] > hi_bound:
            continue
        keep.append(idx)
        obs_list.append(obs_xy)

    return np.asarray(keep, dtype=np.int64), obs_list


def trimmed_top_mean(values: np.ndarray, trim_fraction: float) -> float:
    """Return the mean of the top ``ceil(len * trim_fraction)`` entries of ``values``."""
    count = int(values.size)
    if count == 0:
        return 0.0
    keep_n = max(1, math.ceil(count * float(trim_fraction)))
    if keep_n >= count:
        return float(values.mean())
    drop_n = count - keep_n
    return float(np.partition(values, drop_n)[drop_n:].mean())


def collect_valid_template_pairs(
    prop_fg_masks: Sequence[np.ndarray],
    tmpl_fg_masks: np.ndarray,
    top_view_indices: np.ndarray,
    vis_factors: np.ndarray,
) -> tuple[list[int], list[int]]:
    """Return parallel ``(pair_k, pair_v)`` lists for non-empty, visible proposal-view pairs."""
    tmpl_has_fg = np.any(tmpl_fg_masks, axis=1)
    pair_k: list[int] = []
    pair_v: list[int] = []
    for k, p_fg in enumerate(prop_fg_masks):
        if not np.any(p_fg):
            continue
        for v_idx in top_view_indices[k].tolist():
            v_int = int(v_idx)
            if tmpl_has_fg[v_int] and float(vis_factors[v_int]) > 0.0:
                pair_k.append(k)
                pair_v.append(v_int)
    return pair_k, pair_v


def update_best_pair_score(
    s_app: np.ndarray,
    k: int,
    p2t_fg: np.ndarray,
    t2p_fg: np.ndarray,
    vis_factor: float,
    trim_fraction: float,
) -> None:
    """Update ``s_app[k]`` with the visibility-weighted bidirectional trimmed mean for one pair."""
    score = 0.5 * (trimmed_top_mean(p2t_fg, trim_fraction) + trimmed_top_mean(t2p_fg, trim_fraction)) * vis_factor
    if score > s_app[k]:
        s_app[k] = score


def _visibility_factors(
    template_areas: np.ndarray,
    patch_fg_masks: np.ndarray,
    cfg: CadPromptedSettings,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(vis_factors, valid_views)`` where empty views get ``0.0`` (never floored up)."""
    valid_views = np.isfinite(template_areas) & (template_areas > 0.0) & np.any(patch_fg_masks, axis=1)
    if not np.any(valid_views):
        return np.zeros_like(template_areas, dtype=np.float32), valid_views
    max_area = float(template_areas[valid_views].max())
    ratio = np.clip(template_areas / max(max_area, 1e-6), cfg.vis_area_floor, 1.0)
    vis = np.where(valid_views, np.power(ratio, cfg.vis_area_exponent), 0.0).astype(np.float32)
    return vis, valid_views


def _shape_2d_consistency(
    prop_ar: np.ndarray,
    prop_fill: np.ndarray,
    border_clipped: np.ndarray,
    tmpl_ar: np.ndarray,
    tmpl_fill: np.ndarray,
    valid_views: np.ndarray,
    cfg: CadPromptedSettings,
) -> np.ndarray:
    sigma_ar = np.maximum(
        np.where(border_clipped, cfg.shape_ar_sigma * cfg.shape_border_relax, cfg.shape_ar_sigma),
        1e-6,
    ).astype(np.float32)[:, None]
    sigma_fill = np.maximum(
        np.where(border_clipped, cfg.shape_fill_sigma * cfg.shape_border_relax, cfg.shape_fill_sigma),
        1e-6,
    ).astype(np.float32)[:, None]
    log_ar = np.log(np.maximum(prop_ar[:, None], 1e-4) / np.maximum(tmpl_ar[None, :], 1e-4))
    log_fill = np.log(np.maximum(prop_fill[:, None], 1e-4) / np.maximum(tmpl_fill[None, :], 1e-4))
    sim = np.sqrt(np.exp(-0.5 * (log_ar / sigma_ar) ** 2) * np.exp(-0.5 * (log_fill / sigma_fill) ** 2))
    valid_pair = (
        valid_views[None, :]
        & (prop_ar[:, None] > 0.0)
        & (prop_fill[:, None] > 0.0)
        & (tmpl_ar[None, :] > 0.0)
        & (tmpl_fill[None, :] > 0.0)
    )
    return np.where(valid_pair, np.clip(sim, 0.0, 1.0), 0.0).astype(np.float32)


def _appearance_scores(
    prop_patches: np.ndarray,
    prop_fg_masks: np.ndarray,
    tmpl_patches: np.ndarray,
    tmpl_fg_masks: np.ndarray,
    top_view_indices: np.ndarray,
    vis_factors: np.ndarray,
    trim_fraction: float,
) -> np.ndarray:
    num_props = prop_patches.shape[0]
    s_app = np.zeros((num_props,), dtype=np.float32)
    pair_k, pair_v = collect_valid_template_pairs(prop_fg_masks, tmpl_fg_masks, top_view_indices, vis_factors)
    for k, v_int in zip(pair_k, pair_v, strict=True):
        sim = np.clip(prop_patches[k, prop_fg_masks[k]] @ tmpl_patches[v_int, tmpl_fg_masks[v_int]].T, 0.0, 1.0)
        update_best_pair_score(s_app, k, sim.max(axis=1), sim.max(axis=0), float(vis_factors[v_int]), trim_fraction)
    return s_app


def score_proposals_for_cad(
    rgb: np.ndarray,
    proposals: SceneProposals,
    template_bank: CadTemplateBank,
    encode_crops_fn: EncodeCropsFn,
    *,
    crop_size: int = 224,
    patch_grid: int = 16,
    depth_m: np.ndarray | None = None,
    camera_matrix: np.ndarray | None = None,
    confidence_threshold: float = 0.35,
    top_k: int = 32,
    feature_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    geometry_cache: dict[int, tuple[np.ndarray, float] | None] | None = None,
    shape_cache: dict[int, tuple[float, float, bool]] | None = None,
    scoring_config: CadPromptedSettings | None = None,
    patch_matcher: object | None = None,
    scene_token: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score class-agnostic ``SceneProposals`` against one ``CadTemplateBank``."""
    cfg = scoring_config or DEFAULT_CAD_PROMPTED
    rgb_u8 = ensure_rgb_uint8(rgb)
    h, w = rgb_u8.shape[:2]
    empty = (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0, h, w), dtype=bool),
    )
    if len(proposals) == 0:
        return empty

    finite_cls = np.all(np.isfinite(template_bank.cls_tokens), axis=1)
    vis_factors, valid_views = _visibility_factors(
        np.where(finite_cls, template_bank.template_areas, 0.0), template_bank.patch_fg_masks, cfg
    )
    if not np.any(valid_views):
        return empty

    keep_idx, obs_xy_list = _prefilter_proposals_by_extent(
        proposals.masks,
        proposals.boxes_xyxy,
        cad_extents_m=template_bank.extents_m,
        cad_diameter_m=template_bank.diameter_m,
        depth_m=depth_m,
        camera_matrix=camera_matrix,
        cfg=cfg,
        geometry_cache=geometry_cache,
    )
    if keep_idx.size == 0:
        return empty

    # Reuse encoded proposal descriptors across targets in the same scene via feature_cache.
    lookup = feature_cache if feature_cache is not None else {}
    missing_indices = [int(i) for i in keep_idx.tolist() if int(i) not in lookup]
    if missing_indices:
        crops = np.empty((len(missing_indices), 3, crop_size, crop_size), dtype=np.float32)
        fg_masks = np.empty((len(missing_indices), patch_grid * patch_grid), dtype=bool)
        for pos, prop_idx in enumerate(missing_indices):
            c_i, fg_i = crop_and_normalize_masked_rgb(
                rgb_u8,
                proposals.masks[prop_idx],
                proposals.boxes_xyxy[prop_idx],
                crop_size=crop_size,
                patch_grid=patch_grid,
                crop_padding=cfg.crop_padding,
                patch_fg_threshold=cfg.patch_fg_threshold,
            )
            crops[pos] = c_i
            fg_masks[pos] = fg_i
        cls_new, patch_new = encode_crops_fn(crops)
        cls_new = l2_normalize(cls_new, axis=-1)
        patch_new = l2_normalize(patch_new, axis=-1)
        if patch_matcher is not None and scene_token is not None:
            patch_matcher.upload_scene_proposals(scene_token, missing_indices, patch_new, fg_masks)  # type: ignore[attr-defined]
        for pos, prop_idx in enumerate(missing_indices):
            lookup[prop_idx] = (cls_new[pos], patch_new[pos], fg_masks[pos])

    prop_cls = np.stack([lookup[int(i)][0] for i in keep_idx], axis=0)

    num_k = int(keep_idx.size)
    prop_ar = np.zeros((num_k,), dtype=np.float32)
    prop_fill = np.zeros((num_k,), dtype=np.float32)
    prop_clip = np.zeros((num_k,), dtype=bool)
    for k, prop_idx in enumerate(keep_idx.tolist()):
        if shape_cache is not None and prop_idx in shape_cache:
            ar, fill, clipped = shape_cache[prop_idx]
        else:
            ar, fill, clipped = compute_mask_shape_stats(proposals.masks[prop_idx], proposals.boxes_xyxy[prop_idx])
            if shape_cache is not None:
                shape_cache[prop_idx] = (ar, fill, clipped)
        prop_ar[k], prop_fill[k], prop_clip[k] = ar, fill, clipped

    # Template bank tokens are already unit-normalized once on build/load (no per-call copy).
    cls_sim = np.clip(prop_cls @ template_bank.cls_tokens.T, 0.0, 1.0)
    shape_2d = _shape_2d_consistency(
        prop_ar,
        prop_fill,
        prop_clip,
        template_bank.template_aspect_ratios,
        template_bank.template_fill_ratios,
        valid_views,
        cfg,
    )
    rank_score = np.where(
        valid_views[None, :],
        cls_sim * vis_factors[None, :] * (0.75 + 0.25 * shape_2d),
        -np.inf,
    )
    num_valid_views = int(np.count_nonzero(valid_views))
    top_m = min(max(1, cfg.top_m_views), num_valid_views)
    top_views = np.argpartition(-rank_score, kth=top_m - 1, axis=1)[:, :top_m]

    row_ids = np.arange(num_k)[:, None]
    s_cls = (cls_sim[row_ids, top_views] * vis_factors[top_views]).max(axis=1)
    s_shape = shape_2d[row_ids, top_views].max(axis=1)
    s_patch: np.ndarray | None = None
    if patch_matcher is not None and scene_token is not None:
        s_patch = patch_matcher.appearance_scores(  # type: ignore[attr-defined]
            scene_token,
            keep_idx,
            template_bank.cad_sha256,
            template_bank.patch_tokens,
            template_bank.patch_fg_masks,
            top_views,
            vis_factors,
            cfg.trim_fraction,
        )
    if s_patch is None:
        prop_patches = np.stack([lookup[int(i)][1] for i in keep_idx], axis=0)
        prop_fg = np.stack([lookup[int(i)][2] for i in keep_idx], axis=0)
        s_patch = _appearance_scores(
            prop_patches,
            prop_fg,
            template_bank.patch_tokens,
            template_bank.patch_fg_masks,
            top_views,
            vis_factors,
            cfg.trim_fraction,
        )

    s_geo = np.full((num_k,), 0.5, dtype=np.float32)
    for k, obs_xy in enumerate(obs_xy_list):
        if obs_xy is not None:
            s_geo[k] = _view_coupled_geo_score(
                obs_xy,
                template_bank.template_proj_extents_m[top_views[k]],
                log_sigma=cfg.geo_log_sigma,
            )

    w_sum = max(cfg.weight_cls + cfg.weight_patch + cfg.weight_geo + cfg.weight_shape_2d, 1e-6)
    combined = (
        cfg.weight_cls * s_cls
        + cfg.weight_patch * s_patch
        + cfg.weight_geo * s_geo
        + cfg.weight_shape_2d * s_shape
    ) / w_sum
    combined = np.clip(combined, 0.0, 1.0).astype(np.float32)

    valid_out = np.isfinite(combined) & (combined >= float(confidence_threshold))
    if not np.any(valid_out):
        return empty
    sel = np.flatnonzero(valid_out)
    order = sel[np.argsort(-combined[sel])]
    if top_k > 0:
        order = order[:top_k]
    chosen_prop = keep_idx[order]
    return (
        np.ascontiguousarray(proposals.boxes_xyxy[chosen_prop], dtype=np.float32),
        np.ascontiguousarray(combined[order], dtype=np.float32),
        np.ascontiguousarray(proposals.masks[chosen_prop], dtype=bool),
    )
