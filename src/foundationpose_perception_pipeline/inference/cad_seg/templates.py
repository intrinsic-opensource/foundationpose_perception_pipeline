#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAD template rendering, icosphere viewpoint sampling, and DINOv2 template bank caching.

Renders shaded multi-view RGB/mask templates of a CAD mesh on CPU using a fast painter's-algorithm
rasterizer (NumPy + OpenCV) with zero GPU/OpenGL dependencies, encodes them with a DINOv2 crop
encoder callback, and caches the resulting descriptors to disk keyed by a geometry SHA-256 hash.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import os
import re
import tempfile
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import pdist

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGENET_MEAN_U8 = np.round(IMAGENET_MEAN * 255.0).astype(np.uint8)

DEFAULT_CAD_GRAY_RGB = np.array([205.0, 205.0, 205.0], dtype=np.float32)
_GLTF_DEFAULT_BASE_RGB = np.array([255.0, 255.0, 255.0], dtype=np.float32)
MAX_RENDER_FACES: int = 15_000
DECIMATION_TARGET_FACES: int = 3_000
MAX_ENCODE_BATCH: int = 64
CROP_MARGIN_SCALE: float = 1.10
DEFAULT_NUM_INPLANE_ROTATIONS: int = 4
TEMPLATE_CACHE_VERSION: bytes = b"cad_template_bank_v3"

_SUPPORTED_MESH_SUFFIXES: frozenset[str] = frozenset({".glb", ".gltf", ".obj", ".ply"})
_DARK_ALBEDO_P90_LUMA_THRESH: float = 70.0
_DARK_ALBEDO_P90_VAL_THRESH: float = 95.0
_DARK_ALBEDO_LOW_CONTRAST_SPAN: float = 30.0
_DARK_ALBEDO_LOW_CONTRAST_P90_LUMA: float = 90.0
_DARK_ALBEDO_LOW_CONTRAST_P90_VAL: float = 110.0
_DARK_ALBEDO_BRIGHT_FEATURE_P95_LUMA: float = 140.0
_DARK_ALBEDO_BRIGHT_FEATURE_SPAN: float = 80.0
_FLAT_PBR_BRIGHT_LUMA_THRESH: float = 180.0
_FLAT_PBR_CHROMA_THRESH: float = 35.0
_MIN_DARK_ALBEDO_RGB: float = 32.0
_SHAPE_MASK_MAX_SIDE: int = 256
# 7-point barycentric stencil (vertices, edge midpoints, centroid) for area-weighted texture stats.
_BARY_STENCIL_7 = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    ],
    dtype=np.float32,
)
# 15-point barycentric stencil (order-4 lattice) for small textured face counts (e.g. quads/labels).
_BARY_STENCIL_15 = np.array(
    [
        [i / 4.0, j / 4.0, (4 - i - j) / 4.0]
        for i in range(5)
        for j in range(5 - i)
    ],
    dtype=np.float32,
)

# Directional lighting in OpenCV camera coordinates (+X right, +Y down, +Z into scene).
# Light directions point from the surface toward the light source.
_KEY_LIGHT_DIR = np.array([-0.35, -0.45, -0.82], dtype=np.float32)
_KEY_LIGHT_DIR /= float(np.linalg.norm(_KEY_LIGHT_DIR))
_FILL_LIGHT_DIR = np.array([0.55, 0.20, -0.81], dtype=np.float32)
_FILL_LIGHT_DIR /= float(np.linalg.norm(_FILL_LIGHT_DIR))
_AMBIENT_STRENGTH: float = 0.22
_KEY_STRENGTH: float = 0.65
_FILL_STRENGTH: float = 0.20

_ICOSPHERE_VERTEX_COUNTS: dict[int, int] = {0: 12, 1: 42, 2: 162, 3: 642}
_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class CadTemplateBank:
    """Encoded multi-view DINOv2 template descriptors and 2D/3D view metadata for one CAD model.

    Attributes:
        cad_sha256: Deterministic SHA-256 hex digest of the CAD geometry and optional colors.
        cls_tokens: L2-normalized CLS tokens of shape ``(V, D)``, float32.
        patch_tokens: L2-normalized patch tokens of shape ``(V, P, D)``, float32.
        patch_fg_masks: Foreground patch indicators of shape ``(V, P)``, bool.
        extents_m: Principal 3D extents of the CAD mesh sorted ascending ``(min, mid, max)`` in
            meters, shape ``(3,)``, float32.
        diameter_m: Maximum Euclidean diameter of the CAD mesh in meters.
        template_areas: Foreground silhouette area fraction in ``[0, 1]`` for each rendered view,
            shape ``(V,)``, float32.
        template_aspect_ratios: Per-view tight oriented mask bbox aspect ratio
            ``min(bw, bh) / max(bw, bh)`` in ``(0, 1]``, shape ``(V,)``, float32.
        template_fill_ratios: Per-view mask fill ratio ``area / (bw * bh)`` in ``(0, 1]``,
            shape ``(V,)``, float32.
        template_proj_extents_m: Per-view ascending ``(min_span_m, max_span_m)`` of the full-res
            mesh projected onto each template view's camera XY plane in meters, shape ``(V, 2)``,
            float32.
        num_inplane_rotations: Number of uniform in-plane roll blocks grouping ``V`` as
            ``num_inplane_rotations * num_base_views``.
    """

    cad_sha256: str
    cls_tokens: np.ndarray
    patch_tokens: np.ndarray
    patch_fg_masks: np.ndarray
    extents_m: np.ndarray
    diameter_m: float
    template_areas: np.ndarray
    template_aspect_ratios: np.ndarray | None = None
    template_fill_ratios: np.ndarray | None = None
    template_proj_extents_m: np.ndarray | None = None
    num_inplane_rotations: int = 1


def l2_normalize(array: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize an array along ``axis`` in float32."""
    arr = np.asarray(array, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(norms, eps)


def ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Validate and convert an RGB image array to ``uint8`` with shape ``(H, W, 3)``.

    Accepts ``(H, W, 3)`` ``uint8`` arrays directly, scales floating-point arrays in ``[0, 1]``
    by ``255.0``, handles floating-point arrays already in ``[0, 255]``, clips to ``[0, 255]``,
    and raises ``ValueError`` for unsupported shapes or dtypes.

    Args:
        image: Input RGB image array of shape ``(H, W, 3)``.

    Returns:
        ``uint8`` array of shape ``(H, W, 3)``.

    Raises:
        ValueError: If ``image`` does not have shape ``(H, W, 3)`` or has an unsupported dtype.
    """
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {arr.shape}")

    if arr.dtype == np.uint8:
        return arr

    if np.issubdtype(arr.dtype, np.floating):
        if arr.size == 0:
            return np.empty(arr.shape, dtype=np.uint8)
        rgb_f = arr.astype(np.float32, copy=False)
        if not np.all(np.isfinite(rgb_f)):
            rgb_f = np.nan_to_num(rgb_f, nan=0.0, posinf=255.0, neginf=0.0)
        scale = 255.0 if float(rgb_f.max()) <= 1.0 else 1.0
        return np.clip(np.rint(rgb_f * scale), 0.0, 255.0).astype(np.uint8)

    raise ValueError(
        f"Unsupported RGB image dtype {arr.dtype}; expected uint8 or floating-point"
    )


def crop_and_normalize_masked_rgb(
    rgb: np.ndarray,
    mask: np.ndarray,
    box_xyxy: np.ndarray | None,
    *,
    crop_size: int = 224,
    patch_grid: int = 16,
    margin_scale: float = CROP_MARGIN_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce one ImageNet-normalized masked square crop and its patch foreground mask.

    Background pixels (outside ``mask`` and any out-of-frame padding) are filled with ImageNet
    mean RGB before resizing so border interpolation never leaks background clutter into
    foreground patches.

    Args:
        rgb: RGB image of shape ``(H, W, 3)`` (uint8 ``[0, 255]`` or float).
        mask: Binary foreground mask of shape ``(H, W)``.
        box_xyxy: Optional tight ``[x0, y0, x1, y1]`` box in pixel coordinates. Computed from
            ``mask`` when ``None`` or degenerate.
        crop_size: Output square spatial resolution.
        patch_grid: Side length of the patch token grid (e.g., 16 for 224/14).
        margin_scale: Multiplicative padding around the tight square crop.

    Returns:
        Tuple of ``(crop_chw [3, crop_size, crop_size] float32, patch_fg [patch_grid^2] bool)``.
    """
    rgb_u8 = ensure_rgb_uint8(rgb)
    height, width = rgb_u8.shape[:2]
    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.shape != (height, width):
        mask_bool = (
            cv2.resize(mask_bool.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        )

    x0 = y0 = x1 = y1 = 0.0
    valid_box = False
    if box_xyxy is not None:
        bx0, by0, bx1, by1 = (float(v) for v in box_xyxy)
        bx0 = max(0.0, min(float(width), bx0))
        by0 = max(0.0, min(float(height), by0))
        bx1 = max(0.0, min(float(width), bx1))
        by1 = max(0.0, min(float(height), by1))
        if bx1 > bx0 and by1 > by0:
            x0, y0, x1, y1 = bx0, by0, bx1, by1
            valid_box = True

    if not valid_box:
        ys, xs = np.nonzero(mask_bool)
        if ys.size == 0:
            return (
                np.zeros((3, crop_size, crop_size), dtype=np.float32),
                np.zeros((patch_grid * patch_grid,), dtype=bool),
            )
        x0 = float(xs.min())
        y0 = float(ys.min())
        x1 = float(xs.max() + 1)
        y1 = float(ys.max() + 1)

    bw = x1 - x0
    bh = y1 - y0
    side = max(bw, bh, 1.0) * margin_scale
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    sq_side = max(1, math.ceil(side))
    sq_x0 = math.floor(cx - 0.5 * sq_side)
    sq_y0 = math.floor(cy - 0.5 * sq_side)
    sq_x1 = sq_x0 + sq_side
    sq_y1 = sq_y0 + sq_side

    canvas_rgb = np.empty((sq_side, sq_side, 3), dtype=np.uint8)
    canvas_rgb[:, :] = IMAGENET_MEAN_U8
    canvas_mask = np.zeros((sq_side, sq_side), dtype=bool)

    src_x0 = max(0, sq_x0)
    src_y0 = max(0, sq_y0)
    src_x1 = min(width, sq_x1)
    src_y1 = min(height, sq_y1)
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0 = src_x0 - sq_x0
        dst_y0 = src_y0 - sq_y0
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)

        sub_mask = mask_bool[src_y0:src_y1, src_x0:src_x1]
        canvas_mask[dst_y0:dst_y1, dst_x0:dst_x1] = sub_mask
        sub_canvas = canvas_rgb[dst_y0:dst_y1, dst_x0:dst_x1]
        sub_rgb = rgb_u8[src_y0:src_y1, src_x0:src_x1]
        sub_canvas[sub_mask] = sub_rgb[sub_mask]

    interp = cv2.INTER_AREA if sq_side > crop_size else cv2.INTER_LINEAR
    resized = cv2.resize(canvas_rgb, (crop_size, crop_size), interpolation=interp)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    crop_chw = np.ascontiguousarray(np.transpose(norm, (2, 0, 1)), dtype=np.float32)

    mask_grid = cv2.resize(
        canvas_mask.astype(np.float32),
        (patch_grid, patch_grid),
        interpolation=cv2.INTER_AREA,
    )
    patch_fg = mask_grid >= 0.25
    if not patch_fg.any() and canvas_mask.any():
        patch_fg = mask_grid > 0.0
    return crop_chw, patch_fg.reshape(-1)


def icosphere_viewpoints(subdivisions: int = 1) -> np.ndarray:
    """Generate nearly uniform unit-sphere viewing directions via icosahedron subdivision.

    Args:
        subdivisions: Number of recursive edge-midpoint subdivisions (``0`` -> 12 views,
            ``1`` -> 42 views, ``2`` -> 162 views).

    Returns:
        Array of shape ``(V, 3)``, float32, containing unit-length direction vectors.

    Raises:
        ValueError: If ``subdivisions`` is negative.
    """
    if subdivisions < 0:
        raise ValueError(f"subdivisions must be >= 0, got {subdivisions}")

    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts: list[np.ndarray] = [
        np.array(v, dtype=np.float64)
        for v in (
            (-1.0, phi, 0.0),
            (1.0, phi, 0.0),
            (-1.0, -phi, 0.0),
            (1.0, -phi, 0.0),
            (0.0, -1.0, phi),
            (0.0, 1.0, phi),
            (0.0, -1.0, -phi),
            (0.0, 1.0, -phi),
            (phi, 0.0, -1.0),
            (phi, 0.0, 1.0),
            (-phi, 0.0, -1.0),
            (-phi, 0.0, 1.0),
        )
    ]
    verts = [v / float(np.linalg.norm(v)) for v in verts]

    faces: list[tuple[int, int, int]] = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]

    for _ in range(subdivisions):
        midpoint_cache: dict[tuple[int, int], int] = {}
        new_faces: list[tuple[int, int, int]] = []

        def _midpoint(i: int, j: int, cache: dict[tuple[int, int], int] = midpoint_cache) -> int:
            key = (i, j) if i < j else (j, i)
            idx = cache.get(key)
            if idx is not None:
                return idx
            mid = 0.5 * (verts[i] + verts[j])
            mid = mid / float(np.linalg.norm(mid))
            idx = len(verts)
            verts.append(mid)
            cache[key] = idx
            return idx

        for a, b, c in faces:
            ab = _midpoint(a, b)
            bc = _midpoint(b, c)
            ca = _midpoint(c, a)
            new_faces.extend(((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)))
        faces = new_faces

    result = np.asarray(verts, dtype=np.float32)
    return l2_normalize(result, axis=-1)


def _fibonacci_sphere_viewpoints(num_views: int) -> np.ndarray:
    """Generate ``num_views`` evenly distributed unit vectors on the sphere."""
    if num_views == 1:
        return np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    idx = np.arange(num_views, dtype=np.float64)
    y = 1.0 - (2.0 * idx + 1.0) / float(num_views)
    radius = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = golden_angle * idx
    pts = np.stack([np.cos(theta) * radius, y, np.sin(theta) * radius], axis=-1)
    return l2_normalize(pts.astype(np.float32), axis=-1)


def _select_viewpoints(num_views: int) -> np.ndarray:
    """Select icosphere viewpoints when ``num_views`` matches a subdivision level, else Fibonacci."""
    for subdiv, count in _ICOSPHERE_VERTEX_COUNTS.items():
        if num_views == count:
            return icosphere_viewpoints(subdiv)
    return _fibonacci_sphere_viewpoints(num_views)


def _compute_mesh_extents_and_diameter(vertices_m: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute tight 3D extents (ascending) and Euclidean diameter in meters.

    Compares the canonical axis-aligned bounding box against the PCA-aligned bounding box and
    keeps whichever has smaller bounding volume (preventing arbitrary basis rotations when PCA
    eigenvalues are degenerate, e.g. for cubes and spheres, while remaining rotation-invariant
    for off-axis elongated parts).
    """
    verts = np.asarray(vertices_m, dtype=np.float64)
    if verts.shape[0] <= 1:
        return np.zeros((3,), dtype=np.float32), 0.0

    aabb_ext = np.sort(verts.max(axis=0) - verts.min(axis=0))

    centered = verts - verts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, verts.shape[0])
    _, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    pca_ext = np.sort(proj.max(axis=0) - proj.min(axis=0))

    # Pick tighter bounding box (preferring AABB on ties for canonical CAD meshes).
    aabb_vol = float(np.prod(np.maximum(aabb_ext, 1e-6)))
    pca_vol = float(np.prod(np.maximum(pca_ext, 1e-6)))
    extents = (pca_ext if pca_vol < aabb_vol * (1.0 - 1e-5) else aabb_ext).astype(np.float32)

    if verts.shape[0] <= 512:
        diameter_m = float(pdist(verts).max())
    else:
        # Extreme vertices along 42 uniform sphere directions capture the convex hull boundary
        # in O(N) with a single BLAS matmul.
        dirs = icosphere_viewpoints(1).astype(np.float64)
        dots = centered @ dirs.T
        ext_idx = np.unique(np.concatenate([dots.argmax(axis=0), dots.argmin(axis=0)]))
        diameter_m = float(pdist(verts[ext_idx]).max()) if ext_idx.size >= 2 else 0.0

    return extents, diameter_m


def compute_mask_shape_stats(
    mask: np.ndarray,
    box_xyxy: np.ndarray | None = None,
) -> tuple[float, float, bool]:
    """Compute rotation-invariant 2D shape stats ``(aspect_ratio, fill_ratio, border_clipped)``.

    Uses the minimum-area oriented bounding rectangle (``cv2.minAreaRect``) so arbitrary
    in-plane rotations of elongated objects preserve their true aspect ratio and fill ratio
    while matching the tight axis-aligned bounding box exactly for upright rectangles.
    """
    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.ndim != 2 or mask_bool.size == 0:
        return 0.0, 0.0, False

    height, width = mask_bool.shape
    border_clipped = bool(
        mask_bool[0, :].any()
        or mask_bool[-1, :].any()
        or mask_bool[:, 0].any()
        or mask_bool[:, -1].any()
    )

    sub: np.ndarray | None = None
    if box_xyxy is not None:
        bx0 = max(0, min(width, math.floor(float(box_xyxy[0]))))
        by0 = max(0, min(height, math.floor(float(box_xyxy[1]))))
        bx1 = max(0, min(width, math.ceil(float(box_xyxy[2]))))
        by1 = max(0, min(height, math.ceil(float(box_xyxy[3]))))
        if bx1 > bx0 and by1 > by0:
            sub = mask_bool[by0:by1, bx0:bx1]

    if sub is None or not sub.any():
        rows = np.flatnonzero(mask_bool.any(axis=1))
        if rows.size == 0:
            return 0.0, 0.0, border_clipped
        cols = np.flatnonzero(mask_bool.any(axis=0))
        sub = mask_bool[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]

    sub_h, sub_w = sub.shape
    max_side = max(sub_h, sub_w)
    if max_side > _SHAPE_MASK_MAX_SIDE:
        scale = float(_SHAPE_MASK_MAX_SIDE) / float(max_side)
        new_h = max(1, round(sub_h * scale))
        new_w = max(1, round(sub_w * scale))
        resized = cv2.resize(
            sub.astype(np.uint8) * 255,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA,
        )
        sub_u8 = (resized >= 128).astype(np.uint8)
        if not sub_u8.any():
            sub_u8 = (resized > 0).astype(np.uint8)
    else:
        sub_u8 = sub.astype(np.uint8)

    area = float(np.count_nonzero(sub_u8))
    if area <= 0.0:
        return 0.0, 0.0, border_clipped

    contours, _ = cv2.findContours(sub_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        bw = float(sub_u8.shape[1])
        bh = float(sub_u8.shape[0])
    else:
        pts = np.concatenate(contours, axis=0)
        _, (rw, rh), _ = cv2.minAreaRect(pts)
        bw = float(rw) + 1.0
        bh = float(rh) + 1.0

    aspect_ratio = float(np.clip(min(bw, bh) / max(bw, bh, 1.0), 1e-4, 1.0))
    fill_ratio = float(np.clip(area / max(bw * bh, 1.0), 1e-4, 1.0))
    return aspect_ratio, fill_ratio, border_clipped


def _compute_view_projected_extents_m(
    vertices_mm: np.ndarray,
    *,
    num_views: int,
    num_inplane_rotations: int,
) -> np.ndarray:
    """Compute per-view ascending ``(min_span_m, max_span_m)`` in camera XY for full-res mesh."""
    total_views = num_views * num_inplane_rotations
    verts = np.asarray(vertices_mm, dtype=np.float32)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] <= 1:
        return np.zeros((total_views, 2), dtype=np.float32)

    centered_mm = (verts - 0.5 * (verts.min(axis=0) + verts.max(axis=0))).astype(np.float32)
    viewpoints = _select_viewpoints(num_views)
    base_extents = np.zeros((num_views, 2), dtype=np.float32)

    for view_idx in range(num_views):
        rot = _look_at_rotation(viewpoints[view_idx])
        xy_mm = np.ascontiguousarray(centered_mm @ rot[:2].T, dtype=np.float32)
        if xy_mm.shape[0] == 2:
            span_m = float(np.linalg.norm(xy_mm[1] - xy_mm[0])) * 1e-3
            base_extents[view_idx] = (0.0, span_m)
        else:
            _, (rw, rh), _ = cv2.minAreaRect(xy_mm)
            s_min = float(min(rw, rh)) * 1e-3
            s_max = float(max(rw, rh)) * 1e-3
            base_extents[view_idx] = (s_min, s_max)

    if num_inplane_rotations == 1:
        return base_extents
    return np.ascontiguousarray(np.tile(base_extents, (num_inplane_rotations, 1)), dtype=np.float32)


def _normalize_single_rgb(color: object) -> np.ndarray | None:
    """Normalize an RGB or RGBA color sequence to float32 ``(3,)`` in ``[0, 255]``."""
    if color is None:
        return None
    arr = np.asarray(color)
    if arr.ndim != 1 or arr.shape[0] < 3:
        return None
    rgb = arr[:3].astype(np.float32, copy=False)
    if not np.all(np.isfinite(rgb)):
        return None
    if arr.dtype != np.uint8 and float(arr.max()) <= 1.0:
        rgb = rgb * 255.0
    return np.clip(rgb, 0.0, 255.0).astype(np.float32, copy=False)


def _texture_image_to_rgb_uint8(tex_img: object) -> np.ndarray | None:
    """Convert a PIL image or ndarray texture into a contiguous ``(H, W, 3)`` uint8 RGB array."""
    if tex_img is None:
        return None
    if hasattr(tex_img, "convert"):
        rgb = np.asarray(tex_img.convert("RGB"), dtype=np.uint8)
        if rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.shape[0] > 0 and rgb.shape[1] > 0:
            return np.ascontiguousarray(rgb)
        return None
    arr = np.asarray(tex_img)
    if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] > 0:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None
    return np.ascontiguousarray(ensure_rgb_uint8(arr[:, :, :3]))


@dataclass(frozen=True)
class _RenderSubmesh:
    """One mesh primitive with geometry and optional UV texture or per-element colors."""

    vertices: np.ndarray  # (N, 3) float32
    faces: np.ndarray  # (F, 3) int32
    uv: np.ndarray | None = None  # (N, 2) float32 in glTF convention
    texture_rgb: np.ndarray | None = None  # (Ht, Wt, 3) uint8
    vertex_colors: np.ndarray | None = None  # (N, 3) float32 in [0, 255]
    face_colors: np.ndarray | None = None  # (F, 3) float32 in [0, 255]
    base_rgb: np.ndarray | None = None  # (3,) float32 in [0, 255]


def _load_submeshes_from_path(
    mesh_path: Path | str,
    target_vertices_mm: np.ndarray,
) -> list[_RenderSubmesh] | None:
    """Load per-submesh geometry, UVs, textures, and materials via lazy ``trimesh`` import.

    Returns ``None`` if the file does not exist, has an unsupported suffix, ``trimesh`` is
    unavailable, or loading fails, allowing callers to fall back cleanly to raw geometry arrays.
    """
    path = Path(mesh_path)
    if not path.is_file() or path.suffix.lower() not in _SUPPORTED_MESH_SUFFIXES:
        return None

    try:
        import trimesh
    except ImportError:
        logger.debug("trimesh not installed; skipping textured CAD loading for %s", path)
        return None

    try:
        loaded = trimesh.load(str(path), force="scene")
    except Exception as exc:  # noqa: BLE001 -- trimesh raises varied parser errors across formats
        logger.warning("Failed to load CAD appearance from %s (falling back to geometry): %s", path, exc)
        return None

    geom_entries: list[tuple[object, np.ndarray]] = []
    if hasattr(loaded, "graph") and hasattr(loaded, "geometry"):
        for node_name in loaded.graph.nodes_geometry:
            xform, geom_name = loaded.graph[node_name]
            geom_entries.append((loaded.geometry[geom_name], np.asarray(xform, dtype=np.float64)))
    elif hasattr(loaded, "vertices") and hasattr(loaded, "faces"):
        geom_entries.append((loaded, np.eye(4, dtype=np.float64)))
    else:
        return None

    raw_submeshes: list[_RenderSubmesh] = []
    for geom, xform in geom_entries:
        verts_raw = np.asarray(getattr(geom, "vertices", ()), dtype=np.float64)
        faces_raw = np.asarray(getattr(geom, "faces", ()), dtype=np.int32)
        if (
            verts_raw.ndim != 2
            or verts_raw.shape[1] != 3
            or verts_raw.shape[0] == 0
            or faces_raw.ndim != 2
            or faces_raw.shape[1] != 3
            or faces_raw.shape[0] == 0
        ):
            continue

        verts_t = verts_raw @ xform[:3, :3].T + xform[:3, 3]
        faces_t = faces_raw.copy()
        if float(np.linalg.det(xform[:3, :3])) < 0.0:
            faces_t = faces_t[:, [0, 2, 1]].copy()

        vis = getattr(geom, "visual", None)
        mat = getattr(vis, "material", None)
        vis_kind = getattr(vis, "kind", None)
        vis_defined = bool(getattr(vis, "defined", True))
        is_gltf = path.suffix.lower() in {".glb", ".gltf"}
        has_pbr_bcf_attr = mat is not None and hasattr(mat, "baseColorFactor")

        raw_bcf = getattr(mat, "baseColorFactor", None) if mat is not None else None
        bcf_rgb = _normalize_single_rgb(raw_bcf)
        if bcf_rgb is None and mat is not None:
            bcf_rgb = _normalize_single_rgb(getattr(mat, "diffuse", None))

        tex_img = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if tex_img is None and mat is not None:
            tex_img = getattr(mat, "image", None)
        tex_rgb = _texture_image_to_rgb_uint8(tex_img)

        uv_raw = getattr(vis, "uv", None)
        uv_arr: np.ndarray | None = None
        if uv_raw is not None:
            uv_cand = np.asarray(uv_raw, dtype=np.float32)
            if (
                uv_cand.ndim == 2
                and uv_cand.shape == (verts_t.shape[0], 2)
                and bool(np.all(np.isfinite(uv_cand)))
            ):
                uv_arr = np.ascontiguousarray(uv_cand)

        if tex_rgb is not None and uv_arr is not None:
            if bcf_rgb is not None and not np.allclose(bcf_rgb, 255.0, atol=1.0):
                tex_rgb = np.clip(
                    np.rint(tex_rgb.astype(np.float32) * (bcf_rgb / 255.0)),
                    0.0,
                    255.0,
                ).astype(np.uint8)
            raw_submeshes.append(
                _RenderSubmesh(
                    vertices=verts_t.astype(np.float32),
                    faces=faces_t,
                    uv=uv_arr,
                    texture_rgb=tex_rgb,
                )
            )
            continue

        if bcf_rgb is not None:
            raw_submeshes.append(
                _RenderSubmesh(
                    vertices=verts_t.astype(np.float32),
                    faces=faces_t,
                    base_rgb=bcf_rgb,
                )
            )
            continue

        vc_raw = getattr(vis, "vertex_colors", None) if (vis_defined and vis_kind == "vertex") else None
        if vc_raw is not None:
            try:
                vc_norm = _normalize_vertex_colors(vc_raw, verts_t.shape[0])
            except ValueError:
                vc_norm = None
            if vc_norm is not None:
                raw_submeshes.append(
                    _RenderSubmesh(
                        vertices=verts_t.astype(np.float32),
                        faces=faces_t,
                        vertex_colors=vc_norm,
                    )
                )
                continue

        fc_raw = getattr(vis, "face_colors", None) if (vis_defined and vis_kind == "face") else None
        if fc_raw is not None:
            try:
                fc_norm = _normalize_vertex_colors(fc_raw, faces_t.shape[0])
            except ValueError:
                fc_norm = None
            if fc_norm is not None:
                raw_submeshes.append(
                    _RenderSubmesh(
                        vertices=verts_t.astype(np.float32),
                        faces=faces_t,
                        face_colors=fc_norm,
                    )
                )
                continue

        # Per glTF 2.0 spec, omitted baseColorFactor with no baseColorTexture defaults to white
        # [255, 255, 255]; never fall back to trimesh's PBRMaterial.main_color=[102, 102, 102].
        if mat is not None and (has_pbr_bcf_attr or is_gltf) and raw_bcf is None and tex_img is None:
            fallback_rgb = _GLTF_DEFAULT_BASE_RGB.copy()
        else:
            fallback_rgb = DEFAULT_CAD_GRAY_RGB.copy()

        raw_submeshes.append(
            _RenderSubmesh(
                vertices=verts_t.astype(np.float32),
                faces=faces_t,
                base_rgb=fallback_rgb,
            )
        )

    if not raw_submeshes:
        return None

    # Normalize units consistently with caller-provided vertices_mm and center at bbox midpoint.
    all_v = np.concatenate([sub.vertices.astype(np.float64) for sub in raw_submeshes], axis=0)
    vmin = all_v.min(axis=0)
    vmax = all_v.max(axis=0)
    loaded_center = 0.5 * (vmin + vmax)
    loaded_span = float(np.linalg.norm(vmax - vmin))
    target_v = np.asarray(target_vertices_mm, dtype=np.float64)
    target_span = float(np.linalg.norm(target_v.max(axis=0) - target_v.min(axis=0)))
    unit_scale = (target_span / loaded_span) if (loaded_span > 1e-12 and target_span > 1e-12) else 1.0

    normalized: list[_RenderSubmesh] = []
    for sub in raw_submeshes:
        centered = ((sub.vertices.astype(np.float64) - loaded_center) * unit_scale).astype(np.float32)
        normalized.append(
            _RenderSubmesh(
                vertices=centered,
                faces=sub.faces,
                uv=sub.uv,
                texture_rgb=sub.texture_rgb,
                vertex_colors=sub.vertex_colors,
                face_colors=sub.face_colors,
                base_rgb=sub.base_rgb,
            )
        )
    return normalized


def _weighted_quantiles(
    values: np.ndarray,
    weights: np.ndarray,
    quantiles: tuple[float, ...],
) -> tuple[float, ...]:
    """Compute weighted quantiles in ``[0, 1]`` for 1D arrays."""
    total_w = float(weights.sum())
    if values.size == 0 or total_w <= 0.0:
        return tuple(0.0 for _ in quantiles)
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    cdf = np.cumsum(weights[order], dtype=np.float64) / total_w
    return tuple(
        float(v_sorted[min(int(np.searchsorted(cdf, q, side="left")), v_sorted.size - 1)])
        for q in quantiles
    )


def _apply_dark_albedo_floor(rgb: np.ndarray, floor: float = _MIN_DARK_ALBEDO_RGB) -> np.ndarray:
    """Lift near-black RGB values so 3D Lambertian shading stays visible without desaturating hues."""
    rgb_f = rgb.astype(np.float32, copy=False)
    max_ch = np.max(rgb_f, axis=-1, keepdims=True)
    deficit = np.maximum(0.0, float(floor) - max_ch)
    return np.clip(rgb_f + deficit, 0.0, 255.0).astype(np.float32, copy=False)


def _sample_texture_at_uv(tex_rgb: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Sample an RGB texture at glTF UV coordinates ``(..., 2)`` via nearest-pixel lookup."""
    th, tw = tex_rgb.shape[:2]
    tx = np.rint(uv[..., 0] * float(max(tw - 1, 1))).astype(np.int64) % tw
    ty = np.rint((1.0 - uv[..., 1]) * float(max(th - 1, 1))).astype(np.int64) % th
    return tex_rgb[ty, tx].astype(np.float32)


def _apply_luminance_guard(submeshes: list[_RenderSubmesh]) -> list[_RenderSubmesh]:
    """Guard against dark or flat mid-gray PBR meshes collapsing into charcoal silhouettes.

    Computes surface-area-weighted foreground brightness, chroma, and contrast across all
    submeshes:
    - Untextured flat-colored CADs (no UV texture and low luminance variance) only retain their
      flat PBR/vertex color when clearly bright (``luma >= 180``, e.g. white parts) or clearly
      chromatic (``max(RGB) - min(RGB) >= 35``); mid-dark metallic/achromatic flat colors fall
      back to ``DEFAULT_CAD_GRAY_RGB`` so bare aluminum and black parts keep crisp 3D shading.
    - Textured or multi-tone meshes preserve their true textures and colors with a gentle minimum
      dark-albedo floor, falling back to ``DEFAULT_CAD_GRAY_RGB`` only when the surface itself is
      uniformly dark and featureless.
    """
    has_texture = any(sub.texture_rgb is not None and sub.uv is not None for sub in submeshes)
    luma_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    chroma_chunks: list[np.ndarray] = []
    weight_chunks: list[np.ndarray] = []

    for sub in submeshes:
        v0 = sub.vertices[sub.faces[:, 0]]
        v1 = sub.vertices[sub.faces[:, 1]]
        v2 = sub.vertices[sub.faces[:, 2]]
        areas = (0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)).astype(np.float64)
        valid = areas > 1e-12
        if not np.any(valid):
            continue
        faces_v = sub.faces[valid]
        areas_v = areas[valid]

        if sub.texture_rgb is not None and sub.uv is not None:
            tri_uvs = sub.uv[faces_v]  # (F, 3, 2)
            stencil = _BARY_STENCIL_15 if faces_v.shape[0] <= 1_000 else _BARY_STENCIL_7
            uv_samples = np.einsum("kb,fbi->fki", stencil, tri_uvs)
            rgb_samples = _sample_texture_at_uv(sub.texture_rgb, uv_samples).reshape(-1, 3)
            w_samples = np.repeat(areas_v / float(stencil.shape[0]), stencil.shape[0])
        elif sub.vertex_colors is not None:
            rgb_samples = (
                sub.vertex_colors[faces_v[:, 0]]
                + sub.vertex_colors[faces_v[:, 1]]
                + sub.vertex_colors[faces_v[:, 2]]
            ) / 3.0
            w_samples = areas_v
        elif sub.face_colors is not None:
            rgb_samples = sub.face_colors[valid]
            w_samples = areas_v
        else:
            base = sub.base_rgb if sub.base_rgb is not None else DEFAULT_CAD_GRAY_RGB
            rgb_samples = np.broadcast_to(base[None, :], (faces_v.shape[0], 3))
            w_samples = areas_v

        luma = 0.299 * rgb_samples[:, 0] + 0.587 * rgb_samples[:, 1] + 0.114 * rgb_samples[:, 2]
        val = np.max(rgb_samples, axis=1)
        chroma = val - np.min(rgb_samples, axis=1)
        luma_chunks.append(luma.astype(np.float32, copy=False))
        val_chunks.append(val.astype(np.float32, copy=False))
        chroma_chunks.append(chroma.astype(np.float32, copy=False))
        weight_chunks.append(w_samples)

    if not luma_chunks:
        return submeshes

    all_luma = np.concatenate(luma_chunks, axis=0)
    all_val = np.concatenate(val_chunks, axis=0)
    all_chroma = np.concatenate(chroma_chunks, axis=0)
    all_w = np.concatenate(weight_chunks, axis=0)
    p5_luma, p90_luma, p95_luma = _weighted_quantiles(all_luma, all_w, (0.05, 0.90, 0.95))
    (p90_val,) = _weighted_quantiles(all_val, all_w, (0.90,))
    (p90_chroma,) = _weighted_quantiles(all_chroma, all_w, (0.90,))
    luma_span = p95_luma - p5_luma

    is_flat_untextured = (not has_texture) and (luma_span < _DARK_ALBEDO_LOW_CONTRAST_SPAN)
    is_flat_non_distinct = is_flat_untextured and (
        p90_luma < _FLAT_PBR_BRIGHT_LUMA_THRESH and p90_chroma < _FLAT_PBR_CHROMA_THRESH
    )

    has_bright_feature = (
        p95_luma >= _DARK_ALBEDO_BRIGHT_FEATURE_P95_LUMA
        and luma_span >= _DARK_ALBEDO_BRIGHT_FEATURE_SPAN
    )
    is_too_dark = (
        p90_luma < _DARK_ALBEDO_P90_LUMA_THRESH and p90_val < _DARK_ALBEDO_P90_VAL_THRESH
    )
    is_dim_low_contrast = (
        luma_span < _DARK_ALBEDO_LOW_CONTRAST_SPAN
        and p90_luma < _DARK_ALBEDO_LOW_CONTRAST_P90_LUMA
        and p90_val < _DARK_ALBEDO_LOW_CONTRAST_P90_VAL
    )

    if is_flat_non_distinct or (not has_bright_feature and (is_too_dark or is_dim_low_contrast)):
        logger.debug(
            "CAD albedo guard triggered (has_tex=%s, p5=%.1f, p90=%.1f, p95=%.1f, p90_val=%.1f, "
            "p90_chroma=%.1f); falling back to neutral shaded gray",
            has_texture,
            p5_luma,
            p90_luma,
            p95_luma,
            p90_val,
            p90_chroma,
        )
        return [
            _RenderSubmesh(
                vertices=sub.vertices,
                faces=sub.faces,
                base_rgb=DEFAULT_CAD_GRAY_RGB.copy(),
            )
            for sub in submeshes
        ]

    guarded: list[_RenderSubmesh] = []
    for sub in submeshes:
        if sub.texture_rgb is not None and sub.uv is not None:
            tex_floored = np.rint(_apply_dark_albedo_floor(sub.texture_rgb)).astype(np.uint8)
            if int(tex_floored.max()) - int(tex_floored.min()) <= 1:
                guarded.append(
                    _RenderSubmesh(
                        vertices=sub.vertices,
                        faces=sub.faces,
                        base_rgb=tex_floored.reshape(-1, 3).mean(axis=0).astype(np.float32),
                    )
                )
            else:
                guarded.append(
                    _RenderSubmesh(
                        vertices=sub.vertices,
                        faces=sub.faces,
                        uv=sub.uv,
                        texture_rgb=np.ascontiguousarray(tex_floored),
                    )
                )
        elif sub.vertex_colors is not None:
            guarded.append(
                _RenderSubmesh(
                    vertices=sub.vertices,
                    faces=sub.faces,
                    vertex_colors=_apply_dark_albedo_floor(sub.vertex_colors),
                )
            )
        elif sub.face_colors is not None:
            guarded.append(
                _RenderSubmesh(
                    vertices=sub.vertices,
                    faces=sub.faces,
                    face_colors=_apply_dark_albedo_floor(sub.face_colors),
                )
            )
        else:
            base = sub.base_rgb if sub.base_rgb is not None else DEFAULT_CAD_GRAY_RGB
            guarded.append(
                _RenderSubmesh(
                    vertices=sub.vertices,
                    faces=sub.faces,
                    base_rgb=_apply_dark_albedo_floor(base),
                )
            )
    return guarded


def _bake_submesh_vertex_colors(sub: _RenderSubmesh) -> np.ndarray:
    """Bake any submesh appearance (texture/face/base color) into per-vertex RGB for decimation."""
    num_v = sub.vertices.shape[0]
    if sub.vertex_colors is not None:
        return sub.vertex_colors
    if sub.texture_rgb is not None and sub.uv is not None:
        return _sample_texture_at_uv(sub.texture_rgb, sub.uv)
    if sub.face_colors is not None:
        acc = np.zeros((num_v, 3), dtype=np.float32)
        cnt = np.zeros((num_v, 1), dtype=np.float32)
        for corner in range(3):
            np.add.at(acc, sub.faces[:, corner], sub.face_colors)
            np.add.at(cnt, sub.faces[:, corner], 1.0)
        return np.where(cnt > 0.0, acc / np.maximum(cnt, 1.0), DEFAULT_CAD_GRAY_RGB[None, :])
    base = sub.base_rgb if sub.base_rgb is not None else DEFAULT_CAD_GRAY_RGB
    return np.broadcast_to(base[None, :], (num_v, 3)).copy()


def _draw_textured_triangle(
    rgba: np.ndarray,
    pts_i32: np.ndarray,
    pts_f32: np.ndarray,
    uv_px: np.ndarray,
    tex_rgb: np.ndarray,
    shade: float,
    fallback_col: list[int],
    image_size: int,
) -> None:
    """Rasterize one UV-textured triangle onto ``rgba`` with affine warp and Lambertian shade."""
    x0 = max(0, int(pts_i32[:, 0].min()))
    y0 = max(0, int(pts_i32[:, 1].min()))
    x1 = min(image_size, int(pts_i32[:, 0].max()) + 1)
    y1 = min(image_size, int(pts_i32[:, 1].max()) + 1)
    bw = x1 - x0
    bh = y1 - y0
    if bw <= 0 or bh <= 0:
        return
    if bw <= 2 and bh <= 2:
        cv2.fillConvexPoly(rgba, pts_i32, fallback_col)
        return

    uv_det = abs(
        float(
            (uv_px[1, 0] - uv_px[0, 0]) * (uv_px[2, 1] - uv_px[0, 1])
            - (uv_px[1, 1] - uv_px[0, 1]) * (uv_px[2, 0] - uv_px[0, 0])
        )
    )
    if uv_det < 1e-4:
        cv2.fillConvexPoly(rgba, pts_i32, fallback_col)
        return

    dst = np.empty((3, 2), dtype=np.float32)
    dst[:, 0] = pts_f32[:, 0] - float(x0)
    dst[:, 1] = pts_f32[:, 1] - float(y0)
    dst_det = abs(
        float(
            (dst[1, 0] - dst[0, 0]) * (dst[2, 1] - dst[0, 1])
            - (dst[1, 1] - dst[0, 1]) * (dst[2, 0] - dst[0, 0])
        )
    )
    if dst_det < 1e-4:
        cv2.fillConvexPoly(rgba, pts_i32, fallback_col)
        return

    th, tw = tex_rgb.shape[:2]
    in_bounds = (
        float(uv_px[:, 0].min()) >= 0.0
        and float(uv_px[:, 0].max()) <= float(tw - 1)
        and float(uv_px[:, 1].min()) >= 0.0
        and float(uv_px[:, 1].max()) <= float(th - 1)
    )
    border_mode = cv2.BORDER_REPLICATE if in_bounds else cv2.BORDER_WRAP
    affine = cv2.getAffineTransform(uv_px, dst)
    warped = cv2.warpAffine(
        tex_rgb,
        affine,
        (bw, bh),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
    )
    shaded = cv2.convertScaleAbs(warped, alpha=shade)
    tri_mask = np.zeros((bh, bw), dtype=np.uint8)
    local_pts = pts_i32 - np.array([x0, y0], dtype=np.int32)
    cv2.fillConvexPoly(tri_mask, local_pts, 255)
    mask_bool = tri_mask > 0
    roi = rgba[y0:y1, x0:x1]
    roi[mask_bool, :3] = shaded[mask_bool]
    roi[mask_bool, 3] = 255


def _expand_inplane_rotations(
    rgb_views: np.ndarray,
    mask_views: np.ndarray,
    num_inplane_rotations: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand base rendered views with ``num_inplane_rotations`` uniform in-plane roll angles."""
    if num_inplane_rotations == 1:
        return rgb_views, mask_views
    if num_inplane_rotations == 4:
        rgb_parts = [rgb_views] + [np.rot90(rgb_views, k=k, axes=(1, 2)) for k in (1, 2, 3)]
        mask_parts = [mask_views] + [np.rot90(mask_views, k=k, axes=(1, 2)) for k in (1, 2, 3)]
        return (
            np.ascontiguousarray(np.concatenate(rgb_parts, axis=0)),
            np.ascontiguousarray(np.concatenate(mask_parts, axis=0)),
        )
    if num_inplane_rotations == 2:
        return (
            np.ascontiguousarray(
                np.concatenate([rgb_views, np.rot90(rgb_views, k=2, axes=(1, 2))], axis=0)
            ),
            np.ascontiguousarray(
                np.concatenate([mask_views, np.rot90(mask_views, k=2, axes=(1, 2))], axis=0)
            ),
        )

    height, width = rgb_views.shape[1], rgb_views.shape[2]
    center = (0.5 * float(width - 1), 0.5 * float(height - 1))
    rgb_parts = [rgb_views]
    mask_parts = [mask_views]
    for rot_idx in range(1, num_inplane_rotations):
        angle_deg = 360.0 * float(rot_idx) / float(num_inplane_rotations)
        rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rot_rgb = np.empty_like(rgb_views)
        rot_mask = np.empty_like(mask_views)
        for v_idx in range(rgb_views.shape[0]):
            rot_rgb[v_idx] = cv2.warpAffine(
                rgb_views[v_idx],
                rot_mat,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            rot_mask[v_idx] = (
                cv2.warpAffine(
                    mask_views[v_idx].astype(np.uint8),
                    rot_mat,
                    (width, height),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                > 0
            )
        rgb_parts.append(rot_rgb)
        mask_parts.append(rot_mask)
    return (
        np.ascontiguousarray(np.concatenate(rgb_parts, axis=0)),
        np.ascontiguousarray(np.concatenate(mask_parts, axis=0)),
    )


def _normalize_vertex_colors(vertex_colors: np.ndarray | None, num_vertices: int) -> np.ndarray | None:
    """Validate and convert optional vertex colors to float32 RGB in ``[0, 255]``."""
    if vertex_colors is None:
        return None
    colors = np.asarray(vertex_colors)
    if colors.ndim != 2 or colors.shape[0] != num_vertices or colors.shape[1] < 3:
        raise ValueError(
            f"vertex_colors must have shape ({num_vertices}, 3[+]), got {colors.shape}"
        )
    rgb = colors[:, :3].astype(np.float32, copy=False)
    if colors.dtype != np.uint8 and rgb.size > 0 and float(rgb.max()) <= 1.0:
        rgb = rgb * 255.0
    return np.clip(rgb, 0.0, 255.0).astype(np.float32, copy=False)


def _decimate_by_vertex_clustering(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_colors: np.ndarray | None,
    *,
    max_faces: int = MAX_RENDER_FACES,
    target_faces: int = DECIMATION_TARGET_FACES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Reduce very large meshes via voxel vertex clustering while preserving watertight silhouettes."""
    if faces.shape[0] <= max_faces:
        return vertices, faces, vertex_colors

    vmin = vertices.min(axis=0)
    span = np.maximum(vertices.max(axis=0) - vmin, 1e-9)
    cur_v = vertices
    cur_f = faces
    cur_c = vertex_colors

    for grid_res in (36, 28, 22, 16):
        q = np.floor((cur_v - vmin) / span * grid_res).astype(np.int32)
        q = np.clip(q, 0, grid_res)
        keys = q[:, 0].astype(np.int64) * ((grid_res + 1) ** 2) + q[:, 1].astype(np.int64) * (grid_res + 1) + q[:, 2].astype(np.int64)
        _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
        num_clusters = counts.shape[0]

        new_v = np.zeros((num_clusters, 3), dtype=np.float32)
        np.add.at(new_v, inverse, cur_v)
        new_v /= counts[:, None].astype(np.float32)

        new_c: np.ndarray | None = None
        if cur_c is not None:
            new_c = np.zeros((num_clusters, 3), dtype=np.float32)
            np.add.at(new_c, inverse, cur_c)
            new_c /= counts[:, None].astype(np.float32)

        remapped = inverse[cur_f]
        non_deg = (
            (remapped[:, 0] != remapped[:, 1])
            & (remapped[:, 1] != remapped[:, 2])
            & (remapped[:, 0] != remapped[:, 2])
        )
        remapped = remapped[non_deg]
        if remapped.shape[0] == 0:
            break

        # Deduplicate faces sharing the same unordered vertex triple.
        sorted_tri = np.sort(remapped, axis=1)
        _, unique_idx = np.unique(sorted_tri, axis=0, return_index=True)
        remapped = remapped[np.sort(unique_idx)].astype(np.int32, copy=False)

        cur_v, cur_f, cur_c = new_v, remapped, new_c
        if cur_f.shape[0] <= target_faces:
            return cur_v, cur_f, cur_c

    if cur_f.shape[0] > max_faces:
        stride = max(1, cur_f.shape[0] // target_faces)
        cur_f = cur_f[::stride]
    return cur_v, cur_f, cur_c


def _look_at_rotation(view_dir: np.ndarray) -> np.ndarray:
    """Build world-to-camera rotation matrix placing camera along ``view_dir`` looking at origin.

    Uses OpenCV camera axes (+X right, +Y down, +Z forward from camera to origin).
    """
    forward = -view_dir.astype(np.float64)
    forward /= float(np.linalg.norm(forward))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.99:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= float(np.linalg.norm(right))
    down = np.cross(forward, right)
    return np.stack([right, down, forward], axis=0).astype(np.float32)


def render_cad_templates(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    *,
    vertex_colors: np.ndarray | None = None,
    mesh_path: Path | str | None = None,
    num_views: int = 42,
    num_inplane_rotations: int = DEFAULT_NUM_INPLANE_ROTATIONS,
    image_size: int = 224,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Render shaded multi-view RGB images and silhouettes of a CAD mesh on CPU.

    Uses a vectorized depth-sorted painter's algorithm with two-sided Lambertian shading,
    ``cv2.fillConvexPoly`` for solid-colored triangles, and OpenCV affine UV warping for
    textured submeshes when ``mesh_path`` supplies PBR/material textures. Applies a dark-albedo
    luminance guard so uniformly near-black meshes fall back to neutral shaded gray while
    high-contrast textured meshes preserve labels and surface markings. Meshes exceeding
    ``MAX_RENDER_FACES`` (15,000) faces are decimated via voxel vertex clustering.

    Args:
        vertices_mm: Mesh vertex coordinates in millimeters, shape ``(N, 3)``.
        faces: Triangle vertex indices, shape ``(F, 3)``.
        vertex_colors: Optional per-vertex RGB colors, shape ``(N, 3)`` (uint8 ``[0, 255]`` or
            float ``[0, 1]``/``[0, 255]``). Defaults to neutral shaded light gray.
        mesh_path: Optional path to the original CAD asset (``.glb``, ``.gltf``, ``.obj``,
            ``.ply``) for loading UV textures and material colors via lazy ``trimesh`` import.
        num_views: Number of viewpoints to render (42 uses icosphere subdivision 1).
        num_inplane_rotations: Number of uniform in-plane roll augmentations per viewpoint
            (default ``4`` for ``0/90/180/270`` degrees via ``np.rot90``).
        image_size: Square output image resolution in pixels.

    Returns:
        Tuple ``(rgb_uint8 [V*R, H, W, 3], masks_bool [V*R, H, W], extents_m [3], diameter_m)``.

    Raises:
        ValueError: If inputs have invalid shapes or ``num_views`` / ``num_inplane_rotations`` /
            ``image_size`` < 1.
    """
    if num_views < 1:
        raise ValueError(f"num_views must be >= 1, got {num_views}")
    if num_inplane_rotations < 1:
        raise ValueError(f"num_inplane_rotations must be >= 1, got {num_inplane_rotations}")
    if image_size < 1:
        raise ValueError(f"image_size must be >= 1, got {image_size}")

    verts_raw = np.asarray(vertices_mm, dtype=np.float32)
    faces_raw = np.asarray(faces, dtype=np.int32)
    if verts_raw.ndim != 2 or verts_raw.shape[1] != 3 or verts_raw.shape[0] == 0:
        raise ValueError(f"vertices_mm must have shape (N>0, 3), got {verts_raw.shape}")
    if faces_raw.ndim != 2 or faces_raw.shape[1] != 3 or faces_raw.shape[0] == 0:
        raise ValueError(f"faces must have shape (F>0, 3), got {faces_raw.shape}")

    colors_norm = _normalize_vertex_colors(vertex_colors, verts_raw.shape[0])

    # Compute exact extents and diameter from the full-resolution mesh before any decimation.
    verts_m = verts_raw.astype(np.float64) * 1e-3
    extents_m, diameter_m = _compute_mesh_extents_and_diameter(verts_m)

    total_views = num_views * num_inplane_rotations
    submeshes = (
        _load_submeshes_from_path(mesh_path, verts_raw) if mesh_path is not None else None
    )
    if submeshes is None:
        vmin = verts_raw.min(axis=0)
        vmax = verts_raw.max(axis=0)
        center = 0.5 * (vmin + vmax)
        centered_v = (verts_raw - center).astype(np.float32)
        submeshes = [
            _RenderSubmesh(
                vertices=centered_v,
                faces=faces_raw,
                vertex_colors=colors_norm,
                base_rgb=None if colors_norm is not None else DEFAULT_CAD_GRAY_RGB.copy(),
            )
        ]

    # Guard against uniformly near-black meshes collapsing to black-on-black silhouettes.
    has_explicit_appearance = any(
        sub.texture_rgb is not None
        or sub.vertex_colors is not None
        or sub.face_colors is not None
        or (sub.base_rgb is not None and not np.allclose(sub.base_rgb, DEFAULT_CAD_GRAY_RGB))
        for sub in submeshes
    )
    if has_explicit_appearance:
        submeshes = _apply_luminance_guard(submeshes)

    total_raw_faces = sum(sub.faces.shape[0] for sub in submeshes)
    textures: list[np.ndarray] = []
    face_tex_id: np.ndarray | None = None
    face_uv_px: np.ndarray | None = None

    if total_raw_faces > MAX_RENDER_FACES:
        # Huge mesh: bake appearance into vertex colors and decimate via voxel vertex clustering.
        all_verts_list: list[np.ndarray] = []
        all_faces_list: list[np.ndarray] = []
        all_vc_list: list[np.ndarray] = []
        all_neutral = all(
            sub.texture_rgb is None
            and sub.vertex_colors is None
            and sub.face_colors is None
            and (sub.base_rgb is None or np.allclose(sub.base_rgb, DEFAULT_CAD_GRAY_RGB))
            for sub in submeshes
        )
        v_offset = 0
        for sub in submeshes:
            all_verts_list.append(sub.vertices)
            all_faces_list.append(sub.faces + v_offset)
            if not all_neutral:
                all_vc_list.append(_bake_submesh_vertex_colors(sub))
            v_offset += sub.vertices.shape[0]
        cat_v = np.concatenate(all_verts_list, axis=0)
        cat_f = np.concatenate(all_faces_list, axis=0).astype(np.int32, copy=False)
        cat_c = None if all_neutral else np.concatenate(all_vc_list, axis=0).astype(np.float32, copy=False)
        render_v, render_f, render_c = _decimate_by_vertex_clustering(cat_v, cat_f, cat_c)
        face_base_rgb_all = (
            (render_c[render_f[:, 0]] + render_c[render_f[:, 1]] + render_c[render_f[:, 2]]) / 3.0
            if render_c is not None
            else np.broadcast_to(DEFAULT_CAD_GRAY_RGB[None, :], (render_f.shape[0], 3)).copy()
        )
    else:
        all_verts_list = []
        all_faces_list = []
        face_rgb_list: list[np.ndarray] = []
        face_tex_id_list: list[np.ndarray] = []
        face_uv_px_list: list[np.ndarray] = []
        v_offset = 0

        for sub in submeshes:
            num_f = sub.faces.shape[0]
            all_verts_list.append(sub.vertices)
            all_faces_list.append(sub.faces + v_offset)

            if sub.texture_rgb is not None and sub.uv is not None:
                tex_idx = len(textures)
                textures.append(sub.texture_rgb)
                th, tw = sub.texture_rgb.shape[:2]
                tri_uv = sub.uv[sub.faces]  # (F, 3, 2)
                uv_px = np.empty((num_f, 3, 2), dtype=np.float32)
                uv_px[:, :, 0] = tri_uv[:, :, 0] * float(max(tw - 1, 1))
                uv_px[:, :, 1] = (1.0 - tri_uv[:, :, 1]) * float(max(th - 1, 1))
                centroid_uv = tri_uv.mean(axis=1)
                face_rgb_list.append(_sample_texture_at_uv(sub.texture_rgb, centroid_uv))
                face_tex_id_list.append(np.full((num_f,), tex_idx, dtype=np.int32))
                face_uv_px_list.append(uv_px)
            else:
                if sub.vertex_colors is not None:
                    f_rgb = (
                        sub.vertex_colors[sub.faces[:, 0]]
                        + sub.vertex_colors[sub.faces[:, 1]]
                        + sub.vertex_colors[sub.faces[:, 2]]
                    ) / 3.0
                elif sub.face_colors is not None:
                    f_rgb = sub.face_colors
                else:
                    base = sub.base_rgb if sub.base_rgb is not None else DEFAULT_CAD_GRAY_RGB
                    f_rgb = np.broadcast_to(base[None, :], (num_f, 3)).copy()
                face_rgb_list.append(f_rgb.astype(np.float32, copy=False))
                face_tex_id_list.append(np.full((num_f,), -1, dtype=np.int32))
                face_uv_px_list.append(np.zeros((num_f, 3, 2), dtype=np.float32))
            v_offset += sub.vertices.shape[0]

        render_v = np.concatenate(all_verts_list, axis=0).astype(np.float32, copy=False)
        render_f = np.concatenate(all_faces_list, axis=0).astype(np.int32, copy=False)
        face_base_rgb_all = np.concatenate(face_rgb_list, axis=0).astype(np.float32, copy=False)
        if textures:
            face_tex_id = np.concatenate(face_tex_id_list, axis=0)
            face_uv_px = np.concatenate(face_uv_px_list, axis=0)

    radii = np.linalg.norm(render_v, axis=1)
    radius = float(radii.max())
    if radius <= 1e-9:
        rgb_empty = np.zeros((total_views, image_size, image_size, 3), dtype=np.uint8)
        masks_empty = np.zeros((total_views, image_size, image_size), dtype=bool)
        return rgb_empty, masks_empty, extents_m, diameter_m

    # Precompute per-face normals and base RGB colors once across all views.
    v0 = render_v[render_f[:, 0]]
    v1 = render_v[render_f[:, 1]]
    v2 = render_v[render_f[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    normal_lens = np.linalg.norm(face_normals, axis=1, keepdims=True)
    valid_face_mask = normal_lens[:, 0] > 1e-12
    if not np.all(valid_face_mask):
        render_f = render_f[valid_face_mask]
        face_normals = face_normals[valid_face_mask]
        normal_lens = normal_lens[valid_face_mask]
        v0 = v0[valid_face_mask]
        v1 = v1[valid_face_mask]
        v2 = v2[valid_face_mask]
        face_base_rgb = face_base_rgb_all[valid_face_mask]
        if face_tex_id is not None and face_uv_px is not None:
            face_tex_id = face_tex_id[valid_face_mask]
            face_uv_px = face_uv_px[valid_face_mask]
    else:
        face_base_rgb = face_base_rgb_all
    if render_f.shape[0] == 0:
        rgb_empty = np.zeros((total_views, image_size, image_size, 3), dtype=np.uint8)
        masks_empty = np.zeros((total_views, image_size, image_size), dtype=bool)
        return rgb_empty, masks_empty, extents_m, diameter_m

    face_normals = (face_normals / normal_lens).astype(np.float32)
    face_centers = ((v0 + v1 + v2) / 3.0).astype(np.float32)

    # Check if the mesh is a closed outward- or inward-oriented solid so safe back-face culling
    # can cut rasterization work in half. Only cull when orientation consistency is strong.
    outward_dots = np.einsum("ij,ij->i", face_centers, face_normals)
    pos_frac = float(np.mean(outward_dots > 0.0))
    neg_frac = float(np.mean(outward_dots < 0.0))
    cull_backfaces = False
    if pos_frac > 0.95:
        cull_backfaces = True
    elif neg_frac > 0.95:
        face_normals = -face_normals
        cull_backfaces = True

    viewpoints = _select_viewpoints(num_views)
    cam_dist = 2.6 * radius
    focal = 0.43 * float(image_size) * math.sqrt(cam_dist * cam_dist - radius * radius) / radius
    half_img = 0.5 * float(image_size)

    rgb_out = np.zeros((num_views, image_size, image_size, 3), dtype=np.uint8)
    masks_out = np.zeros((num_views, image_size, image_size), dtype=bool)

    fill_convex = cv2.fillConvexPoly
    has_textures = bool(textures and face_tex_id is not None and face_uv_px is not None)

    for view_idx in range(num_views):
        rot = _look_at_rotation(viewpoints[view_idx])
        v_cam = render_v @ rot.T
        z_v = v_cam[:, 2] + cam_dist
        inv_z = focal / np.maximum(z_v, 1e-6)
        u_v = v_cam[:, 0] * inv_z + half_img
        v_coord = v_cam[:, 1] * inv_z + half_img
        uv_i32 = np.empty((render_v.shape[0], 2), dtype=np.int32)
        uv_i32[:, 0] = np.rint(u_v).astype(np.int32)
        uv_i32[:, 1] = np.rint(v_coord).astype(np.int32)
        uv_f32: np.ndarray | None = None
        if has_textures:
            uv_f32 = np.empty((render_v.shape[0], 2), dtype=np.float32)
            uv_f32[:, 0] = u_v
            uv_f32[:, 1] = v_coord

        n_cam = face_normals @ rot.T
        c_cam = face_centers @ rot.T
        c_cam[:, 2] += cam_dist
        z_face = c_cam[:, 2]
        cam_dots = np.einsum("ij,ij->i", n_cam, c_cam)

        if cull_backfaces:
            # Perspective back-face test: dot(n_cam, face_center_cam) < 0 means front-facing.
            # Keep a small positive grazing margin (0.08 * cam_dist) so silhouettes and recessed
            # inward-facing walls remain watertight under perspective projection.
            visible = cam_dots < (0.08 * cam_dist)
            vis_idx = np.nonzero(visible)[0]
        else:
            vis_idx = np.arange(render_f.shape[0], dtype=np.int64)

        if vis_idx.size == 0:
            continue

        # Sort visible triangles far-to-near (largest z first) for painter's algorithm.
        order = vis_idx[np.argsort(-z_face[vis_idx], kind="mergesort")]

        n_vis = n_cam[order]
        # Flip normals pointing away from the camera for two-sided Lambertian shading.
        away = cam_dots[order] > 0.0
        if np.any(away):
            n_vis = n_vis.copy()
            n_vis[away] = -n_vis[away]

        key_diff = np.clip(n_vis @ _KEY_LIGHT_DIR, 0.0, 1.0)
        fill_diff = np.clip(n_vis @ _FILL_LIGHT_DIR, 0.0, 1.0)
        shade = np.clip(
            _AMBIENT_STRENGTH + _KEY_STRENGTH * key_diff + _FILL_STRENGTH * fill_diff,
            0.0,
            1.15,
        )
        tri_colors = np.clip(
            np.rint(face_base_rgb[order] * shade[:, None]), 0.0, 255.0
        ).astype(np.uint8)

        ordered_faces = render_f[order]
        tris_pts = uv_i32[ordered_faces]  # (K, 3, 2) int32
        # Skip degenerate zero-area projected triangles.
        dx1 = tris_pts[:, 1, 0] - tris_pts[:, 0, 0]
        dy1 = tris_pts[:, 1, 1] - tris_pts[:, 0, 1]
        dx2 = tris_pts[:, 2, 0] - tris_pts[:, 0, 0]
        dy2 = tris_pts[:, 2, 1] - tris_pts[:, 0, 1]
        non_zero_area = (dx1 * dy2 - dy1 * dx2) != 0
        tris_pts = tris_pts[non_zero_area]
        tri_colors = tri_colors[non_zero_area]
        if tris_pts.shape[0] == 0:
            continue

        rgba = np.zeros((image_size, image_size, 4), dtype=np.uint8)
        colors_rgba = np.empty((tri_colors.shape[0], 4), dtype=np.uint8)
        colors_rgba[:, :3] = tri_colors
        colors_rgba[:, 3] = 255
        colors_list = colors_rgba.tolist()

        if not has_textures:
            for pts, col in zip(tris_pts, colors_list, strict=True):
                fill_convex(rgba, pts, col)
        else:
            assert face_tex_id is not None and face_uv_px is not None and uv_f32 is not None
            order_kept = order[non_zero_area]
            vis_tex_ids = face_tex_id[order_kept].tolist()
            vis_uv_px = face_uv_px[order_kept]
            vis_pts_f32 = uv_f32[ordered_faces[non_zero_area]]
            vis_shade = shade[non_zero_area].tolist()
            for idx_k, tex_id in enumerate(vis_tex_ids):
                if tex_id < 0:
                    fill_convex(rgba, tris_pts[idx_k], colors_list[idx_k])
                else:
                    _draw_textured_triangle(
                        rgba,
                        tris_pts[idx_k],
                        vis_pts_f32[idx_k],
                        vis_uv_px[idx_k],
                        textures[tex_id],
                        float(vis_shade[idx_k]),
                        colors_list[idx_k],
                        image_size,
                    )

        rgb_out[view_idx] = rgba[:, :, :3]
        masks_out[view_idx] = rgba[:, :, 3] > 0

    rgb_final, masks_final = _expand_inplane_rotations(rgb_out, masks_out, num_inplane_rotations)
    return rgb_final, masks_final, extents_m, diameter_m


def compute_cad_sha256(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    *,
    vertex_colors: np.ndarray | None = None,
    mesh_path: Path | str | None = None,
    num_views: int = 42,
    num_inplane_rotations: int = DEFAULT_NUM_INPLANE_ROTATIONS,
    patch_grid: int = 16,
    descriptor_id: str = "",
    precision: str = "",
) -> str:
    """Compute a deterministic SHA-256 hex digest from CAD geometry, appearance, and bank params.

    Args:
        vertices_mm: Mesh vertex coordinates in millimeters, shape ``(N, 3)``.
        faces: Triangle vertex indices, shape ``(F, 3)``.
        vertex_colors: Optional per-vertex RGB colors, shape ``(N, 3)``.
        mesh_path: Optional path to the source CAD asset whose file bytes are hashed when present.
        num_views: Number of rendered viewpoints.
        num_inplane_rotations: Number of in-plane roll augmentations per viewpoint.
        patch_grid: Side length of the DINOv2 patch grid.
        descriptor_id: Optional identifier/fingerprint of the descriptor model or plan file.
        precision: Optional inference precision string (e.g., ``"fp16"``, ``"fp32"``).

    Returns:
        Deterministic 64-character lowercase SHA-256 hex digest.
    """
    hasher = hashlib.sha256()
    hasher.update(TEMPLATE_CACHE_VERSION)
    desc_bytes = descriptor_id.encode("utf-8")
    prec_bytes = precision.encode("utf-8")
    hasher.update(
        f"|v={num_views}|r={num_inplane_rotations}|p={patch_grid}|dlen={len(desc_bytes)}|".encode(
            "ascii"
        )
    )
    hasher.update(desc_bytes)
    hasher.update(f"|plen={len(prec_bytes)}|".encode("ascii"))
    hasher.update(prec_bytes)
    hasher.update(b"|")

    verts_c = np.ascontiguousarray(vertices_mm, dtype=np.float32)
    faces_c = np.ascontiguousarray(faces, dtype=np.int32)
    hasher.update(f"verts:{verts_c.shape}|".encode("ascii"))
    hasher.update(verts_c.tobytes())
    hasher.update(f"faces:{faces_c.shape}|".encode("ascii"))
    hasher.update(faces_c.tobytes())

    if vertex_colors is not None:
        colors_c = np.ascontiguousarray(vertex_colors, dtype=np.float32)
        hasher.update(f"colors:{colors_c.shape}|".encode("ascii"))
        hasher.update(colors_c.tobytes())
    else:
        hasher.update(b"nocolors")

    if mesh_path is not None:
        path = Path(mesh_path)
        if path.is_file():
            file_hasher = hashlib.sha256()
            file_size = 0
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    file_size += len(chunk)
                    file_hasher.update(chunk)
            hasher.update(
                f"|meshfile:{file_size}:{file_hasher.hexdigest()}".encode("ascii")
            )
        else:
            hasher.update(b"|nomeshfile")
    else:
        hasher.update(b"|nomeshfile")

    return hasher.hexdigest()


def _cache_file_path(cache_dir: Path, cad_key: str, cad_sha256: str) -> Path:
    """Build a safe filesystem path for a cached template bank."""
    safe_key = _SAFE_KEY_RE.sub("_", cad_key).strip("._-") or "cad"
    return cache_dir / f"{safe_key}_{cad_sha256[:16]}.npz"


def _try_load_cached_bank(
    cache_path: Path,
    expected_sha256: str,
    *,
    num_views: int,
    num_inplane_rotations: int,
    patch_grid: int,
) -> CadTemplateBank | None:
    """Load and validate a cached ``CadTemplateBank`` from disk, returning ``None`` on miss."""
    if not cache_path.is_file():
        return None
    try:
        with cache_path.open("rb") as fh, np.load(fh, allow_pickle=False) as data:
            stored_sha = str(data["cad_sha256"].item())
            if stored_sha != expected_sha256:
                return None
            cls_tokens = np.asarray(data["cls_tokens"], dtype=np.float32)
            patch_tokens = np.asarray(data["patch_tokens"], dtype=np.float32)
            patch_fg_masks = np.asarray(data["patch_fg_masks"], dtype=bool)
            extents_m = np.asarray(data["extents_m"], dtype=np.float32)
            diameter_m = float(data["diameter_m"].item())
            template_areas = np.asarray(data["template_areas"], dtype=np.float32)
            template_aspect_ratios = np.asarray(data["template_aspect_ratios"], dtype=np.float32)
            template_fill_ratios = np.asarray(data["template_fill_ratios"], dtype=np.float32)
            template_proj_extents_m = np.asarray(data["template_proj_extents_m"], dtype=np.float32)
            stored_rolls = int(data["num_inplane_rotations"].item())
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, zlib.error, EOFError) as exc:
        logger.warning("Ignoring corrupt CAD template cache %s: %s", cache_path, exc)
        return None

    expected_patches = patch_grid * patch_grid
    if (
        cls_tokens.ndim != 2
        or cls_tokens.shape[0] != num_views
        or cls_tokens.shape[1] == 0
        or patch_tokens.ndim != 3
        or patch_tokens.shape[:2] != (num_views, expected_patches)
        or cls_tokens.shape[1] != patch_tokens.shape[2]
        or patch_fg_masks.shape != (num_views, expected_patches)
        or extents_m.shape != (3,)
        or template_areas.shape != (num_views,)
        or template_aspect_ratios.shape != (num_views,)
        or template_fill_ratios.shape != (num_views,)
        or template_proj_extents_m.shape != (num_views, 2)
        or stored_rolls != num_inplane_rotations
    ):
        logger.warning("Ignoring shape-mismatched CAD template cache %s", cache_path)
        return None

    return CadTemplateBank(
        cad_sha256=stored_sha,
        cls_tokens=cls_tokens,
        patch_tokens=patch_tokens,
        patch_fg_masks=patch_fg_masks,
        extents_m=extents_m,
        diameter_m=diameter_m,
        template_areas=template_areas,
        template_aspect_ratios=template_aspect_ratios,
        template_fill_ratios=template_fill_ratios,
        template_proj_extents_m=template_proj_extents_m,
        num_inplane_rotations=stored_rolls,
    )


def _save_cached_bank(cache_path: Path, bank: CadTemplateBank) -> None:
    """Best-effort atomic persistence of a ``CadTemplateBank`` as a compressed ``.npz`` archive."""
    tmp_path: Path | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".tmp_cad_bank_",
            suffix=".npz",
            dir=str(cache_path.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        num_views = int(bank.cls_tokens.shape[0])
        aspect_ratios = (
            bank.template_aspect_ratios
            if bank.template_aspect_ratios is not None
            else np.ones((num_views,), dtype=np.float32)
        )
        fill_ratios = (
            bank.template_fill_ratios
            if bank.template_fill_ratios is not None
            else np.ones((num_views,), dtype=np.float32)
        )
        proj_extents = (
            bank.template_proj_extents_m
            if bank.template_proj_extents_m is not None
            else np.zeros((num_views, 2), dtype=np.float32)
        )
        np.savez_compressed(
            tmp_path,
            cad_sha256=np.array(bank.cad_sha256),
            cls_tokens=bank.cls_tokens,
            patch_tokens=bank.patch_tokens,
            patch_fg_masks=bank.patch_fg_masks,
            extents_m=bank.extents_m,
            diameter_m=np.array(bank.diameter_m, dtype=np.float64),
            template_areas=bank.template_areas,
            template_aspect_ratios=aspect_ratios,
            template_fill_ratios=fill_ratios,
            template_proj_extents_m=proj_extents,
            num_inplane_rotations=np.array(bank.num_inplane_rotations, dtype=np.int32),
        )
        os.replace(tmp_path, cache_path)
    except OSError as exc:
        logger.warning(
            "Failed to save CAD template cache %s (continuing in-memory): %s",
            cache_path,
            exc,
        )
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def build_or_load_template_bank(
    cad_key: str,
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    encode_crops_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    cache_dir: Path | None = None,
    vertex_colors: np.ndarray | None = None,
    mesh_path: Path | str | None = None,
    num_views: int = 42,
    num_inplane_rotations: int = DEFAULT_NUM_INPLANE_ROTATIONS,
    patch_grid: int = 16,
    descriptor_id: str = "",
    precision: str = "",
) -> CadTemplateBank:
    """Build or load a cached multi-view DINOv2 template bank for a CAD model.

    Computes a deterministic SHA-256 hash of the mesh geometry, optional appearance/mesh file,
    roll count, and descriptor configuration. If ``cache_dir`` contains a matching compressed
    ``.npz`` archive, it is loaded directly without rendering or running ``encode_crops_fn``.
    Otherwise, renders ``num_views * num_inplane_rotations`` shaded templates, tightly crops and
    ImageNet-normalizes them to ``224x224``, encodes them in batches of at most 64 via
    ``encode_crops_fn``, validates descriptor shapes, and best-effort saves the cache if
    ``cache_dir`` is provided.

    Args:
        cad_key: Human-readable identifier for the CAD object (used in cache filenames).
        vertices_mm: Mesh vertices in millimeters, shape ``(N, 3)``.
        faces: Triangle indices, shape ``(F, 3)``.
        encode_crops_fn: Callable mapping ``float32[B, 3, 224, 224]`` to
            ``(cls_tokens [B, D], patch_tokens [B, P, D])``.
        cache_dir: Optional directory for compressed ``.npz`` template cache files.
        vertex_colors: Optional per-vertex RGB colors, shape ``(N, 3)``.
        mesh_path: Optional path to the source CAD asset for UV texture / material rendering.
        num_views: Number of rendered viewpoints.
        num_inplane_rotations: Number of uniform in-plane roll augmentations per viewpoint.
        patch_grid: Side length of the DINOv2 patch grid (16 for ViT-S/14 at 224x224).
        descriptor_id: Optional identifier/fingerprint of the descriptor model or plan file.
        precision: Optional inference precision string (e.g., ``"fp16"``, ``"fp32"``).

    Returns:
        Populated ``CadTemplateBank`` with L2-normalized CLS and patch tokens.

    Raises:
        ValueError: If ``patch_grid < 1``, ``num_inplane_rotations < 1``, or ``encode_crops_fn``
            returns mismatched shapes.
    """
    if patch_grid < 1:
        raise ValueError(f"patch_grid must be >= 1, got {patch_grid}")
    if num_inplane_rotations < 1:
        raise ValueError(f"num_inplane_rotations must be >= 1, got {num_inplane_rotations}")

    total_templates = num_views * num_inplane_rotations
    cad_sha256 = compute_cad_sha256(
        vertices_mm,
        faces,
        vertex_colors=vertex_colors,
        mesh_path=mesh_path,
        num_views=num_views,
        num_inplane_rotations=num_inplane_rotations,
        patch_grid=patch_grid,
        descriptor_id=descriptor_id,
        precision=precision,
    )

    cache_path: Path | None = None
    if cache_dir is not None:
        cache_path = _cache_file_path(Path(cache_dir), cad_key, cad_sha256)
        cached = _try_load_cached_bank(
            cache_path,
            cad_sha256,
            num_views=total_templates,
            num_inplane_rotations=num_inplane_rotations,
            patch_grid=patch_grid,
        )
        if cached is not None:
            return cached

    crop_size = 224
    rgb_views, mask_views, extents_m, diameter_m = render_cad_templates(
        vertices_mm,
        faces,
        vertex_colors=vertex_colors,
        mesh_path=mesh_path,
        num_views=num_views,
        num_inplane_rotations=num_inplane_rotations,
        image_size=crop_size,
    )
    template_areas = mask_views.mean(axis=(1, 2)).astype(np.float32)
    template_aspect_ratios = np.empty((total_templates,), dtype=np.float32)
    template_fill_ratios = np.empty((total_templates,), dtype=np.float32)
    for idx in range(total_templates):
        ar_i, fill_i, _ = compute_mask_shape_stats(mask_views[idx])
        template_aspect_ratios[idx] = ar_i
        template_fill_ratios[idx] = fill_i
    template_proj_extents_m = _compute_view_projected_extents_m(
        vertices_mm,
        num_views=num_views,
        num_inplane_rotations=num_inplane_rotations,
    )

    crops = np.empty((total_templates, 3, crop_size, crop_size), dtype=np.float32)
    patch_fg_masks = np.empty((total_templates, patch_grid * patch_grid), dtype=bool)
    for idx in range(total_templates):
        crop_chw, fg_mask = crop_and_normalize_masked_rgb(
            rgb_views[idx],
            mask_views[idx],
            None,
            crop_size=crop_size,
            patch_grid=patch_grid,
        )
        crops[idx] = crop_chw
        patch_fg_masks[idx] = fg_mask

    cls_batches: list[np.ndarray] = []
    patch_batches: list[np.ndarray] = []
    for start in range(0, total_templates, MAX_ENCODE_BATCH):
        batch = np.ascontiguousarray(crops[start : start + MAX_ENCODE_BATCH], dtype=np.float32)
        cls_b, patch_b = encode_crops_fn(batch)
        cls_batches.append(np.asarray(cls_b, dtype=np.float32))
        patch_batches.append(np.asarray(patch_b, dtype=np.float32))

    cls_tokens = l2_normalize(np.concatenate(cls_batches, axis=0), axis=-1)
    patch_tokens = l2_normalize(np.concatenate(patch_batches, axis=0), axis=-1)

    expected_patches = patch_grid * patch_grid
    if (
        cls_tokens.ndim != 2
        or cls_tokens.shape[0] != total_templates
        or cls_tokens.shape[1] == 0
        or patch_tokens.ndim != 3
        or patch_tokens.shape[:2] != (total_templates, expected_patches)
        or cls_tokens.shape[1] != patch_tokens.shape[2]
    ):
        raise ValueError(
            "encode_crops_fn returned incompatible descriptor shapes: "
            f"cls_tokens={cls_tokens.shape}, patch_tokens={patch_tokens.shape}; "
            f"expected cls_tokens=({total_templates}, D>0) and "
            f"patch_tokens=({total_templates}, {expected_patches}, D)"
        )

    bank = CadTemplateBank(
        cad_sha256=cad_sha256,
        cls_tokens=cls_tokens,
        patch_tokens=patch_tokens,
        patch_fg_masks=patch_fg_masks,
        extents_m=extents_m,
        diameter_m=diameter_m,
        template_areas=template_areas,
        template_aspect_ratios=template_aspect_ratios,
        template_fill_ratios=template_fill_ratios,
        template_proj_extents_m=template_proj_extents_m,
        num_inplane_rotations=num_inplane_rotations,
    )
    if cache_path is not None:
        _save_cached_bank(cache_path, bank)
    return bank
