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
MAX_RENDER_FACES: int = 5_000
DECIMATION_TARGET_FACES: int = 3_000
MAX_ENCODE_BATCH: int = 64
CROP_MARGIN_SCALE: float = 1.10
TEMPLATE_CACHE_VERSION: bytes = b"cad_template_bank_v1"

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
    """Encoded multi-view DINOv2 template descriptors and 3D size metadata for one CAD model.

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
    """

    cad_sha256: str
    cls_tokens: np.ndarray
    patch_tokens: np.ndarray
    patch_fg_masks: np.ndarray
    extents_m: np.ndarray
    diameter_m: float
    template_areas: np.ndarray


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
    num_views: int = 42,
    image_size: int = 224,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Render shaded multi-view RGB images and silhouettes of a CAD mesh on CPU.

    Uses a vectorized depth-sorted painter's algorithm with two-sided Lambertian shading and
    ``cv2.fillConvexPoly``. Meshes exceeding 15,000 faces are decimated via voxel vertex
    clustering so 42 views render well under 300 ms on CPU.

    Args:
        vertices_mm: Mesh vertex coordinates in millimeters, shape ``(N, 3)``.
        faces: Triangle vertex indices, shape ``(F, 3)``.
        vertex_colors: Optional per-vertex RGB colors, shape ``(N, 3)`` (uint8 ``[0, 255]`` or
            float ``[0, 1]``/``[0, 255]``). Defaults to neutral shaded light gray.
        num_views: Number of viewpoints to render (42 uses icosphere subdivision 1).
        image_size: Square output image resolution in pixels.

    Returns:
        Tuple ``(rgb_uint8 [V, H, W, 3], masks_bool [V, H, W], extents_m [3], diameter_m)``.

    Raises:
        ValueError: If inputs have invalid shapes or ``num_views`` / ``image_size`` < 1.
    """
    if num_views < 1:
        raise ValueError(f"num_views must be >= 1, got {num_views}")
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

    # Center mesh at bounding-box midpoint and normalize scale for rendering.
    vmin = verts_raw.min(axis=0)
    vmax = verts_raw.max(axis=0)
    center = 0.5 * (vmin + vmax)
    centered_v = (verts_raw - center).astype(np.float32)

    render_v, render_f, render_c = _decimate_by_vertex_clustering(
        centered_v, faces_raw, colors_norm
    )

    radii = np.linalg.norm(render_v, axis=1)
    radius = float(radii.max())
    if radius <= 1e-9:
        rgb_empty = np.zeros((num_views, image_size, image_size, 3), dtype=np.uint8)
        masks_empty = np.zeros((num_views, image_size, image_size), dtype=bool)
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
    if render_f.shape[0] == 0:
        rgb_empty = np.zeros((num_views, image_size, image_size, 3), dtype=np.uint8)
        masks_empty = np.zeros((num_views, image_size, image_size), dtype=bool)
        return rgb_empty, masks_empty, extents_m, diameter_m

    face_normals = (face_normals / normal_lens).astype(np.float32)
    face_centers = ((v0 + v1 + v2) / 3.0).astype(np.float32)

    if render_c is not None:
        face_base_rgb = (
            render_c[render_f[:, 0]] + render_c[render_f[:, 1]] + render_c[render_f[:, 2]]
        ) / 3.0
    else:
        face_base_rgb = np.broadcast_to(
            DEFAULT_CAD_GRAY_RGB[None, :], (render_f.shape[0], 3)
        ).copy()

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

        tris_pts = uv_i32[render_f[order]]  # (K, 3, 2) int32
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
        for pts, col in zip(tris_pts, colors_list, strict=True):
            fill_convex(rgba, pts, col)

        rgb_out[view_idx] = rgba[:, :, :3]
        masks_out[view_idx] = rgba[:, :, 3] > 0

    return rgb_out, masks_out, extents_m, diameter_m


def compute_cad_sha256(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    *,
    vertex_colors: np.ndarray | None = None,
    num_views: int = 42,
    patch_grid: int = 16,
    descriptor_id: str = "",
    precision: str = "",
) -> str:
    """Compute a deterministic SHA-256 hex digest from CAD geometry, colors, and bank params.

    Args:
        vertices_mm: Mesh vertex coordinates in millimeters, shape ``(N, 3)``.
        faces: Triangle vertex indices, shape ``(F, 3)``.
        vertex_colors: Optional per-vertex RGB colors, shape ``(N, 3)``.
        num_views: Number of rendered viewpoints.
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
        f"|v={num_views}|p={patch_grid}|dlen={len(desc_bytes)}|".encode("ascii")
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
        np.savez_compressed(
            tmp_path,
            cad_sha256=np.array(bank.cad_sha256),
            cls_tokens=bank.cls_tokens,
            patch_tokens=bank.patch_tokens,
            patch_fg_masks=bank.patch_fg_masks,
            extents_m=bank.extents_m,
            diameter_m=np.array(bank.diameter_m, dtype=np.float64),
            template_areas=bank.template_areas,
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
    num_views: int = 42,
    patch_grid: int = 16,
    descriptor_id: str = "",
    precision: str = "",
) -> CadTemplateBank:
    """Build or load a cached multi-view DINOv2 template bank for a CAD model.

    Computes a deterministic SHA-256 hash of the mesh geometry, optional vertex colors, and
    descriptor configuration. If ``cache_dir`` contains a matching compressed ``.npz`` archive,
    it is loaded directly without rendering or running ``encode_crops_fn``. Otherwise, renders
    ``num_views`` shaded templates, tightly crops and ImageNet-normalizes them to ``224x224``,
    encodes them in batches of at most 64 via ``encode_crops_fn``, validates descriptor shapes,
    and best-effort saves the cache if ``cache_dir`` is provided.

    Args:
        cad_key: Human-readable identifier for the CAD object (used in cache filenames).
        vertices_mm: Mesh vertices in millimeters, shape ``(N, 3)``.
        faces: Triangle indices, shape ``(F, 3)``.
        encode_crops_fn: Callable mapping ``float32[B, 3, 224, 224]`` to
            ``(cls_tokens [B, D], patch_tokens [B, P, D])``.
        cache_dir: Optional directory for compressed ``.npz`` template cache files.
        vertex_colors: Optional per-vertex RGB colors, shape ``(N, 3)``.
        num_views: Number of rendered viewpoints.
        patch_grid: Side length of the DINOv2 patch grid (16 for ViT-S/14 at 224x224).
        descriptor_id: Optional identifier/fingerprint of the descriptor model or plan file.
        precision: Optional inference precision string (e.g., ``"fp16"``, ``"fp32"``).

    Returns:
        Populated ``CadTemplateBank`` with L2-normalized CLS and patch tokens.

    Raises:
        ValueError: If ``patch_grid < 1`` or ``encode_crops_fn`` returns mismatched shapes.
    """
    if patch_grid < 1:
        raise ValueError(f"patch_grid must be >= 1, got {patch_grid}")

    cad_sha256 = compute_cad_sha256(
        vertices_mm,
        faces,
        vertex_colors=vertex_colors,
        num_views=num_views,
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
            num_views=num_views,
            patch_grid=patch_grid,
        )
        if cached is not None:
            return cached

    crop_size = 224
    rgb_views, mask_views, extents_m, diameter_m = render_cad_templates(
        vertices_mm,
        faces,
        vertex_colors=vertex_colors,
        num_views=num_views,
        image_size=crop_size,
    )
    template_areas = mask_views.mean(axis=(1, 2)).astype(np.float32)

    crops = np.empty((num_views, 3, crop_size, crop_size), dtype=np.float32)
    patch_fg_masks = np.empty((num_views, patch_grid * patch_grid), dtype=bool)
    for idx in range(num_views):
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
    for start in range(0, num_views, MAX_ENCODE_BATCH):
        batch = np.ascontiguousarray(crops[start : start + MAX_ENCODE_BATCH], dtype=np.float32)
        cls_b, patch_b = encode_crops_fn(batch)
        cls_batches.append(np.asarray(cls_b, dtype=np.float32))
        patch_batches.append(np.asarray(patch_b, dtype=np.float32))

    cls_tokens = l2_normalize(np.concatenate(cls_batches, axis=0), axis=-1)
    patch_tokens = l2_normalize(np.concatenate(patch_batches, axis=0), axis=-1)

    expected_patches = patch_grid * patch_grid
    if (
        cls_tokens.ndim != 2
        or cls_tokens.shape[0] != num_views
        or cls_tokens.shape[1] == 0
        or patch_tokens.ndim != 3
        or patch_tokens.shape[:2] != (num_views, expected_patches)
        or cls_tokens.shape[1] != patch_tokens.shape[2]
    ):
        raise ValueError(
            "encode_crops_fn returned incompatible descriptor shapes: "
            f"cls_tokens={cls_tokens.shape}, patch_tokens={patch_tokens.shape}; "
            f"expected cls_tokens=({num_views}, D>0) and "
            f"patch_tokens=({num_views}, {expected_patches}, D)"
        )

    bank = CadTemplateBank(
        cad_sha256=cad_sha256,
        cls_tokens=cls_tokens,
        patch_tokens=patch_tokens,
        patch_fg_masks=patch_fg_masks,
        extents_m=extents_m,
        diameter_m=diameter_m,
        template_areas=template_areas,
    )
    if cache_path is not None:
        _save_cached_bank(cache_path, bank)
    return bank
