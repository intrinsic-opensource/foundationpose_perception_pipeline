#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAD mesh loading, normalization, and vectorized perspective-correct z-buffer template rendering."""

from __future__ import annotations

import importlib.util
import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.distance import pdist

from foundationpose_perception_pipeline.config import DEFAULT_CAD_PROMPTED
from foundationpose_perception_pipeline.geometry import ensure_rgb_uint8, min_area_rect_extents
from foundationpose_perception_pipeline.inference.config import check_pos_int
from foundationpose_perception_pipeline.inference.models import DEFAULT_DINOV2_CROP_SIZE

logger = logging.getLogger(__name__)

_DEFAULT_SOLID_GRAY = np.array([205.0, 205.0, 205.0], dtype=np.float32)
_TRIMESH_DEFAULT_SIMPLE_DIFFUSE = np.array([102.0, 102.0, 102.0], dtype=np.float32)
_LIGHT_DIR_1 = np.array([-0.35, -0.45, -0.82], dtype=np.float32)
_LIGHT_DIR_1 /= float(np.linalg.norm(_LIGHT_DIR_1))
_LIGHT_DIR_2 = np.array([0.45, 0.30, -0.84], dtype=np.float32)
_LIGHT_DIR_2 /= float(np.linalg.norm(_LIGHT_DIR_2))
_SMALL_TRI_BBOX_PIXELS = 256
_ZBUF_EMPTY = np.uint64(0xFFFFFFFFFFFFFFFF)
_MISSING_TRIMESH_WARNED: list[bool] = [False]
_TRIMESH_SUFFIXES = frozenset({".glb", ".gltf", ".obj", ".ply"})


@dataclass(frozen=True)
class TemplateRenderSpec:
    """Rendering and template-cropping parameters defining a rendered CAD template bank."""

    num_views: int = 42
    num_inplane_rotations: int = 1
    image_size: int = DEFAULT_DINOV2_CROP_SIZE
    crop_size: int = DEFAULT_DINOV2_CROP_SIZE
    max_render_faces: int = 15000
    decimation_target_faces: int = 5000
    crop_padding: float = DEFAULT_CAD_PROMPTED.crop_padding
    patch_fg_threshold: float = DEFAULT_CAD_PROMPTED.patch_fg_threshold
    max_texture_side: int = DEFAULT_CAD_PROMPTED.max_texture_side
    dark_albedo_floor: float = DEFAULT_CAD_PROMPTED.dark_albedo_floor

    def __post_init__(self) -> None:
        for name in (
            "num_views",
            "num_inplane_rotations",
            "image_size",
            "crop_size",
            "max_render_faces",
            "decimation_target_faces",
            "max_texture_side",
        ):
            check_pos_int(name, getattr(self, name))


@dataclass(frozen=True)
class _RenderSubmesh:
    vertices: np.ndarray  # (N, 3) float32 centered meters (or mm before centering)
    faces: np.ndarray  # (F, 3) int32
    solid_color: np.ndarray | None = None  # (3,) float32 [0, 255]
    vertex_colors: np.ndarray | None = None  # (N, 3) float32 [0, 255]
    face_colors: np.ndarray | None = None  # (F, 3) float32 [0, 255]
    uv: np.ndarray | None = None  # (N, 2) float32
    texture: np.ndarray | None = None  # (Th, Tw, 3) uint8
    cull_backfaces: bool = True


def _linear_to_srgb_255(rgb_255: np.ndarray) -> np.ndarray:
    lin = np.clip(np.asarray(rgb_255, dtype=np.float32) / 255.0, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.maximum(lin, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(srgb * 255.0, 0.0, 255.0).astype(np.float32)


def _normalize_rgb(
    colors: object, *, expected_len: int | None = None, linear_srgb: bool = False
) -> np.ndarray | None:
    """Normalize a single RGB/RGBA color or ``(N, 3/4)`` array to float32 in ``[0, 255]``."""
    if colors is None:
        return None
    arr = np.asarray(colors)
    if expected_len is None:
        if arr.ndim != 1 or arr.shape[0] < 3:
            return None
        rgb_raw = arr[:3]
        rgb = rgb_raw.astype(np.float32, copy=False)
        if not np.all(np.isfinite(rgb)):
            return None
    else:
        if arr.ndim != 2 or arr.shape[0] != expected_len or arr.shape[1] < 3:
            return None
        rgb_raw = arr[:, :3]
        rgb = rgb_raw.astype(np.float32, copy=False)
        if not np.all(np.isfinite(rgb)):
            rgb = np.nan_to_num(rgb, nan=0.0, posinf=255.0, neginf=0.0)
    if np.issubdtype(rgb_raw.dtype, np.floating) and rgb.size > 0 and float(rgb.max()) <= 1.0:
        rgb = rgb * 255.0
    rgb = np.clip(rgb, 0.0, 255.0).astype(np.float32, copy=False)
    return _linear_to_srgb_255(rgb) if linear_srgb else rgb


def _texture_to_rgb_uint8(tex_img: Any, *, max_side: int) -> np.ndarray | None:
    if tex_img is None:
        return None
    try:
        if hasattr(tex_img, "convert"):
            pil_img = tex_img.convert("RGB")
            w, h = pil_img.size
            if w <= 0 or h <= 0:
                return None
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                pil_img = pil_img.resize(
                    (max(1, round(w * scale)), max(1, round(h * scale))),
                    Image.Resampling.BILINEAR,
                )
            return ensure_rgb_uint8(pil_img)
        arr = ensure_rgb_uint8(tex_img)
        if max(arr.shape[:2]) > max_side:
            h, w = arr.shape[:2]
            s = max_side / float(max(w, h))
            arr = cv2.resize(arr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(arr, dtype=np.uint8)
    except Exception:  # noqa: BLE001 -- malformed optional texture falls back to solid/vertex color
        return None


def _make_confined_resolver(base_dir: Path, trimesh_mod: Any, *, root_dir: Path | None = None) -> Any:
    """Build a ``trimesh`` resolver confined to ``root_dir`` (default ``base_dir``)."""
    resolved_base = base_dir.expanduser().resolve()
    resolved_root = resolved_base if root_dir is None else root_dir.expanduser().resolve()
    base_cls = getattr(getattr(trimesh_mod, "resolvers", None), "Resolver", object)

    class _ConfinedResolver(base_cls):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            self.base = resolved_base
            self.root = resolved_root

        def get(self, name: str) -> bytes:
            raw = str(name).strip()
            low = raw.lower()
            if (
                not raw
                or "\x00" in raw
                or low.startswith(("http://", "https://", "file://", "ftp://"))
                or Path(raw).is_absolute()
            ):
                raise ValueError(f"Blocked external or absolute mesh resource URI: {name!r}")
            try:
                candidate = (self.base / raw).resolve()
                if not candidate.is_relative_to(self.root):
                    raise ValueError(f"Mesh resource path escapes CAD directory: {name!r}")
                if not candidate.is_file():
                    raise ValueError(f"Mesh resource is not a regular file: {name!r}")
                return candidate.read_bytes()
            except ValueError:
                raise
            except (OSError, RuntimeError) as exc:
                raise ValueError(f"Cannot read mesh resource {name!r}: {exc}") from exc

        def write(self, name: str, data: bytes) -> None:
            raise PermissionError(f"Read-only mesh resolver cannot write {name!r}")

        def keys(self) -> list[str]:
            if not self.base.is_dir():
                return []
            names: list[str] = []
            for p in self.base.iterdir():
                try:
                    target = p.resolve()
                except (OSError, RuntimeError, ValueError):
                    continue
                if target.is_relative_to(self.root) and target.is_file():
                    names.append(p.name)
            return sorted(names)

        def namespaced(self, namespace: str) -> Any:
            try:
                sub = (self.base / namespace).resolve()
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"Invalid mesh resource namespace {namespace!r}: {exc}") from exc
            if not sub.is_relative_to(self.root):
                raise ValueError(f"Mesh resource namespace escapes CAD directory: {namespace!r}")
            return _make_confined_resolver(sub, trimesh_mod, root_dir=self.root)

    return _ConfinedResolver()


def _validate_mesh_arrays(verts: np.ndarray, faces: np.ndarray) -> str | None:
    """Return an error message if ``(verts, faces)`` is malformed, or ``None`` if valid."""
    if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        return f"Expected vertices (N, 3) and faces (F, 3), got {verts.shape}, {faces.shape}"
    if verts.shape[0] == 0 or faces.shape[0] == 0:
        return "CAD mesh must contain at least one vertex and one face"
    if not np.all(np.isfinite(verts)):
        return "CAD mesh vertices contain NaN or Inf values"
    if int(faces.min()) < 0 or int(faces.max()) >= verts.shape[0]:
        return f"CAD mesh face indices out of bounds for {verts.shape[0]} vertices"
    return None


def _extract_submesh(
    geom: Any,
    xform: np.ndarray,
    *,
    max_texture_side: int,
) -> _RenderSubmesh | None:
    raw_verts = getattr(geom, "vertices", None)
    raw_faces = getattr(geom, "faces", None)
    if raw_verts is None or raw_faces is None:
        return None
    verts = np.asarray(raw_verts, dtype=np.float64)
    faces = np.asarray(raw_faces, dtype=np.int32)
    if _validate_mesh_arrays(verts, faces) is not None or not np.all(np.isfinite(xform)):
        return None

    rot = xform[:3, :3]
    trans = xform[:3, 3]
    v_world = (verts @ rot.T + trans[None, :]).astype(np.float32)
    if float(np.linalg.det(rot)) < 0.0:
        faces = faces[:, [0, 2, 1]].copy()

    cull_backfaces = bool(getattr(geom, "is_volume", False))
    visual = getattr(geom, "visual", None)
    kind = str(getattr(visual, "kind", "") or "").lower()
    mat = getattr(visual, "material", None)
    is_pbr = mat is not None and type(mat).__name__.startswith("PBR")

    # 1. Texture + optional tint (do not dim textured PLY/OBJ by trimesh's [102,102,102] SimpleMaterial default).
    tex_img = None
    if mat is not None:
        tex_img = getattr(mat, "baseColorTexture", None)
        if tex_img is None:
            tex_img = getattr(mat, "image", None)
    tex_rgb = _texture_to_rgb_uint8(tex_img, max_side=max_texture_side)
    uv_raw = getattr(visual, "uv", None)
    uv = None
    if tex_rgb is not None and uv_raw is not None:
        uv_arr = np.asarray(uv_raw, dtype=np.float32)
        if uv_arr.ndim == 2 and uv_arr.shape == (verts.shape[0], 2) and np.all(np.isfinite(uv_arr)):
            uv = uv_arr

    tint = None
    if mat is not None:
        bcf = getattr(mat, "baseColorFactor", None)
        if bcf is not None:
            tint = _normalize_rgb(bcf, linear_srgb=is_pbr)
        else:
            diff = _normalize_rgb(getattr(mat, "diffuse", None), linear_srgb=False)
            if diff is not None and not (
                tex_rgb is not None and np.allclose(diff, _TRIMESH_DEFAULT_SIMPLE_DIFFUSE, atol=1.0)
            ):
                tint = diff

    if tex_rgb is not None and uv is not None:
        if tint is not None and not np.allclose(tint, 255.0, atol=1.0):
            tex_rgb = np.clip(np.rint(tex_rgb.astype(np.float32) * (tint / 255.0)), 0.0, 255.0).astype(np.uint8)
        return _RenderSubmesh(v_world, faces, uv=uv, texture=tex_rgb, cull_backfaces=cull_backfaces)

    # 2. Vertex colors (multiplying glTF baseColorFactor * COLOR_0 when both exist).
    vcols = _normalize_rgb(getattr(visual, "vertex_colors", None), expected_len=verts.shape[0]) if kind == "vertex" else None
    if vcols is not None:
        if tint is not None and not np.allclose(tint, 255.0, atol=1.0):
            vcols = np.clip(vcols * (tint / 255.0), 0.0, 255.0).astype(np.float32)
        return _RenderSubmesh(v_world, faces, vertex_colors=vcols, cull_backfaces=cull_backfaces)

    # 3. Face colors.
    if kind == "face":
        fcols = _normalize_rgb(getattr(visual, "face_colors", None), expected_len=faces.shape[0])
        if fcols is not None:
            return _RenderSubmesh(v_world, faces, face_colors=fcols, cull_backfaces=cull_backfaces)

    # 4. Solid material color (or default neutral gray).
    return _RenderSubmesh(
        v_world,
        faces,
        solid_color=tint if tint is not None else _DEFAULT_SOLID_GRAY.copy(),
        cull_backfaces=cull_backfaces,
    )


def resolve_trimesh_path(mesh_path: Path | None) -> Path | None:
    """Return the resolved path when ``mesh_path`` targets a supported ``trimesh`` file, else ``None``."""
    if mesh_path is None or mesh_path.suffix.lower() not in _TRIMESH_SUFFIXES:
        return None
    try:
        resolved = mesh_path.expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if resolved.is_file() and resolved.suffix.lower() in _TRIMESH_SUFFIXES:
        return resolved
    return None


def _load_render_submeshes_with_status(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    *,
    vertex_colors: np.ndarray | None = None,
    mesh_path: Path | None = None,
    max_texture_side: int = DEFAULT_CAD_PROMPTED.max_texture_side,
) -> tuple[list[_RenderSubmesh], bool]:
    """Load colored/textured submeshes via confined ``trimesh`` or fall back to raw arrays.

    Returns ``(submeshes, used_fallback)``, where ``used_fallback`` is ``True`` only when
    ``trimesh`` was expected to load a supported file and failed or returned no submeshes.
    """
    used_fallback = False
    resolved_mesh = resolve_trimesh_path(mesh_path) if vertex_colors is None else None
    if resolved_mesh is not None:
        try:
            import trimesh
        except ImportError as exc:
            try:
                installed = importlib.util.find_spec("trimesh") is not None
            except ValueError:
                installed = False
            if installed:
                used_fallback = True
                logger.warning(
                    "Falling back to raw geometry after trimesh import failed for %s: %s",
                    resolved_mesh.name,
                    exc,
                )
            elif not _MISSING_TRIMESH_WARNED[0] and resolved_mesh.suffix.lower() in {".glb", ".gltf", ".obj"}:
                logger.warning(
                    "Optional package `trimesh` is not installed; falling back to untextured mesh arrays for %s",
                    resolved_mesh.name,
                )
                _MISSING_TRIMESH_WARNED[0] = True
        else:
            try:
                resolver = _make_confined_resolver(resolved_mesh.parent, trimesh)
                loaded = trimesh.load(str(resolved_mesh), force="scene", resolver=resolver, process=False)
                subs: list[_RenderSubmesh] = []
                for node_name in loaded.graph.nodes_geometry:
                    xform, geom_name = loaded.graph[node_name]
                    geom = loaded.geometry.get(geom_name)
                    if geom is None:
                        continue
                    sub = _extract_submesh(
                        geom, np.asarray(xform, dtype=np.float64), max_texture_side=max_texture_side
                    )
                    if sub is not None:
                        subs.append(sub)
                if subs:
                    return subs, False
                used_fallback = True
                logger.warning(
                    "Falling back to raw geometry because trimesh produced no valid submeshes for %s",
                    resolved_mesh.name,
                )
            except Exception as exc:  # noqa: BLE001 -- fall back cleanly to raw vertices/faces
                used_fallback = True
                logger.warning(
                    "Falling back to raw geometry after trimesh load failed for %s: %s", resolved_mesh.name, exc
                )

    verts = np.asarray(vertices_mm, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.int32)
    err = _validate_mesh_arrays(verts, tris)
    if err is not None:
        raise ValueError(err)
    vcols = _normalize_rgb(vertex_colors, expected_len=verts.shape[0])
    return (
        [
            _RenderSubmesh(
                vertices=verts,
                faces=tris,
                vertex_colors=vcols,
                solid_color=None if vcols is not None else _DEFAULT_SOLID_GRAY.copy(),
                cull_backfaces=False,
            )
        ],
        used_fallback,
    )


def load_render_submeshes(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    *,
    vertex_colors: np.ndarray | None = None,
    mesh_path: Path | None = None,
    max_texture_side: int = DEFAULT_CAD_PROMPTED.max_texture_side,
) -> list[_RenderSubmesh]:
    """Load colored/textured submeshes via confined ``trimesh`` or fall back to raw arrays."""
    subs, _ = _load_render_submeshes_with_status(
        vertices_mm,
        faces,
        vertex_colors=vertex_colors,
        mesh_path=mesh_path,
        max_texture_side=max_texture_side,
    )
    return subs


def _barycentric(
    x: np.ndarray, y: np.ndarray, x0: Any, y0: Any, x1: Any, y1: Any, x2: Any, y2: Any, inv_denom: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) * inv_denom
    b1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) * inv_denom
    return b0, b1, 1.0 - b0 - b1


def _pack_z(z_px: np.ndarray, tri_id: np.ndarray | int, z_near: float, inv_z_span: float) -> np.ndarray:
    z_u32 = np.clip((z_px - z_near) * inv_z_span, 0.0, 1.0).astype(np.float64) * 4294967295.0
    tid_u64 = tri_id.astype(np.uint64) if isinstance(tri_id, np.ndarray) else np.uint64(tri_id)
    return (z_u32.astype(np.uint64) << np.uint64(32)) | tid_u64


def _rasterize_packed_z(
    x: np.ndarray,
    y: np.ndarray,
    x0: Any, y0: Any, x1: Any, y1: Any, x2: Any, y2: Any,
    inv_denom: Any,
    iz0: Any, iz1: Any, iz2: Any,
    tri_id: np.ndarray | int,
    z_near: float,
    inv_z_span: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(inside_mask, packed_z_u64)`` for sample coordinates inside a triangle, or ``None``."""
    b0, b1, b2 = _barycentric(x, y, x0, y0, x1, y1, x2, y2, inv_denom)
    inside = (b0 >= -1e-4) & (b1 >= -1e-4) & (b2 >= -1e-4)
    if not np.any(inside):
        return None
    if isinstance(iz0, np.ndarray):
        iz0, iz1, iz2 = iz0[inside], iz1[inside], iz2[inside]
    inv_z_px = b0[inside] * iz0 + b1[inside] * iz1 + b2[inside] * iz2
    z_px = 1.0 / np.maximum(inv_z_px, 1e-6)
    tid = tri_id[inside] if isinstance(tri_id, np.ndarray) else tri_id
    return inside, _pack_z(z_px, tid, z_near, inv_z_span)


def _sample_texture(texture: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    th, tw = texture.shape[:2]
    ux = np.zeros_like(u, dtype=np.int64) if tw == 1 else np.floor(u * tw).astype(np.int64) % tw
    vy = np.zeros_like(v, dtype=np.int64) if th == 1 else np.floor((1.0 - v) * th).astype(np.int64) % th
    return texture[vy, ux].astype(np.float32)


def _decimate_submesh(sub: _RenderSubmesh, target_faces: int) -> _RenderSubmesh:
    """Grid vertex-clustering decimation preserving vertex/solid colors and baked UVs."""
    if sub.faces.shape[0] <= target_faces:
        return sub
    verts = sub.vertices
    vcols = sub.vertex_colors
    if vcols is None and sub.texture is not None and sub.uv is not None:
        vcols = _sample_texture(sub.texture, sub.uv[:, 0], sub.uv[:, 1])
    elif vcols is None and sub.face_colors is not None:
        vcols = np.zeros_like(verts)
        counts = np.zeros((verts.shape[0], 1), dtype=np.float32)
        for corner in range(3):
            np.add.at(vcols, sub.faces[:, corner], sub.face_colors)
            np.add.at(counts[:, 0], sub.faces[:, corner], 1.0)
        vcols /= np.maximum(counts, 1.0)

    vmin = verts.min(axis=0)
    span = np.maximum(verts.max(axis=0) - vmin, 1e-6)
    # Iteratively scale grid bins so multi-shell / high-genus meshes actually land <= target_faces.
    bins = max(8, round((target_faces / 4.0) ** 0.5) + 2)
    best: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for _ in range(4):
        q = np.floor((verts - vmin) / span * bins).astype(np.int64)
        _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        cand_faces = inv[sub.faces].astype(np.int32)
        non_deg = (
            (cand_faces[:, 0] != cand_faces[:, 1])
            & (cand_faces[:, 1] != cand_faces[:, 2])
            & (cand_faces[:, 2] != cand_faces[:, 0])
        )
        cand_faces = cand_faces[non_deg]
        if cand_faces.shape[0] == 0:
            break
        # Deduplicate faces collapsed onto identical vertex triplets.
        _, uniq_idx = np.unique(np.sort(cand_faces, axis=1), axis=0, return_index=True)
        cand_faces = cand_faces[np.sort(uniq_idx)]
        best = (inv, counts, cand_faces)
        if cand_faces.shape[0] <= target_faces or bins <= 6:
            break
        ratio = math.sqrt(float(target_faces) / float(cand_faces.shape[0]))
        bins = max(6, min(bins - 1, math.floor(bins * ratio)))

    if best is None:
        return sub
    inv, counts, new_faces = best
    new_n = len(counts)
    new_verts = np.zeros((new_n, 3), dtype=np.float32)
    np.add.at(new_verts, inv, verts)
    new_verts /= counts[:, None].astype(np.float32)

    new_vcols = None
    if vcols is not None:
        new_vcols = np.zeros((new_n, 3), dtype=np.float32)
        np.add.at(new_vcols, inv, vcols)
        new_vcols /= counts[:, None].astype(np.float32)

    return _RenderSubmesh(
        vertices=new_verts,
        faces=new_faces,
        vertex_colors=new_vcols,
        solid_color=sub.solid_color if new_vcols is None else None,
        cull_backfaces=False,
    )


def _apply_monotonic_dark_albedo_lift(subs: list[_RenderSubmesh], floor: float) -> list[_RenderSubmesh]:
    """Monotonically lift very dark meshes so shading stays visible to DINOv2 without clipping highlights."""
    if floor <= 0.0:
        return subs
    luma_sum = 0.0
    weight_sum = 0.0
    for sub in subs:
        w = float(sub.faces.shape[0])
        if sub.texture is not None:
            mean_rgb = sub.texture.reshape(-1, 3).mean(axis=0)
        elif sub.vertex_colors is not None:
            mean_rgb = sub.vertex_colors.mean(axis=0)
        elif sub.face_colors is not None:
            mean_rgb = sub.face_colors.mean(axis=0)
        else:
            mean_rgb = sub.solid_color if sub.solid_color is not None else _DEFAULT_SOLID_GRAY
        luma = float(0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2])
        luma_sum += luma * w
        weight_sum += w
    if weight_sum <= 0.0 or (luma_sum / weight_sum) >= floor:
        return subs

    gain = (255.0 - floor) / 255.0
    lifted: list[_RenderSubmesh] = []
    for sub in subs:
        tex = (
            np.clip(np.rint(floor + sub.texture.astype(np.float32) * gain), 0.0, 255.0).astype(np.uint8)
            if sub.texture is not None
            else None
        )
        vcols = np.clip(floor + sub.vertex_colors * gain, 0.0, 255.0).astype(np.float32) if sub.vertex_colors is not None else None
        fcols = np.clip(floor + sub.face_colors * gain, 0.0, 255.0).astype(np.float32) if sub.face_colors is not None else None
        scol = np.clip(floor + sub.solid_color * gain, 0.0, 255.0).astype(np.float32) if sub.solid_color is not None else None
        lifted.append(replace(sub, solid_color=scol, vertex_colors=vcols, face_colors=fcols, texture=tex))
    return lifted


def icosphere_viewpoints(num_views: int = 42) -> np.ndarray:
    """Return ``(num_views, 3)`` unit camera directions on the sphere."""
    if num_views <= 0:
        raise ValueError(f"num_views must be positive, got {num_views}")
    if num_views in {12, 42, 162}:
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        verts = np.array(
            [
                [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
                [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
                [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
            ],
            dtype=np.float64,
        )
        verts /= np.linalg.norm(verts, axis=1, keepdims=True)
        faces = [
            (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
            (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
            (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
            (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
        ]
        subdivisions = {12: 0, 42: 1, 162: 2}[num_views]
        vlist = [v for v in verts]
        for _ in range(subdivisions):
            mid_cache: dict[tuple[int, int], int] = {}
            next_faces: list[tuple[int, int, int]] = []

            def _mid(a: int, b: int, cache: dict[tuple[int, int], int] = mid_cache) -> int:
                key = (a, b) if a < b else (b, a)
                if key not in cache:
                    m = vlist[a] + vlist[b]
                    m = m / float(np.linalg.norm(m))
                    cache[key] = len(vlist)
                    vlist.append(m)
                return cache[key]

            for a, b, c in faces:
                ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
                next_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
            faces = next_faces
        return np.asarray(vlist, dtype=np.float32)

    golden = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(num_views, dtype=np.float64)
    y = 1.0 - (idx + 0.5) * (2.0 / num_views)
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden * idx
    return np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=-1).astype(np.float32)


def _look_at_rotation(viewpoint: np.ndarray, roll_rad: float = 0.0) -> np.ndarray:
    """Build proper right-handed ``SO(3)`` world-to-camera rotation (+Z forward, +X right, +Y down)."""
    forward = -np.asarray(viewpoint, dtype=np.float64)
    forward /= max(float(np.linalg.norm(forward)), 1e-12)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(forward[2]) > 0.99 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    down = np.cross(forward, right)
    rot = np.stack([right, down, forward], axis=0)
    if roll_rad != 0.0:
        c, s = math.cos(roll_rad), math.sin(roll_rad)
        r_roll = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rot = r_roll @ rot
    return rot.astype(np.float32)


def compute_mesh_extents_and_diameter_m(vertices_mm: np.ndarray) -> tuple[np.ndarray, float]:
    """Return sorted PCA principal extents ``(3,)`` and bounding diameter in metres."""
    verts_m = np.asarray(vertices_mm, dtype=np.float64) * 0.001
    if verts_m.ndim != 2 or verts_m.shape[1] != 3 or verts_m.shape[0] == 0:
        return np.zeros((3,), dtype=np.float32), 0.0
    if not np.all(np.isfinite(verts_m)):
        raise ValueError("CAD vertices must be finite")
    centered = verts_m - verts_m.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, centered.shape[0])
    _, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    extents = np.sort(np.ptp(proj, axis=0)).astype(np.float32)
    if verts_m.shape[0] <= 512:
        diam = float(pdist(verts_m).max()) if verts_m.shape[0] >= 2 else 0.0
    else:
        rng = np.random.default_rng(0)
        sample = verts_m[rng.choice(verts_m.shape[0], size=512, replace=False)]
        diam = float(pdist(sample).max())
    return extents, diam


def _rasterize_view_zbuf(
    subs: list[_RenderSubmesh],
    rot: np.ndarray,
    cam_dist: float,
    focal: float,
    image_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one view with a vectorized perspective-correct per-pixel z-buffer."""
    h = w = int(image_size)
    cx = cy = 0.5 * image_size
    zbuf = np.full((h, w), _ZBUF_EMPTY, dtype=np.uint64)

    # Concatenate transformed geometry per submesh so one z-buffer resolves cross-submesh occlusion.
    all_v_cam: list[np.ndarray] = []
    all_uv_scr: list[np.ndarray] = []
    all_inv_z: list[np.ndarray] = []
    all_tri_v: list[np.ndarray] = []
    all_normals: list[np.ndarray] = []
    sub_offsets: list[tuple[int, int, _RenderSubmesh, np.ndarray]] = []  # (tri_start, tri_end, sub, orig_face_idx)
    z_near = max(cam_dist * 0.1, 1e-4)
    z_far = cam_dist * 2.5
    inv_z_span = 1.0 / max(z_far - z_near, 1e-6)

    tri_cursor = 0
    v_cursor = 0
    for sub in subs:
        v_cam = sub.vertices @ rot.T
        v_cam[:, 2] += cam_dist
        z = v_cam[:, 2]
        inv_z = 1.0 / np.maximum(z, 1e-5)
        u = focal * (v_cam[:, 0] * inv_z) + cx
        v = focal * (v_cam[:, 1] * inv_z) + cy
        uv_scr = np.stack([u, v], axis=-1).astype(np.float32)

        f = sub.faces
        p0 = v_cam[f[:, 0]]
        p1 = v_cam[f[:, 1]]
        p2 = v_cam[f[:, 2]]
        n_cam = np.cross(p1 - p0, p2 - p0)
        n_len = np.linalg.norm(n_cam, axis=1)
        valid = (z[f[:, 0]] > z_near) & (z[f[:, 1]] > z_near) & (z[f[:, 2]] > z_near) & (n_len > 1e-12)
        if sub.cull_backfaces:
            valid &= np.einsum("ij,ij->i", n_cam, p0) < 0.0

        s0 = uv_scr[f[:, 0]]
        s1 = uv_scr[f[:, 1]]
        s2 = uv_scr[f[:, 2]]
        area2 = (s1[:, 0] - s0[:, 0]) * (s2[:, 1] - s0[:, 1]) - (s1[:, 1] - s0[:, 1]) * (s2[:, 0] - s0[:, 0])
        valid &= np.abs(area2) > 1e-6

        keep_idx = np.flatnonzero(valid)
        if keep_idx.size == 0:
            continue

        f_kept = f[keep_idx]
        n_unit = (n_cam[keep_idx] / n_len[keep_idx, None]).astype(np.float32)
        # Flip normals facing away from camera on double-sided / open meshes so shading stays bright.
        away = np.einsum("ij,ij->i", n_unit, p0[keep_idx]) > 0.0
        n_unit[away] = -n_unit[away]

        all_v_cam.append(v_cam)
        all_uv_scr.append(uv_scr)
        all_inv_z.append(inv_z.astype(np.float32))
        all_tri_v.append(f_kept + v_cursor)
        all_normals.append(n_unit)
        sub_offsets.append((tri_cursor, tri_cursor + keep_idx.size, sub, keep_idx))
        tri_cursor += keep_idx.size
        v_cursor += v_cam.shape[0]

    if tri_cursor == 0:
        return (
            np.zeros((h, w, 3), dtype=np.uint8),
            np.zeros((h, w), dtype=bool),
            np.zeros((2,), dtype=np.float32),
        )

    v_cam_cat = np.concatenate(all_v_cam, axis=0)
    uv_scr_cat = np.concatenate(all_uv_scr, axis=0)
    inv_z_cat = np.concatenate(all_inv_z, axis=0)
    tris_cat = np.concatenate(all_tri_v, axis=0)
    normals_cat = np.concatenate(all_normals, axis=0)

    t0 = uv_scr_cat[tris_cat[:, 0]]
    t1 = uv_scr_cat[tris_cat[:, 1]]
    t2 = uv_scr_cat[tris_cat[:, 2]]
    iz0 = inv_z_cat[tris_cat[:, 0]]
    iz1 = inv_z_cat[tris_cat[:, 1]]
    iz2 = inv_z_cat[tris_cat[:, 2]]
    denom = (t1[:, 1] - t2[:, 1]) * (t0[:, 0] - t2[:, 0]) + (t2[:, 0] - t1[:, 0]) * (t0[:, 1] - t2[:, 1])
    inv_denom = 1.0 / np.where(np.abs(denom) > 1e-12, denom, 1e-12)

    min_x = np.maximum(0, np.floor(np.minimum(np.minimum(t0[:, 0], t1[:, 0]), t2[:, 0])).astype(np.int32))
    max_x = np.minimum(w - 1, np.ceil(np.maximum(np.maximum(t0[:, 0], t1[:, 0]), t2[:, 0])).astype(np.int32))
    min_y = np.maximum(0, np.floor(np.minimum(np.minimum(t0[:, 1], t1[:, 1]), t2[:, 1])).astype(np.int32))
    max_y = np.minimum(h - 1, np.ceil(np.maximum(np.maximum(t0[:, 1], t1[:, 1]), t2[:, 1])).astype(np.int32))

    bw = max_x - min_x + 1
    bh = max_y - min_y + 1
    in_screen = (bw > 0) & (bh > 0)
    area_bb = np.where(in_screen, bw * bh, 0)

    # Vectorized pass for all small triangles (covers ~98% of high-poly mesh triangles with zero Python loop).
    small_ids = np.flatnonzero(in_screen & (area_bb <= _SMALL_TRI_BBOX_PIXELS))
    if small_ids.size > 0:
        counts = area_bb[small_ids]
        total_px = int(counts.sum())
        tri_rep = np.repeat(small_ids, counts)
        # Compute local (dx, dy) inside each triangle's bounding box in one vectorized call.
        starts = np.cumsum(counts) - counts
        local_idx = np.arange(total_px, dtype=np.int32) - np.repeat(starts, counts)
        bw_rep = bw[tri_rep]
        px = min_x[tri_rep] + (local_idx % bw_rep)
        py = min_y[tri_rep] + (local_idx // bw_rep)
        fx_p = px.astype(np.float32) + 0.5
        fy_p = py.astype(np.float32) + 0.5

        hit = _rasterize_packed_z(
            fx_p, fy_p,
            t0[tri_rep, 0], t0[tri_rep, 1], t1[tri_rep, 0], t1[tri_rep, 1], t2[tri_rep, 0], t2[tri_rep, 1],
            inv_denom[tri_rep], iz0[tri_rep], iz1[tri_rep], iz2[tri_rep],
            tri_rep, z_near, inv_z_span,
        )
        if hit is not None:
            inside, packed = hit
            np.minimum.at(zbuf, (py[inside], px[inside]), packed)

    # Direct sliced update for the few large triangles (e.g. box faces / labels).
    large_ids = np.flatnonzero(in_screen & (area_bb > _SMALL_TRI_BBOX_PIXELS))
    for tid in large_ids.tolist():
        x_lo, x_hi = int(min_x[tid]), int(max_x[tid]) + 1
        y_lo, y_hi = int(min_y[tid]), int(max_y[tid]) + 1
        xx, yy = np.meshgrid(np.arange(x_lo, x_hi, dtype=np.float32) + 0.5, np.arange(y_lo, y_hi, dtype=np.float32) + 0.5)
        hit = _rasterize_packed_z(
            xx, yy,
            float(t0[tid, 0]), float(t0[tid, 1]), float(t1[tid, 0]), float(t1[tid, 1]),
            float(t2[tid, 0]), float(t2[tid, 1]), float(inv_denom[tid]),
            float(iz0[tid]), float(iz1[tid]), float(iz2[tid]),
            tid, z_near, inv_z_span,
        )
        if hit is not None:
            inside, packed = hit
            patch = zbuf[y_lo:y_hi, x_lo:x_hi]
            patch[inside] = np.minimum(patch[inside], packed)

    # Safeguard ultra-thin edge-on silhouettes: if no pixel center landed inside any triangle, stamp centroids.
    if not np.any(zbuf != _ZBUF_EMPTY):
        cx_tri = np.clip(np.rint((t0[:, 0] + t1[:, 0] + t2[:, 0]) / 3.0).astype(np.int32), 0, w - 1)
        cy_tri = np.clip(np.rint((t0[:, 1] + t1[:, 1] + t2[:, 1]) / 3.0).astype(np.int32), 0, h - 1)
        z_mid = (1.0 / np.maximum(iz0, 1e-6) + 1.0 / np.maximum(iz1, 1e-6) + 1.0 / np.maximum(iz2, 1e-6)) / 3.0
        np.minimum.at(zbuf, (cy_tri, cx_tri), _pack_z(z_mid, np.arange(tri_cursor, dtype=np.uint64), z_near, inv_z_span))

    mask = zbuf != _ZBUF_EMPTY
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    fg_y, fg_x = np.nonzero(mask)
    if fg_y.size == 0:
        return rgb, mask, np.zeros((2,), dtype=np.float32)

    win_tri = (zbuf[fg_y, fg_x] & np.uint64(0xFFFFFFFF)).astype(np.int32)
    b0_raw, b1_raw, _ = _barycentric(
        fg_x.astype(np.float32) + 0.5, fg_y.astype(np.float32) + 0.5,
        t0[win_tri, 0], t0[win_tri, 1], t1[win_tri, 0], t1[win_tri, 1], t2[win_tri, 0], t2[win_tri, 1],
        inv_denom[win_tri],
    )
    b0 = np.clip(b0_raw, 0.0, 1.0)
    b1 = np.clip(b1_raw, 0.0, 1.0)
    b2 = np.clip(1.0 - b0 - b1, 0.0, 1.0)
    # Perspective-correct barycentric weights for texture & vertex-color interpolation.
    pw0 = b0 * iz0[win_tri]
    pw1 = b1 * iz1[win_tri]
    pw2 = b2 * iz2[win_tri]
    pw_sum = np.maximum(pw0 + pw1 + pw2, 1e-8)
    w0, w1, w2 = pw0 / pw_sum, pw1 / pw_sum, pw2 / pw_sum

    win_n = normals_cat[win_tri]
    nd1 = np.maximum(0.0, win_n @ _LIGHT_DIR_1)
    nd2 = np.maximum(0.0, win_n @ _LIGHT_DIR_2)
    shade = np.clip(0.35 + 0.55 * nd1 + 0.20 * nd2, 0.25, 1.10)[:, None]

    albedo = np.empty((fg_y.size, 3), dtype=np.float32)
    for tri_start, tri_end, sub, orig_fidx in sub_offsets:
        sel = (win_tri >= tri_start) & (win_tri < tri_end)
        if not np.any(sel):
            continue
        local_f = sub.faces[orig_fidx[win_tri[sel] - tri_start]]
        if sub.texture is not None and sub.uv is not None:
            u_interp = w0[sel] * sub.uv[local_f[:, 0], 0] + w1[sel] * sub.uv[local_f[:, 1], 0] + w2[sel] * sub.uv[local_f[:, 2], 0]
            v_interp = w0[sel] * sub.uv[local_f[:, 0], 1] + w1[sel] * sub.uv[local_f[:, 1], 1] + w2[sel] * sub.uv[local_f[:, 2], 1]
            albedo[sel] = _sample_texture(sub.texture, u_interp, v_interp)
        elif sub.vertex_colors is not None:
            albedo[sel] = (
                w0[sel, None] * sub.vertex_colors[local_f[:, 0]]
                + w1[sel, None] * sub.vertex_colors[local_f[:, 1]]
                + w2[sel, None] * sub.vertex_colors[local_f[:, 2]]
            )
        elif sub.face_colors is not None:
            albedo[sel] = sub.face_colors[orig_fidx[win_tri[sel] - tri_start]]
        else:
            albedo[sel] = sub.solid_color if sub.solid_color is not None else _DEFAULT_SOLID_GRAY

    rgb[fg_y, fg_x] = np.clip(np.rint(albedo * shade), 0.0, 255.0).astype(np.uint8)

    # Projected camera-XY OBB extents (in same units as input submesh vertices).
    vis_xy = v_cam_cat[np.unique(tris_cat[np.unique(win_tri)])][:, :2].astype(np.float32)
    if vis_xy.shape[0] >= 3:
        proj_ext = np.array(min_area_rect_extents(vis_xy), dtype=np.float32)
    else:
        spans = np.ptp(vis_xy, axis=0) if vis_xy.shape[0] > 0 else np.zeros((2,), dtype=np.float32)
        proj_ext = np.sort(spans).astype(np.float32)
    return rgb, mask, proj_ext


def _render_cad_templates_with_status(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    *,
    spec: TemplateRenderSpec | None = None,
    vertex_colors: np.ndarray | None = None,
    mesh_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    cfg = spec or TemplateRenderSpec()
    num_views = cfg.num_views
    num_inplane_rotations = cfg.num_inplane_rotations
    image_size = cfg.image_size
    if num_views <= 0 or num_inplane_rotations <= 0 or image_size <= 0:
        raise ValueError("num_views, num_inplane_rotations, and image_size must be positive")

    subs, used_fallback = _load_render_submeshes_with_status(
        vertices_mm,
        faces,
        vertex_colors=vertex_colors,
        mesh_path=mesh_path,
        max_texture_side=cfg.max_texture_side,
    )

    # Center and convert to metres consistently using the input mesh's bounding scale.
    raw_verts_m = np.asarray(vertices_mm, dtype=np.float64) * 0.001
    raw_span_m = float(np.linalg.norm(np.ptp(raw_verts_m, axis=0))) if raw_verts_m.size else 1.0
    all_v = np.concatenate([s.vertices.astype(np.float64) for s in subs], axis=0)
    center = 0.5 * (all_v.min(axis=0) + all_v.max(axis=0))
    loaded_span = float(np.linalg.norm(all_v.max(axis=0) - all_v.min(axis=0)))
    unit_scale = (raw_span_m / loaded_span) if (loaded_span > 1e-9 and raw_span_m > 1e-9) else 0.001

    total_faces = sum(s.faces.shape[0] for s in subs)
    norm_subs: list[_RenderSubmesh] = []
    for s in subs:
        v_m = ((s.vertices.astype(np.float64) - center[None, :]) * unit_scale).astype(np.float32)
        sub_m = replace(s, vertices=v_m)
        if total_faces > cfg.max_render_faces:
            share = max(64, round(cfg.decimation_target_faces * (s.faces.shape[0] / total_faces)))
            sub_m = _decimate_submesh(sub_m, share)
        norm_subs.append(sub_m)

    norm_subs = _apply_monotonic_dark_albedo_lift(norm_subs, cfg.dark_albedo_floor)

    radius = max(float(np.linalg.norm(s.vertices, axis=1).max()) for s in norm_subs)
    if not math.isfinite(radius) or radius <= 1e-9:
        raise ValueError(f"Degenerate CAD mesh radius: {radius!r}")

    cam_dist = 2.6 * radius
    focal = 0.43 * float(image_size) * math.sqrt(cam_dist * cam_dist - radius * radius) / radius
    viewpoints = icosphere_viewpoints(num_views)
    rolls = [2.0 * math.pi * r / float(num_inplane_rotations) for r in range(num_inplane_rotations)]

    total_views = num_views * num_inplane_rotations
    rgb_out = np.zeros((total_views, image_size, image_size, 3), dtype=np.uint8)
    mask_out = np.zeros((total_views, image_size, image_size), dtype=bool)
    proj_out = np.zeros((total_views, 2), dtype=np.float32)

    idx = 0
    for vp in viewpoints:
        rot0 = _look_at_rotation(vp, roll_rad=0.0)
        rgb0, mask0, proj0 = _rasterize_view_zbuf(norm_subs, rot0, cam_dist, focal, image_size)
        for r_idx, roll_rad in enumerate(rolls):
            if r_idx == 0:
                rgb_v, mask_v, proj_v = rgb0, mask0, proj0
            elif (r_idx * 4) % num_inplane_rotations == 0:
                # Fast path for 90-degree multiples: lossless pixel rotation of the 0-degree render.
                # The mask matches a re-render, while directional shading rotates with the image
                # rather than staying fixed in camera space.
                k_ccw = (r_idx * 4) // num_inplane_rotations
                rgb_v = np.ascontiguousarray(np.rot90(rgb0, k=-k_ccw))
                mask_v = np.ascontiguousarray(np.rot90(mask0, k=-k_ccw))
                proj_v = proj0
            else:
                rot = _look_at_rotation(vp, roll_rad=roll_rad)
                rgb_v, mask_v, proj_v = _rasterize_view_zbuf(norm_subs, rot, cam_dist, focal, image_size)
            rgb_out[idx] = rgb_v
            mask_out[idx] = mask_v
            proj_out[idx] = proj_v
            idx += 1

    return rgb_out, mask_out, proj_out, used_fallback


def render_cad_templates(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    *,
    spec: TemplateRenderSpec | None = None,
    vertex_colors: np.ndarray | None = None,
    mesh_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render ``spec.num_views * spec.num_inplane_rotations`` perspective-correct RGB + mask templates.

    Returns ``(rgb_views [V, S, S, 3], mask_views [V, S, S], proj_extents_m [V, 2])``.
    """
    rgb_out, mask_out, proj_out, _ = _render_cad_templates_with_status(
        vertices_mm,
        faces,
        spec=spec,
        vertex_colors=vertex_colors,
        mesh_path=mesh_path,
    )
    return rgb_out, mask_out, proj_out
