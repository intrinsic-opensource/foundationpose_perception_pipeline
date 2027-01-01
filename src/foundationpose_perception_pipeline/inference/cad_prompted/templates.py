#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAD template bank cropping, shape stats, hashing, and content-addressed disk caching."""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import stat
import zipfile
import zlib
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import cv2
import numpy as np

from foundationpose_perception_pipeline.config import DEFAULT_CAD_PROMPTED
from foundationpose_perception_pipeline.geometry import (
    bbox_from_mask_or_none,
    ensure_rgb_uint8,
    imagenet_normalize_chw,
    l2_normalize,
    min_area_rect_extents,
    roi_subsample_step,
)
from foundationpose_perception_pipeline.inference.cad_prompted.renderer import (
    TemplateRenderSpec,
    _render_cad_templates_with_status,
    compute_mesh_extents_and_diameter_m,
    resolve_trimesh_path,
)
from foundationpose_perception_pipeline.inference.models import DEFAULT_DINOV2_CROP_SIZE
from foundationpose_perception_pipeline.io.files import (
    READ_ONLY_ERRNOS,
    advisory_lock,
    atomic_write_path,
    update_hash_from_file,
)

logger = logging.getLogger(__name__)

_CACHE_SCHEMA_VERSION = "cad-bank-v2"
CAD_SHA256_RE = re.compile(r"[0-9a-f]{32,64}")
_SIDE_ASSET_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tga", ".mtl", ".bin"})
_MTL_TEX_KEYWORDS = frozenset({"bump", "disp", "decal", "norm"})
_MTL_OPT_1ARG = frozenset({"-blendu", "-blendv", "-boost", "-cc", "-clamp", "-imfchan", "-texres", "-bm", "-type"})
_MTL_OPT_2ARG = frozenset({"-mm"})
_MTL_OPT_FLOAT3 = frozenset({"-o", "-s", "-t"})
_EXTERNAL_URI_PREFIXES = ("data:", "http://", "https://", "file://", "ftp://")
_EXPECTED_BANK_ARCHIVE_ENTRIES = frozenset(
    {
        "cad_sha256.npy",
        "cls_tokens.npy",
        "patch_tokens.npy",
        "patch_fg_masks.npy",
        "extents_m.npy",
        "diameter_m.npy",
        "template_areas.npy",
        "template_aspect_ratios.npy",
        "template_fill_ratios.npy",
        "template_proj_extents_m.npy",
        "num_inplane_rotations.npy",
    }
)


def has_trimesh() -> bool:
    """Return ``True`` when the optional ``trimesh`` package is importable."""
    return importlib.util.find_spec("trimesh") is not None


EncodeCropsFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class CadTemplateBank:
    """Precomputed, L2-normalized DINOv2 template descriptors and CAD geometry stats."""

    cad_sha256: str
    cls_tokens: np.ndarray  # (V, D) float32, unit-normalized
    patch_tokens: np.ndarray  # (V, P, D) float32, unit-normalized
    patch_fg_masks: np.ndarray  # (V, P) bool
    extents_m: np.ndarray  # (3,) float32 sorted principal extents in m
    diameter_m: float
    template_areas: np.ndarray  # (V,) float32 foreground pixel counts
    template_aspect_ratios: np.ndarray  # (V,) float32
    template_fill_ratios: np.ndarray  # (V,) float32
    template_proj_extents_m: np.ndarray  # (V, 2) float32 sorted camera-XY OBB extents in m
    num_inplane_rotations: int = 1


def clamp_box_xyxy(
    box_xyxy: np.ndarray | None, width: int, height: int
) -> tuple[int, int, int, int] | None:
    """Clamp a finite ``[x0, y0, x1, y1]`` box to integer bounds inside ``(width, height)``."""
    if box_xyxy is None:
        return None
    arr = np.asarray(box_xyxy, dtype=np.float64).reshape(-1)
    if arr.size != 4 or not np.all(np.isfinite(arr)):
        return None
    x0 = max(0, min(width, math.floor(float(arr[0]))))
    y0 = max(0, min(height, math.floor(float(arr[1]))))
    x1 = max(0, min(width, math.ceil(float(arr[2]))))
    y1 = max(0, min(height, math.ceil(float(arr[3]))))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _resolve_mask_bbox(
    mask_bool: np.ndarray, box_xyxy: np.ndarray | None
) -> tuple[int, int, int, int] | None:
    h, w = mask_bool.shape
    bbox = clamp_box_xyxy(box_xyxy, w, h)
    if bbox is not None:
        return bbox
    tight = bbox_from_mask_or_none(mask_bool)
    return None if tight is None else (int(tight[0]), int(tight[1]), int(tight[2]), int(tight[3]))


def crop_and_normalize_masked_rgb(
    rgb: np.ndarray,
    mask: np.ndarray,
    box_xyxy: np.ndarray | None = None,
    *,
    crop_size: int = DEFAULT_DINOV2_CROP_SIZE,
    patch_grid: int = 16,
    crop_padding: float = DEFAULT_CAD_PROMPTED.crop_padding,
    patch_fg_threshold: float = DEFAULT_CAD_PROMPTED.patch_fg_threshold,
) -> tuple[np.ndarray, np.ndarray]:
    """Square-pad a masked crop, ImageNet-normalize it, and build an aligned ``(P,)`` foreground mask."""
    rgb_u8 = ensure_rgb_uint8(rgb)
    h, w = rgb_u8.shape[:2]
    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.shape != (h, w):
        raise ValueError(f"Mask shape {mask_bool.shape} does not match RGB shape {(h, w)}")

    bbox = _resolve_mask_bbox(mask_bool, box_xyxy)
    if bbox is None:
        return (
            np.zeros((3, crop_size, crop_size), dtype=np.float32),
            np.zeros((patch_grid * patch_grid,), dtype=bool),
        )
    x0, y0, x1, y1 = bbox
    sub_mask = mask_bool[y0:y1, x0:x1]
    if not np.any(sub_mask):
        return (
            np.zeros((3, crop_size, crop_size), dtype=np.float32),
            np.zeros((patch_grid * patch_grid,), dtype=bool),
        )

    bw, bh = x1 - x0, y1 - y0
    sq_side = max(1, math.ceil(max(bw, bh) * float(crop_padding)))
    if sq_side > crop_size * 2:
        # Downsample huge 4K ROIs by an integer stride first (keeping >= 2 * crop_size) so we never
        # allocate multi-megabyte full-resolution masked RGB/float32 mask copies before INTER_AREA.
        step = max(1, sq_side // (crop_size * 2))
        sub_m_s = sub_mask[::step, ::step]
        if np.any(sub_m_s):
            sub_rgb_s = rgb_u8[y0:y1:step, x0:x1:step]
            used_unstrided = False
        else:
            sub_m_s = sub_mask
            sub_rgb_s = rgb_u8[y0:y1, x0:x1]
            used_unstrided = True
        masked_sub = np.where(sub_m_s[:, :, None], sub_rgb_s, 0)
        scale = crop_size / float(sq_side)
        dst_w = max(1, min(crop_size, round(bw * scale)))
        dst_h = max(1, min(crop_size, round(bh * scale)))
        ox = (crop_size - dst_w) // 2
        oy = (crop_size - dst_h) // 2
        resized_u8 = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
        resized_u8[oy : oy + dst_h, ox : ox + dst_w] = cv2.resize(
            masked_sub, (dst_w, dst_h), interpolation=cv2.INTER_AREA
        )
        resized_mask = np.zeros((crop_size, crop_size), dtype=np.float32)
        if used_unstrided:
            resized_mask[oy : oy + dst_h, ox : ox + dst_w] = cv2.resize(
                sub_m_s.astype(np.float32), (dst_w, dst_h), interpolation=cv2.INTER_AREA
            )
        else:
            resized_mask[oy : oy + dst_h, ox : ox + dst_w] = (
                cv2.resize(sub_m_s.astype(np.uint8) * 255, (dst_w, dst_h), interpolation=cv2.INTER_AREA).astype(np.float32)
                / 255.0
            )
    else:
        sub_rgb = rgb_u8[y0:y1, x0:x1]
        masked_sub = np.where(sub_mask[:, :, None], sub_rgb, 0)
        canvas_rgb = np.zeros((sq_side, sq_side, 3), dtype=np.uint8)
        canvas_mask = np.zeros((sq_side, sq_side), dtype=bool)
        ox = (sq_side - bw) // 2
        oy = (sq_side - bh) // 2
        canvas_rgb[oy : oy + bh, ox : ox + bw] = masked_sub
        canvas_mask[oy : oy + bh, ox : ox + bw] = sub_mask
        interp = cv2.INTER_AREA if sq_side > crop_size else cv2.INTER_LINEAR
        resized_u8 = cv2.resize(canvas_rgb, (crop_size, crop_size), interpolation=interp)
        # Compute patch foreground occupancy at crop_size using the exact same resampling kernel so
        # tiny masks (sq_side < patch_grid) never shift relative to DINOv2's patch grid.
        resized_mask = cv2.resize(canvas_mask.astype(np.float32), (crop_size, crop_size), interpolation=interp)
    crop_chw = imagenet_normalize_chw(resized_u8, add_batch=False)
    if crop_size % patch_grid == 0:
        ps = crop_size // patch_grid
        grid_occ = resized_mask.reshape(patch_grid, ps, patch_grid, ps).mean(axis=(1, 3))
    else:
        grid_occ = cv2.resize(resized_mask, (patch_grid, patch_grid), interpolation=cv2.INTER_AREA)
    patch_fg = (grid_occ.reshape(-1) >= float(patch_fg_threshold))
    if not np.any(patch_fg):
        patch_fg[int(np.argmax(grid_occ.reshape(-1)))] = True
    return crop_chw, patch_fg


def compute_mask_shape_stats(
    mask: np.ndarray,
    box_xyxy: np.ndarray | None = None,
) -> tuple[float, float, bool]:
    """Return ``(aspect_ratio_short_over_long, fill_ratio, border_clipped)`` for one binary mask."""
    mask_bool = np.asarray(mask, dtype=bool)
    h, w = mask_bool.shape
    bbox = _resolve_mask_bbox(mask_bool, box_xyxy)
    if bbox is None:
        return 0.0, 0.0, False
    x0, y0, x1, y1 = bbox
    sub = mask_bool[y0:y1, x0:x1]
    area = int(np.count_nonzero(sub))
    if area == 0:
        return 0.0, 0.0, False

    border_clipped = x0 == 0 or y0 == 0 or x1 >= w or y1 >= h
    sh, sw = sub.shape
    step = roi_subsample_step(sh, sw)
    ys, xs = np.nonzero(sub[::step, ::step])
    area_s = float(ys.size)
    if ys.size < 3:
        short, long = min(sw, sh), max(sw, sh)
        return float(short / max(long, 1)), float(min(1.0, area / float(max(sw * sh, 1)))), border_clipped

    short, long = min_area_rect_extents(np.stack([xs, ys], axis=-1), pad=1.0)
    ar = float(np.clip(short / max(long, 1e-6), 0.0, 1.0))
    fill = float(np.clip(area_s / max(short * long, 1.0), 0.0, 1.0))
    return ar, fill, border_clipped


def _is_float_token(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _strip_mtl_options(rest: str) -> str:
    """Strip known leading Wavefront ``.mtl`` texture options while preserving spaces in the filename."""
    cur = rest.strip()
    while cur:
        head_split = cur.split(None, 1)
        if len(head_split) < 2:
            return cur
        opt, after = head_split[0].lower(), head_split[1]
        if opt in _MTL_OPT_1ARG:
            parts = after.split(None, 1)
            if len(parts) < 2:
                return cur
            cur = parts[1]
        elif opt in _MTL_OPT_2ARG:
            parts = after.split(None, 2)
            if len(parts) < 3:
                return cur
            cur = parts[2]
        elif opt in _MTL_OPT_FLOAT3:
            consumed = 0
            rem = after
            while consumed < 3:
                parts = rem.split(None, 1)
                if len(parts) < 2 or not _is_float_token(parts[0]):
                    break
                rem = parts[1]
                consumed += 1
            if consumed == 0:
                return cur
            cur = rem
        else:
            return cur
    return cur


def _extract_asset_refs(path: Path) -> list[str]:
    """Extract relative external asset references declared inside a ``.gltf``, ``.obj``, ``.mtl``, or ``.ply``."""
    suffix = path.suffix.lower()
    refs: list[str] = []
    try:
        if suffix == ".gltf":
            doc = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                for section in ("images", "buffers"):
                    items = doc.get(section)
                    if isinstance(items, list):
                        refs.extend(
                            unquote(item["uri"])
                            for item in items
                            if isinstance(item, dict) and isinstance(item.get("uri"), str)
                        )
        elif suffix in {".obj", ".mtl"}:
            with path.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    parts = stripped.split()
                    head = parts[0].lower()
                    if suffix == ".obj" and head == "mtllib" and len(parts) >= 2:
                        refs.append(stripped[len(parts[0]) :].strip())
                    elif suffix == ".mtl" and (head.startswith("map_") or head in _MTL_TEX_KEYWORDS) and len(parts) >= 2:
                        refs.append(_strip_mtl_options(stripped[len(parts[0]) :]))
        elif suffix == ".ply":
            with path.open("rb") as fh:
                for _ in range(512):
                    raw = fh.readline(4096)
                    if not raw:
                        break
                    line = raw.decode("ascii", errors="ignore").strip()
                    if line == "end_header":
                        break
                    parts = line.split(None, 2)
                    if len(parts) == 3 and parts[0] == "comment" and parts[1].lower() == "texturefile":
                        refs.append(parts[2].strip())
    except (OSError, ValueError):
        return []
    return refs


def mesh_sidecar_paths(resolved: Path) -> list[Path]:
    """Return external sidecar asset files belonging to ``resolved`` (stem-matched and referenced subpaths)."""
    try:
        resolved = resolved.expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return []
    base = resolved.parent
    stem = resolved.stem
    found: set[Path] = set()
    try:
        entries = list(base.iterdir())
    except OSError:
        return []
    for sibling in entries:
        if (
            sibling.suffix.lower() not in _SIDE_ASSET_SUFFIXES
            or not (
                sibling.stem == stem
                or sibling.stem.startswith(f"{stem}_")
                or sibling.stem.startswith(f"{stem}.")
            )
        ):
            continue
        try:
            target = sibling.resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if (
            target != resolved
            and target.is_relative_to(base)
            and target.suffix.lower() in _SIDE_ASSET_SUFFIXES
            and target.is_file()
        ):
            found.add(target)
    worklist: list[Path] = [resolved, *(p for p in found if p.suffix.lower() == ".mtl")]
    scanned: set[Path] = set()
    while worklist:
        owner = worklist.pop()
        if owner in scanned:
            continue
        scanned.add(owner)
        for ref in _extract_asset_refs(owner):
            cleaned = ref.strip()
            if (
                not cleaned
                or "\x00" in cleaned
                or cleaned.lower().startswith(_EXTERNAL_URI_PREFIXES)
                or Path(cleaned).is_absolute()
            ):
                continue
            try:
                candidate = (owner.parent / cleaned).resolve()
            except (OSError, RuntimeError, ValueError):
                continue
            if (
                candidate != resolved
                and candidate.is_relative_to(base)
                and candidate.suffix.lower() in _SIDE_ASSET_SUFFIXES
                and candidate.is_file()
                and candidate not in found
            ):
                found.add(candidate)
                if candidate.suffix.lower() == ".mtl":
                    worklist.append(candidate)
    return sorted(found, key=lambda p: p.relative_to(base).as_posix())


def _hash_mesh_file_and_sidecars(hasher: Any, mesh_path: Path) -> None:
    resolved = mesh_path.expanduser().resolve()
    base = resolved.parent
    hasher.update(f"|mesh:{resolved.suffix.lower()}".encode())
    update_hash_from_file(hasher, resolved)
    for sibling in mesh_sidecar_paths(resolved):
        rel = sibling.relative_to(base).as_posix()
        hasher.update(f"|side:{rel}".encode())
        update_hash_from_file(hasher, sibling)


def compute_cad_sha256(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    *,
    descriptor_id: str,
    spec: TemplateRenderSpec | None = None,
    vertex_colors: np.ndarray | None = None,
    mesh_path: Path | None = None,
) -> str:
    """Compute a complete content hash covering geometry, appearance, rendering params, and descriptor."""
    cfg = spec or TemplateRenderSpec()
    use_trimesh = has_trimesh()
    hasher = hashlib.sha256()
    hasher.update(
        (
            f"{_CACHE_SCHEMA_VERSION}|{descriptor_id}|trimesh={int(use_trimesh)}"
            f"|v={cfg.num_views}|r={cfg.num_inplane_rotations}|img={cfg.image_size}|crop={cfg.crop_size}"
            f"|maxf={cfg.max_render_faces}|decf={cfg.decimation_target_faces}"
            f"|pad={cfg.crop_padding:.4f}|pfg={cfg.patch_fg_threshold:.4f}|tex={cfg.max_texture_side}"
            f"|floor={cfg.dark_albedo_floor:.2f}"
        ).encode()
    )
    resolved_mesh = resolve_trimesh_path(mesh_path) if (use_trimesh and vertex_colors is None) else None
    if resolved_mesh is not None:
        _hash_mesh_file_and_sidecars(hasher, resolved_mesh)
        verts = np.ascontiguousarray(vertices_mm, dtype=np.float32)
        hasher.update(f"|verts:{verts.shape}".encode())
        hasher.update(verts.tobytes())
    else:
        verts = np.ascontiguousarray(vertices_mm, dtype=np.float32)
        tris = np.ascontiguousarray(faces, dtype=np.int32)
        hasher.update(f"|raw:{verts.shape}:{tris.shape}".encode())
        hasher.update(verts.tobytes())
        hasher.update(tris.tobytes())
        if vertex_colors is not None:
            vc = np.ascontiguousarray(vertex_colors)
            hasher.update(f"|vc:{vc.dtype}:{vc.shape}".encode())
            hasher.update(vc.tobytes())
    return hasher.hexdigest()


def cache_file_path(cache_dir: Path, cad_sha256: str) -> Path:
    """Content-addressed cache filename (independent of ephemeral caller object IDs)."""
    if not isinstance(cad_sha256, str) or not CAD_SHA256_RE.fullmatch(cad_sha256):
        raise ValueError(f"Invalid cad_sha256 digest: {cad_sha256!r}")
    return cache_dir / f"{cad_sha256[:32]}.npz"


def _try_load_cached_bank(
    cache_path: Path,
    expected_sha256: str,
    *,
    num_views: int,
    num_inplane_rotations: int,
    patch_grid: int,
    descriptor_dim: int | None = None,
) -> CadTemplateBank | None:
    expected_patches = patch_grid * patch_grid
    max_dim = descriptor_dim if descriptor_dim is not None else 4096
    max_bytes = num_views * (expected_patches + 1) * max_dim * 4 + 16 * 1024 * 1024
    try:
        try:
            fd = os.open(cache_path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
                logger.warning("Ignoring invalid CAD template cache %s", cache_path)
                return None
            with zipfile.ZipFile(fh, "r") as zf:
                infos = zf.infolist()
                names = [info.filename for info in infos]
                if (
                    len(names) != len(set(names))
                    or set(names) != _EXPECTED_BANK_ARCHIVE_ENTRIES
                    or any(
                        info.compress_type != zipfile.ZIP_STORED
                        or info.file_size != info.compress_size
                        or info.file_size > max_bytes
                        for info in infos
                    )
                    or sum(info.file_size for info in infos) > st.st_size
                ):
                    logger.warning("Ignoring unexpected CAD template cache archive %s", cache_path)
                    return None
            fh.seek(0)
            loaded = np.load(fh, allow_pickle=False)
            if not isinstance(loaded, np.lib.npyio.NpzFile):
                logger.warning("Ignoring non-archive CAD template cache %s", cache_path)
                return None
            with loaded as data:
                if str(data["cad_sha256"].item()) != expected_sha256:
                    return None
                cls_tokens = np.asarray(data["cls_tokens"], dtype=np.float32)
                patch_tokens = np.asarray(data["patch_tokens"], dtype=np.float32)
                patch_fg_masks = np.asarray(data["patch_fg_masks"], dtype=bool)
                extents_m = np.asarray(data["extents_m"], dtype=np.float32)
                diameter_m = float(data["diameter_m"].item())
                template_areas = np.asarray(data["template_areas"], dtype=np.float32)
                template_ar = np.asarray(data["template_aspect_ratios"], dtype=np.float32)
                template_fill = np.asarray(data["template_fill_ratios"], dtype=np.float32)
                template_proj = np.asarray(data["template_proj_extents_m"], dtype=np.float32)
                stored_rolls = int(data["num_inplane_rotations"].item())
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, zlib.error, EOFError) as exc:
        logger.warning("Ignoring unreadable CAD template cache %s: %s", cache_path, exc)
        return None

    dim = cls_tokens.shape[1] if cls_tokens.ndim == 2 else 0
    checks = (
        (cls_tokens, (num_views, dim), True),
        (patch_tokens, (num_views, expected_patches, dim), True),
        (patch_fg_masks, (num_views, expected_patches), False),
        (extents_m, (3,), True),
        (template_areas, (num_views,), True),
        (template_ar, (num_views,), True),
        (template_fill, (num_views,), True),
        (template_proj, (num_views, 2), True),
    )
    if (
        dim == 0
        or (descriptor_dim is not None and dim != descriptor_dim)
        or stored_rolls != num_inplane_rotations
        or not math.isfinite(diameter_m)
        or diameter_m < 0.0
        or any(
            arr.shape != shape or (check_fin and not np.all(np.isfinite(arr)))
            for arr, shape, check_fin in checks
        )
        or np.any(extents_m < 0.0)
        or not (float(extents_m[0]) <= float(extents_m[1]) <= float(extents_m[2]))
    ):
        logger.warning("Ignoring invalid or mismatched CAD template cache %s", cache_path)
        return None

    return CadTemplateBank(
        cad_sha256=expected_sha256,
        cls_tokens=l2_normalize(cls_tokens, axis=-1),
        patch_tokens=l2_normalize(patch_tokens, axis=-1),
        patch_fg_masks=patch_fg_masks,
        extents_m=extents_m,
        diameter_m=diameter_m,
        template_areas=template_areas,
        template_aspect_ratios=template_ar,
        template_fill_ratios=template_fill,
        template_proj_extents_m=template_proj,
        num_inplane_rotations=stored_rolls,
    )


def _save_cached_bank(cache_path: Path, bank: CadTemplateBank) -> None:
    """Atomically save an uncompressed ``.npz`` bank with owner-only (0o600) permissions."""
    try:
        with atomic_write_path(cache_path, prefix=".tmp_cad_bank_", suffix=".npz") as tmp_path:
            np.savez(
                tmp_path,
                cad_sha256=np.array(bank.cad_sha256),
                cls_tokens=bank.cls_tokens,
                patch_tokens=bank.patch_tokens,
                patch_fg_masks=bank.patch_fg_masks,
                extents_m=bank.extents_m,
                diameter_m=np.array(bank.diameter_m, dtype=np.float64),
                template_areas=bank.template_areas,
                template_aspect_ratios=bank.template_aspect_ratios,
                template_fill_ratios=bank.template_fill_ratios,
                template_proj_extents_m=bank.template_proj_extents_m,
                num_inplane_rotations=np.array(bank.num_inplane_rotations, dtype=np.int32),
            )
    except OSError as exc:
        logger.warning("Failed to save CAD template cache %s (continuing in-memory): %s", cache_path, exc)


def build_or_load_template_bank(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    encode_crops_fn: EncodeCropsFn,
    *,
    descriptor_id: str,
    spec: TemplateRenderSpec | None = None,
    cache_dir: Path | None = None,
    patch_grid: int = 16,
    descriptor_dim: int | None = None,
    vertex_colors: np.ndarray | None = None,
    mesh_path: Path | None = None,
    cad_sha256: str | None = None,
) -> CadTemplateBank:
    """Load a content-addressed ``CadTemplateBank`` from disk or render and encode it."""
    cfg = spec or TemplateRenderSpec()
    total_views = cfg.num_views * cfg.num_inplane_rotations
    sha = cad_sha256 or compute_cad_sha256(
        vertices_mm,
        faces,
        descriptor_id=descriptor_id,
        spec=cfg,
        vertex_colors=vertex_colors,
        mesh_path=mesh_path,
    )
    cache_path = cache_file_path(cache_dir, sha) if cache_dir is not None else None

    def _load() -> CadTemplateBank | None:
        if cache_path is None:
            return None
        return _try_load_cached_bank(
            cache_path,
            sha,
            num_views=total_views,
            num_inplane_rotations=cfg.num_inplane_rotations,
            patch_grid=patch_grid,
            descriptor_dim=descriptor_dim,
        )

    cached = _load()
    if cached is not None:
        return cached

    lock_acquired = False
    with ExitStack() as stack:
        if cache_path is not None:
            try:
                stack.enter_context(advisory_lock(cache_path.with_suffix(".lock")))
            except OSError as exc:
                if exc.errno not in READ_ONLY_ERRNOS and exc.errno != errno.ENAMETOOLONG:
                    logger.warning("Template cache lock unavailable for %s: %s", cache_path, exc)
            else:
                lock_acquired = True
                cached = _load()
                if cached is not None:
                    return cached

        extents_m, diameter_m = compute_mesh_extents_and_diameter_m(vertices_mm)
        rgb_views, mask_views, proj_extents_m, used_fallback = _render_cad_templates_with_status(
            vertices_mm,
            faces,
            spec=cfg,
            vertex_colors=vertex_colors,
            mesh_path=mesh_path,
        )

        crops = np.empty((total_views, 3, cfg.crop_size, cfg.crop_size), dtype=np.float32)
        patch_fg_masks = np.zeros((total_views, patch_grid * patch_grid), dtype=bool)
        template_areas = np.zeros((total_views,), dtype=np.float32)
        template_ar = np.zeros((total_views,), dtype=np.float32)
        template_fill = np.zeros((total_views,), dtype=np.float32)

        for i in range(total_views):
            area = int(np.count_nonzero(mask_views[i]))
            template_areas[i] = float(area)
            crop_i, fg_i = crop_and_normalize_masked_rgb(
                rgb_views[i],
                mask_views[i],
                crop_size=cfg.crop_size,
                patch_grid=patch_grid,
                crop_padding=cfg.crop_padding,
                patch_fg_threshold=cfg.patch_fg_threshold,
            )
            crops[i] = crop_i
            patch_fg_masks[i] = fg_i if area > 0 else False
            ar, fill, _ = compute_mask_shape_stats(mask_views[i])
            template_ar[i] = ar
            template_fill[i] = fill

        cls_raw, patch_raw = encode_crops_fn(crops)
        cls_tokens = l2_normalize(cls_raw, axis=-1)
        patch_tokens = l2_normalize(patch_raw, axis=-1)
        if not (
            np.all(np.isfinite(cls_tokens))
            and np.all(np.isfinite(patch_tokens))
            and np.all(np.isfinite(extents_m))
            and math.isfinite(diameter_m)
            and np.all(np.isfinite(proj_extents_m))
        ):
            raise ValueError("Template encoder produced non-finite descriptors or geometry stats")
        bank = CadTemplateBank(
            cad_sha256=sha,
            cls_tokens=cls_tokens,
            patch_tokens=patch_tokens,
            patch_fg_masks=patch_fg_masks,
            extents_m=extents_m,
            diameter_m=diameter_m,
            template_areas=template_areas,
            template_aspect_ratios=template_ar,
            template_fill_ratios=template_fill,
            template_proj_extents_m=proj_extents_m,
            num_inplane_rotations=cfg.num_inplane_rotations,
        )
        if cache_path is not None and lock_acquired and not used_fallback:
            _save_cached_bank(cache_path, bank)
        return bank
