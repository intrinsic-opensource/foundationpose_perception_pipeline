#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-PyTorch TensorRT batched patch-similarity matcher for CAD template scoring."""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from foundationpose_perception_pipeline.inference.cad_prompted.scoring import (
    collect_valid_template_pairs,
    update_best_pair_score,
)
from foundationpose_perception_pipeline.inference.models import TrtPrecision
from foundationpose_perception_pipeline.inference.trt import (
    DeviceBuffer,
    PlanLoadError,
    TRTEngine,
    infer_batched,
    release_resources,
)
from foundationpose_perception_pipeline.inference.trt_build import build_cached_network

logger = logging.getLogger(__name__)

_FP32_BYTES = 4
_DEFAULT_MAX_PAIRS = 256
_DEFAULT_MAX_PROPS = 512
_DEFAULT_MAX_VIEWS = 256
_DEFAULT_MAX_CACHED_BANKS = 4
_WORKSPACE_MB = 1024
_OPTIMIZATION_LEVEL = 1
_PLAN_SCHEMA = "v3"


def _mask_fp32(patches: np.ndarray, fg_masks: np.ndarray) -> np.ndarray:
    """Zero out background patches in contiguous FP32 (avoids slow numpy software FP16 casts).

    Because patch similarities are clipped to ``[0, 1]``, zeroed background rows/columns
    contribute ``0.0`` and leave ``max`` over ``clip(dot, 0, 1)`` identical to masking them out
    (as long as at least one foreground patch exists).
    """
    out = np.array(patches, dtype=np.float32, copy=True, order="C")
    out[~np.asarray(fg_masks, dtype=bool)] = 0.0
    return out


def _make_network_populator(
    num_patches: int, dim: int, precision: TrtPrecision = TrtPrecision.FP16
) -> Callable[[Any, Any], None]:
    def _populate(net: Any, trt: Any) -> None:
        props = net.add_input("props", trt.float32, (-1, num_patches, dim))
        tmpls = net.add_input("tmpls", trt.float32, (-1, num_patches, dim))
        p_idx = net.add_input("p_idx", trt.int32, (-1,))
        t_idx = net.add_input("t_idx", trt.int32, (-1,))

        ga = net.add_gather(props, p_idx, axis=0)
        gb = net.add_gather(tmpls, t_idx, axis=0)
        mm = net.add_matrix_multiply(
            ga.get_output(0), trt.MatrixOperation.NONE, gb.get_output(0), trt.MatrixOperation.TRANSPOSE
        )
        p2t = net.add_reduce(mm.get_output(0), trt.ReduceOperation.MAX, 1 << 2, keep_dims=False)
        t2p = net.add_reduce(mm.get_output(0), trt.ReduceOperation.MAX, 1 << 1, keep_dims=False)
        out_dtype = trt.float32 if precision == TrtPrecision.FP32 else trt.float16
        for name, layer in (("p2t", p2t), ("t2p", t2p)):
            tensor = layer.get_output(0)
            tensor.name = name
            net.mark_output(tensor)
            tensor.dtype = out_dtype

    return _populate


class TrtPatchMatcher:
    """Compute bidirectional trimmed patch-level similarity on GPU via ``TRTEngine``.

    Caches masked FP32 template banks in a bounded GPU LRU and uploads each scene's encoded
    proposal patches once (FP32 inputs, configured TRT precision compute), reusing them across
    all target objects.
    """

    def __init__(
        self,
        num_patches: int,
        dim: int,
        *,
        device_id: int = 0,
        precision: TrtPrecision | str = TrtPrecision.FP16,
        max_props: int = _DEFAULT_MAX_PROPS,
        max_views: int = _DEFAULT_MAX_VIEWS,
        max_pairs: int = _DEFAULT_MAX_PAIRS,
        max_cached_banks: int = _DEFAULT_MAX_CACHED_BANKS,
        models_dir: Path | str | None = None,
    ) -> None:
        self.num_patches = int(num_patches)
        self.dim = int(dim)
        self.device_id = int(device_id)
        self.precision = TrtPrecision(precision)
        self.max_props = int(max_props)
        self.max_views = int(max_views)
        self.max_pairs = int(max_pairs)
        self.max_cached_banks = max(1, int(max_cached_banks))
        self._row_bytes = self.num_patches * self.dim * _FP32_BYTES

        self._engine: TRTEngine | None = None
        self._props_buf: DeviceBuffer | None = None
        self._props_capacity: int = 0
        self._scene_token: int | None = None
        self._scene_slot_map: dict[int, int] = {}
        self._scene_fg_map: dict[int, np.ndarray] = {}
        self._bank_cache: OrderedDict[str, tuple[DeviceBuffer, int]] = OrderedDict()

        profiles = {
            "props": (
                (1, self.num_patches, self.dim),
                (min(32, self.max_props), self.num_patches, self.dim),
                (self.max_props, self.num_patches, self.dim),
            ),
            "tmpls": (
                (1, self.num_patches, self.dim),
                (min(168, self.max_views), self.num_patches, self.dim),
                (self.max_views, self.num_patches, self.dim),
            ),
            "p_idx": ((1,), (min(160, self.max_pairs),), (self.max_pairs,)),
            "t_idx": ((1,), (min(160, self.max_pairs),), (self.max_pairs,)),
        }
        build_kw: dict[str, Any] = {
            "profiles": profiles,
            "precision": str(self.precision),
            "workspace_mb": _WORKSPACE_MB,
            "optimization_level": _OPTIMIZATION_LEVEL,
            "schema": _PLAN_SCHEMA,
            "device_id": self.device_id,
            "models_dir": models_dir,
        }
        populate = _make_network_populator(self.num_patches, self.dim, self.precision)
        plan = build_cached_network("patch_matcher", populate, **build_kw)
        try:
            self._engine = TRTEngine(plan, device_id=self.device_id, precision=str(self.precision))
        except PlanLoadError:
            if not isinstance(plan, Path):
                raise
            logger.warning("Failed to deserialize cached patch matcher plan %s; rebuilding once", plan)
            # Rebuild under the cache lock and atomically swap instead of unlinking unlocked.
            rebuilt = build_cached_network("patch_matcher", populate, **build_kw, force=True)
            self._engine = TRTEngine(rebuilt, device_id=self.device_id, precision=str(self.precision))

    def reset_scene(self, scene_token: int) -> None:
        if self._scene_token != scene_token:
            self._scene_token = scene_token
            self._scene_slot_map.clear()
            self._scene_fg_map.clear()

    def _ensure_props_capacity(self, needed: int, stream: int) -> None:
        if needed <= self._props_capacity:
            return
        new_cap = min(self.max_props, max(64, needed, self._props_capacity * 2))
        if new_cap < needed:
            raise ValueError(f"Proposal count {needed} exceeds TrtPatchMatcher.max_props={self.max_props}")
        if self._props_buf is None:
            self._props_buf = DeviceBuffer(new_cap * self._row_bytes, np.float32, device_id=self.device_id)
        else:
            self._props_buf.grow(
                new_cap * self._row_bytes,
                copy_bytes=len(self._scene_slot_map) * self._row_bytes,
                stream=stream,
            )
        self._props_capacity = new_cap

    def upload_scene_proposals(
        self,
        scene_token: int,
        prop_indices: list[int],
        patches: np.ndarray,
        fg_masks: np.ndarray,
    ) -> bool:
        """Upload newly encoded masked FP32 proposals for ``scene_token``; returns ``False`` if over capacity."""
        if self._engine is None:
            raise RuntimeError("TrtPatchMatcher has been released")
        self.reset_scene(scene_token)
        if not prop_indices:
            return True
        if patches.shape != (len(prop_indices), self.num_patches, self.dim):
            raise ValueError(
                f"Expected patches shape {(len(prop_indices), self.num_patches, self.dim)}, got {patches.shape}"
            )
        if fg_masks.shape != (len(prop_indices), self.num_patches):
            raise ValueError(
                f"Expected fg_masks shape {(len(prop_indices), self.num_patches)}, got {fg_masks.shape}"
            )
        seen: set[int] = set()
        new_positions: list[int] = []
        for pos, raw_idx in enumerate(prop_indices):
            idx = int(raw_idx)
            if idx not in self._scene_slot_map and idx not in seen:
                seen.add(idx)
                new_positions.append(pos)
        if not new_positions:
            return True
        start_slot = len(self._scene_slot_map)
        needed = start_slot + len(new_positions)
        if needed > self.max_props:
            return False
        self._ensure_props_capacity(needed, self._engine.stream)
        assert self._props_buf is not None
        sub_p = patches[new_positions] if len(new_positions) != len(prop_indices) else patches
        sub_fg = fg_masks[new_positions] if len(new_positions) != len(prop_indices) else fg_masks
        host_fp32 = _mask_fp32(sub_p, sub_fg)
        self._props_buf.upload(
            host_fp32,
            byte_offset=start_slot * self._row_bytes,
            stream=self._engine.stream,
            shape=(needed, self.num_patches, self.dim),
        )
        for offset, pos in enumerate(new_positions):
            p_idx = int(prop_indices[pos])
            self._scene_slot_map[p_idx] = start_slot + offset
            self._scene_fg_map[p_idx] = np.asarray(fg_masks[pos], dtype=bool)
        return True

    def _get_or_upload_bank(
        self,
        bank_key: str,
        tmpl_patches: np.ndarray,
        tmpl_fg_masks: np.ndarray,
        stream: int,
    ) -> tuple[DeviceBuffer, int] | None:
        cached = self._bank_cache.get(bank_key)
        if cached is not None:
            self._bank_cache.move_to_end(bank_key)
            return cached
        num_views = int(tmpl_patches.shape[0])
        if num_views == 0 or num_views > self.max_views:
            return None
        evicted: list[DeviceBuffer] = []
        while len(self._bank_cache) >= self.max_cached_banks:
            _, (old_buf, _) = self._bank_cache.popitem(last=False)
            evicted.append(old_buf)
        if evicted:
            release_resources(*evicted)
        host_fp32 = _mask_fp32(tmpl_patches, tmpl_fg_masks)
        buf = DeviceBuffer(host_fp32.nbytes, np.float32, shape=host_fp32.shape, device_id=self.device_id)
        try:
            buf.upload(host_fp32, stream=stream)
        except Exception:
            with suppress(Exception):
                buf.release()
            raise
        self._bank_cache[bank_key] = (buf, num_views)
        return buf, num_views

    def has_all_proposals(self, scene_token: int, prop_indices: np.ndarray) -> bool:
        if self._scene_token != scene_token:
            return False
        return all(int(i) in self._scene_slot_map for i in prop_indices.tolist())

    def appearance_scores(
        self,
        scene_token: int,
        prop_indices: np.ndarray,
        bank_key: str,
        tmpl_patches: np.ndarray,
        tmpl_fg_masks: np.ndarray,
        top_view_indices: np.ndarray,
        vis_factors: np.ndarray,
        trim_fraction: float,
    ) -> np.ndarray | None:
        """Compute ``(K,)`` appearance scores on GPU, or return ``None`` to fall back to CPU."""
        if (
            self._engine is None
            or self._engine.context is None
            or tmpl_patches.ndim != 3
            or int(tmpl_patches.shape[1]) != self.num_patches
            or int(tmpl_patches.shape[2]) != self.dim
            or not self.has_all_proposals(scene_token, prop_indices)
        ):
            return None

        num_props = int(prop_indices.shape[0])
        s_app = np.zeros((num_props,), dtype=np.float32)
        if num_props == 0:
            return s_app
        num_views = int(tmpl_patches.shape[0])
        if num_views == 0 or num_views > self.max_views:
            return None

        raw_ids = [int(i) for i in prop_indices.tolist()]
        prop_fg_list = [self._scene_fg_map[i] for i in raw_ids]
        slot_list = [self._scene_slot_map[i] for i in raw_ids]
        pair_k, pair_v = collect_valid_template_pairs(prop_fg_list, tmpl_fg_masks, top_view_indices, vis_factors)
        if not pair_k:
            return s_app

        bank_entry = self._get_or_upload_bank(bank_key, tmpl_patches, tmpl_fg_masks, self._engine.stream)
        if bank_entry is None:
            return None
        tmpl_buf, _ = bank_entry

        assert self._props_buf is not None
        self._props_buf.shape = (len(self._scene_slot_map), self.num_patches, self.dim)
        out = infer_batched(
            self._engine,
            {
                "p_idx": np.ascontiguousarray([slot_list[k] for k in pair_k], dtype=np.int32),
                "t_idx": np.ascontiguousarray(pair_v, dtype=np.int32),
            },
            max_batch_size=self.max_pairs,
            static_inputs={"props": self._props_buf, "tmpls": tmpl_buf},
            output_names=("p2t", "t2p"),
        )
        p2t_f32 = np.clip(out["p2t"].astype(np.float32), 0.0, 1.0)
        t2p_f32 = np.clip(out["t2p"].astype(np.float32), 0.0, 1.0)
        for i, (k, v_int) in enumerate(zip(pair_k, pair_v, strict=True)):
            update_best_pair_score(
                s_app, k, p2t_f32[i, prop_fg_list[k]], t2p_f32[i, tmpl_fg_masks[v_int]], float(vis_factors[v_int]), trim_fraction
            )
        return s_app

    def evict_bank(self, bank_key: str) -> None:
        entry = self._bank_cache.pop(bank_key, None)
        if entry is not None:
            entry[0].release()

    def clear_banks(self) -> None:
        bufs = [buf for buf, _ in self._bank_cache.values()]
        self._bank_cache.clear()
        release_resources(*bufs)

    def release(self) -> None:
        """Release all cached GPU buffers and the underlying TensorRT engine, draining all before raising."""
        bufs = [buf for buf, _ in self._bank_cache.values()]
        self._bank_cache.clear()
        props_buf, self._props_buf = self._props_buf, None
        engine, self._engine = self._engine, None
        self._props_capacity = 0
        self._scene_token = None
        self._scene_slot_map.clear()
        self._scene_fg_map.clear()
        release_resources(*bufs, props_buf, engine)

    def __del__(self) -> None:
        with suppress(Exception):
            self.release()
