#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAD-prompted detector composing Grounding-DINO, SAM 2.1, and DINOv2."""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from foundationpose_perception_pipeline.config import DEFAULT_CAD_PROMPTED, CadPromptedSettings
from foundationpose_perception_pipeline.geometry import bbox_from_mask_or_none
from foundationpose_perception_pipeline.inference.cad_prompted.backend import CadPromptedConfig
from foundationpose_perception_pipeline.inference.cad_prompted.renderer import (
    TemplateRenderSpec,
    resolve_trimesh_path,
)
from foundationpose_perception_pipeline.inference.cad_prompted.scoring import score_proposals_for_cad
from foundationpose_perception_pipeline.inference.cad_prompted.templates import (
    CAD_SHA256_RE,
    CadTemplateBank,
    build_or_load_template_bank,
    cache_file_path,
    compute_cad_sha256,
    has_trimesh,
    mesh_sidecar_paths,
)
from foundationpose_perception_pipeline.inference.config import check_unit_float
from foundationpose_perception_pipeline.inference.models import release_resources
from foundationpose_perception_pipeline.inference.sam2.proposals import SceneProposals
from foundationpose_perception_pipeline.io.files import advisory_lock

logger = logging.getLogger(__name__)
_PER_PROMPT_KEYS = ("cad_template_bank", "boxes", "scores", "masks")
_SCENE_KEYS = (
    "original_height",
    "original_width",
    "backbone_out",
    "rgb",
    "depth_m",
    "camera_matrix",
    "scene_proposals",
    "scene_token",
    "feature_cache",
    "proposal_geom_cache",
    "proposal_shape_cache",
)


class CadPromptedDetector:
    """Composes a box proposer (Grounding-DINO), mask generator (SAM 2.1), and descriptor (DINOv2)."""

    def __init__(
        self,
        mask_generator: Any,
        descriptor: Any,
        *,
        box_proposer: Any | None = None,
        patch_matcher: Any | None = None,
        config: CadPromptedConfig | None = None,
        confidence_threshold: float = 0.35,
        scoring_config: CadPromptedSettings | None = None,
        template_cache_dir: Path | None = None,
        max_cached_banks: int | None = None,
        max_texture_side: int | None = None,
        dark_albedo_floor: float | None = None,
    ) -> None:
        if box_proposer is None:
            raise ValueError("CadPromptedDetector requires a `box_proposer` (e.g. GroundingDinoTrtProcessor)")
        self.mask_generator = mask_generator
        self.descriptor = descriptor
        self.box_proposer = box_proposer
        self.patch_matcher = patch_matcher
        self._scene_seq = 0
        self.config = config or CadPromptedConfig()
        self.scoring_config = scoring_config or DEFAULT_CAD_PROMPTED
        check_unit_float("confidence_threshold", float(confidence_threshold))
        self.confidence_threshold = float(confidence_threshold)
        self.template_cache_dir = (
            None
            if self.config.no_template_cache
            else (
                template_cache_dir.expanduser().resolve()
                if template_cache_dir is not None
                else self.config.template_cache_dir
            )
        )
        self.max_cached_banks = max(
            1, int(self.scoring_config.max_cached_banks if max_cached_banks is None else max_cached_banks)
        )
        self.max_texture_side = int(
            self.scoring_config.max_texture_side if max_texture_side is None else max_texture_side
        )
        self.dark_albedo_floor = float(
            self.scoring_config.dark_albedo_floor if dark_albedo_floor is None else dark_albedo_floor
        )

        # Content-addressed LRU RAM cache keyed by cad_sha256; cad_key -> sha index supports eviction by caller key.
        self._template_banks: OrderedDict[str, CadTemplateBank] = OrderedDict()
        self._key_to_sha: OrderedDict[str, str] = OrderedDict()
        self._max_key_to_sha = max(self.max_cached_banks * 16, 4096)
        self._mesh_stat_sha: dict[tuple[Any, ...], str] = {}

    def set_image(
        self,
        image: Image.Image | np.ndarray,
        state: dict[str, Any] | None = None,
        *,
        depth_m: np.ndarray | None = None,
        camera_matrix: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Encode the scene RGB image once and run class-agnostic proposal generation."""
        if state is None:
            state = {}
        # Drop any stale per-target prompt state before encoding a new scene.
        for key in _PER_PROMPT_KEYS:
            state.pop(key, None)

        depth_arr: np.ndarray | None = None
        if depth_m is not None:
            depth_arr = np.asarray(depth_m, dtype=np.float32)
            if depth_arr.ndim == 3 and depth_arr.shape[2] == 1:
                depth_arr = depth_arr[:, :, 0]
            if depth_arr.ndim != 2 or depth_arr.shape[0] <= 0 or depth_arr.shape[1] <= 0:
                raise ValueError(f"Expected non-empty 2D depth map (H, W), got shape {depth_arr.shape}")

        cam_arr: np.ndarray | None = None
        if camera_matrix is not None:
            cam_arr = np.asarray(camera_matrix, dtype=np.float32)
            if cam_arr.shape != (3, 3) or not np.all(np.isfinite(cam_arr)):
                raise ValueError(f"Expected finite (3, 3) camera_matrix, got shape {cam_arr.shape}")

        try:
            backbone_out, rgb, height, width = self.mask_generator.encode_image(image)
            boxes_xyxy, box_scores = self.box_proposer.propose_boxes(
                rgb, box_threshold=self.config.gdino_box_thresh
            )
            proposals = self.mask_generator.generate_proposals_from_boxes(
                backbone_out,
                boxes_xyxy,
                box_scores,
                image_height=height,
                image_width=width,
                pred_iou_thresh=self.config.pred_iou_thresh,
                nms_iou_thresh=self.config.nms_iou_thresh,
                min_mask_pixels=self.config.min_mask_pixels,
            )
        except Exception:
            for key in _SCENE_KEYS:
                state.pop(key, None)
            raise

        state["original_height"] = height
        state["original_width"] = width
        state["backbone_out"] = backbone_out
        state["rgb"] = rgb
        state["depth_m"] = depth_arr
        state["camera_matrix"] = cam_arr
        state["scene_proposals"] = proposals
        self._scene_seq += 1
        state["scene_token"] = self._scene_seq
        state["feature_cache"] = {}
        state["proposal_geom_cache"] = {}
        state["proposal_shape_cache"] = {}
        return state

    def encode_scene(
        self,
        image: Image.Image | np.ndarray,
        *,
        depth_m: np.ndarray | None = None,
        camera_matrix: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """``SceneDetector`` entry point delegating to ``set_image``."""
        return self.set_image(image, depth_m=depth_m, camera_matrix=camera_matrix)

    def detect_target(
        self,
        *,
        prompt: str,
        target: Any | None,
        pose_renderer: Any | None,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        """``SceneDetector`` entry point resolving the target CAD mesh via ``pose_renderer``."""
        del prompt
        if target is None or pose_renderer is None:
            raise ValueError("CAD-prompted detection requires both `target` and `pose_renderer`")
        vertices_mm, faces = pose_renderer.mesh(target.dataset, target.obj_id)
        mesh_path = (
            pose_renderer.mesh_path(target.dataset, target.obj_id)
            if hasattr(pose_renderer, "mesh_path")
            else None
        )
        return self.set_cad_prompt(
            f"{target.dataset}:{target.obj_id}",
            vertices_mm,
            faces,
            state,
            mesh_path=mesh_path,
        )

    def _render_spec(self) -> TemplateRenderSpec:
        return TemplateRenderSpec(
            num_views=self.config.num_views,
            num_inplane_rotations=self.config.num_inplane_rotations,
            image_size=self.config.template_image_size,
            crop_size=self.descriptor.crop_size,
            max_render_faces=self.config.max_render_faces,
            decimation_target_faces=self.config.decimation_target_faces,
            crop_padding=self.scoring_config.crop_padding,
            patch_fg_threshold=self.scoring_config.patch_fg_threshold,
            max_texture_side=self.max_texture_side,
            dark_albedo_floor=self.dark_albedo_floor,
        )

    def _resolve_cad_sha256(
        self,
        vertices_mm: np.ndarray,
        faces: np.ndarray,
        *,
        vertex_colors: np.ndarray | None,
        mesh_path: Path | None,
    ) -> str:
        spec = self._render_spec()
        # Stat-cache only when trimesh reads the file directly (no vertex_colors override).
        resolved = resolve_trimesh_path(mesh_path) if (has_trimesh() and vertex_colors is None) else None
        if resolved is not None:
            files = [resolved, *mesh_sidecar_paths(resolved)]
            verts = np.ascontiguousarray(vertices_mm, dtype=np.float32)
            stat_key: tuple[Any, ...] = (
                verts.shape,
                hashlib.sha256(verts.tobytes()).hexdigest(),
                tuple((str(p), st.st_mtime_ns, st.st_size) for p in files for st in (p.stat(),)),
            )
            cached_sha = self._mesh_stat_sha.get(stat_key)
            if cached_sha is not None:
                return cached_sha
            sha = compute_cad_sha256(
                vertices_mm,
                faces,
                descriptor_id=self.descriptor.descriptor_id,
                spec=spec,
                vertex_colors=None,
                mesh_path=resolved,
            )
            self._mesh_stat_sha[stat_key] = sha
            return sha

        return compute_cad_sha256(
            vertices_mm,
            faces,
            descriptor_id=self.descriptor.descriptor_id,
            spec=spec,
            vertex_colors=vertex_colors,
            mesh_path=None,
        )

    def _remember_key_sha(self, cad_key: str, sha: str) -> None:
        self._key_to_sha[cad_key] = sha
        self._key_to_sha.move_to_end(cad_key)
        while len(self._key_to_sha) > self._max_key_to_sha:
            self._key_to_sha.popitem(last=False)

    def _get_or_build_bank(
        self,
        cad_key: str,
        vertices_mm: np.ndarray,
        faces: np.ndarray,
        *,
        vertex_colors: np.ndarray | None,
        mesh_path: Path | None,
        use_disk_cache: bool,
    ) -> CadTemplateBank:
        sha = self._resolve_cad_sha256(
            vertices_mm, faces, vertex_colors=vertex_colors, mesh_path=mesh_path
        )
        bank = self._template_banks.get(sha)
        if bank is not None:
            self._template_banks.move_to_end(sha)
            self._remember_key_sha(cad_key, sha)
            return bank

        bank = build_or_load_template_bank(
            vertices_mm,
            faces,
            self.descriptor.encode_crops,
            descriptor_id=self.descriptor.descriptor_id,
            spec=self._render_spec(),
            cache_dir=self.template_cache_dir if use_disk_cache else None,
            patch_grid=self.descriptor.patch_grid,
            descriptor_dim=self.descriptor.descriptor_dim,
            vertex_colors=vertex_colors,
            mesh_path=mesh_path if vertex_colors is None else None,
            cad_sha256=sha,
        )
        self._template_banks[sha] = bank
        self._template_banks.move_to_end(sha)
        while len(self._template_banks) > self.max_cached_banks:
            evicted_sha, _ = self._template_banks.popitem(last=False)
            if self.template_cache_dir is None:
                for k in [k for k, v in self._key_to_sha.items() if v == evicted_sha]:
                    del self._key_to_sha[k]
            self._mesh_stat_sha = {k: v for k, v in self._mesh_stat_sha.items() if v != evicted_sha}
            if self.patch_matcher is not None:
                self.patch_matcher.evict_bank(evicted_sha)
        self._remember_key_sha(cad_key, sha)
        return bank

    def set_cad_prompt(
        self,
        cad_key: str,
        vertices_mm: np.ndarray,
        faces: np.ndarray,
        state: dict[str, Any],
        *,
        vertex_colors: np.ndarray | None = None,
        mesh_path: Path | None = None,
        use_disk_cache: bool = True,
    ) -> dict[str, Any]:
        """Match cached scene proposals against ``cad_key``'s rendered CAD template bank."""
        if "scene_proposals" not in state or "rgb" not in state:
            raise ValueError("Must call set_image before set_cad_prompt")
        check_unit_float("confidence_threshold", float(self.confidence_threshold))

        bank = self._get_or_build_bank(
            cad_key,
            vertices_mm,
            faces,
            vertex_colors=vertex_colors,
            mesh_path=mesh_path,
            use_disk_cache=use_disk_cache,
        )
        boxes, scores, masks = score_proposals_for_cad(
            state["rgb"],
            state["scene_proposals"],
            bank,
            self.descriptor.encode_crops,
            crop_size=self.descriptor.crop_size,
            patch_grid=self.descriptor.patch_grid,
            depth_m=state.get("depth_m"),
            camera_matrix=state.get("camera_matrix"),
            confidence_threshold=self.confidence_threshold,
            top_k=self.config.top_k,
            feature_cache=state.get("feature_cache"),
            geometry_cache=state.get("proposal_geom_cache"),
            shape_cache=state.get("proposal_shape_cache"),
            scoring_config=self.scoring_config,
            patch_matcher=self.patch_matcher,
            scene_token=state.get("scene_token"),
        )
        state["cad_template_bank"] = bank
        state["boxes"] = boxes
        state["scores"] = scores
        state["masks"] = masks[:, None, :, :]
        return state

    def add_geometric_prompt(
        self,
        box: list[float] | np.ndarray,
        label: bool,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        """Run Pass 2 box refinement and CAD-rescore candidates, enforcing ``confidence_threshold``."""
        for required in ("backbone_out", "original_height", "original_width"):
            if required not in state:
                raise ValueError(f"Must call set_image before add_geometric_prompt (missing {required!r})")
        orig_h = int(state["original_height"])
        orig_w = int(state["original_width"])
        empty_boxes = np.zeros((0, 4), dtype=np.float32)
        empty_scores = np.zeros((0,), dtype=np.float32)
        empty_masks = np.zeros((0, 1, orig_h, orig_w), dtype=bool)

        cand_masks, cand_ious = self.mask_generator.decode_box(
            state["backbone_out"],
            box,
            image_height=orig_h,
            image_width=orig_w,
            label=label,
        )
        if not cand_masks:
            state["boxes"], state["scores"], state["masks"] = empty_boxes, empty_scores, empty_masks
            return state

        valid = [
            (box_i.astype(np.float32), np.asarray(mask_i, dtype=bool), float(sam_iou))
            for mask_i, sam_iou in zip(cand_masks, cand_ious, strict=True)
            if (box_i := bbox_from_mask_or_none(np.asarray(mask_i, dtype=bool))) is not None
        ]
        if not valid:
            state["boxes"], state["scores"], state["masks"] = empty_boxes, empty_scores, empty_masks
            return state

        bank = state.get("cad_template_bank")
        rgb = state.get("rgb")
        if bank is not None and rgb is not None:
            batch = SceneProposals(
                boxes_xyxy=np.asarray([b for b, _, _ in valid], dtype=np.float32),
                masks=np.asarray([m for _, m, _ in valid], dtype=bool),
                iou_preds=np.asarray([iou for _, _, iou in valid], dtype=np.float32),
                image_height=orig_h,
                image_width=orig_w,
            )
            boxes_arr, scores_arr, masks_arr = score_proposals_for_cad(
                rgb,
                batch,
                bank,
                self.descriptor.encode_crops,
                crop_size=self.descriptor.crop_size,
                patch_grid=self.descriptor.patch_grid,
                depth_m=state.get("depth_m"),
                camera_matrix=state.get("camera_matrix"),
                confidence_threshold=self.confidence_threshold,
                top_k=0,
                scoring_config=self.scoring_config,
            )
            state["boxes"], state["scores"], state["masks"] = boxes_arr, scores_arr, masks_arr[:, None, :, :]
            return state

        kept = [(b, iou, m) for b, m, iou in valid if iou >= self.confidence_threshold]
        if not kept:
            state["boxes"], state["scores"], state["masks"] = empty_boxes, empty_scores, empty_masks
            return state

        state["boxes"] = np.asarray([b for b, _, _ in kept], dtype=np.float32)
        state["scores"] = np.asarray([s for _, s, _ in kept], dtype=np.float32)
        state["masks"] = np.asarray([m for _, _, m in kept], dtype=bool)[:, None, :, :]
        return state

    def evict_template_bank(self, cad_key_or_sha: str, *, remove_disk_cache: bool = False) -> bool:
        """Publicly evict a cached CAD template bank from RAM (and optionally disk).

        Disk eviction requires either a tracked ``cad_key`` or a full 64-character hex SHA-256
        so prefixes cannot remove a disk file while leaving the RAM entry behind.
        """
        sha = self._key_to_sha.get(cad_key_or_sha, cad_key_or_sha)
        removed = self._template_banks.pop(sha, None) is not None
        if self.patch_matcher is not None:
            self.patch_matcher.evict_bank(sha)
        self._mesh_stat_sha = {k: v for k, v in self._mesh_stat_sha.items() if v != sha}
        drop_key_mapping = self.template_cache_dir is None
        if (
            remove_disk_cache
            and self.template_cache_dir is not None
            and len(sha) == 64
            and CAD_SHA256_RE.fullmatch(sha)
        ):
            path = cache_file_path(self.template_cache_dir, sha)
            if path.exists():
                try:
                    with advisory_lock(path.with_suffix(".lock")):
                        if path.exists():
                            path.unlink(missing_ok=True)
                            removed = True
                    drop_key_mapping = True
                except OSError as exc:
                    logger.warning("Failed to remove template cache file %s: %s", path, exc)
            else:
                drop_key_mapping = True
        if drop_key_mapping:
            for k in [k for k, v in self._key_to_sha.items() if v == sha]:
                del self._key_to_sha[k]
        return removed

    def clear_template_banks(self) -> None:
        """Clear all in-memory cached template banks."""
        self._template_banks.clear()
        self._key_to_sha.clear()
        self._mesh_stat_sha.clear()
        if self.patch_matcher is not None:
            self.patch_matcher.clear_banks()

    def release(self) -> None:
        """Release mask generator, visual descriptor, box proposer, and patch matcher engines safely."""
        self._template_banks.clear()
        self._key_to_sha.clear()
        self._mesh_stat_sha.clear()
        release_resources(self.patch_matcher, self.box_proposer, self.mask_generator, self.descriptor)
