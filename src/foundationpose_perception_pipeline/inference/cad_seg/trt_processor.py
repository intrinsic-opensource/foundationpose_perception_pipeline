#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT CAD-Guided Zero-Shot Segmentation & Refinement Processor."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from foundationpose_perception_pipeline.config import parse_cuda_device_id
from foundationpose_perception_pipeline.inference.cad_seg.amg import generate_scene_proposals
from foundationpose_perception_pipeline.inference.cad_seg.scoring import score_proposals_for_cad
from foundationpose_perception_pipeline.inference.cad_seg.templates import (
    CadTemplateBank,
    build_or_load_template_bank,
)
from foundationpose_perception_pipeline.inference.models import CAD_SEG_MODELS, ModelPaths
from foundationpose_perception_pipeline.inference.trt import TRTEngine
from foundationpose_perception_pipeline.inference.trt_build import SUPPORTED_PRECISIONS

CAD_SEG_ENCODER_SIZE: int = 1024
CAD_SEG_CROP_SIZE: int = 224
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.2
DEFAULT_PRECISION: str = "fp16"
DEFAULT_GRID_SIZE: int = 16
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_TOP_K: int = 5
_UINT8_MAX: float = 255.0
_IMAGENET_MEAN: np.ndarray = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD: np.ndarray = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_DESCRIPTOR_DIM: int = 384
_DESCRIPTOR_NUM_PATCHES: int = 256
_SAM_BOX_TOP_LEFT_LABEL: int = 2
_SAM_BOX_BOTTOM_RIGHT_LABEL: int = 3

logger = logging.getLogger(__name__)


def _to_rgb_uint8(image: Image.Image | np.ndarray) -> tuple[np.ndarray, int, int]:
    """Convert a PIL Image or ndarray into a contiguous ``(H, W, 3)`` uint8 RGB array."""
    if isinstance(image, Image.Image):
        width, height = image.size
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(rgb), int(height), int(width)
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
    rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    height, width = rgb.shape[:2]
    return rgb, int(height), int(width)


class CadGuidedTrtProcessor:
    """TensorRT CAD-guided segmentation processor using SAM 2.1 Tiny + DINOv2.

    Runs a class-agnostic segmenter once per scene (`set_image`), matches proposals against
    rendered CAD templates (`set_cad_prompt`), and reuses the same cached image embedding and
    mask decoder for Pass 2 box refinement (`add_geometric_prompt`).
    """

    def __init__(
        self,
        backend_name: str = "cad_sam21_tiny",
        models_dir: Path | str | None = None,
        device: str = "cuda",
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        precision: str = DEFAULT_PRECISION,
        grid_size: int = DEFAULT_GRID_SIZE,
        batch_size: int = DEFAULT_BATCH_SIZE,
        top_k: int = DEFAULT_TOP_K,
        min_depth_m: float | None = None,
        max_depth_m: float | None = None,
    ) -> None:
        if backend_name not in CAD_SEG_MODELS:
            raise ValueError(
                f"Unsupported CAD segmentation backend: {backend_name!r}. "
                f"Expected one of {tuple(CAD_SEG_MODELS)}."
            )
        if precision not in SUPPORTED_PRECISIONS:
            raise ValueError(
                f"Unsupported TensorRT precision: {precision!r}. Expected one of {SUPPORTED_PRECISIONS}."
            )
        if grid_size < 1:
            raise ValueError(f"grid_size must be >= 1, got {grid_size}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        try:
            self.device_id = parse_cuda_device_id(device)
        except ValueError as exc:
            raise ValueError("TensorRT CAD-guided segmentation requires cuda or cuda:<device_id>") from exc

        self.backend_name = backend_name
        self.device = device
        self.confidence_threshold = float(confidence_threshold)
        self.precision = precision
        self.grid_size = int(grid_size)
        self.batch_size = int(batch_size)
        self.top_k = int(top_k)
        self.min_depth_m = None if min_depth_m is None else float(min_depth_m)
        self.max_depth_m = None if max_depth_m is None else float(max_depth_m)

        self.paths = ModelPaths.configured(models_dir)
        self.template_cache_dir: Path | None = self.paths.root / "template_cache"
        self._template_banks: dict[str, CadTemplateBank] = {}

        model_map = CAD_SEG_MODELS[backend_name]
        opt_desc_batch = min(32, self.batch_size)
        profiles_by_component = {
            "encoder": {
                "image": (
                    (1, 3, CAD_SEG_ENCODER_SIZE, CAD_SEG_ENCODER_SIZE),
                    (1, 3, CAD_SEG_ENCODER_SIZE, CAD_SEG_ENCODER_SIZE),
                    (1, 3, CAD_SEG_ENCODER_SIZE, CAD_SEG_ENCODER_SIZE),
                ),
            },
            "decoder": {
                "point_coords": (
                    (1, 1, 2),
                    (self.batch_size, 1, 2),
                    (self.batch_size, 2, 2),
                ),
                "point_labels": (
                    (1, 1),
                    (self.batch_size, 1),
                    (self.batch_size, 2),
                ),
            },
            "descriptor": {
                "crops": (
                    (1, 3, CAD_SEG_CROP_SIZE, CAD_SEG_CROP_SIZE),
                    (opt_desc_batch, 3, CAD_SEG_CROP_SIZE, CAD_SEG_CROP_SIZE),
                    (self.batch_size, 3, CAD_SEG_CROP_SIZE, CAD_SEG_CROP_SIZE),
                ),
            },
        }

        loaded: list[TRTEngine] = []
        try:
            self.encoder_engine = TRTEngine(
                self.paths.preferred(model_map["encoder"]),
                device_id=self.device_id,
                models_dir=self.paths.root,
                profiles=profiles_by_component["encoder"],
                precision=self.precision,
            )
            loaded.append(self.encoder_engine)
            self.decoder_engine = TRTEngine(
                self.paths.preferred(model_map["decoder"]),
                device_id=self.device_id,
                models_dir=self.paths.root,
                profiles=profiles_by_component["decoder"],
                precision=self.precision,
            )
            loaded.append(self.decoder_engine)
            self.descriptor_engine = TRTEngine(
                self.paths.preferred(model_map["descriptor"]),
                device_id=self.device_id,
                models_dir=self.paths.root,
                profiles=profiles_by_component["descriptor"],
                precision=self.precision,
            )
            loaded.append(self.descriptor_engine)
        except Exception:
            for engine in loaded:
                engine.release()
            raise

    def _encode_crops(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the DINOv2 descriptor engine on ``[N, 3, 224, 224]`` float32 crops in chunks."""
        crops_f32 = np.ascontiguousarray(crops, dtype=np.float32)
        count = int(crops_f32.shape[0])
        if count == 0:
            return (
                np.zeros((0, _DESCRIPTOR_DIM), dtype=np.float32),
                np.zeros((0, _DESCRIPTOR_NUM_PATCHES, _DESCRIPTOR_DIM), dtype=np.float32),
            )
        cls_chunks: list[np.ndarray] = []
        patch_chunks: list[np.ndarray] = []
        for start in range(0, count, self.batch_size):
            batch = np.ascontiguousarray(crops_f32[start : start + self.batch_size], dtype=np.float32)
            out = self.descriptor_engine.infer({"crops": batch})
            cls_chunks.append(np.asarray(out["cls_token"], dtype=np.float32))
            patch_chunks.append(np.asarray(out["patch_tokens"], dtype=np.float32))
        if len(cls_chunks) == 1:
            return cls_chunks[0], patch_chunks[0]
        return np.concatenate(cls_chunks, axis=0), np.concatenate(patch_chunks, axis=0)

    def _decode_with_backbone(
        self,
        backbone_out: dict[str, Any],
        point_coords: np.ndarray,
        point_labels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Invoke the unified mask decoder against cached encoder ``DeviceTensor`` outputs."""
        feed: dict[str, Any] = {
            name: backbone_out[name]
            for name in self.decoder_engine.input_names
            if name in backbone_out
        }
        feed["point_coords"] = np.ascontiguousarray(point_coords, dtype=np.float32)
        feed["point_labels"] = np.ascontiguousarray(point_labels, dtype=np.int32)
        out = self.decoder_engine.infer(feed)
        return (
            np.asarray(out["mask_logits"], dtype=np.float32),
            np.asarray(out["iou_preds"], dtype=np.float32),
        )

    def set_image(
        self,
        image: Image.Image | np.ndarray,
        state: dict[str, Any] | None = None,
        *,
        depth_m: np.ndarray | None = None,
        camera_matrix: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Encode the scene RGB image once and generate class-agnostic scene proposals."""
        if state is None:
            state = {}
        rgb, height, width = _to_rgb_uint8(image)

        depth_arr: np.ndarray | None = None
        if depth_m is not None:
            depth_arr = np.asarray(depth_m, dtype=np.float32)
            if depth_arr.shape[:2] != (height, width):
                depth_arr = cv2.resize(depth_arr, (width, height), interpolation=cv2.INTER_NEAREST)

        cam_arr: np.ndarray | None = (
            None if camera_matrix is None else np.asarray(camera_matrix, dtype=np.float32)
        )

        resized = (
            cv2.resize(rgb, (CAD_SEG_ENCODER_SIZE, CAD_SEG_ENCODER_SIZE), interpolation=cv2.INTER_LINEAR)
            .astype(np.float32)
            / _UINT8_MAX
        )
        norm_img = (resized - _IMAGENET_MEAN) / _IMAGENET_STD
        img_tensor = np.ascontiguousarray(np.transpose(norm_img, (2, 0, 1))[None, ...], dtype=np.float32)

        backbone_out = self.encoder_engine.infer({"image": img_tensor}, device_outputs=True)

        def _decode_points(point_coords: np.ndarray, point_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return self._decode_with_backbone(backbone_out, point_coords, point_labels)

        scene_proposals = generate_scene_proposals(
            _decode_points,
            image_height=height,
            image_width=width,
            encoder_size=CAD_SEG_ENCODER_SIZE,
            grid_size=self.grid_size,
            batch_size=self.batch_size,
            depth_m=depth_arr,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
        )

        state["original_height"] = height
        state["original_width"] = width
        state["backbone_out"] = backbone_out
        state["rgb"] = rgb
        state["depth_m"] = depth_arr
        state["camera_matrix"] = cam_arr
        state["scene_proposals"] = scene_proposals
        state["feature_cache"] = {}
        return state

    def set_cad_prompt(
        self,
        cad_key: str,
        vertices_mm: np.ndarray,
        faces: np.ndarray,
        state: dict[str, Any],
        *,
        vertex_colors: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Match cached scene proposals against a target CAD mesh's DINOv2 template bank."""
        if "scene_proposals" not in state or "rgb" not in state:
            raise ValueError("Must call set_image before set_cad_prompt")

        logger.info(
            "[CAD-Seg:%s] Scoring proposals for CAD '%s' (confidence_threshold=%.4f, top_k=%d)",
            self.backend_name,
            cad_key,
            self.confidence_threshold,
            self.top_k,
        )

        bank = self._template_banks.get(cad_key)
        if bank is None:
            bank = build_or_load_template_bank(
                cad_key,
                vertices_mm,
                faces,
                self._encode_crops,
                cache_dir=self.template_cache_dir,
                vertex_colors=vertex_colors,
            )
            self._template_banks[cad_key] = bank

        boxes, scores, masks = score_proposals_for_cad(
            state["scene_proposals"],
            state["rgb"],
            bank,
            self._encode_crops,
            depth_m=state.get("depth_m"),
            camera_matrix=state.get("camera_matrix"),
            confidence_threshold=self.confidence_threshold,
            top_k=self.top_k,
            feature_cache=state.get("feature_cache"),
            batch_size=self.batch_size,
        )

        boxes_out = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores_out = np.asarray(scores, dtype=np.float32).reshape(-1)
        masks_bool = np.asarray(masks, dtype=bool)
        if masks_bool.ndim == 3:
            masks_out = masks_bool[:, None, :, :]
        elif masks_bool.ndim == 4:
            masks_out = masks_bool
        else:
            orig_h = int(state["original_height"])
            orig_w = int(state["original_width"])
            masks_out = np.zeros((0, 1, orig_h, orig_w), dtype=bool)

        state["boxes"] = boxes_out
        state["scores"] = scores_out
        state["masks"] = masks_out
        return state

    def add_geometric_prompt(
        self,
        box: list[float] | np.ndarray,
        label: bool,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        """Run Pass 2 box-prompted mask refinement on the cached encoder ``DeviceTensor``s."""
        del label  # SAM box prompts use fixed corner labels [2, 3]; retained for protocol parity.
        if "backbone_out" not in state:
            raise ValueError("Must call set_image before add_geometric_prompt")

        cx, cy, bw, bh = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        nx0 = float(np.clip(cx - bw / 2.0, 0.0, 1.0))
        ny0 = float(np.clip(cy - bh / 2.0, 0.0, 1.0))
        nx1 = float(np.clip(cx + bw / 2.0, 0.0, 1.0))
        ny1 = float(np.clip(cy + bh / 2.0, 0.0, 1.0))

        point_coords = np.array(
            [
                [
                    [nx0 * CAD_SEG_ENCODER_SIZE, ny0 * CAD_SEG_ENCODER_SIZE],
                    [nx1 * CAD_SEG_ENCODER_SIZE, ny1 * CAD_SEG_ENCODER_SIZE],
                ]
            ],
            dtype=np.float32,
        )
        point_labels = np.array(
            [[_SAM_BOX_TOP_LEFT_LABEL, _SAM_BOX_BOTTOM_RIGHT_LABEL]], dtype=np.int32
        )

        mask_logits, iou_preds = self._decode_with_backbone(
            state["backbone_out"], point_coords, point_labels
        )
        logits_one = mask_logits[0]  # [3, Hm, Wm]
        ious_one = iou_preds[0]      # [3]

        best_idx = int(np.argmax(ious_one))
        best_score = float(np.clip(ious_one[best_idx], 0.0, 1.0))

        orig_h = int(state["original_height"])
        orig_w = int(state["original_width"])
        resized_logits = cv2.resize(
            logits_one[best_idx], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
        )
        mask_bool = resized_logits > 0.0

        ys, xs = np.nonzero(mask_bool)
        if len(xs) > 0:
            box_xyxy = [
                float(xs.min()),
                float(ys.min()),
                float(xs.max() + 1),
                float(ys.max() + 1),
            ]
        else:
            box_xyxy = [nx0 * orig_w, ny0 * orig_h, nx1 * orig_w, ny1 * orig_h]

        state["boxes"] = np.asarray([box_xyxy], dtype=np.float32)
        state["scores"] = np.asarray([best_score], dtype=np.float32)
        state["masks"] = mask_bool[None, None, :, :]
        return state

    def release(self) -> None:
        """Release all three TensorRT engines cleanly."""
        first_error: Exception | None = None
        for engine in (self.encoder_engine, self.decoder_engine, self.descriptor_engine):
            try:
                engine.release()
            except Exception as exc:  # noqa: BLE001 -- drain every engine before re-raising
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


__all__ = [
    "CAD_SEG_CROP_SIZE",
    "CAD_SEG_ENCODER_SIZE",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_GRID_SIZE",
    "DEFAULT_PRECISION",
    "DEFAULT_TOP_K",
    "CadGuidedTrtProcessor",
]
