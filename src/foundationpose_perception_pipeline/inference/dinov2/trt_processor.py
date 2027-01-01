#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone TensorRT DINOv2 ViT/14 visual-descriptor backend."""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path

import numpy as np

from foundationpose_perception_pipeline.config import parse_cuda_device_id
from foundationpose_perception_pipeline.geometry import l2_normalize
from foundationpose_perception_pipeline.inference.config import check_pos_int
from foundationpose_perception_pipeline.inference.models import (
    DEFAULT_DINOV2_CROP_SIZE,
    DINOV2_IO,
    DINOV2_MODELS,
    Dinov2Variant,
    ModelPaths,
    TrtPrecision,
)
from foundationpose_perception_pipeline.inference.trt import (
    DEFAULT_OPT_BATCH,
    TRTEngine,
    infer_batched,
    release_resources,
)
from foundationpose_perception_pipeline.inference.trt_build import source_model_digest

logger = logging.getLogger(__name__)


def _compute_descriptor_id(
    source_path: Path,
    *,
    precision: TrtPrecision,
    crop_size: int,
    patch_grid: int,
    descriptor_dim: int,
    engine_path: Path | None = None,
    model_digest: str | None = None,
) -> str:
    """Derive a stable descriptor ID from precision, geometry, and the model digest."""
    digest = model_digest if model_digest is not None else source_model_digest(source_path, engine_path=engine_path)
    payload = f"dinov2|{precision}|{crop_size}|{patch_grid}|{descriptor_dim}|{digest}"
    return hashlib.sha256(payload.encode()).hexdigest()


class Dinov2TrtProcessor:
    """TensorRT executor for batched DINOv2 ``(cls_token, patch_tokens)`` crop extraction."""

    def __init__(
        self,
        *,
        variant: Dinov2Variant | str = Dinov2Variant.LARGE,
        models_dir: Path | str | None = None,
        device: str = "cuda",
        precision: TrtPrecision | str = TrtPrecision.FP16,
        batch_size: int = 64,
        crop_size: int = DEFAULT_DINOV2_CROP_SIZE,
    ) -> None:
        self.variant = Dinov2Variant(variant)
        self.precision = TrtPrecision(precision)
        check_pos_int("batch_size", batch_size)
        check_pos_int("crop_size", crop_size)
        self.batch_size = int(batch_size)
        self.device = device
        self.device_id = parse_cuda_device_id(device)
        self.paths = ModelPaths.configured(models_dir)

        model_name = DINOV2_MODELS[self.variant]
        source_path = self.paths.preferred(model_name)
        opt_batch = min(DEFAULT_OPT_BATCH, self.batch_size)
        profiles = {
            DINOV2_IO.inputs[0]: (
                (1, 3, crop_size, crop_size),
                (opt_batch, 3, crop_size, crop_size),
                (self.batch_size, 3, crop_size, crop_size),
            ),
        }
        self.engine = TRTEngine(
            source_path,
            device_id=self.device_id,
            models_dir=self.paths.root,
            profiles=profiles,
            precision=str(self.precision),
        )
        try:
            # Introspect spatial crop size, patch count, and embedding dim directly from the TRT engine.
            in_shape = self.engine.tensor_shape(DINOV2_IO.inputs[0])
            self.crop_size = int(in_shape[2]) if len(in_shape) == 4 and in_shape[2] > 0 else int(crop_size)
            patch_shape = self.engine.tensor_shape(DINOV2_IO.outputs[1])
            cls_shape = self.engine.tensor_shape(DINOV2_IO.outputs[0])
            if len(patch_shape) != 3 or patch_shape[1] <= 0 or patch_shape[2] <= 0:
                raise ValueError(f"Unexpected DINOv2 patch_tokens shape from engine: {patch_shape}")
            if len(cls_shape) == 2 and cls_shape[1] > 0 and cls_shape[1] != patch_shape[2]:
                raise ValueError(f"DINOv2 cls_token dim {cls_shape[1]} != patch_tokens dim {patch_shape[2]}")
            self.num_patches = int(patch_shape[1])
            self.descriptor_dim = int(patch_shape[2])
            grid = round(math.sqrt(self.num_patches))
            if grid * grid != self.num_patches:
                raise ValueError(f"Expected square DINOv2 patch grid, got {self.num_patches} patches")
            self.patch_grid = int(grid)
            self.descriptor_id = _compute_descriptor_id(
                source_path,
                precision=self.precision,
                crop_size=self.crop_size,
                patch_grid=self.patch_grid,
                descriptor_dim=self.descriptor_dim,
                engine_path=getattr(self.engine, "engine_path", None),
                model_digest=getattr(self.engine, "source_digest", None),
            )
        except Exception:
            try:
                release_resources(self.engine)
            except Exception as rel_exc:  # noqa: BLE001 -- preserve root constructor error
                logger.warning("Failed to release DINOv2 engine during rollback: %s", rel_exc)
            raise

    def encode_crops(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run batched ``[N, 3, S, S]`` float32 ImageNet-normalized crops -> L2-normalized tokens."""
        crops_f32 = np.ascontiguousarray(crops, dtype=np.float32)
        if crops_f32.ndim != 4 or crops_f32.shape[1:] != (3, self.crop_size, self.crop_size):
            raise ValueError(
                f"Expected crops of shape (N, 3, {self.crop_size}, {self.crop_size}), got {crops_f32.shape}"
            )
        if int(crops_f32.shape[0]) == 0:
            return (
                np.zeros((0, self.descriptor_dim), dtype=np.float32),
                np.zeros((0, self.num_patches, self.descriptor_dim), dtype=np.float32),
            )

        cls_name, patch_name = DINOV2_IO.outputs
        out = infer_batched(
            self.engine,
            {DINOV2_IO.inputs[0]: crops_f32},
            max_batch_size=self.batch_size,
            output_names=DINOV2_IO.outputs,
        )
        return l2_normalize(out[cls_name], axis=-1), l2_normalize(out[patch_name], axis=-1)

    def release(self) -> None:
        """Release the underlying TensorRT descriptor engine."""
        release_resources(getattr(self, "engine", None))
