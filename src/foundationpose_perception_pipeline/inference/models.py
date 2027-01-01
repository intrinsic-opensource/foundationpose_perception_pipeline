#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic model locations, enums, and ONNX I/O contracts."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from foundationpose_perception_pipeline.config import models_dir_default
from foundationpose_perception_pipeline.io.files import non_empty_file

SAM2_ENCODER_SIZE: int = 1024
DEFAULT_DINOV2_CROP_SIZE: int = 224
#: Vocabulary shipped with SAM3 and copied next to the exported engines during ONNX export.
BPE_VOCAB_FILENAME: str = "bpe_simple_vocab_16e6.txt.gz"


def make_lazy_getattr(
    module_name: str,
    module_globals: dict[str, Any],
    exports: Mapping[str, tuple[str, str]],
) -> Callable[[str], Any]:
    """Build a PEP 562 ``__getattr__`` that lazily imports and caches ``exports`` entries."""

    def __getattr__(name: str) -> Any:
        target = exports.get(name)
        if target is None:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        mod_name, attr_name = target
        module = importlib.import_module(mod_name, module_name)
        value = getattr(module, attr_name)
        module_globals[name] = value
        return value

    return __getattr__


def release_resources(*objs: Any) -> None:
    """Call ``release()`` on every non-None object, draining all before re-raising the first error."""
    first_error: Exception | None = None
    for obj in objs:
        if obj is None:
            continue
        try:
            obj.release()
        except Exception as exc:  # noqa: BLE001 -- drain every resource before re-raising
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


class SegmentationBackend(StrEnum):
    """Supported segmentation backend identifiers."""

    AUTO = "auto"
    SAM3 = "sam3"
    CAD_PROMPTED = "cad_prompted"


class DetectionPreset(StrEnum):
    """Named detection presets defined in ``config/defaults.yaml``."""

    AUTO = "auto"
    CAD_PROMPTED = "cad_prompted"
    TEXT_PROMPTED = "text_prompted"


class Sam2Variant(StrEnum):
    """Supported SAM 2.1 image-backbone variants."""

    LARGE = "large"
    TINY = "tiny"


class Dinov2Variant(StrEnum):
    """Supported DINOv2 ViT/14 visual-descriptor variants."""

    LARGE = "large"
    SMALL = "small"


class TrtPrecision(StrEnum):
    """Supported TensorRT builder precisions."""

    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"


class GroundingDinoVariant(StrEnum):
    """Supported Grounding-DINO backbone variants (Apache-2.0, BERT-free frozen prompt)."""

    BASE = "base"
    TINY = "tiny"


GROUNDING_DINO_INPUT_HW: tuple[int, int] = (800, 1066)


@dataclass(frozen=True)
class OnnxIOSpec:
    """Shared ONNX input/output tensor names consumed by exporters and TRT processors."""

    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


STEREO_MODEL = "deployable_foundation_stereo_s_dynamic_v2.0"

SAM3_MODELS: dict[str, str] = {
    "vision": "sam3_vision_encoder",
    "text": "sam3_text_encoder",
    "decoder": "sam3_mask_decoder",
    "box_decoder": "sam3_box_decoder",
}

SAM2_MODELS: dict[Sam2Variant, dict[str, str]] = {
    Sam2Variant.LARGE: {
        "encoder": "sam21_large_image_encoder",
        "decoder": "sam21_large_mask_decoder",
    },
    Sam2Variant.TINY: {
        "encoder": "sam21_tiny_image_encoder",
        "decoder": "sam21_tiny_mask_decoder",
    },
}

DINOV2_MODELS: dict[Dinov2Variant, str] = {
    Dinov2Variant.LARGE: "dinov2_vitl14",
    Dinov2Variant.SMALL: "dinov2_vits14",
}

GROUNDING_DINO_MODELS: dict[GroundingDinoVariant, str] = {
    GroundingDinoVariant.BASE: "grounding_dino_base",
    GroundingDinoVariant.TINY: "grounding_dino_tiny",
}

SAM2_ENCODER_IO = OnnxIOSpec(
    inputs=("image",),
    outputs=("image_embed", "high_res_0", "high_res_1"),
)
SAM2_DECODER_IO = OnnxIOSpec(
    inputs=("image_embed", "high_res_0", "high_res_1", "point_coords", "point_labels"),
    outputs=("mask_logits", "iou_preds"),
)
DINOV2_IO = OnnxIOSpec(
    inputs=("crops",),
    outputs=("cls_token", "patch_tokens"),
)
GROUNDING_DINO_IO = OnnxIOSpec(
    inputs=("pixel_values",),
    outputs=("scores", "pred_boxes"),
)


@dataclass(frozen=True)
class ModelPaths:
    """Use an explicit directory, ``$PERCEPTION_PIPELINE_MODELS_DIR``, or ``defaults.yaml``'s ``models_dir``.

    Entry points should resolve a profile's ``models_dir`` once and pass it explicitly; calling
    ``configured(None)`` falls back to ``models_dir_default()`` without reading ``sys.argv``.

    Named plans are user-supplied overrides. Automatically built plans live in the
    same cache directory with a fingerprint suffix; there is no directory search.
    """

    root: Path

    @classmethod
    def configured(cls, root: Path | str | None = None) -> ModelPaths:
        return cls(Path(root).expanduser().resolve() if root is not None else models_dir_default())

    @property
    def engine_cache(self) -> Path:
        return self.root / "engine_cache"

    @property
    def template_cache(self) -> Path:
        return self.root / "template_cache"

    def onnx(self, name: str) -> Path:
        return self.root / f"{name}.onnx"

    def engine(self, name: str) -> Path:
        return self.engine_cache / f"{name}.plan"

    def preferred(self, name: str) -> Path:
        """Return the best artifact available for `name`, in precedence order.

        1. `{name}.plan`, a user-supplied override.
        2. The ONNX source, which `TRTEngine` resolves through `build_cached_engine`: that
           computes the cache key and reuses the matching fingerprinted plan or builds one.
        """
        engine = self.engine(name)
        if non_empty_file(engine):
            return engine
        return self.onnx(name)
