#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAD-prompted backend config, CLI flags, and ``DetectionBackend`` registration."""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from foundationpose_perception_pipeline.config import (
    DEFAULT_CAD_PROMPTED,
    DEFAULT_DETECTION_PRESETS,
    Settings,
)
from foundationpose_perception_pipeline.inference.config import check_pos_int, check_unit_float
from foundationpose_perception_pipeline.inference.detect import (
    DetectionBackend,
    SceneDetector,
    register_detection_backend,
)
from foundationpose_perception_pipeline.inference.models import (
    DINOV2_MODELS,
    GROUNDING_DINO_MODELS,
    SAM2_MODELS,
    DetectionPreset,
    Dinov2Variant,
    GroundingDinoVariant,
    ModelPaths,
    Sam2Variant,
    SegmentationBackend,
    TrtPrecision,
    non_empty_file,
)

_CP_DEFAULTS = DEFAULT_DETECTION_PRESETS[DetectionPreset.CAD_PROMPTED]
_DEFAULT_GDINO_VARIANT = GroundingDinoVariant(str(_CP_DEFAULTS["gdino_variant"]))
_DEFAULT_SAM2_VARIANT = Sam2Variant(str(_CP_DEFAULTS["sam2_variant"]))
_DEFAULT_DINOV2_VARIANT = Dinov2Variant(str(_CP_DEFAULTS["dinov2_variant"]))
_DEFAULT_TRT_PRECISION = TrtPrecision(str(_CP_DEFAULTS["trt_precision"]))
_MIN_PATCH_MATCHER_VIEWS = 256

# (argparse_attr, CadPromptedConfig_field_or_None, cli_flag, argparse_kwargs)
_CLI_SPECS: tuple[tuple[str, str | None, str, dict[str, Any]], ...] = (
    ("gdino_variant", "gdino_variant", "--gdino-variant", {"choices": [v.value for v in GroundingDinoVariant], "help": "Grounding-DINO backbone variant (base or tiny)."}),
    ("gdino_box_thresh", "gdino_box_thresh", "--gdino-box-thresh", {"type": float, "help": "Grounding-DINO box confidence threshold."}),
    ("sam2_variant", "sam2_variant", "--sam2-variant", {"choices": [v.value for v in Sam2Variant], "help": "SAM 2.1 backbone variant (large or tiny)."}),
    ("dinov2_variant", "dinov2_variant", "--dinov2-variant", {"choices": [v.value for v in Dinov2Variant], "help": "DINOv2 descriptor variant (large or small)."}),
    ("trt_precision", "trt_precision", "--trt-precision", {"choices": [p.value for p in TrtPrecision], "help": "TensorRT builder precision for Grounding-DINO, SAM 2.1, and DINOv2 (fp32, fp16, or bf16)."}),
    ("cad_models_dir", None, "--cad-models-dir", {"type": Path, "help": "Directory holding Grounding-DINO, SAM 2.1, and DINOv2 ONNX/plan files."}),
    ("cad_top_k", "top_k", "--cad-top-k", {"type": int, "help": "Maximum CAD proposals kept per target."}),
    ("cad_pred_iou_thresh", "pred_iou_thresh", "--cad-pred-iou-thresh", {"type": float, "help": "SAM 2.1 box-decoded predicted-IoU threshold."}),
    ("cad_nms_iou_thresh", "nms_iou_thresh", "--cad-nms-iou-thresh", {"type": float, "help": "Mask-NMS IoU threshold for box-decoded proposals."}),
    ("cad_min_mask_pixels", "min_mask_pixels", "--cad-min-mask-pixels", {"type": int, "help": "Minimum full-res pixels for decoded proposals."}),
    ("cad_batch_size", "batch_size", "--cad-batch-size", {"type": int, "help": "Max batch size for SAM 2.1 decoder and DINOv2."}),
    ("cad_num_views", "num_views", "--cad-num-views", {"type": int, "help": "Number of spherical CAD template viewpoints."}),
    ("cad_num_inplane_rotations", "num_inplane_rotations", "--cad-num-inplane-rotations", {"type": int, "help": "In-plane camera rolls per CAD viewpoint."}),
    ("cad_template_cache_dir", "template_cache_dir", "--cad-template-cache-dir", {"type": Path, "help": "Explicit directory for CAD template .npz cache."}),
    ("no_cad_template_cache", "no_template_cache", "--no-cad-template-cache", {"action": "store_true", "help": "Disable persistent disk caching of CAD template banks."}),
)


@dataclass(frozen=True)
class CadPromptedConfig:
    """Validated configuration owned by the Grounding-DINO + SAM 2.1 + DINOv2 CAD backend."""

    gdino_variant: GroundingDinoVariant = _DEFAULT_GDINO_VARIANT
    gdino_box_thresh: float = float(_CP_DEFAULTS["gdino_box_thresh"])
    sam2_variant: Sam2Variant = _DEFAULT_SAM2_VARIANT
    dinov2_variant: Dinov2Variant = _DEFAULT_DINOV2_VARIANT
    trt_precision: TrtPrecision = _DEFAULT_TRT_PRECISION
    top_k: int = int(_CP_DEFAULTS["top_k"])
    pred_iou_thresh: float = float(_CP_DEFAULTS["pred_iou_thresh"])
    nms_iou_thresh: float = float(_CP_DEFAULTS["nms_iou_thresh"])
    min_mask_pixels: int = int(_CP_DEFAULTS["min_mask_pixels"])
    batch_size: int = int(_CP_DEFAULTS["batch_size"])
    num_views: int = int(_CP_DEFAULTS["num_views"])
    num_inplane_rotations: int = int(_CP_DEFAULTS["num_inplane_rotations"])
    template_image_size: int = int(_CP_DEFAULTS["template_image_size"])
    max_render_faces: int = int(_CP_DEFAULTS["max_render_faces"])
    decimation_target_faces: int = int(_CP_DEFAULTS["decimation_target_faces"])
    template_cache_dir: Path | None = None
    no_template_cache: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "gdino_variant", GroundingDinoVariant(self.gdino_variant))
        object.__setattr__(self, "sam2_variant", Sam2Variant(self.sam2_variant))
        object.__setattr__(self, "dinov2_variant", Dinov2Variant(self.dinov2_variant))
        object.__setattr__(self, "trt_precision", TrtPrecision(self.trt_precision))
        if self.template_cache_dir is not None and not isinstance(self.template_cache_dir, Path):
            object.__setattr__(self, "template_cache_dir", Path(self.template_cache_dir))
        for name in ("gdino_box_thresh", "pred_iou_thresh", "nms_iou_thresh"):
            check_unit_float(name, getattr(self, name))
        for name in (
            "top_k",
            "min_mask_pixels",
            "batch_size",
            "num_views",
            "num_inplane_rotations",
            "template_image_size",
            "max_render_faces",
            "decimation_target_faces",
        ):
            check_pos_int(name, getattr(self, name))
        if self.no_template_cache and self.template_cache_dir is not None:
            raise ValueError("Cannot pass both template_cache_dir and no_template_cache=True")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None) -> CadPromptedConfig:
        """Build a validated ``CadPromptedConfig`` from a preset/options mapping."""
        if not mapping:
            return cls()
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in mapping.items() if k in known and v is not None})


def _missing_cad_prompted_files(
    models_dir: Path,
    options: Mapping[str, Any],
    *,
    require_box_decoder: bool = False,
) -> list[str]:
    del require_box_decoder
    cp_cfg = CadPromptedConfig.from_mapping(options)
    paths = ModelPaths.configured(models_dir)
    s2_names = SAM2_MODELS[cp_cfg.sam2_variant]
    required = (
        GROUNDING_DINO_MODELS[cp_cfg.gdino_variant],
        s2_names["encoder"],
        s2_names["decoder"],
        DINOV2_MODELS[cp_cfg.dinov2_variant],
    )
    return [f"{name}.onnx" for name in required if not non_empty_file(paths.preferred(name))]


def _create_cad_prompted_detector(
    config: Any,
    *,
    models_dir: Path,
    device: str = "cuda",
    settings: Settings | None = None,
    require_box_decoder: bool = False,
) -> SceneDetector:
    del require_box_decoder
    from foundationpose_perception_pipeline.config import parse_cuda_device_id
    from foundationpose_perception_pipeline.inference.cad_prompted.detector import CadPromptedDetector
    from foundationpose_perception_pipeline.inference.cad_prompted.patch_matcher import TrtPatchMatcher
    from foundationpose_perception_pipeline.inference.dinov2.trt_processor import Dinov2TrtProcessor
    from foundationpose_perception_pipeline.inference.grounding_dino.trt_processor import (
        GroundingDinoTrtProcessor,
    )
    from foundationpose_perception_pipeline.inference.sam2.trt_processor import Sam2TrtProcessor
    from foundationpose_perception_pipeline.inference.trt import release_resources

    cp_cfg = CadPromptedConfig.from_mapping(getattr(config, "options", None))
    paths = ModelPaths.configured(models_dir)
    created: list[Any] = []
    try:
        sam2 = Sam2TrtProcessor(
            variant=cp_cfg.sam2_variant,
            models_dir=paths.root,
            device=device,
            precision=cp_cfg.trt_precision,
            max_batch_size=cp_cfg.batch_size,
        )
        created.append(sam2)
        dinov2 = Dinov2TrtProcessor(
            variant=cp_cfg.dinov2_variant,
            models_dir=paths.root,
            device=device,
            precision=cp_cfg.trt_precision,
            batch_size=cp_cfg.batch_size,
        )
        created.append(dinov2)
        patch_matcher = TrtPatchMatcher(
            num_patches=dinov2.patch_grid * dinov2.patch_grid,
            dim=dinov2.descriptor_dim,
            device_id=parse_cuda_device_id(device),
            precision=cp_cfg.trt_precision,
            max_views=max(_MIN_PATCH_MATCHER_VIEWS, cp_cfg.num_views * cp_cfg.num_inplane_rotations),
            models_dir=paths.root,
        )
        created.append(patch_matcher)
        box_proposer = GroundingDinoTrtProcessor(
            variant=cp_cfg.gdino_variant,
            models_dir=paths.root,
            device=device,
            precision=cp_cfg.trt_precision,
        )
        created.append(box_proposer)
        cp_settings = settings.cad_prompted if settings is not None else DEFAULT_CAD_PROMPTED
        cache_dir = None if cp_cfg.no_template_cache else (cp_cfg.template_cache_dir or paths.template_cache)
        return CadPromptedDetector(
            sam2,
            dinov2,
            box_proposer=box_proposer,
            patch_matcher=patch_matcher,
            config=cp_cfg,
            confidence_threshold=float(config.confidence_threshold),
            scoring_config=cp_settings,
            template_cache_dir=cache_dir,
            max_cached_banks=cp_settings.max_cached_banks,
            max_texture_side=cp_settings.max_texture_side,
            dark_albedo_floor=cp_settings.dark_albedo_floor,
        )
    except Exception:
        with contextlib.suppress(Exception):
            release_resources(*reversed(created))
        raise


def _add_cad_prompted_arguments(parser: argparse.ArgumentParser) -> None:
    for _attr, _key, flag, kwargs in _CLI_SPECS:
        extra = dict(kwargs)
        if extra.get("action") != "store_true":
            extra.setdefault("default", None)
        parser.add_argument(flag, **extra)


def _extract_cli_values(args: argparse.Namespace, *, as_flags: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for attr, key, flag, kwargs in _CLI_SPECS:
        target = flag if as_flags else key
        if target is None:
            continue
        val = getattr(args, attr, None)
        if kwargs.get("action") == "store_true":
            if val:
                out[target] = True
        elif val is not None:
            out[target] = Path(val).expanduser().resolve() if kwargs.get("type") is Path else val
    return out


def _cad_prompted_options_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return _extract_cli_values(args, as_flags=False)


def _cad_prompted_models_dir(args: argparse.Namespace) -> Path | None:
    return getattr(args, "cad_models_dir", None)


def _cad_prompted_forwarded_flags(args: argparse.Namespace) -> dict[str, Any]:
    return _extract_cli_values(args, as_flags=True)


def _cad_prompted_provenance(config: Any, detector: Any) -> dict[str, Any]:
    cp_cfg = CadPromptedConfig.from_mapping(getattr(config, "options", None))
    cache_dir = getattr(detector, "template_cache_dir", None)
    return {
        "gdino_variant": str(cp_cfg.gdino_variant),
        "gdino_box_thresh": float(cp_cfg.gdino_box_thresh),
        "sam2_variant": str(cp_cfg.sam2_variant),
        "dinov2_variant": str(cp_cfg.dinov2_variant),
        "trt_precision": str(cp_cfg.trt_precision),
        "template_cache_dir": str(cache_dir) if cache_dir is not None else None,
    }


register_detection_backend(
    DetectionBackend(
        name=SegmentationBackend.CAD_PROMPTED.value,
        missing_files=_missing_cad_prompted_files,
        create=_create_cad_prompted_detector,
        describe="CAD-prompted Grounding-DINO + SAM 2.1 + DINOv2 TensorRT detector",
        priority=10,
        add_arguments=_add_cad_prompted_arguments,
        options_from_args=_cad_prompted_options_from_args,
        models_dir_from_args=_cad_prompted_models_dir,
        forwarded_flags=_cad_prompted_forwarded_flags,
        provenance=_cad_prompted_provenance,
    )
)
