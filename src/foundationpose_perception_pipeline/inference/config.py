#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-stage configuration for the inference path.

**Distinct from `foundationpose_perception_pipeline.config`**, which loads YAML profiles and tuned defaults
from disk. These are the small, immutable objects a stage actually needs at call time. The
former answers "what are the defaults for this deployment"; the latter answers "what is this
one stage configured to do right now".

The problem they solve: every stage used to read attributes straight off an
`argparse.Namespace`. That coupled the algorithms to *the command line*, with three costs that
only get worse as options multiply --

- adding an option meant editing every entry point that constructs the namespace, and forgetting
  one produced an `AttributeError` at the first call rather than at start-up;
- a library caller -- a service, a notebook, a test -- had to fabricate a Namespace carrying
  fields it did not care about, just to call one function;
- nothing declared which of the ~45 CLI flags a given stage actually read, so the blast radius
  of changing one was unknowable without grepping.

Each config is frozen, so a stage cannot mutate what it was handed, and each carries a
`from_args` builder so entry points keep parsing a CLI exactly as before. Adding a knob is now
one field plus one line in one builder, and the type says which stage owns it.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from foundationpose_perception_pipeline.config import (
    DEFAULT_DETECTION_PRESET,
    DEFAULT_DETECTION_PRESETS,
    DEFAULT_SAM3_RESOLUTION,
)
from foundationpose_perception_pipeline.inference.models import (
    DetectionPreset,
    SegmentationBackend,
)

_PRESET_META_KEYS = frozenset(
    {"backend", "confidence_threshold", "rerank_formula", "rerank_cutoff", "pose_nms_mm"}
)


def check_unit_float(name: str, value: float) -> None:
    """Raise ``ValueError`` unless ``value`` is finite and in ``[0, 1]``."""
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")


def check_pos_int(name: str, value: int) -> None:
    """Raise ``ValueError`` unless ``value`` is a positive integer (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def preset_for_backend(
    presets: Mapping[str, Mapping[str, Any]], backend: str
) -> tuple[str | None, dict[str, Any] | None]:
    """Return ``(preset_name, preset_map)`` matching ``backend``, or ``(None, None)``."""
    target = str(backend)
    direct = presets.get(target)
    if direct is not None and str(direct.get("backend", target)) == target:
        return target, dict(direct)
    for name, cfg in presets.items():
        if str(cfg.get("backend", "")) == target:
            return str(name), dict(cfg)
    return None, None


def preset_options_for_backend(
    presets: Mapping[str, Mapping[str, Any]],
    backend: str,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return non-meta options for ``backend``'s matching preset overlaid with non-None ``overrides``."""
    _, matched = preset_for_backend(presets, backend)
    merged: dict[str, Any] = (
        {k: v for k, v in matched.items() if k not in _PRESET_META_KEYS} if matched is not None else {}
    )
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                merged[key] = value
    return merged


@dataclass(frozen=True)
class DetectionConfig:
    """Backend-agnostic proposal generation configuration.

    Backend-specific settings live in ``options`` and are validated by each registered
    ``DetectionBackend`` (e.g. ``CadPromptedConfig`` for ``cad_prompted``).
    """

    confidence_threshold: float
    resolution: int = DEFAULT_SAM3_RESOLUTION
    preset: str = DEFAULT_DETECTION_PRESET
    backend: str = (
        SegmentationBackend.AUTO.value
        if DEFAULT_DETECTION_PRESET == DetectionPreset.AUTO
        else str(
            DEFAULT_DETECTION_PRESETS.get(DEFAULT_DETECTION_PRESET, {}).get(
                "backend", SegmentationBackend.SAM3.value
            )
        )
    )
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_unit_float("confidence_threshold", self.confidence_threshold)
        check_pos_int("resolution", self.resolution)
        object.__setattr__(self, "preset", str(self.preset))
        object.__setattr__(self, "backend", str(self.backend))
        if not self.backend:
            raise ValueError("backend must be a non-empty string")
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))

    @classmethod
    def from_preset(
        cls,
        preset: DetectionPreset | str,
        *,
        presets: Mapping[str, Mapping[str, object]] | None = None,
        backend: str | None = None,
        confidence_threshold: float | None = None,
        resolution: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> DetectionConfig:
        """Build from a named preset in ``defaults.yaml`` with optional explicit overrides."""
        preset_enum = DetectionPreset(preset)
        table = DEFAULT_DETECTION_PRESETS if presets is None else presets
        base_key = (
            DetectionPreset.CAD_PROMPTED
            if preset_enum == DetectionPreset.AUTO
            else preset_enum
        )
        raw = dict(table[str(base_key)])
        resolved_backend = (
            str(backend)
            if backend is not None
            else (
                SegmentationBackend.AUTO.value
                if preset_enum == DetectionPreset.AUTO
                else str(raw["backend"])
            )
        )
        if resolved_backend != SegmentationBackend.AUTO.value and resolved_backend != str(raw.get("backend", "")):
            _, matched = preset_for_backend(table, resolved_backend)
            raw = matched if matched is not None else {"backend": resolved_backend}
        merged_options: dict[str, Any] = {
            k: v for k, v in raw.items() if k not in _PRESET_META_KEYS
        }
        if options:
            for key, value in options.items():
                if value is not None:
                    merged_options[key] = value
        return cls(
            confidence_threshold=(
                float(confidence_threshold)
                if confidence_threshold is not None
                else float(raw.get("confidence_threshold", 0.2))
            ),
            resolution=int(resolution) if resolution is not None else DEFAULT_SAM3_RESOLUTION,
            preset=preset_enum.value,
            backend=resolved_backend,
            options=merged_options,
        )

    @classmethod
    def from_args(
        cls,
        args: argparse.Namespace,
        *,
        presets: Mapping[str, Mapping[str, object]] | None = None,
    ) -> DetectionConfig:
        """Build from a parsed CLI namespace, collecting backend options via the registry."""
        from foundationpose_perception_pipeline.inference.detect import detection_options_from_args

        preset = DetectionPreset(getattr(args, "detection_preset", DEFAULT_DETECTION_PRESET))
        return cls.from_preset(
            preset,
            presets=presets,
            backend=getattr(args, "segmentation_backend", None),
            confidence_threshold=getattr(args, "confidence_threshold", None),
            resolution=int(getattr(args, "resolution", DEFAULT_SAM3_RESOLUTION)),
            options=detection_options_from_args(args),
        )


@dataclass(frozen=True)
class PoseConfig:
    """FoundationPose hypothesis generation and refinement."""

    n_refine: int
    n_hypotheses: int

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> PoseConfig:
        """Build from a parsed CLI namespace."""
        return cls(n_refine=int(args.fp_n_refine), n_hypotheses=int(args.fp_n_hypotheses))


@dataclass(frozen=True)
class RefinementConfig:
    """CAD box-prompt refinement: which proposals get a second pass, and how they merge.

    `low_miou`/`high_miou` bound the band that gets replaced. Proposals below it are too wrong
    to rescue and above it are already good, so re-prompting either is cost without benefit.
    """

    policy: str
    low_miou: float
    high_miou: float
    nms_threshold: float

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> RefinementConfig:
        """Build from a parsed CLI namespace."""
        return cls(
            policy=str(args.sam3_refinement_policy),
            low_miou=float(args.refinement_low_miou),
            high_miou=float(args.refinement_high_miou),
            nms_threshold=float(args.refinement_nms_threshold),
        )


@dataclass(frozen=True)
class SelectionConfig:
    """Proposal reranking, keep/drop cutoff, and optional 3D pose NMS.

    Every weight here multiplies a quantity inference produced about itself -- the detector's own
    score and the IoUs between a proposal's mask and a CAD render of *its own predicted pose*.
    None of it touches ground truth, which is why this policy is deployable rather than an
    evaluation artefact.
    """

    policy: str
    cutoff: float
    weight_sam_score: float = 2.0
    weight_render_mask_iou: float = 4.0
    weight_render_box_iou: float = 1.0
    fp_score_divisor: float = 100.0
    pose_nms_mm: float = 0.0

    def __post_init__(self) -> None:
        """Reject a zero divisor or negative pose-NMS radius at construction rather than at the first proposal."""
        if not math.isfinite(self.fp_score_divisor) or self.fp_score_divisor == 0:
            raise ValueError("fp_score_divisor must be finite and non-zero")
        if not math.isfinite(self.pose_nms_mm) or self.pose_nms_mm < 0.0:
            raise ValueError(f"pose_nms_mm must be finite and >= 0, got {self.pose_nms_mm!r}")

    def formula_text(self) -> str:
        """Human-readable form of the rerank score, for reports and provenance."""
        return (
            f"{self.weight_sam_score:g} * sam_score"
            f" + {self.weight_render_mask_iou:g} * render_mask_iou"
            f" + {self.weight_render_box_iou:g} * render_box_iou"
            f" - fp_score / {self.fp_score_divisor:g}"
        )

    def score(self, *, sam_score: float, render_mask_iou: float, render_box_iou: float, fp_score: float) -> float:
        """Evaluate the rerank score for one proposal."""
        return (
            self.weight_sam_score * sam_score
            + self.weight_render_mask_iou * render_mask_iou
            + self.weight_render_box_iou * render_box_iou
            - fp_score / self.fp_score_divisor
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> SelectionConfig:
        """Build from a parsed CLI namespace."""
        return cls(
            policy=str(args.proposal_selection_policy),
            cutoff=float(args.rerank_cutoff),
            weight_sam_score=float(args.rerank_weight_sam_score),
            weight_render_mask_iou=float(args.rerank_weight_render_mask_iou),
            weight_render_box_iou=float(args.rerank_weight_render_box_iou),
            fp_score_divisor=float(args.rerank_fp_score_divisor),
            pose_nms_mm=float(getattr(args, "pose_nms_mm", 0.0)),
        )


@dataclass(frozen=True)
class InferenceConfig:
    """The four stage configs, built once per run.

    Bundled so an entry point hands the estimator one object instead of four, while each stage
    still receives only its own.
    """

    detection: DetectionConfig
    pose: PoseConfig
    refinement: RefinementConfig
    selection: SelectionConfig

    @classmethod
    def from_args(
        cls,
        args: argparse.Namespace,
        *,
        presets: Mapping[str, Mapping[str, object]] | None = None,
    ) -> InferenceConfig:
        """Build every stage config from one parsed CLI namespace."""
        return cls(
            detection=DetectionConfig.from_args(args, presets=presets),
            pose=PoseConfig.from_args(args),
            refinement=RefinementConfig.from_args(args),
            selection=SelectionConfig.from_args(args),
        )
