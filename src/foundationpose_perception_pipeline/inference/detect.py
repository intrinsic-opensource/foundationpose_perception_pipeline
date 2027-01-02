#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Detection registry and uniform detector protocol, mirroring ``inference/depth.py``.

A *detection backend* supplies proposals for one scene and refines them from CAD box prompts.
Both shipped backends (``sam3`` and ``cad_prompted``) register themselves through the same
``DetectionBackend`` registry that external extensions use via ``extensions.py``, so adding a
new detector requires no branching in this module, ``engine.py``, or the CLI scripts.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from foundationpose_perception_pipeline.config import (
    ConfigError,
    Settings,
    preparse_flag,
    rerank_weights_from_formula,
    resolve_rerank_overrides,
)
from foundationpose_perception_pipeline.inference.config import (
    DetectionConfig,
    InferenceConfig,
    preset_for_backend,
    preset_options_for_backend,
)
from foundationpose_perception_pipeline.inference.models import (
    DetectionPreset,
    ModelPaths,
    SegmentationBackend,
)

AUTO_DETECTION_BACKEND = SegmentationBackend.AUTO.value
_CORE_FORWARDED_FLAGS: tuple[tuple[str, str], ...] = (
    ("detection_preset", "--detection-preset"),
    ("segmentation_backend", "--segmentation-backend"),
    ("pose_nms_mm", "--pose-nms-mm"),
)
_RERANK_WEIGHT_ARG_MAP: tuple[tuple[str, str], ...] = (
    ("rerank_weight_sam_score", "weight_sam_score"),
    ("rerank_weight_render_mask_iou", "weight_render_mask_iou"),
    ("rerank_weight_render_box_iou", "weight_render_box_iou"),
    ("rerank_fp_score_divisor", "fp_score_divisor"),
)
_PER_PASS_EXCLUDED_KEYS = frozenset(
    {
        "boxes",
        "scores",
        "masks",
        "scene_proposals",
        "feature_cache",
        "proposal_geom_cache",
        "proposal_shape_cache",
    }
)


class TrackExplicitAction(argparse.Action):
    """Store a parsed value and record its ``dest`` in ``namespace._explicit_args``."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        del parser, option_string
        setattr(namespace, self.dest, values)
        explicit = getattr(namespace, "_explicit_args", None)
        if explicit is None:
            explicit = set()
            namespace._explicit_args = explicit
        explicit.add(self.dest)


def explicit_args_from_namespace(args: argparse.Namespace) -> frozenset[str]:
    """Return the set of CLI argument ``dest`` names explicitly supplied via ``TrackExplicitAction``."""
    return frozenset(getattr(args, "_explicit_args", ()))


def is_auto_detection(args: argparse.Namespace) -> bool:
    """Return ``True`` when the active detection backend is deferred to runtime auto-resolution."""
    backend = getattr(args, "segmentation_backend", None)
    if backend is not None:
        return str(backend) == AUTO_DETECTION_BACKEND
    return str(getattr(args, "detection_preset", "")) == DetectionPreset.AUTO


@runtime_checkable
class SceneDetector(Protocol):
    """Uniform scene-level proposal and Pass 2 box-refinement strategy used by ``PoseEstimator``."""

    confidence_threshold: float

    def encode_scene(
        self,
        image: Any,
        *,
        depth_m: np.ndarray | None = None,
        camera_matrix: np.ndarray | None = None,
    ) -> dict[str, Any]: ...

    def detect_target(
        self,
        *,
        prompt: str,
        target: Any | None,
        pose_renderer: Any | None,
        state: dict[str, Any],
    ) -> dict[str, Any]: ...

    def add_geometric_prompt(self, box: Any, label: bool, state: dict[str, Any]) -> dict[str, Any]: ...
    def release(self) -> None: ...


class _LegacyTextDetectorAdapter:
    """Adapt a raw ``Sam3TrtProcessor``-like object (``set_image``/``set_text_prompt``) to ``SceneDetector``."""

    def __init__(self, processor: Any) -> None:
        self._processor = processor

    @property
    def confidence_threshold(self) -> float:
        return float(getattr(self._processor, "confidence_threshold", 0.2))

    def encode_scene(
        self,
        image: Any,
        *,
        depth_m: np.ndarray | None = None,
        camera_matrix: np.ndarray | None = None,
    ) -> dict[str, Any]:
        del depth_m, camera_matrix
        return dict(self._processor.set_image(image))

    def detect_target(
        self,
        *,
        prompt: str,
        target: Any | None,
        pose_renderer: Any | None,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        del target, pose_renderer
        return dict(self._processor.set_text_prompt(prompt=prompt, state=state))

    def add_geometric_prompt(self, box: Any, label: bool, state: dict[str, Any]) -> dict[str, Any]:
        return dict(self._processor.add_geometric_prompt(box=box, label=label, state=state))

    def release(self) -> None:
        if hasattr(self._processor, "release"):
            self._processor.release()


def as_scene_detector(processor: Any) -> SceneDetector:
    """Return ``processor`` directly if it already implements ``SceneDetector``, else adapt it."""
    if isinstance(processor, SceneDetector):
        return processor
    return _LegacyTextDetectorAdapter(processor)


def base_text_state_from_prompt_state(prompt_state: dict[str, Any]) -> dict[str, Any]:
    """Extract reusable per-target state needed for Pass 2 box refinement (backend-agnostic)."""
    base: dict[str, Any] = {
        "original_height": prompt_state["original_height"],
        "original_width": prompt_state["original_width"],
        "backbone_out": prompt_state["backbone_out"],
    }
    for key, value in prompt_state.items():
        if key not in base and key not in _PER_PASS_EXCLUDED_KEYS:
            base[key] = value
    return base


@dataclass(frozen=True)
class DetectionBackend:
    """One registered proposal/refinement backend (built-in or supplied via ``extensions.py``)."""

    name: str
    missing_files: Callable[..., list[str]]
    create: Callable[..., SceneDetector]
    describe: str = ""
    priority: int = 100
    add_arguments: Callable[[argparse.ArgumentParser], None] | None = None
    options_from_args: Callable[[argparse.Namespace], dict[str, Any]] = field(default=lambda _args: {})
    models_dir_from_args: Callable[[argparse.Namespace], Path | None] = field(default=lambda _args: None)
    forwarded_flags: Callable[[argparse.Namespace], dict[str, Any]] = field(default=lambda _args: {})
    provenance: Callable[[Any, Any], dict[str, Any]] = field(default=lambda _cfg, _det: {})


_BACKENDS: dict[str, DetectionBackend] = {}
_BUILTINS_LOADED: list[bool] = [False]


def register_detection_backend(backend: DetectionBackend) -> None:
    """Register a detection backend, refusing duplicate names or the reserved ``auto`` sentinel."""
    if not backend.name or backend.name == AUTO_DETECTION_BACKEND:
        raise ValueError(f"Invalid detection backend name: {backend.name!r}")
    if backend.name in _BACKENDS:
        raise ValueError(f"detection backend {backend.name!r} is already registered")
    _BACKENDS[backend.name] = backend


def _ensure_builtin_backends() -> None:
    if _BUILTINS_LOADED[0]:
        return
    from foundationpose_perception_pipeline.inference.cad_prompted import (
        backend as _cad_backend,  # noqa: F401
    )
    from foundationpose_perception_pipeline.inference.sam3 import backend as _sam3_backend  # noqa: F401

    _BUILTINS_LOADED[0] = True


def registered_detection_backends() -> dict[str, DetectionBackend]:
    """Return all registered detection backends (built-ins plus external extensions)."""
    _ensure_builtin_backends()
    from foundationpose_perception_pipeline.extensions import load_extensions

    load_extensions()
    return dict(_BACKENDS)


def detection_backend_choices() -> tuple[str, ...]:
    """Values ``--segmentation-backend`` accepts: ``auto`` plus every registered backend."""
    return (AUTO_DETECTION_BACKEND, *sorted(registered_detection_backends()))


def _ordered_backends(backends: Mapping[str, DetectionBackend]) -> list[DetectionBackend]:
    return sorted(backends.values(), key=lambda b: (b.priority, b.name))


def missing_backend_files(
    backend: str,
    models_dir: Path | str | None = None,
    *,
    options: Mapping[str, Any] | None = None,
    require_box_decoder: bool = False,
) -> list[str]:
    """Return missing (or 0-byte) model files required by ``backend`` under ``models_dir``."""
    backends = registered_detection_backends()
    key = str(backend)
    if key not in backends:
        raise ValueError(
            f"Unknown detection backend {backend!r}; registered: {', '.join(sorted(backends))}"
        )
    paths = ModelPaths.configured(models_dir)
    return list(
        backends[key].missing_files(
            paths.root,
            dict(options or {}),
            require_box_decoder=require_box_decoder,
        )
    )


def resolve_detection_backend(
    requested: str,
    *,
    default_models_dir: Path | str | None = None,
    models_dir_overrides: Mapping[str, Path | str | None] | None = None,
    options: Mapping[str, Any] | None = None,
    presets: Mapping[str, Mapping[str, Any]] | None = None,
    require_box_decoder: bool = False,
) -> tuple[str, Path]:
    """Resolve ``requested`` (or ``auto``) and return ``(backend_name, resolved_models_dir)``."""
    backends = registered_detection_backends()
    overrides = models_dir_overrides or {}
    default_root = ModelPaths.configured(default_models_dir).root
    opts = dict(options or {})

    def _dir_for(name: str) -> Path:
        raw = overrides.get(name)
        return Path(raw).expanduser().resolve() if raw is not None else default_root

    def _opts_for(name: str) -> dict[str, Any]:
        return preset_options_for_backend(presets, name, opts) if presets is not None else opts

    req = str(requested)
    if req != AUTO_DETECTION_BACKEND:
        if req not in backends:
            raise ValueError(
                f"Unknown detection backend {requested!r}; choices: {', '.join(detection_backend_choices())}"
            )
        root = _dir_for(req)
        missing = backends[req].missing_files(root, _opts_for(req), require_box_decoder=require_box_decoder)
        if missing:
            raise FileNotFoundError(
                f"Missing required files for {req} backend in {root}: {', '.join(missing)}"
            )
        return req, root

    missing_summary: list[str] = []
    for entry in _ordered_backends(backends):
        root = _dir_for(entry.name)
        missing = entry.missing_files(root, _opts_for(entry.name), require_box_decoder=require_box_decoder)
        if not missing:
            return entry.name, root
        missing_summary.append(f"{entry.name} ({root}) missing: {', '.join(missing)}")

    raise FileNotFoundError(f"No complete detection backend found. {'; '.join(missing_summary)}.")


def preparse_detection_preset(argv: list[str] | None = None) -> str | None:
    """Extract the last ``--detection-preset`` from argv before parser defaults are materialized."""
    return preparse_flag("--detection-preset", argv)


def resolve_preset_defaults(
    settings: Settings,
    *,
    preset_name: str | None = None,
    backend: str | None = None,
    backend_overridden: bool = False,
) -> dict[str, Any]:
    """Compute matched confidence/rerank defaults for a preset and optional concrete backend."""
    profile_preset = str(settings.detection.preset)
    profile_backend = (
        None
        if profile_preset == DetectionPreset.AUTO
        else str(settings.detection.active_preset(profile_preset).get("backend", ""))
    )
    active_name = profile_preset if preset_name is None else str(preset_name)
    req_backend = None if backend is None or str(backend) == AUTO_DETECTION_BACKEND else str(backend)

    matched_name: str | None
    if req_backend is not None:
        effective_backend: str | None = req_backend
        cand = settings.detection.presets.get(active_name) if active_name != DetectionPreset.AUTO else None
        if cand is not None and str(cand.get("backend", "")) == req_backend:
            matched_name, preset_map = active_name, dict(cand)
        else:
            matched_name, matched_map = preset_for_backend(settings.detection.presets, req_backend)
            preset_map = matched_map or {}
    elif active_name == DetectionPreset.AUTO:
        effective_backend = None
        matched_name = None
        preset_map = settings.detection.active_preset(DetectionPreset.AUTO)
    else:
        matched_name = active_name
        preset_map = settings.detection.active_preset(active_name)
        effective_backend = str(preset_map.get("backend", "")) or None

    if matched_name is not None and matched_name in settings.detection.preset_confidence_overridden:
        confidence_threshold = float(preset_map["confidence_threshold"])
    elif (
        effective_backend == SegmentationBackend.SAM3
        and settings.detection.sam3_confidence_overridden
    ):
        confidence_threshold = float(settings.detection.sam3_confidence_threshold)
    else:
        confidence_threshold = float(
            preset_map.get("confidence_threshold", settings.detection.sam3_confidence_threshold)
        )

    honor_profile_rerank = (
        (effective_backend is not None and effective_backend == profile_backend)
        or (profile_backend is None and active_name == DetectionPreset.AUTO and not backend_overridden)
    )
    overridden = settings.rerank.overridden_keys if honor_profile_rerank else frozenset()
    rerank_formula, rerank_cutoff, pose_nms_mm = resolve_rerank_overrides(
        preset_map,
        fallback_formula=settings.rerank.formula,
        fallback_cutoff=settings.rerank.cutoff,
        fallback_pose_nms_mm=settings.rerank.pose_nms_mm,
        overridden_keys=overridden,
    )
    return {
        "preset_map": preset_map,
        "confidence_threshold": confidence_threshold,
        "rerank_formula": rerank_formula,
        "rerank_weights": rerank_weights_from_formula(rerank_formula),
        "rerank_cutoff": rerank_cutoff,
        "pose_nms_mm": pose_nms_mm,
    }


def effective_preset_defaults(settings: Settings, argv: list[str] | None = None) -> tuple[str, dict[str, Any]]:
    """Return ``(preset_name, defaults_dict)`` honoring ``--detection-preset`` and ``--segmentation-backend``."""
    cli_preset = preparse_detection_preset(argv)
    preset_name = cli_preset if cli_preset is not None else str(settings.detection.preset)
    try:
        settings.detection.active_preset(preset_name)
    except ConfigError:
        # Leave invalid CLI choices for argparse to reject with its standard error message.
        preset_name = str(settings.detection.preset)

    cli_backend = preparse_flag("--segmentation-backend", argv)
    if cli_backend is not None and cli_backend not in detection_backend_choices():
        cli_backend = None
    defaults = resolve_preset_defaults(
        settings,
        preset_name=preset_name,
        backend=cli_backend,
        backend_overridden=cli_backend is not None,
    )
    return preset_name, defaults


def resolve_inference_config(
    inference_config: InferenceConfig,
    settings: Settings,
    *,
    resolved_backend: str,
    explicit_args: frozenset[str] = frozenset(),
    cli_options: Mapping[str, Any] | None = None,
    backend_overridden: bool = False,
) -> InferenceConfig:
    """Apply matched preset defaults for ``resolved_backend`` without clobbering explicit CLI flags."""
    det_cfg = inference_config.detection
    preset_cfg = settings.detection.presets.get(det_cfg.preset)
    preset_backend = str(preset_cfg.get("backend", "")) if preset_cfg is not None else ""
    if (
        det_cfg.backend != AUTO_DETECTION_BACKEND
        and det_cfg.preset != DetectionPreset.AUTO
        and (not preset_backend or resolved_backend == preset_backend)
    ):
        return inference_config
    defaults = resolve_preset_defaults(
        settings,
        preset_name=det_cfg.preset,
        backend=resolved_backend,
        backend_overridden=backend_overridden,
    )
    new_conf = (
        det_cfg.confidence_threshold
        if "confidence_threshold" in explicit_args
        else float(defaults["confidence_threshold"])
    )
    if det_cfg.backend != resolved_backend:
        new_det = DetectionConfig.from_preset(
            det_cfg.preset,
            presets=settings.detection.presets,
            backend=resolved_backend,
            confidence_threshold=new_conf,
            resolution=det_cfg.resolution,
            options=cli_options,
        )
    elif new_conf != det_cfg.confidence_threshold:
        new_det = replace(det_cfg, confidence_threshold=new_conf)
    else:
        new_det = det_cfg

    sel_updates: dict[str, Any] = {}
    if "rerank_cutoff" not in explicit_args:
        sel_updates["cutoff"] = float(defaults["rerank_cutoff"])
    for arg_name, field_name in _RERANK_WEIGHT_ARG_MAP:
        if arg_name not in explicit_args:
            sel_updates[field_name] = float(defaults["rerank_weights"][field_name])
    if "pose_nms_mm" not in explicit_args:
        sel_updates["pose_nms_mm"] = float(defaults["pose_nms_mm"])
    new_sel = replace(inference_config.selection, **sel_updates) if sel_updates else inference_config.selection
    return replace(inference_config, detection=new_det, selection=new_sel)


def add_detection_arguments(
    parser: argparse.ArgumentParser,
    *,
    preset_name: str,
    preset_defaults: dict[str, Any],
) -> None:
    """Register shared threshold/preset/backend/pose-NMS flags plus every registered backend's own flags."""
    backends = registered_detection_backends()
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=preset_defaults["confidence_threshold"],
        action=TrackExplicitAction,
    )
    parser.add_argument(
        "--detection-preset",
        choices=[p.value for p in DetectionPreset],
        default=preset_name,
        help="Named detection preset from config/defaults.yaml (switches backend and tuned defaults).",
    )
    parser.add_argument(
        "--segmentation-backend",
        choices=detection_backend_choices(),
        default=None,
        help="Override the preset's detection backend. "
             + "; ".join(f"{b.name}: {b.describe}" for b in _ordered_backends(backends) if b.describe),
    )
    parser.add_argument(
        "--pose-nms-mm",
        type=float,
        default=float(preset_defaults["pose_nms_mm"]),
        action=TrackExplicitAction,
        help="Adaptive 3D pose NMS radius in mm (0 disables).",
    )
    for backend in _ordered_backends(backends):
        if backend.add_arguments is not None:
            backend.add_arguments(parser)


def add_rerank_arguments(parser: argparse.ArgumentParser, preset_defaults: Mapping[str, Any]) -> None:
    """Register soft-global rerank cutoff and weight override flags from ``preset_defaults``."""
    parser.add_argument(
        "--rerank-cutoff",
        type=float,
        default=preset_defaults["rerank_cutoff"],
        action=TrackExplicitAction,
        help="Keep proposals whose soft-global rerank score is at least this cutoff.",
    )
    rerank_weights = preset_defaults["rerank_weights"]
    for flag, key, help_text in (
        ("--rerank-weight-sam-score", "weight_sam_score", None),
        ("--rerank-weight-render-mask-iou", "weight_render_mask_iou", None),
        ("--rerank-weight-render-box-iou", "weight_render_box_iou", None),
        (
            "--rerank-fp-score-divisor",
            "fp_score_divisor",
            "FoundationPose score term divisor for soft-global reranking. "
            "The score contribution is `-fp_score / rerank_fp_score_divisor`.",
        ),
    ):
        parser.add_argument(flag, type=float, default=rerank_weights[key], action=TrackExplicitAction, help=help_text)


def detection_options_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Collect non-None backend-specific options from a parsed CLI namespace across all backends."""
    opts: dict[str, Any] = {}
    for backend in _ordered_backends(registered_detection_backends()):
        for key, value in backend.options_from_args(args).items():
            if value is not None:
                opts[key] = value
    return opts


def detection_models_dirs_from_args(args: argparse.Namespace) -> dict[str, Path]:
    """Collect per-backend model directory overrides from a parsed CLI namespace."""
    out: dict[str, Path] = {}
    for backend in _ordered_backends(registered_detection_backends()):
        path = backend.models_dir_from_args(args)
        if path is not None:
            out[backend.name] = Path(path).expanduser().resolve()
    return out


def detection_forwarded_flags(args: argparse.Namespace) -> list[str]:
    """Build CLI flag tokens forwarding shared and backend-specific detection settings."""
    tokens: list[str] = []
    auto_mode = is_auto_detection(args)
    explicit = explicit_args_from_namespace(args)
    for attr, flag in _CORE_FORWARDED_FLAGS:
        if attr == "pose_nms_mm" and auto_mode and attr not in explicit:
            continue
        val = getattr(args, attr, None)
        if val is not None:
            tokens.extend([flag, str(val)])
    for backend in _ordered_backends(registered_detection_backends()):
        for flag, value in backend.forwarded_flags(args).items():
            if value is None or value is False:
                continue
            if value is True:
                tokens.append(flag)
            else:
                tokens.extend([flag, str(value)])
    return tokens
