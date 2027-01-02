#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAD-prompted detection composing Grounding-DINO boxes, SAM 2.1 masks, and DINOv2 descriptors."""

from __future__ import annotations

from foundationpose_perception_pipeline.inference.models import make_lazy_getattr

_EXPORTS: dict[str, tuple[str, str]] = {
    "CadPromptedConfig": (".backend", "CadPromptedConfig"),
    "CadPromptedDetector": (".detector", "CadPromptedDetector"),
    "TemplateRenderSpec": (".renderer", "TemplateRenderSpec"),
    "compute_mesh_extents_and_diameter_m": (".renderer", "compute_mesh_extents_and_diameter_m"),
    "icosphere_viewpoints": (".renderer", "icosphere_viewpoints"),
    "render_cad_templates": (".renderer", "render_cad_templates"),
    "score_proposals_for_cad": (".scoring", "score_proposals_for_cad"),
    "CadTemplateBank": (".templates", "CadTemplateBank"),
    "build_or_load_template_bank": (".templates", "build_or_load_template_bank"),
    "compute_cad_sha256": (".templates", "compute_cad_sha256"),
    "compute_mask_shape_stats": (".templates", "compute_mask_shape_stats"),
    "crop_and_normalize_masked_rgb": (".templates", "crop_and_normalize_masked_rgb"),
}

__all__ = sorted(_EXPORTS)
__getattr__ = make_lazy_getattr(__name__, globals(), _EXPORTS)
