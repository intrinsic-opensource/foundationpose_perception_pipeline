#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAD-guided zero-shot segmentation core (template rendering, AMG, and multi-cue scoring)."""

from __future__ import annotations

from foundationpose_perception_pipeline.inference.cad_seg.amg import (
    SceneProposals,
    generate_scene_proposals,
    sample_depth_filtered_grid,
)
from foundationpose_perception_pipeline.inference.cad_seg.scoring import (
    prefilter_by_3d_extent,
    prepare_masked_crops,
    score_proposals_for_cad,
)
from foundationpose_perception_pipeline.inference.cad_seg.templates import (
    CadTemplateBank,
    build_or_load_template_bank,
    icosphere_viewpoints,
    render_cad_templates,
)

__all__ = [
    "CadTemplateBank",
    "SceneProposals",
    "build_or_load_template_bank",
    "generate_scene_proposals",
    "icosphere_viewpoints",
    "prefilter_by_3d_extent",
    "prepare_masked_crops",
    "render_cad_templates",
    "sample_depth_filtered_grid",
    "score_proposals_for_cad",
]
