#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone TensorRT SAM 2.1 backend and batched box-prompted proposals (lazy re-exports)."""

from __future__ import annotations

from foundationpose_perception_pipeline.inference.models import make_lazy_getattr

_EXPORTS: dict[str, tuple[str, str]] = {
    "SAM2_ENCODER_SIZE": ("foundationpose_perception_pipeline.inference.models", "SAM2_ENCODER_SIZE"),
    "Sam2PromptLabel": (".proposals", "Sam2PromptLabel"),
    "SceneProposals": (".proposals", "SceneProposals"),
    "generate_proposals_from_boxes": (".proposals", "generate_proposals_from_boxes"),
    "Sam2TrtProcessor": (".trt_processor", "Sam2TrtProcessor"),
}

__all__ = sorted(_EXPORTS)
__getattr__ = make_lazy_getattr(__name__, globals(), _EXPORTS)
