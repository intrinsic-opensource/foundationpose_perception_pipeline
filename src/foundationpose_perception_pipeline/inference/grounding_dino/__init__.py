#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BERT-free Grounding-DINO TensorRT box-proposal backend (lazy re-export)."""

from __future__ import annotations

from foundationpose_perception_pipeline.inference.models import make_lazy_getattr

__all__ = ["GroundingDinoTrtProcessor"]
__getattr__ = make_lazy_getattr(
    __name__, globals(), {"GroundingDinoTrtProcessor": (".trt_processor", "GroundingDinoTrtProcessor")}
)
