#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone TensorRT DINOv2 visual-descriptor backend (lazy re-exports)."""

from __future__ import annotations

from foundationpose_perception_pipeline.inference.models import (
    DEFAULT_DINOV2_CROP_SIZE,
    make_lazy_getattr,
)

__all__ = ["DEFAULT_DINOV2_CROP_SIZE", "Dinov2TrtProcessor"]
__getattr__ = make_lazy_getattr(__name__, globals(), {"Dinov2TrtProcessor": (".trt_processor", "Dinov2TrtProcessor")})
