#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SAM 3 TensorRT Inference Module (lazy re-export to avoid eager TensorRT imports)."""

from __future__ import annotations

from foundationpose_perception_pipeline.inference.models import make_lazy_getattr

__all__ = ["Sam3TrtProcessor"]
__getattr__ = make_lazy_getattr(__name__, globals(), {"Sam3TrtProcessor": (".trt_processor", "Sam3TrtProcessor")})
