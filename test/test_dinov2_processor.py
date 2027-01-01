#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for standalone DINOv2 TensorRT descriptor backend."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from foundationpose_perception_pipeline.inference.dinov2.trt_processor import (
    Dinov2TrtProcessor,
    _compute_descriptor_id,
)
from foundationpose_perception_pipeline.inference.models import Dinov2Variant, TrtPrecision


class _FakeDinov2Engine:
    def __init__(self, dim: int, num_patches: int = 256, crop_size: int = 224) -> None:
        self.dim = dim
        self.num_patches = num_patches
        self.crop_size = crop_size
        self.batch_sizes: list[int] = []
        self.released = False

    def tensor_shape(self, name: str) -> tuple[int, ...]:
        if name == "crops":
            return (-1, 3, self.crop_size, self.crop_size)
        if name == "cls_token":
            return (-1, self.dim)
        if name == "patch_tokens":
            return (-1, self.num_patches, self.dim)
        raise KeyError(name)

    def infer(self, feed: dict) -> dict[str, np.ndarray]:
        crops = feed["crops"]
        b = int(crops.shape[0])
        self.batch_sizes.append(b)
        means = crops.mean(axis=(2, 3))  # (B, 3)
        cls = np.zeros((b, self.dim), dtype=np.float32)
        cls[:, :3] = means + 1.0
        patches = np.repeat(cls[:, None, :], self.num_patches, axis=1)
        return {"cls_token": cls, "patch_tokens": patches}

    def release(self) -> None:
        self.released = True


class Dinov2TrtProcessorTest(unittest.TestCase):
    def test_dynamic_shape_introspection_for_small_and_large(self) -> None:
        for variant, dim in ((Dinov2Variant.SMALL, 384), (Dinov2Variant.LARGE, 1024)):
            fake = _FakeDinov2Engine(dim=dim)
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                with patch(
                    "foundationpose_perception_pipeline.inference.dinov2.trt_processor.TRTEngine",
                    return_value=fake,
                ):
                    proc = Dinov2TrtProcessor(variant=variant, models_dir=root, batch_size=4)
                self.assertEqual((proc.crop_size, proc.patch_grid, proc.descriptor_dim), (224, 16, dim))

                # Empty batch returns exact dynamic shapes without calling TRT.
                cls0, pat0 = proc.encode_crops(np.zeros((0, 3, 224, 224), dtype=np.float32))
                self.assertEqual(cls0.shape, (0, dim))
                self.assertEqual(pat0.shape, (0, 256, dim))
                self.assertEqual(fake.batch_sizes, [])

                # Chunked batching + unit L2 norms.
                cls10, pat10 = proc.encode_crops(np.ones((10, 3, 224, 224), dtype=np.float32))
                self.assertEqual(fake.batch_sizes, [4, 4, 2])
                self.assertEqual(cls10.shape, (10, dim))
                self.assertEqual(pat10.shape, (10, 256, dim))
                np.testing.assert_allclose(np.linalg.norm(cls10, axis=-1), 1.0, atol=1e-5)
                np.testing.assert_allclose(np.linalg.norm(pat10, axis=-1), 1.0, atol=1e-5)
                proc.release()
                self.assertTrue(fake.released)

    def test_descriptor_id_includes_external_weights_and_precision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            onnx_path = Path(td) / "dinov2_vitl14.onnx"
            data_path = Path(td) / "dinov2_vitl14.onnx_data"
            onnx_path.write_bytes(b"onnx-header")
            data_path.write_bytes(b"weights-v1")
            id1 = _compute_descriptor_id(onnx_path, precision=TrtPrecision.FP16, crop_size=224, patch_grid=16, descriptor_dim=1024)
            id_fp32 = _compute_descriptor_id(onnx_path, precision=TrtPrecision.FP32, crop_size=224, patch_grid=16, descriptor_dim=1024)
            self.assertNotEqual(id1, id_fp32)
            data_path.write_bytes(b"weights-v2")
            id2 = _compute_descriptor_id(onnx_path, precision=TrtPrecision.FP16, crop_size=224, patch_grid=16, descriptor_dim=1024)
            self.assertNotEqual(id1, id2)

            # Sidecar model_sha256 fast path avoids re-hashing ONNX bytes when stats match.
            st_o, st_d = onnx_path.stat(), data_path.stat()
            plan_path = Path(td) / "dinov2_vitl14__abc.plan"
            plan_path.with_suffix(".plan.json").write_text(
                json.dumps({
                    "model_sha256": "deadbeef",
                    "source_files": [
                        {"path": onnx_path.name, "size": st_o.st_size, "mtime_ns": st_o.st_mtime_ns},
                        {"path": data_path.name, "size": st_d.st_size, "mtime_ns": st_d.st_mtime_ns},
                    ],
                }),
                encoding="utf-8",
            )
            with patch(
                "foundationpose_perception_pipeline.inference.trt_build._digest_files",
                side_effect=AssertionError("should not hash ONNX when sidecar stats match"),
            ):
                id_fast = _compute_descriptor_id(
                    onnx_path, precision=TrtPrecision.FP16, crop_size=224, patch_grid=16, descriptor_dim=1024, engine_path=plan_path
                )
            expected_id = hashlib.sha256(b"dinov2|fp16|224|16|1024|deadbeef").hexdigest()
            self.assertEqual(id_fast, expected_id)


if __name__ == "__main__":
    unittest.main()
