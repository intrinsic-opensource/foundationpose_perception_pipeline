#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for standalone SAM 2.1 TensorRT processor and box-prompted proposals."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from foundationpose_perception_pipeline.inference.sam2.proposals import (
    generate_proposals_from_boxes,
)
from foundationpose_perception_pipeline.inference.sam2.trt_processor import (
    SAM2_ENCODER_SIZE,
    Sam2PromptLabel,
    Sam2TrtProcessor,
)


class _FakeTrtEngine:
    def __init__(self, input_names: list[str], infer_fn, *, fail_release: bool = False) -> None:
        self.input_names = input_names
        self._infer_fn = infer_fn
        self._fail_release = fail_release
        self.released = False
        self.calls: list[dict] = []

    def infer(self, feed: dict, *, device_outputs: bool = False) -> dict:
        self.calls.append(feed)
        return self._infer_fn(feed, device_outputs=device_outputs)

    def release(self) -> None:
        self.released = True
        if self._fail_release:
            raise RuntimeError("simulated CUDA release error")


class Sam2BoxProposalsTest(unittest.TestCase):
    def test_box_proposals_use_channel0_and_nms_after_min_pixels(self) -> None:
        # 640x480 image, 256x256 logits: box 0 gives an undersized 13-px mask (high score),
        # box 1 gives a valid 16-px mask overlapping it (IoU = 13/16 = 0.8125 > 0.70).
        # Undersized mask must be discarded BEFORE suppressing the valid overlapping mask.
        def _decode(coords: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            n = coords.shape[0]
            logits = np.full((n, 4, 256, 256), -4.0, dtype=np.float32)
            ious = np.zeros((n, 4), dtype=np.float32)
            # Channel 0 is the dedicated single-mask box token.
            logits[0, 0, 10:13, 10:14] = 4.0  # 12 low-res px
            logits[0, 0, 13, 10] = 4.0        # 13 low-res px (< 64 full-res px)
            ious[0, 0] = 0.90
            logits[1, 0, 10:14, 10:14] = 4.0  # 16 low-res px (>= 64 full-res px)
            ious[1, 0] = 0.80
            return logits, ious

        boxes = np.array([[20.0, 15.0, 40.0, 35.0], [20.0, 15.0, 45.0, 40.0]], dtype=np.float32)
        scores = np.array([0.95, 0.70], dtype=np.float32)
        props = generate_proposals_from_boxes(
            _decode,
            boxes,
            scores,
            image_height=480,
            image_width=640,
            pred_iou_thresh=0.5,
            nms_iou_thresh=0.70,
            min_mask_pixels=64,
        )
        self.assertEqual(len(props), 1)
        self.assertGreaterEqual(int(np.count_nonzero(props.masks[0])), 64)
        self.assertAlmostEqual(float(props.iou_preds[0]), 0.80, places=5)

        with self.assertRaises(ValueError):
            generate_proposals_from_boxes(_decode, boxes, scores[:1], image_height=480, image_width=640)


class Sam2TrtProcessorTest(unittest.TestCase):
    def _make_processor(self, num_channels: int = 4) -> Sam2TrtProcessor:
        proc = object.__new__(Sam2TrtProcessor)
        proc.max_batch_size = 2

        def _enc(feed: dict, *, device_outputs: bool = False) -> dict:
            return {"image_embed": np.zeros((1, 2, 4, 4), dtype=np.float32)}

        def _dec(feed: dict, *, device_outputs: bool = False) -> dict:
            b = feed["point_coords"].shape[0]
            logits = np.full((b, num_channels, 8, 8), -4.0, dtype=np.float32)
            ious = np.full((b, num_channels), 0.5, dtype=np.float32)
            for ch in range(num_channels):
                logits[:, ch, ch : ch + 3, ch : ch + 3] = 4.0
                ious[:, ch] = 0.6 + 0.05 * ch
            if num_channels == 4:
                # Give channel 0 a lower IoU than channel 3 to verify ch0 is still ordered first for boxes.
                ious[:, 0] = 0.72
            return {"mask_logits": logits, "iou_preds": ious}

        proc.encoder_engine = _FakeTrtEngine(["image"], _enc)
        proc.decoder_engine = _FakeTrtEngine(["image_embed", "point_coords", "point_labels"], _dec)
        return proc

    def test_encode_image_uses_antialiased_pil_bilinear(self) -> None:
        proc = self._make_processor()
        # High-frequency 4K stripe pattern: antialiased PIL averages to mid-gray (~0.5),
        # whereas non-antialiased cv2.INTER_LINEAR aliases sharply.
        img = np.zeros((2048, 4096, 3), dtype=np.uint8)
        img[:, ::2, :] = 255
        _, rgb, h, w = proc.encode_image(img)
        self.assertEqual((h, w), (2048, 4096))
        self.assertEqual(rgb.shape, (2048, 4096, 3))
        fed = proc.encoder_engine.calls[0]["image"]
        self.assertEqual(fed.shape, (1, 3, SAM2_ENCODER_SIZE, SAM2_ENCODER_SIZE))
        # Denormalize channel 0: antialiased average of alternating 0/255 stripes stays close to 0.5.
        ch0 = fed[0, 0] * 0.229 + 0.485
        self.assertLess(float(np.abs(ch0 - 0.5).max()), 0.15)

    def test_decode_box_4ch_prioritizes_channel0_and_validates_inputs(self) -> None:
        proc = self._make_processor(num_channels=4)
        bb = {"image_embed": np.zeros((1, 2, 4, 4), dtype=np.float32)}
        masks, ious = proc.decode_box(bb, [0.5, 0.5, 0.4, 0.4], image_height=32, image_width=32)
        self.assertEqual(len(masks), 4)
        self.assertAlmostEqual(ious[0], 0.72, places=5)
        self.assertEqual(proc.decoder_engine.calls[0]["point_labels"].tolist(), [[Sam2PromptLabel.BOX_TOP_LEFT, Sam2PromptLabel.BOX_BOTTOM_RIGHT]])

        # Off-screen box returns empty without invoking TRT decoder.
        before_calls = len(proc.decoder_engine.calls)
        m_off, i_off = proc.decode_box(bb, [1.5, 1.5, 0.2, 0.2], image_height=32, image_width=32)
        self.assertEqual((m_off, i_off), ([], []))
        self.assertEqual(len(proc.decoder_engine.calls), before_calls)

        with self.assertRaises(ValueError):
            proc.decode_box(bb, [0.5, 0.5, 0.4, 0.4], image_height=32, image_width=32, label=False)
        with self.assertRaises(ValueError):
            proc.decode_box(bb, [float("nan"), 0.5, 0.4, 0.4], image_height=32, image_width=32)
        with self.assertRaises(ValueError):
            proc.decode_box(bb, [0.5, 0.5, -0.2, 0.4], image_height=32, image_width=32)

    def test_decode_points_chunks_by_max_batch_size(self) -> None:
        proc = self._make_processor(num_channels=3)
        bb = {"image_embed": np.zeros((1, 2, 4, 4), dtype=np.float32)}
        coords = np.zeros((5, 1, 2), dtype=np.float32)
        labels = np.ones((5, 1), dtype=np.int32)
        logits, ious = proc.decode_points(bb, coords, labels)
        self.assertEqual(logits.shape, (5, 3, 8, 8))
        self.assertEqual(ious.shape, (5, 3))
        self.assertEqual(len(proc.decoder_engine.calls), 3)

    def test_init_rollback_preserves_root_exception_when_release_fails(self) -> None:
        first_engine = _FakeTrtEngine(["image"], lambda f, **kw: {}, fail_release=True)
        calls = 0

        def _fake_trt(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return first_engine
            raise RuntimeError("ROOT_DECODER_OOM")

        with (
            patch("foundationpose_perception_pipeline.inference.sam2.trt_processor.TRTEngine", side_effect=_fake_trt),
            self.assertRaisesRegex(RuntimeError, "ROOT_DECODER_OOM"),
        ):
            Sam2TrtProcessor(models_dir=Path("/tmp"), device="cuda:0")
        self.assertTrue(first_engine.released)


if __name__ == "__main__":
    unittest.main()
