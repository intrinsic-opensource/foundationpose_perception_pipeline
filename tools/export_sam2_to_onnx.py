#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export SAM 2.1 (Hiera-Large or Hiera-Tiny) image encoder and 4-channel mask decoder to ONNX.

Exports all 4 mask/IoU channels from ``MaskDecoder.predict_masks`` (channel 0 = dedicated
single-mask box token, channels 1..3 = ambiguous single-point multimasks) so both batched box proposals and Pass 2
box refinement share one decoder graph at zero extra compute.

Install upstream ``sam2`` without triggering build-isolation torch/CUDA extension builds:
    SAM2_BUILD_CUDA=0 uv pip install --no-build-isolation --no-deps \\
        "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
    uv pip install hydra-core==1.3.8 iopath==0.1.10
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if __package__:
    from ._onnx_export import (
        DEFAULT_VERIFY_ATOL,
        add_common_export_args,
        default_export_file_mode,
        export_onnx_atomic,
        resolve_output_dir,
    )
else:
    from _onnx_export import (
        DEFAULT_VERIFY_ATOL,
        add_common_export_args,
        default_export_file_mode,
        export_onnx_atomic,
        resolve_output_dir,
    )

from foundationpose_perception_pipeline.inference.models import (  # noqa: E402
    SAM2_DECODER_IO,
    SAM2_ENCODER_IO,
    SAM2_ENCODER_SIZE,
    SAM2_MODELS,
    Sam2Variant,
)
from foundationpose_perception_pipeline.io.files import (  # noqa: E402
    CHUNK_SIZE_BYTES,
    atomic_write_path,
    non_empty_file,
    sha256_file,
)


@dataclass(frozen=True)
class _Sam2Spec:
    config_name: str
    checkpoint_name: str
    checkpoint_url: str
    checkpoint_sha256: str


SAM2_SPECS: dict[Sam2Variant, _Sam2Spec] = {
    Sam2Variant.LARGE: _Sam2Spec(
        config_name="configs/sam2.1/sam2.1_hiera_l.yaml",
        checkpoint_name="sam2.1_hiera_large.pt",
        checkpoint_url="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
        checkpoint_sha256="2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
    ),
    Sam2Variant.TINY: _Sam2Spec(
        config_name="configs/sam2.1/sam2.1_hiera_t.yaml",
        checkpoint_name="sam2.1_hiera_tiny.pt",
        checkpoint_url="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
        checkpoint_sha256="7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
    ),
}


def build_sam2_wrappers(model: Any) -> tuple[nn.Module, nn.Module]:
    """Build exportable PyTorch wrappers for the SAM 2.1 image encoder and 4-channel mask decoder."""

    class Sam2ImageEncoderWrapper(nn.Module):
        def __init__(self, sam_model: Any) -> None:
            super().__init__()
            self.image_encoder = sam_model.image_encoder
            self.no_mem_embed = sam_model.no_mem_embed
            self.conv_s0 = sam_model.sam_mask_decoder.conv_s0
            self.conv_s1 = sam_model.sam_mask_decoder.conv_s1

        def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            out = self.image_encoder(image)
            fpn = list(out["backbone_fpn"])
            fpn[0] = self.conv_s0(fpn[0])
            fpn[1] = self.conv_s1(fpn[1])
            top = fpn[-1]
            # Match SAM2Base._prepare_backbone_features: add no_mem_embed to the lowest-res feature map.
            b, c, h, w = top.shape
            image_embed = (
                top.flatten(2).permute(2, 0, 1) + self.no_mem_embed
            ).permute(1, 2, 0).reshape(b, c, h, w)
            return image_embed.float(), fpn[0].float(), fpn[1].float()

    class Sam2MaskDecoderWrapper(nn.Module):
        def __init__(self, sam_model: Any) -> None:
            super().__init__()
            self.prompt_encoder = sam_model.sam_prompt_encoder
            self.mask_decoder = sam_model.sam_mask_decoder

        def forward(
            self,
            image_embed: torch.Tensor,
            high_res_0: torch.Tensor,
            high_res_1: torch.Tensor,
            point_coords: torch.Tensor,
            point_labels: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sparse_emb, dense_emb = self.prompt_encoder(
                points=(point_coords, point_labels), boxes=None, masks=None
            )
            # Call predict_masks directly to export all 4 channels (ch 0 = single-mask box token,
            # ch 1..3 = multimask tokens) without the trailing slice that discards ch 0.
            low_res_masks, iou_preds, _, _ = self.mask_decoder.predict_masks(
                image_embeddings=image_embed,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                repeat_image=True,
                high_res_features=[high_res_0, high_res_1],
            )
            return low_res_masks.float(), iou_preds.float()

    return Sam2ImageEncoderWrapper(model).eval(), Sam2MaskDecoderWrapper(model).eval()


def ensure_checkpoint(spec: _Sam2Spec, cache_dir: Path, explicit_path: Path | None) -> Path:
    if explicit_path is not None:
        resolved = explicit_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"SAM 2.1 checkpoint not found: {resolved}")
        return resolved

    dest = cache_dir / spec.checkpoint_name
    if dest.is_file():
        actual = sha256_file(dest)
        if actual == spec.checkpoint_sha256:
            return dest
        raise RuntimeError(f"Checkpoint SHA-256 mismatch for {dest}: {actual} != {spec.checkpoint_sha256}")

    if not spec.checkpoint_url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS checkpoint URL: {spec.checkpoint_url!r}")
    with atomic_write_path(dest, prefix=".tmp_sam2_", suffix=".pt", mode=default_export_file_mode()) as tmp_path:
        digest = hashlib.sha256()
        with urllib.request.urlopen(spec.checkpoint_url, timeout=60) as resp, tmp_path.open("wb") as out:
            while chunk := resp.read(CHUNK_SIZE_BYTES):
                out.write(chunk)
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != spec.checkpoint_sha256:
            raise RuntimeError(f"Downloaded {spec.checkpoint_name} SHA-256 mismatch: {actual} != {spec.checkpoint_sha256}")
    return dest


def export_sam2_models(
    *,
    variant: Sam2Variant,
    output_dir: Path,
    checkpoint: Path | None = None,
    cache_dir: Path | None = None,
    device: str = "cpu",
    skip_existing: bool = False,
    verify: bool = False,
    verify_atol: float = DEFAULT_VERIFY_ATOL,
) -> tuple[Path, Path]:
    names = SAM2_MODELS[variant]
    enc_path = output_dir / f"{names['encoder']}.onnx"
    dec_path = output_dir / f"{names['decoder']}.onnx"
    if skip_existing and not verify and non_empty_file(enc_path) and non_empty_file(dec_path):
        return enc_path, dec_path

    try:
        from sam2.build_sam import build_sam2
    except ImportError as exc:
        raise SystemExit(
            "sam2 is required for export. Install with:\n"
            "  SAM2_BUILD_CUDA=0 uv pip install --no-build-isolation --no-deps "
            '"git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"\n'
            "  uv pip install hydra-core==1.3.8 iopath==0.1.10"
        ) from exc

    spec = SAM2_SPECS[variant]
    ckpt_path = ensure_checkpoint(spec, cache_dir or (output_dir / ".checkpoints"), checkpoint)
    model = build_sam2(spec.config_name, str(ckpt_path), device=device).float().eval()
    encoder, decoder = build_sam2_wrappers(model)

    torch.manual_seed(0)
    sample_img = torch.randn(1, 3, SAM2_ENCODER_SIZE, SAM2_ENCODER_SIZE, device=device, dtype=torch.float32)
    enc_out = export_onnx_atomic(
        encoder,
        (sample_img,),
        enc_path,
        input_names=SAM2_ENCODER_IO.inputs,
        output_names=SAM2_ENCODER_IO.outputs,
        skip_existing=skip_existing,
        verify=verify,
        verify_atol=verify_atol,
    )

    # Trace the mask decoder on CPU to avoid upstream sam2's repeat_interleave CUDA/CPU mismatch.
    decoder_cpu = decoder.to("cpu").eval()
    enc_cpu = tuple(t.detach().to("cpu") for t in enc_out)
    pts_sample = torch.tensor(
        [[[256.0, 256.0], [768.0, 768.0]], [[400.0, 300.0], [600.0, 700.0]]], dtype=torch.float32
    )
    lbl_sample = torch.tensor([[2, 3], [2, 3]], dtype=torch.int32)
    pts_point = torch.tensor([[[512.0, 512.0]]], dtype=torch.float32)
    lbl_point = torch.tensor([[1]], dtype=torch.int32)

    export_onnx_atomic(
        decoder_cpu,
        (*enc_cpu, pts_sample, lbl_sample),
        dec_path,
        input_names=SAM2_DECODER_IO.inputs,
        output_names=SAM2_DECODER_IO.outputs,
        dynamic_axes={
            "point_coords": {0: "num_prompts", 1: "num_points"},
            "point_labels": {0: "num_prompts", 1: "num_points"},
            "mask_logits": {0: "num_prompts"},
            "iou_preds": {0: "num_prompts"},
        },
        verify_inputs=[(*enc_cpu, pts_sample, lbl_sample), (*enc_cpu, pts_point, lbl_point)],
        skip_existing=skip_existing,
        verify=verify,
        verify_atol=verify_atol,
    )
    return enc_path, dec_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_export_args(parser)
    parser.add_argument("--variant", choices=[v.value for v in Sam2Variant], default=Sam2Variant.LARGE.value)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    out_dir = resolve_output_dir(args.output_dir, argv)
    enc, dec = export_sam2_models(
        variant=Sam2Variant(args.variant),
        output_dir=out_dir,
        checkpoint=args.checkpoint,
        cache_dir=args.cache_dir,
        device=args.device,
        skip_existing=args.skip_existing,
        verify=args.verify,
        verify_atol=args.verify_atol,
    )
    print(f"exported {enc}")
    print(f"exported {dec}")


if __name__ == "__main__":
    main()
