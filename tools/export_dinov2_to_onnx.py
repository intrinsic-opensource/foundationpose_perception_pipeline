#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export pinned HuggingFace DINOv2 (ViT-L/14 or ViT-S/14) to ONNX for TensorRT inference.

Outputs L2-normalized ``cls_token [B, D]`` and ``patch_tokens [B, 256, D]`` for ``[B, 3, 224, 224]``
ImageNet-normalized RGB crops.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if __package__:
    from ._onnx_export import (
        DEFAULT_VERIFY_ATOL,
        HfModelSpec,
        add_common_export_args,
        export_onnx_atomic,
        resolve_output_dir,
    )
else:
    from _onnx_export import (
        DEFAULT_VERIFY_ATOL,
        HfModelSpec,
        add_common_export_args,
        export_onnx_atomic,
        resolve_output_dir,
    )

from foundationpose_perception_pipeline.inference.models import (  # noqa: E402
    DEFAULT_DINOV2_CROP_SIZE,
    DINOV2_IO,
    DINOV2_MODELS,
    Dinov2Variant,
)
from foundationpose_perception_pipeline.io.files import non_empty_file  # noqa: E402

DINOV2_SPECS: dict[Dinov2Variant, HfModelSpec] = {
    Dinov2Variant.LARGE: HfModelSpec(
        repo_id="facebook/dinov2-large",
        revision="47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
    ),
    Dinov2Variant.SMALL: HfModelSpec(
        repo_id="facebook/dinov2-small",
        revision="ed25f3a31f01632728cabb09d1542f84ab7b0056",
    ),
}


def build_dinov2_wrapper(model: Any) -> nn.Module:
    """Wrap a HuggingFace ``Dinov2Model`` to emit L2-normalized ``(cls_token, patch_tokens)``."""
    num_registers = int(getattr(getattr(model, "config", None), "num_register_tokens", 0) or 0)
    patch_start = 1 + num_registers

    class Dinov2Wrapper(nn.Module):
        def __init__(self, backbone: Any) -> None:
            super().__init__()
            self.backbone = backbone

        def forward(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.backbone(pixel_values=crops)
            tokens = out.last_hidden_state.float()
            cls_tok = F.normalize(tokens[:, 0, :], p=2, dim=-1, eps=1e-6)
            patch_tok = F.normalize(tokens[:, patch_start:, :], p=2, dim=-1, eps=1e-6)
            return cls_tok, patch_tok

    return Dinov2Wrapper(model).eval()


def export_dinov2_model(
    *,
    variant: Dinov2Variant,
    output_dir: Path,
    model_path: str | None = None,
    device: str = "cpu",
    skip_existing: bool = False,
    verify: bool = False,
    verify_atol: float = DEFAULT_VERIFY_ATOL,
) -> Path:
    dest = output_dir / f"{DINOV2_MODELS[variant]}.onnx"
    if skip_existing and not verify and non_empty_file(dest):
        return dest

    try:
        from transformers import AutoModel
    except ImportError as exc:
        raise SystemExit("transformers is required for DINOv2 export: `uv pip install transformers==5.25.0`.") from exc

    spec = DINOV2_SPECS[variant]
    if model_path is not None:
        local = Path(model_path).expanduser().resolve()
        if not local.is_dir():
            raise FileNotFoundError(f"Local DINOv2 model directory not found: {local}")
        model = (
            AutoModel.from_pretrained(str(local), local_files_only=True, trust_remote_code=False)
            .float()
            .to(device)
            .eval()
        )
    else:
        model = (
            AutoModel.from_pretrained(spec.repo_id, revision=spec.revision, trust_remote_code=False)
            .float()
            .to(device)
            .eval()
        )

    wrapper = build_dinov2_wrapper(model)

    torch.manual_seed(0)
    sample_b2 = torch.randn(2, 3, DEFAULT_DINOV2_CROP_SIZE, DEFAULT_DINOV2_CROP_SIZE, device=device, dtype=torch.float32)
    sample_b1 = torch.randn(1, 3, DEFAULT_DINOV2_CROP_SIZE, DEFAULT_DINOV2_CROP_SIZE, device=device, dtype=torch.float32)
    export_onnx_atomic(
        wrapper,
        (sample_b2,),
        dest,
        input_names=DINOV2_IO.inputs,
        output_names=DINOV2_IO.outputs,
        dynamic_axes={
            DINOV2_IO.inputs[0]: {0: "batch"},
            DINOV2_IO.outputs[0]: {0: "batch"},
            DINOV2_IO.outputs[1]: {0: "batch"},
        },
        verify_inputs=[(sample_b2,), (sample_b1,)],
        skip_existing=skip_existing,
        verify=verify,
        verify_atol=verify_atol,
    )
    return dest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_export_args(parser)
    parser.add_argument("--variant", choices=[v.value for v in Dinov2Variant], default=Dinov2Variant.LARGE.value)
    parser.add_argument("--model-path", default=None, help="Optional local HuggingFace directory instead of downloading.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    out_dir = resolve_output_dir(args.output_dir, argv)
    dest = export_dinov2_model(
        variant=Dinov2Variant(args.variant),
        output_dir=out_dir,
        model_path=args.model_path,
        device=args.device,
        skip_existing=args.skip_existing,
        verify=args.verify,
        verify_atol=args.verify_atol,
    )
    print(f"exported {dest}")


if __name__ == "__main__":
    main()
