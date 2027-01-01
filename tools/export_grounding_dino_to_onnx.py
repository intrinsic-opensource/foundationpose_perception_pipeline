#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export BERT-free Grounding-DINO (Swin-B or Swin-T) with a frozen ``"objects."`` prompt to ONNX.

Precomputes the BERT text-backbone output and special-token attention mask once during export so
runtime TensorRT inference has zero tokenizer, zero BERT weights (~400 MB smaller), and zero
``aten::isin`` / ``aten::cummax`` ops. Both ``grounding-dino-base`` and ``grounding-dino-tiny`` are
Apache-2.0.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
from PIL import Image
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
    GROUNDING_DINO_INPUT_HW,
    GROUNDING_DINO_IO,
    GROUNDING_DINO_MODELS,
    GroundingDinoVariant,
)
from foundationpose_perception_pipeline.io.files import non_empty_file  # noqa: E402

DEFAULT_PROMPT = "objects."
_PROMPT_TOKEN_INDEX = 1  # [CLS] objects . [SEP]

GDINO_SPECS: dict[GroundingDinoVariant, HfModelSpec] = {
    GroundingDinoVariant.BASE: HfModelSpec(
        repo_id="IDEA-Research/grounding-dino-base",
        revision="12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    ),
    GroundingDinoVariant.TINY: HfModelSpec(
        repo_id="IDEA-Research/grounding-dino-tiny",
        revision="a2bb814dd30d776dcf7e30523b00659f4f141c71",
    ),
}


class _FrozenTextBackbone(nn.Module):
    def __init__(self, hidden: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("hidden", hidden)

    def forward(self, *args: Any, return_dict: bool = True, **kwargs: Any) -> Any:
        del args, kwargs
        return SimpleNamespace(last_hidden_state=self.hidden) if return_dict else (self.hidden,)


def export_grounding_dino_model(
    *,
    variant: GroundingDinoVariant,
    output_dir: Path,
    model_path: str | None = None,
    input_hw: tuple[int, int] = GROUNDING_DINO_INPUT_HW,
    prompt: str = DEFAULT_PROMPT,
    skip_existing: bool = False,
    verify: bool = False,
    verify_atol: float = DEFAULT_VERIFY_ATOL,
) -> Path:
    dest = output_dir / f"{GROUNDING_DINO_MODELS[variant]}.onnx"
    if skip_existing and not verify and non_empty_file(dest):
        return dest

    try:
        import transformers.models.grounding_dino.modeling_grounding_dino as mgd
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError as exc:
        raise SystemExit("transformers is required for Grounding-DINO export.") from exc

    spec = GDINO_SPECS[variant]
    if model_path is not None:
        local = Path(model_path).expanduser().resolve()
        if not local.is_dir():
            raise FileNotFoundError(f"Local Grounding-DINO model directory not found: {local}")
        repo_or_path = str(local)
        load_kwargs: dict[str, Any] = {"local_files_only": True, "trust_remote_code": False}
    else:
        repo_or_path = spec.repo_id
        load_kwargs = {"revision": spec.revision, "trust_remote_code": False}
    proc = AutoProcessor.from_pretrained(repo_or_path, **load_kwargs)
    # Load with default attention first so BERT (`text_backbone`) keeps its native mask semantics
    # (in transformers 5.x, forcing `attn_implementation="eager"` makes BERT add the boolean 4D
    # special-token mask directly as 0/1 instead of 0/-inf, dropping real-image scores from ~0.57
    # to ~0.31). We only switch the vision backbone to eager AFTER precomputing `text_hidden`,
    # since `text_backbone` is replaced by a constant buffer and never traced into ONNX.
    model = AutoModelForZeroShotObjectDetection.from_pretrained(repo_or_path, **load_kwargs).eval().cpu()

    in_h, in_w = int(input_hw[0]), int(input_hw[1])
    dummy = Image.new("RGB", (in_w, in_h), (128, 128, 128))
    inp = proc(images=dummy, text=prompt, return_tensors="pt")
    ids = [int(t) for t in inp["input_ids"][0].tolist()]
    special_ids = {int(t) for t in model.model.special_tokens}
    special_ids.update(int(t) for t in (getattr(getattr(proc, "tokenizer", None), "all_special_ids", ()) or ()))
    content_positions = [i for i, tok_id in enumerate(ids) if tok_id not in special_ids]
    if content_positions != [_PROMPT_TOKEN_INDEX]:
        raise ValueError(
            f"Prompt {prompt!r} must tokenize to a single content token at index {_PROMPT_TOKEN_INDEX} "
            f"(e.g. {DEFAULT_PROMPT!r}), got token ids {ids} (content positions {content_positions})."
        )
    with torch.inference_mode():
        tsam, pos_ids = mgd.generate_masks_with_special_tokens_and_transfer_map(
            inp["input_ids"], special_tokens=model.model.special_tokens
        )
        tsam_4d = tsam[:, None, :, :] if tsam.ndim == 3 else tsam
        text_attn_mask = (
            torch.where(tsam_4d, 0.0, torch.finfo(torch.float32).min)
            if tsam_4d.dtype == torch.bool
            and getattr(model.model.text_backbone.config, "_attn_implementation", None) == "eager"
            else tsam_4d
        )
        text_hidden = (
            model.model.text_backbone(
                inp["input_ids"], text_attn_mask, inp["token_type_ids"], pos_ids, return_dict=True
            )
            .last_hidden_state.detach()
            .clone()
        )
    if hasattr(model.model.backbone, "set_attn_implementation"):
        model.model.backbone.set_attn_implementation("eager")

    class _GdinoWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = model
            self.register_buffer("input_ids", inp["input_ids"].detach().clone())
            self.register_buffer("token_type_ids", inp["token_type_ids"].detach().clone())
            self.register_buffer("attention_mask", inp["attention_mask"].detach().clone())
            self.register_buffer("tsam", tsam.detach().clone())
            self.register_buffer("pos_ids", pos_ids.detach().clone())

        def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.m(
                pixel_values=pixel_values,
                input_ids=self.input_ids,
                token_type_ids=self.token_type_ids,
                attention_mask=self.attention_mask,
            )
            return out.logits[:, :, _PROMPT_TOKEN_INDEX].sigmoid(), out.pred_boxes

    wrapper = _GdinoWrapper().eval()
    torch.manual_seed(0)
    sample = torch.randn(1, 3, in_h, in_w, dtype=torch.float32)

    def _frozen_masks(*_args: Any, **_kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return wrapper.tsam, wrapper.pos_ids

    with (
        patch.object(mgd, "generate_masks_with_special_tokens_and_transfer_map", _frozen_masks),
        patch.object(model.model, "text_backbone", _FrozenTextBackbone(text_hidden)),
    ):
        export_onnx_atomic(
            wrapper,
            (sample,),
            dest,
            input_names=GROUNDING_DINO_IO.inputs,
            output_names=GROUNDING_DINO_IO.outputs,
            skip_existing=skip_existing,
            verify=verify,
            verify_atol=verify_atol,
        )
    return dest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_export_args(parser, include_device=False)
    parser.add_argument("--variant", choices=[v.value for v in GroundingDinoVariant], default=GroundingDinoVariant.BASE.value)
    parser.add_argument("--model-path", default=None, help="Optional local HuggingFace directory.")
    parser.add_argument("--height", type=int, default=GROUNDING_DINO_INPUT_HW[0])
    parser.add_argument("--width", type=int, default=GROUNDING_DINO_INPUT_HW[1])
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    out_dir = resolve_output_dir(args.output_dir, argv)
    dest = export_grounding_dino_model(
        variant=GroundingDinoVariant(args.variant),
        output_dir=out_dir,
        model_path=args.model_path,
        input_hw=(args.height, args.width),
        prompt=args.prompt,
        skip_existing=args.skip_existing,
        verify=args.verify,
        verify_atol=args.verify_atol,
    )
    print(f"exported {dest}")


if __name__ == "__main__":
    main()
