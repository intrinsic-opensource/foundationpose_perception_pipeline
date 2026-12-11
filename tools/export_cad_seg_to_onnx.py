#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-safe ONNX (opset 17) exporter for CAD-guided segmentation models.

Exports ungated, Apache-2.0 checkpoints into the exact ONNX tensor contracts consumed by
``CadGuidedTrtProcessor`` and ``CAD_SEG_MODELS``:

- ``sam21_tiny_image_encoder.onnx``:
    ``image: float32[1, 3, 1024, 1024]`` ->
    ``image_embed: float32[1, 256, 64, 64]``,
    ``high_res_0: float32[1, 32, 256, 256]``,
    ``high_res_1: float32[1, 64, 128, 128]``.
- ``sam21_tiny_mask_decoder.onnx``:
    ``image_embed``, ``high_res_0``, ``high_res_1``,
    ``point_coords: float32[B, N, 2]``, ``point_labels: int32[B, N]`` ->
    ``mask_logits: float32[B, 3, 256, 256]``, ``iou_preds: float32[B, 3]``.
- ``dinov2_vits14.onnx``:
    ``crops: float32[B, 3, 224, 224]`` ->
    L2-normalized ``cls_token: float32[B, 384]``, ``patch_tokens: float32[B, 256, 384]``.

Pinned upstream revisions:
- ``facebookresearch/sam2`` commit ``SAM2_PINNED_COMMIT`` (``2b90b9f5ceec907a1c18123530e92e794ad901a4``):
  install with ``pip install git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4``.
- ``facebook/dinov2-small`` HuggingFace revision ``DEFAULT_DINOV2_HF_REVISION``
  (``ed25f3a31f01632728cabb09d1542f84ab7b0056``; overridable via ``--dinov2-hf-revision``).
- ``facebookresearch/dinov2`` TorchHub commit ``DINOV2_TORCHHUB_COMMIT``
  (``7764ea0f912e53c92e82eb78a2a1631e92725fc8``; opt-in only via ``--dinov2-source torchhub``).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foundationpose_perception_pipeline.config import (
    CONFIG_ENV_VAR,
    add_config_argument,
    available_profiles,
    models_dir_default,
    preparse_config,
    settings_from_argv,
)
from foundationpose_perception_pipeline.inference.models import CAD_SEG_MODELS

DEFAULT_OPSET_VERSION: int = 17
ENCODER_IMAGE_SIZE: int = 1024
DESCRIPTOR_CROP_SIZE: int = 224
DINOV2_EMBED_DIM: int = 384
DINOV2_NUM_PATCHES: int = 256
SAM_NUM_MULTIMASKS: int = 3
SAM_MASK_SIZE: int = 256
DOWNLOAD_CHUNK_BYTES: int = 1 << 20
L2_NORM_EPS: float = 1e-6
DEFAULT_VERIFY_ATOL: float = 1e-3

SEGMENTER_CHOICES: tuple[str, ...] = ("sam21_tiny",)
DINOV2_SOURCE_CHOICES: tuple[str, ...] = ("auto", "hf", "timm", "torchhub")

SAM21_TINY_CHECKPOINT_URL: str = (
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
)
SAM21_TINY_CHECKPOINT_SHA256: str = (
    "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
)
SAM21_TINY_CHECKPOINT_NAME: str = "sam2.1_hiera_tiny.pt"
SAM21_TINY_CONFIG_NAME: str = "configs/sam2.1/sam2.1_hiera_t.yaml"
SAM2_PINNED_COMMIT: str = "2b90b9f5ceec907a1c18123530e92e794ad901a4"

DINOV2_HF_MODEL_ID: str = "facebook/dinov2-small"
DEFAULT_DINOV2_HF_REVISION: str = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINOV2_TIMM_MODEL_NAME: str = "vit_small_patch14_dinov2.lvd142m"
DINOV2_TORCHHUB_REPO: str = "facebookresearch/dinov2"
DINOV2_TORCHHUB_COMMIT: str = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINOV2_TORCHHUB_MODEL: str = "dinov2_vits14"

SAM21_ENCODER_INPUTS: tuple[str, ...] = ("image",)
SAM21_ENCODER_OUTPUTS: tuple[str, ...] = ("image_embed", "high_res_0", "high_res_1")
SAM21_DECODER_INPUTS: tuple[str, ...] = (
    "image_embed",
    "high_res_0",
    "high_res_1",
    "point_coords",
    "point_labels",
)

DECODER_OUTPUTS: tuple[str, ...] = ("mask_logits", "iou_preds")
DECODER_DYNAMIC_AXES: dict[str, dict[int, str]] = {
    "point_coords": {0: "num_prompts", 1: "num_points"},
    "point_labels": {0: "num_prompts", 1: "num_points"},
    "mask_logits": {0: "num_prompts"},
    "iou_preds": {0: "num_prompts"},
}

DESCRIPTOR_INPUTS: tuple[str, ...] = ("crops",)
DESCRIPTOR_OUTPUTS: tuple[str, ...] = ("cls_token", "patch_tokens")
DESCRIPTOR_DYNAMIC_AXES: dict[str, dict[int, str]] = {
    "crops": {0: "batch"},
    "cls_token": {0: "batch"},
    "patch_tokens": {0: "batch"},
}


@dataclass(frozen=True)
class OnnxContract:
    """Tensor I/O and dynamic-axis specification for one exported ONNX graph."""

    model_stem: str
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    dynamic_axes: dict[str, dict[int, str]] | None = None

    @property
    def filename(self) -> str:
        """Return the ``.onnx`` filename corresponding to ``model_stem``."""
        return f"{self.model_stem}.onnx"


EXPORT_CONTRACTS: dict[str, OnnxContract] = {
    CAD_SEG_MODELS["cad_sam21_tiny"]["encoder"]: OnnxContract(
        model_stem=CAD_SEG_MODELS["cad_sam21_tiny"]["encoder"],
        input_names=SAM21_ENCODER_INPUTS,
        output_names=SAM21_ENCODER_OUTPUTS,
        dynamic_axes=None,
    ),
    CAD_SEG_MODELS["cad_sam21_tiny"]["decoder"]: OnnxContract(
        model_stem=CAD_SEG_MODELS["cad_sam21_tiny"]["decoder"],
        input_names=SAM21_DECODER_INPUTS,
        output_names=DECODER_OUTPUTS,
        dynamic_axes=DECODER_DYNAMIC_AXES,
    ),
    CAD_SEG_MODELS["cad_sam21_tiny"]["descriptor"]: OnnxContract(
        model_stem=CAD_SEG_MODELS["cad_sam21_tiny"]["descriptor"],
        input_names=DESCRIPTOR_INPUTS,
        output_names=DESCRIPTOR_OUTPUTS,
        dynamic_axes=DESCRIPTOR_DYNAMIC_AXES,
    ),
}


def resolve_segmenters(segmenter: str) -> tuple[str, ...]:
    """Expand ``--segmenter`` into the concrete segmenter keys to export.

    Args:
        segmenter: One of ``SEGMENTER_CHOICES`` (``"sam21_tiny"``).

    Returns:
        Ordered tuple of segmenter identifiers to export.

    Raises:
        ValueError: If ``segmenter`` is not a supported choice.
    """
    if segmenter in SEGMENTER_CHOICES:
        return (segmenter,)
    raise ValueError(f"Unsupported segmenter {segmenter!r}; expected one of {SEGMENTER_CHOICES}")


def compute_sha256(path: Path, *, chunk_size: int = DOWNLOAD_CHUNK_BYTES) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Verify that ``path`` matches ``expected_sha256`` and return its digest.

    Raises:
        ValueError: If the computed SHA-256 digest does not match ``expected_sha256``.
    """
    actual = compute_sha256(path)
    expected = expected_sha256.lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 checksum mismatch for {path}: expected {expected}, got {actual}. "
            "Delete the corrupted file and re-download, or pass --skip-checksum to bypass."
        )
    return actual


def download_file(
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    chunk_size: int = DOWNLOAD_CHUNK_BYTES,
    timeout: float = 60.0,
) -> Path:
    """Download an HTTPS file atomically, reusing an existing non-empty file.

    When ``expected_sha256`` is provided, both cached and newly downloaded files are
    verified before returning (a failing download is removed without touching ``destination``).

    Args:
        url: HTTPS URL to download.
        destination: Target local file path.
        expected_sha256: Optional expected SHA-256 hex digest to enforce.
        chunk_size: Streaming read chunk size in bytes.
        timeout: Socket timeout in seconds for the HTTP request.

    Returns:
        Resolved path to the downloaded file.

    Raises:
        ValueError: If ``url`` does not use the ``https://`` scheme or fails SHA-256 verification.
    """
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS checkpoint URL: {url!r}")
    target = Path(destination).expanduser().resolve()
    if target.is_file() and target.stat().st_size > 0:
        if expected_sha256 is not None:
            verify_file_sha256(target, expected_sha256)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        fd, tmp_path = tempfile.mkstemp(dir=target.parent, suffix=".download.tmp")
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as out_handle, urllib.request.urlopen(url, timeout=timeout) as response:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_handle.write(chunk)
                if expected_sha256 is not None:
                    digest.update(chunk)
        if expected_sha256 is not None:
            actual = digest.hexdigest()
            expected = expected_sha256.lower()
            if actual != expected:
                raise ValueError(
                    f"SHA-256 checksum mismatch for downloaded {url} -> {target}: "
                    f"expected {expected}, got {actual}."
                )
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)
    return target


def ensure_sam21_tiny_checkpoint(
    checkpoint_dir: Path,
    override: Path | None = None,
    *,
    verify_checksum: bool = True,
) -> Path:
    """Return a local path to ``sam2.1_hiera_tiny.pt``, downloading and verifying it if absent.

    Args:
        checkpoint_dir: Directory used to cache downloaded checkpoints.
        override: Optional user-supplied checkpoint path to use directly.
        verify_checksum: Verify ``SAM21_TINY_CHECKPOINT_SHA256`` before loading (default ``True``).

    Returns:
        Resolved path to the SAM 2.1 Hiera-Tiny checkpoint.

    Raises:
        FileNotFoundError: If ``override`` does not exist.
        ValueError: If ``verify_checksum`` is enabled and the SHA-256 digest does not match.
    """
    expected_sha = SAM21_TINY_CHECKPOINT_SHA256 if verify_checksum else None
    if override is not None:
        resolved = override.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"SAM 2.1 checkpoint not found: {resolved}")
        if expected_sha is not None:
            verify_file_sha256(resolved, expected_sha)
        return resolved
    return download_file(
        SAM21_TINY_CHECKPOINT_URL,
        checkpoint_dir / SAM21_TINY_CHECKPOINT_NAME,
        expected_sha256=expected_sha,
    )


def verify_onnx_outputs(
    path: Path,
    feed_dict: dict[str, np.ndarray],
    expected_outputs: Sequence[np.ndarray],
    output_names: Sequence[str],
    *,
    atol: float = DEFAULT_VERIFY_ATOL,
    use_cuda: bool = False,
) -> dict[str, float]:
    """Compare ONNX Runtime outputs against reference NumPy arrays.

    Args:
        path: Path to the exported ``.onnx`` file.
        feed_dict: Mapping of ONNX input tensor names to NumPy arrays.
        expected_outputs: Reference output arrays aligned with ``output_names``.
        output_names: Ordered ONNX output tensor names.
        atol: Maximum permitted absolute numerical error.
        use_cuda: Whether to prefer ``CUDAExecutionProvider`` before ``CPUExecutionProvider``.

    Returns:
        Mapping from output name to observed ``max_abs_diff``.

    Raises:
        SystemExit: If ``onnxruntime`` is not installed.
        RuntimeError: If any output shape or value exceeds ``atol``.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(
            "--verify-ort requires onnxruntime; install onnxruntime into the export environment "
            "or omit --verify-ort."
        ) from exc

    preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    providers = [provider for provider in preferred if provider in available]
    if not providers:
        providers = list(available)
    session = ort.InferenceSession(str(path), providers=providers)
    actual_outputs = session.run(list(output_names), feed_dict)

    diffs: dict[str, float] = {}
    for name, ref, got in zip(output_names, expected_outputs, actual_outputs, strict=True):
        ref_arr = np.asarray(ref)
        got_arr = np.asarray(got)
        if ref_arr.shape != got_arr.shape:
            raise RuntimeError(
                f"ONNX verification shape mismatch in {path.name}:{name}: "
                f"expected {ref_arr.shape}, got {got_arr.shape}"
            )
        if ref_arr.dtype == np.bool_:
            if not np.array_equal(ref_arr, got_arr):
                raise RuntimeError(f"ONNX verification mismatch in {path.name}:{name} (bool outputs differ)")
            diffs[name] = 0.0
            continue
        max_diff = float(np.max(np.abs(ref_arr.astype(np.float64) - got_arr.astype(np.float64))))
        if not np.isfinite(max_diff) or max_diff > atol:
            raise RuntimeError(
                f"ONNX verification mismatch in {path.name}:{name}: max abs diff {max_diff:.6g} > {atol}"
            )
        diffs[name] = max_diff
        print(f"[verify-ort] {path.name}:{name} shape={got_arr.shape} max_abs_diff={max_diff:.3e} <= {atol}")
    return diffs


def _require_torch() -> Any:
    """Import and return ``torch`` with an actionable error message if absent."""
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is required to run ONNX model export. Install torch into the export environment."
        ) from exc
    return torch


def _validate_sam21_model_hooks(model: Any) -> None:
    """Validate that a loaded SAM 2.1 model exposes the internal hooks required for export."""
    missing: list[str] = []
    if not callable(getattr(model, "forward_image", None)):
        missing.append("forward_image")
    if not callable(getattr(model, "_prepare_backbone_features", None)):
        missing.append("_prepare_backbone_features")
    prompt_encoder = getattr(model, "sam_prompt_encoder", None)
    if prompt_encoder is None or not callable(getattr(prompt_encoder, "get_dense_pe", None)):
        missing.append("sam_prompt_encoder.get_dense_pe")
    if not callable(getattr(model, "sam_mask_decoder", None)):
        missing.append("sam_mask_decoder")
    if getattr(model, "directly_add_no_mem_embed", False) and getattr(model, "no_mem_embed", None) is None:
        missing.append("no_mem_embed")
    if missing:
        raise RuntimeError(
            f"Incompatible `sam2` package: loaded SAM 2.1 model is missing expected internal hooks "
            f"{missing}. Install the verified revision with: "
            f"`pip install git+https://github.com/facebookresearch/sam2.git@{SAM2_PINNED_COMMIT}`."
        )


def build_sam21_wrappers(model: Any) -> tuple[Any, Any]:
    """Build exportable PyTorch image-encoder and batched mask-decoder wrappers for SAM 2.1.

    Args:
        model: Loaded SAM 2.1 ``SAM2Base`` model instance.

    Returns:
        Tuple ``(encoder_wrapper, decoder_wrapper)`` of ``torch.nn.Module`` instances.
    """
    _validate_sam21_model_hooks(model)
    torch = _require_torch()
    nn = torch.nn

    class Sam21ImageEncoderWrapper(nn.Module):
        """Export SAM 2.1 image backbone features as ``(image_embed, high_res_0, high_res_1)``."""

        def __init__(self, sam2_model: Any) -> None:
            super().__init__()
            self.model = sam2_model

        def forward(self, image: Any) -> tuple[Any, Any, Any]:
            backbone_out = self.model.forward_image(image)
            _, vision_feats, _, feat_sizes = self.model._prepare_backbone_features(backbone_out)
            if getattr(self.model, "directly_add_no_mem_embed", False):
                vision_feats[-1] = vision_feats[-1] + self.model.no_mem_embed
            feats = [
                feat.permute(1, 2, 0).reshape(1, -1, int(size[0]), int(size[1]))
                for feat, size in zip(vision_feats, feat_sizes, strict=True)
            ]
            if len(feats) < 3:
                raise ValueError(f"Expected at least 3 SAM 2.1 feature levels, got {len(feats)}")
            image_embed = feats[-1].float()
            high_res_0 = feats[0].float()
            high_res_1 = feats[1].float()
            return image_embed, high_res_0, high_res_1

    class Sam21MaskDecoderWrapper(nn.Module):
        """Export SAM 2.1 unified batched point/box prompt encoder + mask decoder."""

        def __init__(self, sam2_model: Any) -> None:
            super().__init__()
            self.prompt_encoder = sam2_model.sam_prompt_encoder
            self.mask_decoder = sam2_model.sam_mask_decoder

        def forward(
            self,
            image_embed: Any,
            high_res_0: Any,
            high_res_1: Any,
            point_coords: Any,
            point_labels: Any,
        ) -> tuple[Any, Any]:
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=(point_coords, point_labels),
                boxes=None,
                masks=None,
            )
            decoder_out = self.mask_decoder(
                image_embeddings=image_embed,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
                repeat_image=True,
                high_res_features=[high_res_0, high_res_1],
            )
            mask_logits, iou_preds = decoder_out[0], decoder_out[1]
            return mask_logits.float(), iou_preds.float()

    return Sam21ImageEncoderWrapper(model).eval(), Sam21MaskDecoderWrapper(model).eval()


def build_dinov2_wrapper(model: Any, *, source: str) -> Any:
    """Build an exportable PyTorch wrapper outputting L2-normalized DINOv2 ViT-S/14 tokens.

    Args:
        model: Loaded DINOv2 ViT-S/14 model from HuggingFace, ``timm``, or ``torch.hub``.
        source: Loader backend name (``"hf"``, ``"timm"``, or ``"torchhub"``).

    Returns:
        ``torch.nn.Module`` mapping ``crops: float32[B, 3, 224, 224]`` to L2-normalized
        ``(cls_token: float32[B, 384], patch_tokens: float32[B, 256, 384])``.
    """
    torch = _require_torch()
    nn = torch.nn
    functional = torch.nn.functional

    if source not in ("hf", "timm", "torchhub"):
        raise ValueError(f"Unsupported DINOv2 source {source!r}")

    class Dinov2DescriptorWrapper(nn.Module):
        """Export DINOv2 ViT-S/14 CLS and patch tokens with unit L2 normalization."""

        def __init__(self, backbone: Any, loader_source: str) -> None:
            super().__init__()
            self.model = backbone
            self.source = loader_source

        def forward(self, crops: Any) -> tuple[Any, Any]:
            if self.source == "hf":
                tokens = self.model(pixel_values=crops).last_hidden_state
                cls_raw = tokens[:, 0, :]
                patch_raw = tokens[:, 1:, :]
            elif self.source == "timm":
                tokens = self.model.forward_features(crops)
                cls_raw = tokens[:, 0, :]
                patch_raw = tokens[:, 1:, :]
            else:
                feats = self.model.forward_features(crops)
                cls_raw = feats["x_norm_clstoken"]
                patch_raw = feats["x_norm_patchtokens"]
            cls_token = functional.normalize(cls_raw.float(), p=2, dim=-1, eps=L2_NORM_EPS)
            patch_tokens = functional.normalize(patch_raw.float(), p=2, dim=-1, eps=L2_NORM_EPS)
            return cls_token, patch_tokens

    return Dinov2DescriptorWrapper(model, source).eval()


def load_sam21_tiny_model(checkpoint_path: Path, device: str) -> Any:
    """Load SAM 2.1 Hiera-Tiny from a local checkpoint on the requested device."""
    try:
        from sam2.build_sam import build_sam2
    except ImportError as exc:
        raise SystemExit(
            "SAM 2.1 export requires the Apache-2.0 `sam2` package at pinned commit "
            f"{SAM2_PINNED_COMMIT} "
            f"(e.g. `pip install git+https://github.com/facebookresearch/sam2.git@{SAM2_PINNED_COMMIT}`)."
        ) from exc

    model = build_sam2(SAM21_TINY_CONFIG_NAME, str(checkpoint_path), device=device)
    _validate_sam21_model_hooks(model)
    return model.float().eval()


def load_dinov2_vits14_model(
    source: str,
    device: str,
    *,
    hf_revision: str = DEFAULT_DINOV2_HF_REVISION,
) -> tuple[Any, str]:
    """Load ungated Apache-2.0 DINOv2 ViT-S/14 via HuggingFace, ``timm``, or opt-in ``torch.hub``.

    ``source="auto"`` tries ``hf`` then ``timm`` only (never silently falling back to ``torch.hub``).
    When ``source="torchhub"`` is requested explicitly, the repository is pinned to
    ``DINOV2_TORCHHUB_COMMIT`` and loaded with ``trust_repo=True``.

    Args:
        source: One of ``"auto"``, ``"hf"``, ``"timm"``, or ``"torchhub"``.
        device: Target PyTorch device string (e.g. ``"cpu"`` or ``"cuda"``).
        hf_revision: Verified HuggingFace commit SHA for ``facebook/dinov2-small``.

    Returns:
        Tuple ``(model, resolved_source)``.
    """
    torch = _require_torch()
    order = ("hf", "timm") if source == "auto" else (source,)
    errors: list[str] = []

    for candidate in order:
        if candidate == "hf":
            try:
                from transformers import AutoModel
            except ImportError as exc:
                errors.append(f"hf: {exc}")
                continue
            model = AutoModel.from_pretrained(DINOV2_HF_MODEL_ID, revision=hf_revision)
            return model.to(device=device).float().eval(), "hf"
        if candidate == "timm":
            try:
                import timm
            except ImportError as exc:
                errors.append(f"timm: {exc}")
                continue
            model = timm.create_model(
                DINOV2_TIMM_MODEL_NAME,
                pretrained=True,
                img_size=DESCRIPTOR_CROP_SIZE,
            )
            return model.to(device=device).float().eval(), "timm"
        if candidate == "torchhub":
            pinned_repo = f"{DINOV2_TORCHHUB_REPO}:{DINOV2_TORCHHUB_COMMIT}"
            model = torch.hub.load(
                pinned_repo,
                DINOV2_TORCHHUB_MODEL,
                pretrained=True,
                trust_repo=True,
            )
            return model.to(device=device).float().eval(), "torchhub"
        raise ValueError(f"Unsupported DINOv2 source {candidate!r}")

    joined = "; ".join(errors) or "no loader matched"
    raise SystemExit(
        f"Could not load DINOv2 ViT-S/14 (source={source!r}): {joined}. "
        "Install `transformers` or `timm`, or pass `--dinov2-source torchhub` explicitly."
    )


def export_onnx_graph(
    wrapper: Any,
    inputs: tuple[Any, ...],
    path: Path,
    contract: OnnxContract,
    *,
    skip_existing: bool = False,
    verify_ort: bool = False,
    verify_atol: float = DEFAULT_VERIFY_ATOL,
    extra_verify_inputs: Sequence[tuple[Any, ...]] = (),
    use_cuda_ort: bool = False,
) -> tuple[Any, ...]:
    """Export one PyTorch wrapper to ONNX opset 17 and optionally verify with ONNX Runtime.

    Args:
        wrapper: PyTorch ``nn.Module`` in eval mode.
        inputs: Primary trace input tensors matching ``contract.input_names``.
        path: Destination ``.onnx`` path.
        contract: Input/output names and optional dynamic-axes contract.
        skip_existing: Skip ``torch.onnx.export`` if a non-empty file already exists at ``path``.
        verify_ort: Run ONNX Runtime numerical parity checks against PyTorch.
        verify_atol: Absolute tolerance for ``--verify-ort``.
        extra_verify_inputs: Additional input tuples (e.g. dynamic batch/point counts) to verify
            when ``verify_ort`` is enabled.
        use_cuda_ort: Whether to prefer ``CUDAExecutionProvider`` during ORT verification.

    Returns:
        Tuple of reference PyTorch output tensors from the primary ``inputs``.
    """
    torch = _require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper.eval()

    with torch.inference_mode():
        raw_out = wrapper(*inputs)
        expected = raw_out if isinstance(raw_out, tuple) else (raw_out,)
        if len(expected) != len(contract.output_names):
            raise ValueError(
                f"{contract.filename}: expected {len(contract.output_names)} outputs "
                f"({contract.output_names}), got {len(expected)}"
            )
        if not (skip_existing and path.is_file() and path.stat().st_size > 0):
            print(f"[export] Writing {path} (opset {DEFAULT_OPSET_VERSION})")
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=path.parent,
                    prefix=f".{path.stem}_",
                    suffix=".onnx.tmp",
                    delete=False,
                ) as tmp_handle:
                    tmp_path = Path(tmp_handle.name)
                torch.onnx.export(
                    wrapper,
                    inputs,
                    str(tmp_path),
                    input_names=list(contract.input_names),
                    output_names=list(contract.output_names),
                    dynamic_axes=contract.dynamic_axes,
                    opset_version=DEFAULT_OPSET_VERSION,
                    dynamo=False,
                    do_constant_folding=True,
                )
                os.replace(tmp_path, path)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
        else:
            print(f"[export] Skipping existing {path}")

        if verify_ort:
            verify_cases = [(inputs, expected)]
            for extra in extra_verify_inputs:
                extra_raw = wrapper(*extra)
                extra_out = extra_raw if isinstance(extra_raw, tuple) else (extra_raw,)
                verify_cases.append((extra, extra_out))
            for case_inputs, case_expected in verify_cases:
                feed = {
                    name: tensor.detach().cpu().numpy()
                    for name, tensor in zip(contract.input_names, case_inputs, strict=True)
                }
                refs = [tensor.detach().cpu().numpy() for tensor in case_expected]
                verify_onnx_outputs(
                    path,
                    feed,
                    refs,
                    contract.output_names,
                    atol=verify_atol,
                    use_cuda=use_cuda_ort,
                )
    return expected


def _decoder_verify_cases(torch: Any, device: str) -> tuple[tuple[Any, Any], list[tuple[Any, Any]]]:
    """Construct non-unit trace prompts and dynamic ORT verification cases (points + boxes)."""
    # Trace with B=2, N=2 so TorchScript never folds batch or prompt-length axes into constants.
    trace_coords = torch.tensor(
        [
            [[120.0, 140.0], [420.0, 480.0]],
            [[512.0, 256.0], [820.0, 760.0]],
        ],
        dtype=torch.float32,
        device=device,
    )
    trace_labels = torch.tensor([[2, 3], [2, 3]], dtype=torch.int32, device=device)

    # Verify both N=1 batched foreground points (AMG path) and N=2 box corners (Pass 2 refine).
    fg_points_coords = torch.tensor(
        [[[200.0, 300.0]], [[400.0, 500.0]], [[600.0, 700.0]], [[800.0, 250.0]]],
        dtype=torch.float32,
        device=device,
    )
    fg_points_labels = torch.ones((4, 1), dtype=torch.int32, device=device)

    single_box_coords = torch.tensor([[[100.0, 120.0], [500.0, 620.0]]], dtype=torch.float32, device=device)
    single_box_labels = torch.tensor([[2, 3]], dtype=torch.int32, device=device)

    return (trace_coords, trace_labels), [
        (fg_points_coords, fg_points_labels),
        (single_box_coords, single_box_labels),
    ]


def export_sam21_tiny(
    output_dir: Path,
    checkpoint_dir: Path,
    *,
    checkpoint_override: Path | None = None,
    verify_checksum: bool = True,
    device: str = "cpu",
    skip_existing: bool = False,
    verify_ort: bool = False,
    verify_atol: float = DEFAULT_VERIFY_ATOL,
) -> tuple[Path, Path]:
    """Export SAM 2.1 Tiny image encoder and unified batched mask decoder to ONNX."""
    torch = _require_torch()
    enc_contract = EXPORT_CONTRACTS[CAD_SEG_MODELS["cad_sam21_tiny"]["encoder"]]
    dec_contract = EXPORT_CONTRACTS[CAD_SEG_MODELS["cad_sam21_tiny"]["decoder"]]
    enc_path = output_dir / enc_contract.filename
    dec_path = output_dir / dec_contract.filename

    if (
        skip_existing
        and not verify_ort
        and enc_path.is_file()
        and enc_path.stat().st_size > 0
        and dec_path.is_file()
        and dec_path.stat().st_size > 0
    ):
        print(f"[export] Skipping existing {enc_path} and {dec_path}")
        return enc_path, dec_path

    ckpt_path = ensure_sam21_tiny_checkpoint(
        checkpoint_dir,
        override=checkpoint_override,
        verify_checksum=verify_checksum,
    )
    model = load_sam21_tiny_model(ckpt_path, device=device)
    enc_wrapper, dec_wrapper = build_sam21_wrappers(model)

    use_cuda_ort = device.startswith("cuda")
    dummy_image = torch.randn(
        1, 3, ENCODER_IMAGE_SIZE, ENCODER_IMAGE_SIZE, dtype=torch.float32, device=device
    )
    enc_outputs = export_onnx_graph(
        enc_wrapper,
        (dummy_image,),
        enc_path,
        enc_contract,
        skip_existing=skip_existing,
        verify_ort=verify_ort,
        verify_atol=verify_atol,
        use_cuda_ort=use_cuda_ort,
    )
    (trace_coords, trace_labels), extra_prompts = _decoder_verify_cases(torch, device)
    export_onnx_graph(
        dec_wrapper,
        (*enc_outputs, trace_coords, trace_labels),
        dec_path,
        dec_contract,
        skip_existing=skip_existing,
        verify_ort=verify_ort,
        verify_atol=verify_atol,
        extra_verify_inputs=[(*enc_outputs, coords, labels) for coords, labels in extra_prompts],
        use_cuda_ort=use_cuda_ort,
    )
    return enc_path, dec_path


def export_dinov2_vits14(
    output_dir: Path,
    *,
    source: str = "auto",
    hf_revision: str = DEFAULT_DINOV2_HF_REVISION,
    device: str = "cpu",
    skip_existing: bool = False,
    verify_ort: bool = False,
    verify_atol: float = DEFAULT_VERIFY_ATOL,
) -> Path:
    """Export L2-normalized DINOv2 ViT-S/14 crop descriptor to ONNX."""
    torch = _require_torch()
    contract = EXPORT_CONTRACTS[CAD_SEG_MODELS["cad_sam21_tiny"]["descriptor"]]
    out_path = output_dir / contract.filename

    if skip_existing and not verify_ort and out_path.is_file() and out_path.stat().st_size > 0:
        print(f"[export] Skipping existing {out_path}")
        return out_path

    model, resolved_source = load_dinov2_vits14_model(
        source=source,
        device=device,
        hf_revision=hf_revision,
    )
    wrapper = build_dinov2_wrapper(model, source=resolved_source)

    # Trace with B=2 so dynamic batching is preserved, and verify B=1 and B=4 under ORT.
    trace_crops = torch.randn(
        2, 3, DESCRIPTOR_CROP_SIZE, DESCRIPTOR_CROP_SIZE, dtype=torch.float32, device=device
    )
    extra_crops = [
        (torch.randn(1, 3, DESCRIPTOR_CROP_SIZE, DESCRIPTOR_CROP_SIZE, dtype=torch.float32, device=device),),
        (torch.randn(4, 3, DESCRIPTOR_CROP_SIZE, DESCRIPTOR_CROP_SIZE, dtype=torch.float32, device=device),),
    ]
    export_onnx_graph(
        wrapper,
        (trace_crops,),
        out_path,
        contract,
        skip_existing=skip_existing,
        verify_ort=verify_ort,
        verify_atol=verify_atol,
        extra_verify_inputs=extra_crops,
        use_cuda_ort=device.startswith("cuda"),
    )
    return out_path


def export_cad_seg_models(
    segmenter: str,
    output_dir: Path,
    *,
    checkpoint_dir: Path | None = None,
    device: str = "cpu",
    skip_existing: bool = False,
    verify_ort: bool = False,
    verify_atol: float = DEFAULT_VERIFY_ATOL,
    dinov2_source: str = "auto",
    dinov2_hf_revision: str = DEFAULT_DINOV2_HF_REVISION,
    sam21_checkpoint: Path | None = None,
    verify_checksum: bool = True,
) -> list[Path]:
    """Export SAM 2.1 Tiny segmenter and DINOv2 ViT-S/14 descriptor ONNX graphs.

    Args:
        segmenter: Segmenter backbone identifier (``"sam21_tiny"``).
        output_dir: Directory where ``.onnx`` graphs are written.
        checkpoint_dir: Cache directory for downloaded PyTorch checkpoints. Defaults to
            ``<output_dir>/.checkpoints``.
        device: PyTorch export device (default ``"cpu"``).
        skip_existing: Skip re-exporting non-empty existing ``.onnx`` files.
        verify_ort: Verify exported ONNX graphs numerically against PyTorch via ONNX Runtime.
        verify_atol: Absolute numerical tolerance for ``verify_ort``.
        dinov2_source: DINOv2 loader backend (``"auto"``, ``"hf"``, ``"timm"``, ``"torchhub"``).
        dinov2_hf_revision: Verified HuggingFace commit SHA for ``facebook/dinov2-small``.
        sam21_checkpoint: Optional local SAM 2.1 checkpoint override.
        verify_checksum: Verify ``SAM21_TINY_CHECKPOINT_SHA256`` before loading (default ``True``).

    Returns:
        List of exported ONNX file paths.
    """
    resolved_out = output_dir.expanduser().resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    resolved_ckpt_dir = (
        checkpoint_dir.expanduser().resolve()
        if checkpoint_dir is not None
        else resolved_out / ".checkpoints"
    )

    exported: list[Path] = []
    for target in resolve_segmenters(segmenter):
        if target == "sam21_tiny":
            exported.extend(
                export_sam21_tiny(
                    resolved_out,
                    resolved_ckpt_dir,
                    checkpoint_override=sam21_checkpoint,
                    verify_checksum=verify_checksum,
                    device=device,
                    skip_existing=skip_existing,
                    verify_ort=verify_ort,
                    verify_atol=verify_atol,
                )
            )

    exported.append(
        export_dinov2_vits14(
            resolved_out,
            source=dinov2_source,
            hf_revision=dinov2_hf_revision,
            device=device,
            skip_existing=skip_existing,
            verify_ort=verify_ort,
            verify_atol=verify_atol,
        )
    )
    return exported


def _default_output_dir(argv: Sequence[str] | None = None) -> Path:
    arg_list = list(argv) if argv is not None else None
    if preparse_config(arg_list) or os.environ.get(CONFIG_ENV_VAR) or len(available_profiles()) == 1:
        return settings_from_argv(arg_list).models_dir
    return models_dir_default()


def build_arg_parser(argv: Sequence[str] | None = None) -> argparse.ArgumentParser:
    """Create the CLI argument parser for CAD-guided segmentation ONNX export."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument(
        "--segmenter",
        choices=SEGMENTER_CHOICES,
        default="sam21_tiny",
        help="Segmenter backbone to export alongside DINOv2 ViT-S/14 (default: sam21_tiny).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_default_output_dir(argv),
        help="Directory to write exported ONNX files.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory to cache downloaded checkpoints (default: <output-dir>/.checkpoints).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device used during export (default: cpu).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip re-exporting ONNX files that already exist and are non-empty.",
    )
    parser.add_argument(
        "--verify-ort",
        action="store_true",
        help="Verify exported ONNX graphs numerically against PyTorch using onnxruntime.",
    )
    parser.add_argument(
        "--verify-atol",
        type=float,
        default=DEFAULT_VERIFY_ATOL,
        help=f"Maximum absolute tolerance used with --verify-ort (default: {DEFAULT_VERIFY_ATOL:g}).",
    )
    parser.add_argument(
        "--dinov2-source",
        choices=DINOV2_SOURCE_CHOICES,
        default="auto",
        help="Loader source for DINOv2 ViT-S/14 (default: auto: hf -> timm; torchhub is opt-in only).",
    )
    parser.add_argument(
        "--dinov2-hf-revision",
        default=DEFAULT_DINOV2_HF_REVISION,
        help=(
            "Pinned HuggingFace revision SHA for facebook/dinov2-small "
            f"(default: {DEFAULT_DINOV2_HF_REVISION})."
        ),
    )
    parser.add_argument(
        "--sam21-checkpoint",
        type=Path,
        default=None,
        help="Optional local path to sam2.1_hiera_tiny.pt to bypass downloading.",
    )
    parser.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Skip SHA-256 verification of sam2.1_hiera_tiny.pt (not recommended; verified by default).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for exporting CAD-guided segmentation ONNX graphs."""
    parser = build_arg_parser(argv)
    args = parser.parse_args(argv)
    export_cad_seg_models(
        segmenter=args.segmenter,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        skip_existing=args.skip_existing,
        verify_ort=args.verify_ort,
        verify_atol=args.verify_atol,
        dinov2_source=args.dinov2_source,
        dinov2_hf_revision=args.dinov2_hf_revision,
        sam21_checkpoint=args.sam21_checkpoint,
        verify_checksum=not args.skip_checksum,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
