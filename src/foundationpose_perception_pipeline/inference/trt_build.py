#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared TensorRT compilation for runtime cache misses and stereo prebuilding.

GPU dependencies are imported only when a build or cache lookup is requested.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import warnings
from collections.abc import Callable
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

from foundationpose_perception_pipeline.inference.models import ModelPaths, TrtPrecision
from foundationpose_perception_pipeline.io.files import (
    CHUNK_SIZE_BYTES as CHUNK_SIZE_BYTES,
)
from foundationpose_perception_pipeline.io.files import (
    READ_ONLY_ERRNOS,
    advisory_lock,
    atomic_write_path,
    non_empty_file,
    update_hash_from_file,
)

BYTES_PER_MIB: int = 1 << 20
FINGERPRINT_LENGTH: int = 20
DEFAULT_PRECISION: str = TrtPrecision.FP32.value
SUPPORTED_PRECISIONS: tuple[str, ...] = tuple(p.value for p in TrtPrecision)
DEFAULT_DEVICE_ID: int = 0
_ONNX_DATA_LOCATION_EXTERNAL: int = 1
_VC_PLUGIN_NAME: str = "libnvinfer_vc_plugin"

Shape = tuple[int, ...]
Profiles = dict[str, tuple[Shape, Shape, Shape]]


def _environment(device_id: int) -> tuple[str, str]:
    """The TensorRT version and GPU this process would build for."""
    import tensorrt as trt
    from cuda.bindings import runtime as cudart

    status, = cudart.cudaSetDevice(device_id)
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"Cannot select GPU {device_id}: {status}")
    status, properties = cudart.cudaGetDeviceProperties(device_id)
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"Cannot inspect GPU {device_id}: {status}")
    return str(trt.__version__), bytes(properties.name).split(b"\0", 1)[0].decode()


def _key_spec(
    profiles: Profiles, precision: str, device_id: int, tf32: bool = True, workspace_mb: int | None = None,
    *, optimization_level: int | None = None, schema: str | None = None,
) -> dict:
    """The cache key: what makes two plans mutually unusable, and is free to compute.

    Deliberately excludes the ONNX digest. Hashing the source to derive a *filename* means
    reading gigabytes before the cache can even be consulted, which for the SAM3 encoders
    dominates startup. Provenance still gets recorded -- see `_sidecar`, which is written at
    build time and checked on reuse -- it just is not on the lookup path.

    `profiles` and `tensorrt` are here because a mismatch in either yields a plan that cannot
    be deserialised or cannot accept the caller's shapes, and both are free to obtain. The
    build options are here so plans built with different settings coexist instead of colliding.
    """
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"Unsupported TensorRT precision: {precision}")
    tensorrt_version, gpu = _environment(device_id)
    key: dict[str, Any] = {
        "profiles": profiles, "tensorrt": tensorrt_version, "gpu": gpu,
        "precision": precision, "tf32": tf32, "workspace_mb": workspace_mb,
    }
    if optimization_level is not None:
        key["optimization_level"] = int(optimization_level)
    if schema is not None:
        key["schema"] = str(schema)
    return key


def _read_varint(stream: io.BufferedReader, limit: int) -> int | None:
    value = 0
    shift = 0
    while stream.tell() < limit:
        raw = stream.read(1)
        if not raw:
            return None
        byte = raw[0]
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value
        shift += 7
        if shift > 63:
            return None
    return None


def _skip_field(stream: io.BufferedReader, wire_type: int, limit: int) -> bool:
    if wire_type == 0:
        return _read_varint(stream, limit) is not None
    if wire_type == 1:
        if stream.tell() + 8 > limit:
            return False
        stream.seek(8, os.SEEK_CUR)
        return True
    if wire_type == 2:
        length = _read_varint(stream, limit)
        if length is None or stream.tell() + length > limit:
            return False
        stream.seek(length, os.SEEK_CUR)
        return True
    if wire_type == 5:
        if stream.tell() + 4 > limit:
            return False
        stream.seek(4, os.SEEK_CUR)
        return True
    return False


def _iter_fields(stream: io.BufferedReader, limit: int):
    while stream.tell() < limit:
        tag = _read_varint(stream, limit)
        if tag is None or tag == 0:
            return
        yield tag >> 3, tag & 0x07


def _read_kv_entry(data: bytes) -> tuple[str, str]:
    buf = io.BufferedReader(io.BytesIO(data))
    key = value = ""
    limit = len(data)
    for field_num, wire_type in _iter_fields(buf, limit):
        if wire_type == 2 and field_num in (1, 2):
            length = _read_varint(buf, limit)
            if length is None or buf.tell() + length > limit:
                break
            text = buf.read(length).decode("utf-8", errors="strict")
            if field_num == 1:
                key = text
            else:
                value = text
        elif not _skip_field(buf, wire_type, limit):
            break
    return key, value


def _scan_tensor_proto(stream: io.BufferedReader, limit: int, locations: set[str]) -> None:
    data_location = 0
    location: str | None = None
    for field_num, wire_type in _iter_fields(stream, limit):
        if field_num == 13 and wire_type == 2:  # TensorProto.external_data
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            key, value = _read_kv_entry(stream.read(length))
            if key == "location" and value:
                location = value
        elif field_num == 14 and wire_type == 0:  # TensorProto.data_location
            val = _read_varint(stream, limit)
            if val is None:
                return
            data_location = val
        elif not _skip_field(stream, wire_type, limit):
            return
    if data_location == _ONNX_DATA_LOCATION_EXTERNAL and location is not None:
        locations.add(location)


def _scan_sparse_tensor_proto(stream: io.BufferedReader, limit: int, locations: set[str]) -> None:
    for field_num, wire_type in _iter_fields(stream, limit):
        if field_num in (1, 2) and wire_type == 2:  # SparseTensorProto.{values,indices}
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_tensor_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif not _skip_field(stream, wire_type, limit):
            return


def _scan_attribute_proto(stream: io.BufferedReader, limit: int, locations: set[str]) -> None:
    for field_num, wire_type in _iter_fields(stream, limit):
        if field_num in (5, 10) and wire_type == 2:  # AttributeProto.{t,tensors}
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_tensor_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif field_num in (6, 11) and wire_type == 2:  # AttributeProto.{g,graphs}
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_graph_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif not _skip_field(stream, wire_type, limit):
            return


def _scan_node_proto(stream: io.BufferedReader, limit: int, locations: set[str]) -> None:
    for field_num, wire_type in _iter_fields(stream, limit):
        if field_num == 5 and wire_type == 2:  # NodeProto.attribute
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_attribute_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif not _skip_field(stream, wire_type, limit):
            return


def _scan_graph_proto(stream: io.BufferedReader, limit: int, locations: set[str]) -> None:
    for field_num, wire_type in _iter_fields(stream, limit):
        if field_num == 1 and wire_type == 2:  # GraphProto.node
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_node_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif field_num == 5 and wire_type == 2:  # GraphProto.initializer
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_tensor_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif field_num == 15 and wire_type == 2:  # GraphProto.sparse_initializer
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_sparse_tensor_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif not _skip_field(stream, wire_type, limit):
            return


def _external_weight_locations(source: Path) -> list[str]:
    """Read relative external-data paths recorded inside an ONNX ModelProto without loading raw tensors.

    Streams protobuf fields with `seek()` over inline `raw_data`, so multi-gigabyte models inspect in
    milliseconds without requiring the `onnx` package.
    """
    locations: set[str] = set()
    file_size = source.stat().st_size
    try:
        with source.open("rb") as stream:
            for field_num, wire_type in _iter_fields(stream, file_size):
                if field_num == 7 and wire_type == 2:  # ModelProto.graph
                    length = _read_varint(stream, file_size)
                    if length is None or stream.tell() + length > file_size:
                        break
                    sub_end = stream.tell() + length
                    _scan_graph_proto(stream, sub_end, locations)
                    stream.seek(sub_end)
                elif not _skip_field(stream, wire_type, file_size):
                    break
    except (OSError, UnicodeDecodeError):
        return []
    return sorted(locations)


def _source_files(source: Path) -> list[tuple[str, Path]]:
    """Return `(relative_key, resolved_path)` for the ONNX file and every referenced external data file."""
    base = source.parent.resolve()
    files: dict[str, Path] = {source.name: source}
    for loc in _external_weight_locations(source):
        candidate = (base / loc).resolve()
        if not candidate.is_relative_to(base):
            raise ValueError(f"ONNX external weight path {loc!r} escapes {base}")
        rel = candidate.relative_to(base).as_posix()
        files[rel] = candidate
    conventional = source.with_name(source.name + "_data")
    if conventional.is_file():
        files.setdefault(conventional.name, conventional)
    return sorted(files.items())


_FileStatEntry = dict[str, int | str]
_FileIdentity = tuple[tuple[str, int, int, int, int, int], ...]


def _snapshot_files(files: list[tuple[str, Path]]) -> tuple[list[_FileStatEntry], _FileIdentity]:
    """Capture `(sidecar_entries, strict_identity)` before or after hashing to detect mid-hash writes."""
    entries: list[_FileStatEntry] = []
    ident: list[tuple[str, int, int, int, int, int]] = []
    for rel, path in files:
        stat = path.stat()
        entries.append({"path": rel, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        ident.append((rel, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return entries, tuple(ident)


def _digest_files_with_legacy(
    files: list[tuple[str, Path]], source: Path | None = None, *, include_legacy: bool = False
) -> tuple[str, str | None]:
    """Compute the canonical digest and (optionally) the pre-`source_files` raw concat digest in one pass."""
    digest = hashlib.sha256()
    if len(files) == 1:
        update_hash_from_file(digest, files[0][1])
        return digest.hexdigest(), None

    want_legacy = (
        include_legacy
        and source is not None
        and len(files) == 2
        and [rel for rel, _ in files] == [source.name, source.name + "_data"]
    )
    legacy = hashlib.sha256() if want_legacy else None
    digest.update(b"onnx-multi-v1\0")
    for rel, file_path in files:
        header = rel.encode("utf-8")
        digest.update(len(header).to_bytes(4, "big"))
        digest.update(header)
        stat = file_path.stat()
        digest.update(stat.st_size.to_bytes(8, "big"))
        update_hash_from_file(digest, file_path, legacy=legacy)
    return digest.hexdigest(), (legacy.hexdigest() if legacy is not None else None)


def _digest_files(files: list[tuple[str, Path]]) -> str:
    return _digest_files_with_legacy(files)[0]


def _file_digest(path: Path) -> str:
    return _digest_files(_source_files(path))


def _refresh_sidecar_stats(
    sidecar: Path,
    recorded: dict,
    source_name: str,
    entries: list[_FileStatEntry],
    *,
    model_sha256: str | None = None,
) -> None:
    """Persist pre-captured stat metadata atomically after a verified digest match (best-effort)."""
    source_entry = next((entry for entry in entries if entry["path"] == source_name), None)
    if source_entry is None:
        return
    updated = dict(
        recorded,
        model_sha256=model_sha256 or recorded["model_sha256"],
        model_size=source_entry["size"],
        model_mtime_ns=source_entry["mtime_ns"],
        source_files=entries,
    )
    payload = json.dumps(updated, indent=2)
    with suppress(OSError), atomic_write_path(sidecar, suffix=".plan.json.tmp") as temporary:
        temporary.write_text(payload, encoding="utf-8")


def _sidecar(source: Path, key: dict, precision: str, tf32: bool, workspace_mb: int | None) -> dict:
    """Everything worth knowing about a built plan, including the source model's provenance.

    Written once per build, where a sha256 is negligible beside compiling an engine. `source_files`
    records `(path, size, mtime_ns)` for the `.onnx` graph and every referenced external weight
    file so a reader can detect re-exports and modified external weights without re-hashing.
    Stats are captured before hashing and confirmed unchanged afterward so a concurrent overwrite
    never pairs new stats with an old digest.
    """
    entries: list[_FileStatEntry] | None = None
    digest = ""
    for _ in range(2):
        files = _source_files(source)
        before_entries, before_ident = _snapshot_files(files)
        digest = _digest_files(files)
        _, after_ident = _snapshot_files(files)
        if before_ident == after_ident:
            entries = before_entries
            break
    source_entry = next((e for e in (entries or ()) if e["path"] == source.name), None)
    payload: dict = dict(
        key,
        model_sha256=digest,
        precision=precision,
        tf32=tf32,
        workspace_mb=workspace_mb,
    )
    if entries is not None and source_entry is not None:
        payload["model_size"] = source_entry["size"]
        payload["model_mtime_ns"] = source_entry["mtime_ns"]
        payload["source_files"] = entries
    return payload


def _recorded_stats_match(source: Path, recorded_files: object) -> bool:
    """Fast-path stat check over every file recorded at build time without re-parsing the ONNX."""
    if not isinstance(recorded_files, list) or not recorded_files:
        return False
    try:
        resolved_source = source.resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    base = resolved_source.parent
    saw_source = False
    for entry in recorded_files:
        if not isinstance(entry, dict):
            return False
        rel = entry.get("path")
        if not isinstance(rel, str):
            return False
        try:
            candidate = (base / rel).resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        if not candidate.is_relative_to(base):
            return False
        try:
            stat = candidate.stat()
        except OSError:
            return False
        if stat.st_size != entry.get("size") or stat.st_mtime_ns != entry.get("mtime_ns"):
            return False
        if candidate == resolved_source:
            saw_source = True
    if not saw_source:
        return False
    conventional = resolved_source.with_name(resolved_source.name + "_data")
    recorded_names = {entry["path"] for entry in recorded_files}
    return not (conventional.is_file() and conventional.name not in recorded_names)


def read_sidecar(plan_path: Path | None) -> dict[str, Any] | None:
    """Read and parse the ``.plan.json`` sidecar adjacent to ``plan_path``, or return ``None``."""
    if plan_path is None:
        return None
    sidecar = plan_path.with_suffix(".plan.json")
    try:
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return recorded if isinstance(recorded, dict) else None


def source_model_digest(source_path: Path | str, engine_path: Path | None = None) -> str:
    """Return a stable digest for ``source_path``, reusing a stat-verified ``.plan.json`` sidecar when available.

    Falls back to hashing the ONNX graph plus external weights for ``.onnx`` sources, file
    ``(name, size, mtime_ns)`` for hand-supplied ``.plan`` files, or a ``missing:<name>`` token.
    """
    resolved = Path(source_path).expanduser().resolve()
    recorded = read_sidecar(engine_path)
    is_onnx = resolved.suffix.lower() == ".onnx"
    if not resolved.is_file():
        return f"missing:{resolved.name}"
    if is_onnx:
        if recorded is not None:
            digest = recorded.get("model_sha256")
            if isinstance(digest, str) and digest and _recorded_stats_match(resolved, recorded.get("source_files")):
                return digest
        files = _source_files(resolved)
        return _digest_files(files) if all(p.is_file() for _, p in files) else f"missing:{resolved.name}"
    st = resolved.stat()
    if recorded is not None and engine_path is not None:
        try:
            same_engine = engine_path.expanduser().resolve() == resolved
        except (OSError, RuntimeError, ValueError):
            same_engine = False
        digest = recorded.get("model_sha256")
        if (
            same_engine
            and isinstance(digest, str)
            and digest
            and recorded.get("plan_size") == st.st_size
            and recorded.get("plan_mtime_ns") == st.st_mtime_ns
        ):
            return digest
    return f"stat:{resolved.name}:{st.st_size}:{st.st_mtime_ns}"


def _check_option_fields(destination: Path, recorded: dict[str, Any], expected: tuple[tuple[str, Any], ...]) -> None:
    for field, wanted in expected:
        if field in recorded and recorded[field] != wanted:
            raise RuntimeError(
                f"{destination.name} was built with {field}={recorded[field]!r} but "
                f"{wanted!r} was requested. Delete the plan and rebuild, or pass force=True."
            )


def _check_reusable(
    destination: Path,
    source: Path,
    precision: str,
    tf32: bool,
    workspace_mb: int | None,
    *,
    allow_refresh: bool = True,
) -> bool:
    """Decide whether the cached plan at `destination` may be served for this request.

    The sidecar is the plan's proof of completion: `build_cached_engine` publishes it only after
    the plan it describes is in place. A generated plan without a readable sidecar is therefore
    an interrupted build (or one copied without its sidecar), not a trustworthy cache hit, and
    returns False so the caller rebuilds it. Hand-supplied plans belong at the named
    `{name}.plan` path or an explicit model path, which never reach this function.

    `precision`, `tf32` and `workspace_mb` are part of the cache key, so a mismatch here means
    the plan or its sidecar was placed by hand under a generated name. Fail rather than serve
    an fp16 plan to a caller that asked for fp32.

    A re-exported ONNX or modified external weight file is caught by comparing `(path, size,
    mtime_ns)` across the graph and all referenced external weights; the digest is only computed
    when those disagree (or when upgrading an older sidecar that lacks `source_files`). A digest
    mismatch logs a warning and returns False so the stale plan is rebuilt automatically.
    """
    log = logging.getLogger(__name__)
    sidecar = destination.with_suffix(".plan.json")
    recorded = read_sidecar(destination)
    if recorded is None or "model_sha256" not in recorded:
        log.warning("%s has no valid sidecar (interrupted build?); rebuilding it", destination.name)
        return False

    _check_option_fields(
        destination, recorded, (("precision", precision), ("tf32", tf32), ("workspace_mb", workspace_mb))
    )

    if not _recorded_stats_match(source, recorded.get("source_files")):
        files = _source_files(source)
        before_entries, before_ident = _snapshot_files(files)
        is_legacy = "source_files" not in recorded
        new_digest, legacy_digest = _digest_files_with_legacy(files, source, include_legacy=is_legacy)
        matched_new = recorded["model_sha256"] == new_digest
        matched_legacy = (
            not matched_new
            and legacy_digest is not None
            and recorded["model_sha256"] == legacy_digest
        )
        if not (matched_new or matched_legacy):
            log.warning(
                "%s is stale (%s or its external weights changed); rebuilding it",
                destination.name,
                source.name,
            )
            return False
        if allow_refresh:
            try:
                _, after_ident = _snapshot_files(files)
            except OSError:
                after_ident = None
            if after_ident == before_ident:
                _refresh_sidecar_stats(
                    sidecar, recorded, source.name, before_entries, model_sha256=new_digest
                )
                log.debug("%s touched or legacy sidecar verified; refreshed stats for %s", source.name, destination.name)
            else:
                log.debug("%s changed during digest verification; skipping sidecar refresh for %s", source.name, destination.name)
    return True


def _cache_plan_path(stem: str, key: dict[str, Any], models_dir: Path | str | None) -> Path:
    fingerprint = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:FINGERPRINT_LENGTH]
    directory = ModelPaths.configured(models_dir).engine_cache
    return directory / f"{stem}__{fingerprint}.plan"


def _destination(source: Path, key: dict, models_dir: Path | str | None) -> Path:
    return _cache_plan_path(source.stem, key, models_dir)


def engine_path_for_model(
    onnx_path: Path | str, *, profiles: Profiles | None = None, precision: str = DEFAULT_PRECISION,
    tf32: bool = True, workspace_mb: int | None = None, device_id: int = DEFAULT_DEVICE_ID, models_dir: Path | str | None = None,
) -> Path:
    """Where the plan for this model belongs. Reads nothing; safe before the ONNX exists."""
    source = Path(onnx_path).expanduser().resolve()
    return _destination(source, _key_spec(profiles or {}, precision, device_id, tf32, workspace_mb), models_dir)


def _build_serialized_network(
    label: str,
    populate_fn: Callable[[Any, Any, Any], None],
    *,
    profiles: Profiles,
    precision: str,
    tf32: bool,
    workspace_mb: int | None,
    optimization_level: int | None = None,
) -> Any:
    import tensorrt as trt

    if workspace_mb is not None and workspace_mb <= 0:
        raise ValueError("workspace_mb must be positive")
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    populate_fn(network, trt, logger)

    config = builder.create_builder_config()
    if precision != TrtPrecision.FP32:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            config.set_flag(trt.BuilderFlag.FP16 if precision == TrtPrecision.FP16 else trt.BuilderFlag.BF16)
    if not tf32:
        config.clear_flag(trt.BuilderFlag.TF32)
    if workspace_mb is not None:
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * BYTES_PER_MIB)
    if optimization_level is not None:
        config.builder_optimization_level = int(optimization_level)

    profile = builder.create_optimization_profile()
    has_dynamic = False
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        shapes = profiles.get(tensor.name)
        if any(dim < 0 for dim in tensor.shape):
            if shapes is None:
                raise ValueError(f"A concrete profile is required for {tensor.name} in {label}")
            profile.set_shape(tensor.name, *shapes)
            has_dynamic = True
        elif shapes is not None and any(tuple(shape) != tuple(tensor.shape) for shape in shapes):
            raise ValueError(f"Profile for {tensor.name} disagrees with fixed ONNX shape {tensor.shape}")
    if has_dynamic and config.add_optimization_profile(profile) < 0:
        raise ValueError(f"TensorRT rejected optimization profile for {label}")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build {label}")
    return serialized


def _publish_plan(destination: Path, serialized: Any, metadata: dict[str, Any]) -> None:
    """Publish ``destination`` and its ``.plan.json`` sidecar atomically.

    The sidecar is the plan's proof of completion, so it goes last: drop the old one, swap the
    plan in atomically, then publish the new sidecar atomically.
    """
    sidecar = destination.with_suffix(".plan.json")
    with (
        atomic_write_path(destination, suffix=".plan.tmp", replace=False) as tmp_plan,
        atomic_write_path(sidecar, suffix=".plan.json.tmp", replace=False) as tmp_sidecar,
    ):
        with tmp_plan.open("wb") as handle:
            handle.write(serialized)
        plan_stat = tmp_plan.stat()
        payload = json.dumps(
            dict(metadata, plan_size=plan_stat.st_size, plan_mtime_ns=plan_stat.st_mtime_ns),
            indent=2,
        )
        tmp_sidecar.write_text(payload, encoding="utf-8")
        sidecar.unlink(missing_ok=True)
        os.replace(tmp_plan, destination)
        os.replace(tmp_sidecar, sidecar)


def _build_or_reuse_cached(
    destination: Path,
    *,
    can_reuse: Callable[[bool], bool],
    build_fn: Callable[[], Any],
    make_sidecar: Callable[[], dict[str, Any]],
    allow_memory_fallback: bool = False,
) -> Path | bytes:
    log = logging.getLogger(__name__)
    lock_path = destination.with_suffix(".lock")
    with ExitStack() as stack:
        try:
            stack.enter_context(advisory_lock(lock_path))
        except OSError as exc:
            is_readonly = isinstance(exc, PermissionError) or exc.errno in READ_ONLY_ERRNOS
            if is_readonly and can_reuse(False):
                return destination
            if allow_memory_fallback:
                log_fn = log.debug if is_readonly else log.warning
                log_fn("TensorRT cache lock %s unavailable (%s); building in-memory", lock_path, exc)
                return bytes(build_fn())
            raise
        if can_reuse(True):
            return destination
        serialized = build_fn()
        try:
            _publish_plan(destination, serialized, make_sidecar())
        except OSError as exc:
            if allow_memory_fallback:
                is_readonly = isinstance(exc, PermissionError) or exc.errno in READ_ONLY_ERRNOS
                log_fn = log.debug if is_readonly else log.warning
                log_fn("Could not persist TensorRT plan to %s (%s); using in-memory engine", destination, exc)
                return bytes(serialized)
            raise
        return destination


def _parse_onnx_into_network(source: Path, network: Any, trt: Any, logger: Any) -> None:
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        hint = ""
        if _VC_PLUGIN_NAME in errors:
            hint = (
                f"\n\nHint: {source.name} uses an op (such as `ai.onnx::RoiAlign` in "
                "`sam3_box_decoder.onnx`) whose TensorRT parser plugin lives in "
                f"`libnvinfer_vc_plugin.so.10`, which `tensorrt-cu13-libs` does not bundle. "
                f"It ships in the declared `tensorrt-lean-cu13-libs=={trt.__version__}` "
                "dependency; re-run `uv sync --inexact` so the venv matches uv.lock "
                "(see README.md §2.5)."
            )
        raise RuntimeError(f"Cannot parse {source}:\n{errors}{hint}")


def build_cached_engine(
    onnx_path: Path | str, *, input_shapes: dict[str, Shape] | None = None,
    profiles: Profiles | None = None, precision: str = DEFAULT_PRECISION, tf32: bool = True,
    workspace_mb: int | None = None, device_id: int = DEFAULT_DEVICE_ID, models_dir: Path | str | None = None, force: bool = False,
) -> Path:
    """Build a fingerprinted plan, or reuse it. Explicit input_shapes build static profiles."""
    if profiles is not None and input_shapes is not None:
        raise ValueError("Specify profiles or input_shapes, not both")
    resolved_profiles = profiles or {name: (shape, shape, shape) for name, shape in (input_shapes or {}).items()}
    source = Path(onnx_path).expanduser().resolve()
    key = _key_spec(resolved_profiles, precision, device_id, tf32, workspace_mb)
    destination = _destination(source, key, models_dir)

    def _build() -> Any:
        logging.getLogger(__name__).info("Building TensorRT engine %s from %s", destination, source)
        return _build_serialized_network(
            str(source), lambda net, trt, log: _parse_onnx_into_network(source, net, trt, log),
            profiles=resolved_profiles, precision=precision, tf32=tf32, workspace_mb=workspace_mb,
        )

    result = _build_or_reuse_cached(
        destination,
        can_reuse=lambda allow_refresh: bool(
            not force
            and non_empty_file(destination)
            and _check_reusable(destination, source, precision, tf32, workspace_mb, allow_refresh=allow_refresh)
        ),
        build_fn=_build,
        make_sidecar=lambda: _sidecar(source, key, precision, tf32, workspace_mb),
    )
    assert isinstance(result, Path)
    return result


def build_cached_network(
    name: str, populate_fn: Callable[[Any, Any], None], *, profiles: Profiles,
    precision: str = DEFAULT_PRECISION, tf32: bool = True, workspace_mb: int | None = None,
    optimization_level: int | None = None, schema: str = "v1", device_id: int = DEFAULT_DEVICE_ID,
    models_dir: Path | str | None = None, force: bool = False,
) -> Path | bytes:
    """Build or reuse a fingerprinted plan for a programmatic network (returns ``bytes`` when uncached/unwritable)."""
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"Invalid TensorRT cached network name: {name!r}")
    key = _key_spec(
        profiles, precision, device_id, tf32, workspace_mb, optimization_level=optimization_level, schema=schema
    )

    def _build() -> Any:
        return _build_serialized_network(
            name,
            lambda net, trt, _log: populate_fn(net, trt),
            profiles=profiles,
            precision=precision,
            tf32=tf32,
            workspace_mb=workspace_mb,
            optimization_level=optimization_level,
        )

    if models_dir is None:
        return bytes(_build())
    destination = _cache_plan_path(name, key, models_dir)

    def _can_reuse(_allow_refresh: bool) -> bool:
        if force or not non_empty_file(destination):
            return False
        recorded = read_sidecar(destination)
        if recorded is None or "schema" not in recorded:
            logging.getLogger(__name__).warning("%s has no valid sidecar (interrupted build?); rebuilding it", destination.name)
            return False
        fields = ("precision", "tf32", "workspace_mb", "optimization_level", "schema")
        _check_option_fields(destination, recorded, tuple((f, key.get(f)) for f in fields))
        return True

    return _build_or_reuse_cached(
        destination, can_reuse=_can_reuse, build_fn=_build, make_sidecar=lambda: dict(key), allow_memory_fallback=True
    )
