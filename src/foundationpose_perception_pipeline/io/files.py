#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reading the small JSON files a dataset ships.

Lives in `io/` rather than `geometry.py`, where these sat by accident of history -- neither has
anything to do with geometry. Kept as its own module rather than folded into `bop.py` because
`dataset.py` needs both and `bop.py` imports `dataset`, so putting them there would make the
two circular. Nothing here imports from the rest of the package, which is what keeps that true.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from functools import cache
from pathlib import Path
from typing import Any

CHUNK_SIZE_BYTES: int = 1 << 20
READ_ONLY_ERRNOS: frozenset[int] = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})
_ORIG_PATH_OPEN = Path.open


def non_empty_file(path: Path) -> bool:
    """Return ``True`` iff ``path`` is an existing regular file with size > 0."""
    try:
        st = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size > 0


def update_hash_from_file(hasher: Any, path: Path, *, legacy: Any | None = None) -> None:
    """Stream ``path`` into ``hasher`` (and an optional second ``legacy`` hasher)."""
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE_BYTES):
            hasher.update(chunk)
            if legacy is not None:
                legacy.update(chunk)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    update_hash_from_file(digest, path)
    return digest.hexdigest()


@contextmanager
def atomic_write_path(
    dest: Path,
    *,
    prefix: str | None = None,
    suffix: str | None = None,
    mode: int | None = None,
    replace: bool = True,
) -> Iterator[Path]:
    """Yield a sibling temp path; optionally fchmod and atomically replace ``dest`` on success, unlink on error.

    When ``mode`` is ``None`` (default), the file retains ``tempfile.mkstemp``'s ``0o600`` mode.
    """
    if not dest.parent.is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=prefix if prefix is not None else f".tmp_{dest.stem}_",
        suffix=suffix if suffix is not None else f"{dest.suffix}.tmp",
        dir=dest.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
        if tmp_path.exists():
            if mode is not None:
                ch_fd = os.open(tmp_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
                try:
                    os.fchmod(ch_fd, mode)
                finally:
                    os.close(ch_fd)
            if replace:
                os.replace(tmp_path, dest)
    finally:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)


@contextmanager
def advisory_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive ``fcntl.flock`` on ``lock_path``, creating parent directories if needed."""
    import fcntl

    if not lock_path.parent.is_dir():
        lock_path.parent.mkdir(parents=True, exist_ok=True)

    def _opener(path: str, flags: int) -> int:
        return os.open(path, flags | os.O_NOFOLLOW | os.O_CLOEXEC, 0o666)

    # `Path.open` does not accept `opener`, so use `open` for atomic `O_NOFOLLOW | O_CLOEXEC`
    # while keeping `lock_path.open` active when a caller patches `Path.open`.
    is_unpatched = getattr(lock_path.open, "__func__", None) is _ORIG_PATH_OPEN
    if not is_unpatched and lock_path.is_symlink():
        raise OSError(errno.ELOOP, "Refusing to follow symlink lock file", str(lock_path))
    with (open(lock_path, "a", opener=_opener) if is_unpatched else lock_path.open("a")) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@cache
def load_dataset_map(dataset_dir: Path) -> tuple[dict[str, int], dict[int, str]]:
    """Load and cache the dataset object-name mappings.

    Lives here rather than in `dataset.py` so `detection.py` can call it without importing
    `dataset`, which imports `detection` -- the deferred import that used to paper over that
    cycle is gone.
    """
    name_to_id = {name: int(obj_id) for name, obj_id in load_json(dataset_dir / "dataset_map.json").items()}
    id_to_name = {obj_id: name for name, obj_id in name_to_id.items()}
    return name_to_id, id_to_name


# `read_json` is the historical name used by the depth-rasterizer call sites.
read_json = load_json
