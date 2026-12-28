"""Face-major copy of a per-step field, for fast time series of one facet.

The engine writes one file per output step, so the series of one facet
touches every file. A series cache holds the same float32 values transposed,
one row per facet, so a series is one contiguous read. A cache is written
only on request, into a folder the caller names or into the run folder when
it is writable. It is used only while it matches its sources: every frame
file must have the size and modification time recorded when the cache was
built, and the cache file its recorded size and modification time. Spot
values of the first and last frame are compared as well. These checks are
not a hash of the contents: a frame rewritten in place with its old size and
modification time restored would not be detected. A cache that fails any
check is reported and not used.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "CACHE_DIR_NAME",
    "CacheState",
    "SeriesCacheError",
    "build",
    "cache_paths",
    "check",
]

#: Folder name of a cache written inside the run folder.
CACHE_DIR_NAME = ".ptm_series_cache"

#: Format tag of the sidecar, changed when the layout changes.
FORMAT = "ptm-series-cache-1"

# Bytes of the count header and of one value in a frame file
_HEADER_BYTES = 4
_VALUE_BYTES = 4

# Facets transposed per block while building, about 256 MiB of float32 for
# 500 steps
_BLOCK_VALUES = 64 * 1024 * 1024


class SeriesCacheError(OSError):
    """A series cache cannot be written where it was asked for."""


@dataclass(frozen=True)
class CacheState:
    """Whether a series cache can stand in for the frame files.

    Attributes
    ----------
    valid : bool
        True if the cache matches its sources.
    reason : str
        Why it is not valid, or what was checked.
    data_path : pathlib.Path
        The cache file.
    steps : tuple of int
        Steps of the run held, in column order.
    """

    valid: bool
    reason: str
    data_path: Path
    steps: Tuple[int, ...] = ()


def cache_paths(cache_dir: Path, run_path: Path, field: str) -> Tuple[Path, Path]:
    """Data and sidecar paths of a field's cache in a folder.

    The file names carry a digest of the run path, so one cache folder can
    serve several runs.
    """
    tag = hashlib.sha256(str(run_path).encode()).hexdigest()[:12]
    stem = f"{field}.{tag}"
    return cache_dir / f"{stem}.f32", cache_dir / f"{stem}.json"


def _source_entry(path: Path) -> List:
    """Size and modification time [ns] of a frame file."""
    st = path.stat()
    return [str(path), st.st_size, st.st_mtime_ns]


def _spot_values(frames: Dict[int, Path], steps: Sequence[int], n_faces: int
                 ) -> List[List[float]]:
    """Values of the first and last facet at the first and last step.

    Stored as the bit patterns, so NaN compares equal to itself.
    """
    out = []
    for step in (steps[0], steps[-1]):
        with io.open(frames[step], "rb") as handle:
            for face in (0, n_faces - 1):
                handle.seek(_HEADER_BYTES + _VALUE_BYTES * face)
                out.append([step, face, int(np.frombuffer(handle.read(4), "<u4")[0])])
    return out


def _read_values(path: Path, start: int, stop: int) -> np.ndarray:
    """Values ``start`` to ``stop - 1`` of a frame file, read and the file closed."""
    want = (stop - start) * _VALUE_BYTES
    with io.open(path, "rb", buffering=0) as handle:
        handle.seek(_HEADER_BYTES + _VALUE_BYTES * start)
        data = handle.read(want)
    if len(data) != want:
        raise SeriesCacheError(f"{path}: {len(data)} of {want} bytes read at facet {start}; "
                               f"the frame file is shorter than its run's facet count")
    return np.frombuffer(data, dtype="<f4")


def build(run_path: Path, field: str, n_faces: int, frames: Dict[int, Path],
          steps: Sequence[int], cache_dir: Path) -> Path:
    """Write the face-major cache of one field.

    Parameters
    ----------
    run_path : pathlib.Path
        The run folder.
    field : str
        Field name.
    n_faces : int
        Facets per frame.
    frames : dict of int to pathlib.Path
        Frame file of each step.
    steps : sequence of int
        Steps to hold, increasing. Each must have a frame.
    cache_dir : pathlib.Path
        Folder to write into, created if absent.

    Returns
    -------
    pathlib.Path
        The cache file, float32, shape (n_faces, len(steps)), no header.

    Raises
    ------
    SeriesCacheError
        If the folder cannot be created or written.
    """
    steps = [int(s) for s in steps]
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SeriesCacheError(f"cannot create {cache_dir}: {exc}") from None
    if not os.access(cache_dir, os.W_OK):
        raise SeriesCacheError(f"{cache_dir} is not writable")
    data_path, meta_path = cache_paths(cache_dir, run_path, field)
    # The old sidecar goes first, so that no record describes a file in the
    # middle of being replaced
    if meta_path.exists():
        meta_path.unlink()
    sources = [_source_entry(frames[s]) for s in steps]

    # Written to a temporary name and renamed when complete, so that an
    # interrupted build leaves no file that looks finished
    fd, tmp_name = tempfile.mkstemp(dir=cache_dir, prefix=data_path.name, suffix=".part")
    os.close(fd)
    try:
        table = np.memmap(tmp_name, dtype="<f4", mode="w+", shape=(n_faces, len(steps)))
        block = max(1, _BLOCK_VALUES // max(1, len(steps)))
        for start in range(0, n_faces, block):
            stop = min(n_faces, start + block)
            chunk = np.empty((stop - start, len(steps)), dtype="<f4")
            for col, step in enumerate(steps):
                # One frame file open at a time: a memory map per frame holds a file
                # descriptor, and a run of more steps than the open-file limit (256 by
                # default on macOS) could not be cached
                chunk[:, col] = _read_values(frames[step], start, stop)
            table[start:stop] = chunk
        table.flush()
        del table
        os.replace(tmp_name, data_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    meta = {"format": FORMAT, "run": str(run_path), "field": field, "n_faces": n_faces,
            "steps": steps, "sources": sources,
            "data_bytes": n_faces * len(steps) * _VALUE_BYTES,
            "data_mtime_ns": data_path.stat().st_mtime_ns,
            "spot_bits": _spot_values(frames, steps, n_faces)}
    meta_path.write_text(json.dumps(meta))
    return data_path


def check(run_path: Path, field: str, n_faces: int, frames: Dict[int, Path],
          cache_dir: Path) -> Optional[CacheState]:
    """State of a field's cache in a folder, or None if there is none.

    Parameters
    ----------
    run_path, field, n_faces, frames
        As for :func:`build`, ``frames`` as the run holds them now.
    cache_dir : pathlib.Path
        Folder to look in.

    Returns
    -------
    CacheState or None
        None when the folder holds no cache of this field of this run.
    """
    data_path, meta_path = cache_paths(cache_dir, run_path, field)
    if not meta_path.is_file():
        return None

    def bad(reason: str) -> CacheState:
        return CacheState(False, f"{meta_path.name}: {reason}", data_path)

    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError) as exc:
        return bad(f"sidecar unreadable ({exc})")
    if meta.get("format") != FORMAT:
        return bad(f"format {meta.get('format')!r}, expected {FORMAT!r}")
    if meta.get("run") != str(run_path) or meta.get("field") != field:
        return bad("sidecar names another run or field")
    if meta.get("n_faces") != n_faces:
        return bad(f"{meta.get('n_faces')} facets, the run has {n_faces}")
    steps = [int(s) for s in meta.get("steps", [])]
    if not steps:
        return bad("no steps")
    if not data_path.is_file() or data_path.stat().st_size != meta.get("data_bytes"):
        return bad("cache file absent or not the recorded size")
    if data_path.stat().st_mtime_ns != meta.get("data_mtime_ns"):
        return bad("cache file changed since it was built")
    if sorted(frames) != steps:
        return bad(f"the run now has frames at {len(frames)} steps, the cache holds "
                   f"{len(steps)}")
    for step, (name, size, mtime) in zip(steps, meta.get("sources", [])):
        try:
            now = _source_entry(frames[step])
        except OSError as exc:
            return bad(f"frame of step {step} unreadable ({exc})")
        if now != [name, size, mtime]:
            return bad(f"frame of step {step} changed since the cache was built "
                       f"({frames[step].name})")
    if len(meta.get("sources", [])) != len(steps):
        return bad("sidecar source list does not match its steps")
    table = np.memmap(data_path, dtype="<f4", mode="r", shape=(n_faces, len(steps)))
    column = {s: i for i, s in enumerate(steps)}
    for step, face, bits in meta.get("spot_bits", []):
        if int(table[face, column[step]:column[step] + 1].view("<u4")[0]) != bits:
            return bad(f"cached value of facet {face} at step {step} differs from the record")
    if _spot_values(frames, steps, n_faces) != meta.get("spot_bits"):
        return bad("frame values at the spot checks differ from the record")
    return CacheState(True, f"{len(steps)} frame files match in size and modification "
                            f"time, spot values agree", data_path, tuple(steps))
