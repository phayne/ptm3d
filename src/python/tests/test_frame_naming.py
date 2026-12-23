#!/usr/bin/env python3
"""Tests of per-step frame file names with four-digit and six-digit indices.

Older engines zero-padded the frame index to at least four digits, which does
not sort as text beyond 10,000 frames. Current engines pad to
max(6, digits(n_frames - 1)). These tests check that ``ptm.readers`` and
``ptm.results.Results`` order and find frames by their parsed index under
either width, and that a directory holding one index under two widths raises
ValueError. No engine or SPICE is needed. Run directly. The exit code is 1 if
any test fails::

    python3 src/python/tests/test_frame_naming.py
"""

from __future__ import annotations

import shutil
import struct
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402

from ptm import readers                                          # noqa: E402


def _write_bin(path, values):
    """Write ``values`` as a uint32 count followed by little-endian float32."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype="<f4")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<I", values.size))
        handle.write(values.tobytes())


def _legacy_name(k):
    """File name of frame ``k`` with the older four-digit minimum width."""
    return f"temperature_{k:04d}.bin"


def _new_name(k, n):
    """File name of frame ``k`` in a run of ``n`` frames, current width."""
    return f"temperature_{k:0{readers.frame_index_width(n)}d}.bin"


# Indices on both sides of 10,000. Each frame holds its own index as its value,
# so a misordering shows in the data as well as in the names.
INDICES = [0, 1, 999, 1000, 1001, 9998, 9999, 10000, 10001, 10002]


def test_sorted_frame_files_legacy_rollover():
    """Four-digit names across 10,000 come back in numeric index order.

    A control asserts that a text sort puts 10000 before 1001, and the summary
    file ``temperature_z0p05m_max.bin`` is excluded from the result.
    """
    with tempfile.TemporaryDirectory() as d:
        tdir = Path(d) / "temperature"
        for k in INDICES:
            _write_bin(tdir / _legacy_name(k), [float(k)])
        # A summary file with the same prefix is not a frame.
        _write_bin(tdir / "temperature_z0p05m_max.bin", [-1.0])
        names = [p.name for p in sorted(tdir.glob("temperature_*.bin"))]
        assert names.index("temperature_10000.bin") < names.index("temperature_1001.bin"), \
            "control: the legacy names DO sort wrongly alphabetically"
        got = [readers.frame_index(p) for p in readers.sorted_frame_files(tdir)]
        assert got == INDICES, got


def test_sorted_frame_files_new_naming():
    """Six-digit names come back in index order, which is also their text order."""
    n = 10003
    with tempfile.TemporaryDirectory() as d:
        tdir = Path(d) / "temperature"
        for k in INDICES:
            _write_bin(tdir / _new_name(k, n), [float(k)])
        files = readers.sorted_frame_files(tdir)
        assert [readers.frame_index(p) for p in files] == INDICES
        assert sorted(p.name for p in files) == [p.name for p in files]
        assert files[0].name == "temperature_000000.bin"


def test_frame_path_both_generations():
    """``frame_path`` finds frames under four, six and seven digits.

    For a missing frame it returns the name the engine would write for
    2,000,000 frames (seven digits), and that file does not exist.
    """
    with tempfile.TemporaryDirectory() as d:
        tdir = Path(d) / "temperature"
        _write_bin(tdir / "temperature_0012.bin", [12.0])        # four digits
        _write_bin(tdir / "temperature_10000.bin", [10000.0])    # four-digit width, five digits
        _write_bin(tdir / "temperature_000013.bin", [13.0])      # six digits
        _write_bin(tdir / "temperature_1234567.bin", [1.0])      # seven digits
        assert readers.frame_path(tdir, "temperature", 12).name == "temperature_0012.bin"
        assert readers.frame_path(tdir, "temperature", 10000).name == "temperature_10000.bin"
        assert readers.frame_path(tdir, "temperature", 13).name == "temperature_000013.bin"
        assert readers.frame_path(tdir, "temperature", 1234567).name == "temperature_1234567.bin"
        missing = readers.frame_path(tdir, "temperature", 14, n_frames=2_000_000)
        assert missing.name == "temperature_0000014.bin" and not missing.exists()


def test_results_api_reads_both_generations():
    """``Results`` reads a four-digit and a six-digit copy of one run alike.

    Both give steps 0-5, and their temperature frames are equal element by
    element.
    """
    from test_results_api import make_run                        # 4-digit writer
    from ptm.results import Results
    tmp = Path(tempfile.mkdtemp(prefix="ptm_frames_"))
    try:
        old = make_run(tmp / "old", n_steps=6)
        new = make_run(tmp / "new", n_steps=6)
        # Rename the second run's frames to six digits.
        for sub in ("temperature", "direct_solar"):
            for p in list((new / sub).glob(f"{sub}_*.bin")):
                k = readers.frame_index(p)
                p.rename(p.with_name(f"{sub}_{k:06d}.bin"))
        r_old, r_new = Results(old), Results(new)
        assert r_old.steps() == r_new.steps() == list(range(6))
        for k in range(6):
            assert np.array_equal(r_old.field("temperature", k),
                                  r_new.field("temperature", k)), k
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_mixed_width_duplicate_is_refused():
    """Frame 7 under both four and six digits raises ValueError naming "more than one"."""
    with tempfile.TemporaryDirectory() as d:
        tdir = Path(d) / "temperature"
        _write_bin(tdir / "temperature_0007.bin", [7.0])
        _write_bin(tdir / "temperature_000007.bin", [7.5])
        try:
            readers.sorted_frame_files(tdir)
        except ValueError as exc:
            assert "more than one" in str(exc)
        else:
            raise AssertionError("two files for frame 7 were accepted silently")


TESTS = [test_sorted_frame_files_legacy_rollover, test_sorted_frame_files_new_naming,
         test_frame_path_both_generations, test_results_api_reads_both_generations,
         test_mixed_width_duplicate_is_refused]


if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"  ok    {t.__name__}")
        except Exception as exc:                                  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {t.__name__}: {exc!r}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
