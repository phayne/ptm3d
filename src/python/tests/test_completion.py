#!/usr/bin/env python3
"""The engine's completion marker, partial files, and checks for older runs.

No engine, no SPICE, no GPU. Each test writes a run folder as the engine
does (helpers of test_runs.py), adds or omits ``run_complete.txt`` and
``*.partial`` files, and opens it with :func:`ptm.runs.open`.

What is checked:

1. a run whose marker records status complete and exit code 0 is complete,
   opens with no warning, and its checks for older runs are not run;
2. a run without a marker opens with one warning in neutral words ("no
   completion record"), never "failed", and is never presented as complete;
3. a marker recording a nonzero exit code, another status, a malformed
   marker, or one naming another engine than provenance.txt is refused,
   unless allow_incomplete is passed, and the record says NOT complete;
4. any ``*.partial`` file marks an interrupted write, marker or not;
5. a chunked run is complete only when every chunk has a complete marker;
6. for runs without a marker, the checks find 0 K statistics, uniform
   fields, facets at 200 K throughout, and facets at 50 K in every sampled
   frame, warn once per run whatever is read, and leave a physical floor
   (a facet steady at 24.04 K) and a field varying across facets alone.

Run directly (no pytest needed)::

    python3 src/python/tests/test_completion.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))
sys.path.insert(0, str(HERE))

import numpy as np                                              # noqa: E402

from ptm import completion                                      # noqa: E402
from ptm import runs                                            # noqa: E402
from test_runs import (SHA, expect_raises, make_chunked,        # noqa: E402
                       make_single, write_frame, write_provenance)

try:
    import pytest

    @pytest.fixture
    def tmp(tmp_path):
        """A fresh folder per test, so the tests also run under pytest."""
        return tmp_path
except ImportError:
    pass

N_FACES = 80


def write_marker(folder, status="complete", exit_code="0", engine=SHA, text=None):
    """run_complete.txt as the engine writes it, or ``text`` verbatim."""
    if text is None:
        text = f"status={status}\nexit_code={exit_code}\nengine={engine}\n"
    (Path(folder) / completion.MARKER_NAME).write_text(text)


def open_quiet(path, **kwargs):
    """Open a run and return it with the CompletionWarnings issued."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = runs.open(path, **kwargs)
    return run, [w for w in caught if issubclass(w.category, completion.CompletionWarning)]


def legacy_warnings(call):
    """CompletionWarnings issued by ``call``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [w for w in caught if issubclass(w.category, completion.CompletionWarning)]


def physical_temperature(step, n=N_FACES):
    """A temperature field that varies across facets, all in 40-390 K."""
    return (40.0 + 350.0 * ((np.arange(n) * 37 + step * 11) % 97) / 97.0).astype(np.float32)


def write_temperatures(root, n_steps, fill=None, stats=None):
    """Temperature frames and min/max/avg statistics of a run.

    ``fill(step, values)`` edits each frame in place. ``stats`` maps
    ``'min'``/``'max'``/``'avg'`` to arrays; by default they are computed
    from the frames."""
    frames = []
    for step in range(n_steps):
        values = physical_temperature(step)
        if fill is not None:
            fill(step, values)
        write_frame(Path(root) / "temperature" / f"temperature_{step:06d}.bin", values)
        frames.append(values)
    table = np.vstack(frames)
    computed = {"min": table.min(axis=0), "max": table.max(axis=0),
                "avg": table.mean(axis=0, dtype=np.float64).astype(np.float32)}
    computed.update(stats or {})
    for moment, values in computed.items():
        write_frame(Path(root) / "statistics" / f"temperature_{moment}.bin", values)
    return table


def legacy_run(tmp, n_steps=6, fill=None, stats=None, name="run"):
    """A run without a marker, with controlled temperatures."""
    root, *_ = make_single(tmp / name, n_steps=n_steps, fields=("direct_solar",))
    write_temperatures(root, n_steps, fill, stats)
    return root


def chunked_legacy_run(tmp, chunk_steps=(3,) * 10, edit=None, name="chunked",
                       run_stats=False):
    """A chunked run without markers, with temperature frames and statistics
    per chunk. ``edit(k, step, values)`` edits chunk k's frame at local step;
    ``edit(k, moment, values)`` with moment 'min'/'max'/'avg' edits its
    statistics."""
    root, *_ = make_chunked(tmp / name, chunk_steps=chunk_steps, fields=("direct_solar",))
    table_all = []
    for k, n in enumerate(chunk_steps):
        folder = root / f"chunk_{k:03d}"
        table = []
        for step in range(n):
            values = physical_temperature(step + 7 * k)
            if edit is not None:
                edit(k, step, values)
            write_frame(folder / "temperature" / f"temperature_{step:06d}.bin", values)
            table.append(values)
        table = np.vstack(table)
        table_all.append(table)
        stats = {"min": table.min(axis=0), "max": table.max(axis=0),
                 "avg": table.mean(axis=0, dtype=np.float64).astype(np.float32)}
        for moment, values in stats.items():
            if edit is not None:
                edit(k, moment, values)
            write_frame(folder / "statistics" / f"temperature_{moment}.bin", values)
    if run_stats:
        table = np.vstack(table_all)
        for moment, values in (("min", table.min(axis=0)), ("max", table.max(axis=0)),
                               ("avg", table.mean(axis=0).astype(np.float32))):
            write_frame(root / "statistics" / f"temperature_{moment}.bin", values)
    return root


def rules(found):
    """Rules of a LegacyChecks, as a sorted list."""
    return sorted(f.rule for f in found.findings)


# --- the marker ------------------------------------------------------------------

def test_complete_marker_is_complete_and_quiet(tmp):
    root = legacy_run(tmp)
    write_provenance(root)
    write_marker(root)
    run, caught = open_quiet(root)
    assert run.completion.complete and run.completion.state == "complete"
    assert caught == [], [str(w.message) for w in caught]
    marker = run.completion.markers[0]
    assert (marker.status, marker.exit_code, marker.engine) == ("complete", 0, SHA)
    assert SHA in run.completion.text and "complete" in run.completion.text
    checks = run.legacy_checks()
    assert not checks.ran and checks.findings == () and "completion record" in checks.text
    record = run.record()
    assert record.completion is run.completion
    assert any(line.startswith("completion: complete") for line in record.checked)
    assert "completion.txt" not in " ".join(record.other_files)
    assert completion.MARKER_NAME not in record.other_files
    assert f"completion: {run.completion.text}" in record.summary()


def test_complete_marker_skips_the_checks_even_on_fill_values(tmp):
    # A run with its record is trusted by the record, not by heuristics
    root = legacy_run(tmp, fill=lambda s, v: v.__setitem__(slice(None), 50.0))
    write_marker(root)
    run, _ = open_quiet(root)
    assert legacy_warnings(lambda: run.frame("temperature", 0)) == []
    assert not run.legacy_checks().ran


def test_no_marker_opens_with_one_neutral_warning(tmp):
    root = legacy_run(tmp)
    run, caught = open_quiet(root)
    assert run.completion.state == "no record" and not run.completion.complete
    assert len(caught) == 1, [str(w.message) for w in caught]
    message = str(caught[0].message)
    assert "no completion record (the run predates it or did not finish)" in message
    assert "fail" not in message.lower()
    assert str(root.resolve()) in message
    record = run.record()
    assert any("not recorded as complete" in line for line in record.unknown)
    assert not any(line.startswith("completion: complete") for line in record.checked)
    assert "completion: no completion record" in record.summary()


def test_nonzero_exit_or_other_status_is_refused(tmp):
    for i, (status, code) in enumerate([("complete", "1"), ("failed", "0"),
                                        ("complete", "-6")]):
        root = legacy_run(tmp, name=f"run{i}")
        write_marker(root, status=status, exit_code=code)
        exc = expect_raises(runs.RunIncompleteError, "NOT complete", lambda: runs.open(root))
        assert f"status={status}" in str(exc) and f"exit_code={code}" in str(exc)
        assert "allow_incomplete=True" in str(exc) and str(root.resolve()) in str(exc)
        assert isinstance(exc, runs.RunLayoutError)
        run, caught = open_quiet(root, allow_incomplete=True)
        assert run.completion.state == "not complete" and not run.completion.complete
        assert len(caught) == 1 and "NOT complete" in str(caught[0].message)
        record = run.record()
        assert "completion: NOT complete" in record.summary()
        assert any("not recorded as complete" in line for line in record.unknown)


def test_malformed_markers_are_refused_with_the_problem(tmp):
    cases = {
        "no_engine": ("status=complete\nexit_code=0\n", "no engine= line"),
        "bad_code": ("status=complete\nexit_code=zero\nengine=x\n", "is not an integer"),
        "garbage": ("status=complete\nexit_code=0\nengine=x\nwhat\n", "not key=value"),
        "empty": ("", "no status= line"),
        "twice": ("status=complete\nexit_code=0\nexit_code=1\nengine=x\n", "given twice"),
    }
    for name, (text, fragment) in cases.items():
        root = legacy_run(tmp, name=name)
        write_marker(root, text=text)
        expect_raises(runs.RunIncompleteError, fragment, lambda: runs.open(root))


def test_marker_naming_another_engine_than_provenance_is_refused(tmp):
    root = legacy_run(tmp)
    write_provenance(root, sha="aaaaaaaaaa")
    write_marker(root, engine="bbbbbbbbbb")
    expect_raises(runs.RunIncompleteError, "differs from provenance.txt",
                  lambda: runs.open(root))
    write_marker(root, engine="aaaaaaaaaa")
    assert runs.open(root).completion.complete


def test_partial_files_mark_an_interrupted_write(tmp):
    for where in ("temperature/temperature_000003.bin.partial",
                  "statistics/temperature_avg.bin.partial", "mesh.ply.partial"):
        root = legacy_run(tmp, name=where.split("/")[0].replace(".", "_"))
        write_marker(root)                      # a marker does not outweigh a partial file
        (root / where).write_bytes(b"\0" * 10)
        run, caught = open_quiet(root)
        assert run.completion.state == "interrupted write" and not run.completion.complete
        assert run.completion.partial_files == (where,)
        assert len(caught) == 1 and where in str(caught[0].message)
        assert "still writing, or a write stopped part way" in str(caught[0].message)
    # Other names with .partial inside are not partial files of the engine
    root = legacy_run(tmp, name="export")
    write_marker(root)
    (root / "figure.partial.mp4").write_bytes(b"x")
    assert runs.open(root).completion.complete


def test_chunked_run_needs_a_complete_marker_in_every_chunk(tmp):
    root, *_ = make_chunked(tmp / "all", chunk_steps=(3, 3, 2))
    for k in range(3):
        write_marker(root / f"chunk_{k:03d}")
    run, caught = open_quiet(root)
    assert run.completion.complete and caught == []
    assert [m.folder for m in run.completion.markers] == ["chunk_000", "chunk_001", "chunk_002"]
    assert "all 3 chunks" in run.completion.text

    (root / "chunk_001" / completion.MARKER_NAME).unlink()
    run, caught = open_quiet(root)
    assert run.completion.state == "partly recorded" and not run.completion.complete
    assert "chunk_001 has no completion record" in run.completion.text
    assert "completion recorded in 2 of 3 chunks" in run.completion.text and len(caught) == 1

    write_marker(root / "chunk_001", exit_code="1")
    expect_raises(runs.RunIncompleteError, "chunk_001/run_complete.txt records status=complete, "
                  "exit_code=1", lambda: runs.open(root))

    for k in range(3):
        (root / f"chunk_{k:03d}" / completion.MARKER_NAME).unlink()
    run, caught = open_quiet(root)
    assert run.completion.state == "no record"
    assert "in none of the 3 chunks" in run.completion.text

    (root / "chunk_002" / "temperature" / "temperature_000001.bin.partial").write_bytes(b"x")
    run, _ = open_quiet(root)
    assert run.completion.partial_files == (
        "chunk_002/temperature/temperature_000001.bin.partial",)


# --- checks for runs without a marker -------------------------------------------

def test_failed_gpu_solve_signature_is_found_and_warned_once(tmp):
    # 0 K statistics and uniform 50 K frames, as a failed GPU solve left them
    zero = np.zeros(N_FACES, dtype=np.float32)
    root = legacy_run(tmp, fill=lambda s, v: v.__setitem__(slice(None), 50.0),
                      stats={"min": zero, "max": zero, "avg": zero})
    run, _ = open_quiet(root)
    caught = legacy_warnings(lambda: (
        run.frame("temperature", 0), run.frame("temperature", 3, dtype="u16"),
        run.series("temperature", 5), run.stat("temperature", "avg"),
        run.legacy_checks(), run.frame("temperature", 1)))
    assert len(caught) == 1, [str(w.message) for w in caught]
    message = str(caught[0].message)
    assert "heuristics" in message and "without a completion record" in message
    found = run.legacy_checks()
    assert found.ran
    assert rules(found).count("nonpositive_or_nonfinite") == 3        # three statistics
    assert rules(found).count("constant_field") == 4                  # three stats + frames
    assert "fill_50K" in rules(found)
    fill = next(f for f in found.findings if f.rule == "fill_50K")
    assert fill.n_faces == N_FACES and "every one of 6 sampled frames" in fill.text
    frames = next(f for f in found.findings
                  if f.rule == "constant_field" and f.where == "temperature")
    assert "6 of 6 sampled frames" in frames.text and "50 K" in frames.text


def test_flux_reads_do_not_run_the_checks(tmp):
    root = legacy_run(tmp, fill=lambda s, v: v.__setitem__(slice(None), 50.0))
    run, _ = open_quiet(root)
    assert legacy_warnings(lambda: (run.frame("direct_solar", 0),
                                    run.series("direct_solar", 2))) == []
    assert run._legacy is None
    assert len(legacy_warnings(lambda: run.frame("temperature", 0))) == 1


def test_cpu_200k_column_is_found_only_when_constant_everywhere(tmp):
    def fill(step, values):
        values[7] = 200.0
    root = legacy_run(tmp, fill=fill)
    run, _ = open_quiet(root)
    found = run.legacy_checks()
    assert rules(found) == ["fill_200K"], found.text
    assert found.findings[0].n_faces == 1
    assert "temperature_min, _max and _avg and every one of 6 sampled frames" in \
        found.findings[0].text

    # 200 K at every step but an average that is not 200 K: not the fill
    def stats_off(step, values):
        values[7] = 200.0
    avg = physical_temperature(0)
    avg[7] = 199.5
    root = legacy_run(tmp, fill=stats_off, stats={"avg": avg}, name="avg_off")
    assert rules(open_quiet(root)[0].legacy_checks()) == []

    # 200 K in every frame, the minimum and the mean, but not the maximum: not the fill
    high = physical_temperature(0)
    high[7] = 200.5
    root = legacy_run(tmp, fill=stats_off, stats={"max": high}, name="max_off")
    assert rules(open_quiet(root)[0].legacy_checks()) == []

    # 200 K in the statistics but not in one frame: not the fill
    def one_frame_off(step, values):
        values[7] = 200.0 if step != 2 else 201.0
    two = np.full(N_FACES, 300.0, dtype=np.float32)
    two[7] = 200.0
    root = legacy_run(tmp, fill=one_frame_off, name="frame_off",
                      stats={"min": two, "max": two, "avg": two})
    assert rules(open_quiet(root)[0].legacy_checks()) == []


def test_200k_without_statistics_uses_the_frames_and_says_so(tmp):
    def fill(step, values):
        values[[3, 4]] = 200.0
    root = legacy_run(tmp, fill=fill)
    shutil.rmtree(root / "statistics")
    found = open_quiet(root)[0].legacy_checks()
    assert rules(found) == ["fill_200K"] and found.findings[0].n_faces == 2
    assert "statistics absent" in found.findings[0].text


def test_50k_face_in_every_sampled_frame_and_not_in_one(tmp):
    def fill(step, values):
        values[[10, 11, 12]] = 50.0
        if step == 5:
            values[12] = 51.0
    root = legacy_run(tmp, fill=fill)
    found = open_quiet(root)[0].legacy_checks()
    assert rules(found) == ["fill_50K"], found.text
    assert found.findings[0].n_faces == 2


def test_physical_floor_and_varying_fields_are_not_flagged(tmp):
    # Permanently shadowed facets held at the geothermal floor, steady in time
    floor = np.float32(24.04)

    def fill(step, values):
        values[20:40] = floor
    root = legacy_run(tmp, n_steps=12, fill=fill)
    run, _ = open_quiet(root)
    assert legacy_warnings(lambda: run.frame("temperature", 0)) == []
    found = run.legacy_checks()
    assert found.ran and found.findings == ()
    assert "none of the values older engines wrote" in found.text
    assert "does not show that the solve completed" in found.text


def test_frames_are_sampled_first_and_last_included(tmp):
    assert completion.sample_steps(range(5)) == [0, 1, 2, 3, 4]
    picks = completion.sample_steps(range(501))
    assert len(picks) == completion.SAMPLED_FRAMES and picks[0] == 0 and picks[-1] == 500
    assert completion.sample_steps([1, 5, 9], k=2) == [1, 9]
    root = legacy_run(tmp, n_steps=20)
    found = open_quiet(root)[0].legacy_checks()
    assert "temperature: 8 of 20 frames" in found.read
    assert "statistics/temperature_avg.bin" in found.read


def test_nonfinite_subsurface_frame_is_found(tmp):
    root = legacy_run(tmp)
    for step in range(6):
        values = physical_temperature(step)
        if step == 5:
            values[0] = np.nan
        write_frame(root / "temperature_z0p500m" / f"temperature_z0p500m_{step:06d}.bin", values)
    found = open_quiet(root)[0].legacy_checks()
    assert rules(found) == ["nonpositive_or_nonfinite"], found.text
    assert found.findings[0].where == "temperature_z0p500m"
    assert "1 of 6 sampled frames" in found.findings[0].text


def test_uniform_subsurface_field_is_not_called_constant(tmp):
    # A layer far below the skin depth can keep its uniform initial value
    root = legacy_run(tmp)
    deep = np.full(N_FACES, 250.0, dtype=np.float32)
    for step in range(6):
        write_frame(root / "temperature_z5p000m" / f"temperature_z5p000m_{step:06d}.bin", deep)
    for moment in ("min", "max", "avg"):
        write_frame(root / "statistics" / f"temperature_z5p000m_{moment}.bin", deep)
    found = open_quiet(root)[0].legacy_checks()
    assert found.findings == (), found.text
    assert "statistics/temperature_z5p000m_avg.bin" in found.read


def test_each_reader_runs_the_checks_on_its_own(tmp):
    zero = np.zeros(N_FACES, dtype=np.float32)
    calls = {"frame": lambda r: r.frame("temperature", 2),
             "series": lambda r: r.series("temperature", [1, 2]),
             "stat": lambda r: r.stat("temperature", "min")}
    for name, call in calls.items():
        root = legacy_run(tmp, stats={"min": zero}, name=name)
        run, _ = open_quiet(root)
        caught = legacy_warnings(lambda: (call(run), call(run)))
        assert len(caught) == 1, (name, [str(w.message) for w in caught])
        assert "statistics/temperature_min.bin: all 80 facets at <= 0 K" in str(caught[0].message)


def test_partly_failed_gpu_batch_counts_the_same_facets(tmp):
    batch = np.arange(16, 40)
    zero_min = physical_temperature(0)
    zero_min[batch] = 0.0

    def fill(step, values):
        values[batch] = 50.0
    stats = {m: v for m, v in (("min", zero_min),)}
    root = legacy_run(tmp, fill=fill, stats=stats)
    found = open_quiet(root)[0].legacy_checks()
    by_rule = {f.rule: f for f in found.findings}
    assert set(by_rule) == {"nonpositive_or_nonfinite", "fill_50K"}, found.text
    assert by_rule["nonpositive_or_nonfinite"].n_faces == batch.size
    assert by_rule["fill_50K"].n_faces == batch.size


def test_50k_in_the_statistics_alone_is_found(tmp):
    # The statistics window was padded with 50 K past the end of a short series
    fifty = physical_temperature(0)
    fifty[[5, 6]] = 50.0
    root = legacy_run(tmp, stats={"min": fifty, "max": fifty, "avg": fifty})
    shutil.rmtree(root / "temperature")
    found = open_quiet(root)[0].legacy_checks()
    assert rules(found) == ["fill_50K"], found.text
    assert found.findings[0].n_faces == 2
    assert "temperature_min, _max and _avg" in found.findings[0].text


def test_50k_at_the_end_of_a_short_series_is_found(tmp):
    # A series that ends early on some facets: 50 K in the last frames only
    def fill(step, values):
        if step >= 4:
            values[[30, 31, 32]] = 50.0
    root = legacy_run(tmp, fill=fill)
    found = open_quiet(root)[0].legacy_checks()
    assert rules(found) == ["fill_50K_tail"], found.text
    assert found.findings[0].n_faces == 3
    # A cold facet whose minimum is 50 K at an earlier step, or that reaches
    # 50 K in the last frame from colder values, is not a tail fill
    def cold(step, values):
        values[30] = 50.0 if step == 1 else 60.0
        values[31] = 40.0 if step == 0 else (50.0 if step == 5 else 45.0)
    root = legacy_run(tmp, fill=cold, name="cold")
    assert rules(open_quiet(root)[0].legacy_checks()) == []


def test_chunked_run_checks_each_chunk(tmp):
    batch = np.arange(8, 20)

    def edit(k, what, values):
        if k != 6:
            return
        values[batch] = 0.0 if what in ("min", "max", "avg") else 50.0
    root = chunked_legacy_run(tmp, edit=edit)
    run, _ = open_quiet(root)
    found = run.legacy_checks()
    by_rule = {f.rule: f for f in found.findings}
    assert "nonpositive_or_nonfinite" in by_rule and "fill_50K" in by_rule, found.text
    assert by_rule["fill_50K"].where.startswith("chunk_006")
    assert by_rule["fill_50K"].n_faces == batch.size
    assert "chunk_006/statistics/temperature_min.bin" in found.text
    assert "chunk_003/statistics/temperature_avg.bin" in found.read
    # The heading summarizes the reads of a chunked run; the list is in .read
    assert "of each of 10 chunks; the run has no merged statistics" in found.text
    assert "chunk_003/statistics" not in found.text and len(found.text) < 1500
    # The other chunks are clean
    assert all(f.where.startswith("chunk_006") for f in found.findings), found.text


def test_chunked_run_without_signs_reads_each_chunk(tmp):
    root = chunked_legacy_run(tmp, chunk_steps=(3, 4), run_stats=True)
    # Subsurface statistics are read for the run, not per chunk
    for folder in (root, root / "chunk_000"):
        for moment in ("min", "max", "avg"):
            write_frame(folder / "statistics" / f"temperature_z5p000m_{moment}.bin",
                        np.full(N_FACES, 250.0, dtype=np.float32))
    found = open_quiet(root)[0].legacy_checks()
    assert found.findings == (), found.text
    assert "chunk_001: temperature: 2 of 4 frames" in found.read
    assert "statistics/temperature_min.bin" in found.read
    assert "statistics/temperature_z5p000m_min.bin" in found.read
    assert "chunk_000/statistics/temperature_z5p000m_min.bin" not in found.read
    assert "and the run's merged statistics with sampled frames" in found.text
    assert "does not show that the solve completed" in found.text


def test_only_temperature_extremes_and_means_are_checked_for_zero(tmp):
    # A kelvin statistic that is not a temperature min/max/avg may be <= 0
    root = legacy_run(tmp)
    write_frame(root / "statistics" / "temperature_amplitude.bin", np.zeros(N_FACES))
    found = open_quiet(root)[0].legacy_checks()
    assert found.findings == (), found.text


def test_unreadable_statistic_is_reported_not_raised(tmp):
    root = legacy_run(tmp)
    (root / "statistics" / "temperature_max.bin").write_bytes(b"\1\0\0\0" + b"\0" * 8)
    found = open_quiet(root)[0].legacy_checks()
    assert found.ran and any("temperature_max.bin" in s for s in found.not_read)
    assert "could not read" in found.text


TESTS = [
    test_complete_marker_is_complete_and_quiet,
    test_complete_marker_skips_the_checks_even_on_fill_values,
    test_no_marker_opens_with_one_neutral_warning,
    test_nonzero_exit_or_other_status_is_refused,
    test_malformed_markers_are_refused_with_the_problem,
    test_marker_naming_another_engine_than_provenance_is_refused,
    test_partial_files_mark_an_interrupted_write,
    test_chunked_run_needs_a_complete_marker_in_every_chunk,
    test_failed_gpu_solve_signature_is_found_and_warned_once,
    test_flux_reads_do_not_run_the_checks,
    test_cpu_200k_column_is_found_only_when_constant_everywhere,
    test_200k_without_statistics_uses_the_frames_and_says_so,
    test_50k_face_in_every_sampled_frame_and_not_in_one,
    test_physical_floor_and_varying_fields_are_not_flagged,
    test_frames_are_sampled_first_and_last_included,
    test_nonfinite_subsurface_frame_is_found,
    test_uniform_subsurface_field_is_not_called_constant,
    test_each_reader_runs_the_checks_on_its_own,
    test_partly_failed_gpu_batch_counts_the_same_facets,
    test_50k_in_the_statistics_alone_is_found,
    test_50k_at_the_end_of_a_short_series_is_found,
    test_chunked_run_checks_each_chunk,
    test_chunked_run_without_signs_reads_each_chunk,
    test_only_temperature_extremes_and_means_are_checked_for_zero,
    test_unreadable_statistic_is_reported_not_raised,
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptm_completion_"))
    failures = 0
    try:
        for test in TESTS:
            case = tmp / test.__name__
            case.mkdir()
            try:
                test(case)
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {test.__name__}\n     {exc}")
            except Exception as exc:                   # noqa: BLE001
                failures += 1
                print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
            else:
                print(f"PASS {test.__name__}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    total = len(TESTS)
    print(f"\n[test_completion] {total - failures}/{total} passed")
    if failures:
        print("[test_completion] FAIL")
        return 1
    print("[test_completion] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
