#!/usr/bin/env python3
"""Self-test for ``scripts/check_site_id_patterns.py``.

CI runs this before the check itself. It tests that:

* each shape is found in a file, in a file name and in lower case, and
  ordinary text and near misses are not.
* ``ALLOW_LINES`` exempts only the same line in the same file and counts the
  exemption, and the inline marker and ``ALLOW_PATHS`` exempt what they name.
* commit messages are checked (``--message-file``, ``--commits``,
  ``--github-event``), an event scans only the commits it adds, comment lines
  of a message being edited are ignored, and annotated tag messages are
  scanned.
* the exit status is 0 clean, 1 on a hit, and 2 when git, a named file, the
  event or the range cannot be read, or on a usage error.
* the output names the place and the shape, never the matching text.
* notebook image data is not scanned as text, while text in a notebook and
  in image metadata is.
* the checker, this file and the commit-msg hook match no pattern, with no
  exemption.

Every shaped string here is assembled at run time from fragments, so this
file carries no literal of any shape.

Run directly::

    python3 scripts/test_check_site_id_patterns.py

Exit 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_site_id_patterns as C                            # noqa: E402

REPO_ROOT = HERE.parent

#: A string of the catalog form, assembled so this file holds no literal of
#: that shape. The region code and number are invented.
PLANTED_ID = "A03" + "ZZ" + "9999"

#: A string of the file-name coordinate form, likewise assembled and invented.
PLANTED_COORD = "_8" + "9.999S" + "_"

#: A string of the short form, likewise assembled and invented.
PLANTED_SHORT = "MP0" + "99"

#: An invented tag of the kind tests should use, matching none of the shapes.
SAFE_TAG = "TESTSITE01"


class Failure(AssertionError):
    """A failed check."""
    pass


def _git():
    """The first git binary that runs (CommandLineTools git, then ``git``), or None."""
    for git in ("/Library/Developer/CommandLineTools/usr/bin/git", "git"):
        try:
            subprocess.run([git, "--version"], capture_output=True, check=True)
            return git
        except (OSError, subprocess.CalledProcessError):
            continue
    return None


def _commit(root: Path, message: str, name: str = "f.txt") -> str:
    """Commit one file change with ``message`` and return the new sha."""
    git = _git()
    target = root / name
    target.write_text((target.read_text() if target.exists() else "") + "x\n")
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid",
             "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    subprocess.run([git, "-C", str(root)] + ident + ["add", "-A"],
                   capture_output=True, check=True)
    subprocess.run([git, "-C", str(root)] + ident +
                   ["commit", "-q", "-m", message],
                   capture_output=True, check=True)
    return subprocess.run([git, "-C", str(root), "rev-parse", "HEAD"],
                          capture_output=True, check=True,
                          text=True).stdout.strip()


def _repo(tmp: Path, files: dict) -> Path:
    """A throwaway git repository with ``files`` written and staged."""
    git = _git()
    assert git, "no working git binary to build the fixture repository with"
    subprocess.run([git, "init", "-q", str(tmp)], capture_output=True,
                   check=True)
    for name, body in files.items():
        target = tmp / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body)
    subprocess.run([git, "-C", str(tmp), "add", "-A"], capture_output=True,
                   check=True)
    return tmp


def _run(argv, cwd=None):
    """``(exit code, stdout, stderr)`` from the checker's main().

    A ``SystemExit`` (argparse raises one on a usage error) is returned as
    its exit code, as the shell would see it.
    """
    out, err = io.StringIO(), io.StringIO()
    previous = os.getcwd()
    if cwd:
        os.chdir(cwd)
    try:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = C.main(["check_site_id_patterns.py"] + argv)
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
    finally:
        os.chdir(previous)
    return code, out.getvalue(), err.getvalue()


# --------------------------------------------------------------------------

def check_a_planted_catalog_identifier_is_found():
    """A planted catalog-form string is found, and an invented safe tag is not."""
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {
            "dirty.py": f'MESH = "{PLANTED_ID}_R3km.ply"\n',
            "clean.py": f'MESH = "{SAFE_TAG}_R3km.ply"\n',
        })
        hits = C.scan(C.tracked_files(str(root)), str(root))
        names = {p for p, _n, _w in hits}
        if "dirty.py" not in names:
            raise Failure("a planted catalog identifier was NOT found; the "
                          "checker cannot fail, so its passing says nothing")
        if "clean.py" in names:
            raise Failure("a file with an invented, non-matching tag was "
                          "flagged; the pattern is too broad to keep")


def check_a_planted_coordinate_field_is_found():
    """The file-name coordinate form is found in a file's contents."""
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {
            "paths.md": f"the mesh is at core{PLANTED_COORD}R3km_linear.ply\n",
        })
        hits = C.scan(C.tracked_files(str(root)), str(root))
        if not any(p == "paths.md" for p, _n, _w in hits):
            raise Failure("the coordinate-field shape was not caught, so only "
                          "one of the two patterns is doing anything")


def check_the_exit_code_is_1_on_a_hit_and_0_when_clean():
    """A hit exits 1 and names the file and line. A clean tree exits 0 and says clean."""
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"dirty.py": f"# {PLANTED_ID}\n"})
        code, out, _err = _run(["--root", str(root)], cwd=str(root))
        if code != 1:
            raise Failure(f"expected exit 1 on a hit, got {code}")
        if "dirty.py:1" not in out:
            raise Failure(f"the hit did not name the file and line: {out!r}")

    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"clean.py": f"# {SAFE_TAG}\n"})
        code, out, _err = _run(["--root", str(root)], cwd=str(root))
        if code != 0:
            raise Failure(f"expected exit 0 on a clean tree, got {code}: {out}")
        if "clean" not in out:
            raise Failure(f"a clean tree did not say so: {out!r}")


def check_git_failure_exits_2_and_never_reports_clean():
    """Outside a repository the scan exits 2, does not report clean and gives the reason on stderr.

    ``tracked_files`` raises GitUnavailable there instead of returning a list.
    """
    with tempfile.TemporaryDirectory() as td:
        # A directory that is not a repository: git exits non-zero.
        code, out, err = _run(["--root", td], cwd=td)
        if code != 2:
            raise Failure(
                f"expected exit 2 when the tracked list cannot be obtained, "
                f"got {code}; stdout={out!r}")
        if "clean" in out:
            raise Failure("it reported clean with nothing to scan")
        if "will NOT report clean" not in err:
            raise Failure(f"the reason was not stated on stderr: {err!r}")

    # The function itself raises rather than returning a list.
    with tempfile.TemporaryDirectory() as td:
        try:
            C.tracked_files(td)
        except C.GitUnavailable:
            pass
        else:
            raise Failure("tracked_files returned a list for a non-repository "
                          "instead of raising; an empty list reads as clean")


def check_a_site_shaped_FILENAME_is_found():
    """A .ply and a text file whose names carry a shape are found by name.

    Their contents are clean, the name hit says it is in the NAME, and a clean
    file is not flagged.
    """
    mesh = f"{PLANTED_ID}{PLANTED_COORD}R3km_linear.ply"
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {
            mesh: "not really a mesh, and deliberately clean inside\n",
            f"notes_{PLANTED_ID}.md": "also clean inside\n",
            "fine.md": "clean name, clean contents\n",
        })
        hits = C.scan(C.tracked_files(str(root)), str(root))
        names = {p for p, _n, _w in hits}
        if mesh not in names:
            raise Failure("a .ply NAMED with an identifier shape was not "
                          "caught; a binary suffix must skip the CONTENTS, "
                          "never the name")
        if f"notes_{PLANTED_ID}.md" not in names:
            raise Failure("a text file named with an identifier shape was not "
                          "caught by its name")
        if "fine.md" in names:
            raise Failure("a clean file was flagged")
        for path, number, why in hits:
            if number == C.PATH_LINE and "NAME" not in why:
                raise Failure(f"a name hit did not say so: {why!r}")


def check_the_patterns_are_case_insensitive():
    """Lowercased shapes are found, as the deny list ignores case too."""
    lowered = PLANTED_ID.lower() + PLANTED_COORD.lower() + "r3km.ply"
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"paths.md": f"see {lowered}\n"})
        hits = C.scan(C.tracked_files(str(root)), str(root))
        if not hits:
            raise Failure("a lowercased identifier shape was not caught; this "
                          "half and the deny list disagree on case")


def check_an_unreadable_named_path_exits_2():
    """A named path that does not exist exits 2, does not report clean and gives the reason.

    ``check`` raises Unreadable for it instead of returning a list.
    """
    with tempfile.TemporaryDirectory() as td:
        code, out, err = _run(["--root", td, "does/not/exist.py"], cwd=td)
        if code != 2:
            raise Failure(f"expected exit 2 for an unreadable named path, "
                          f"got {code}; stdout={out!r}")
        if "clean" in out:
            raise Failure("it reported clean on a file it could not open")
        if "could not open" not in err and "could not be read" not in err:
            raise Failure(f"the reason was not stated: {err!r}")

    # The function itself raises rather than returning a list.
    with tempfile.TemporaryDirectory() as td:
        try:
            C.check("does/not/exist.py", td)
        except C.Unreadable:
            pass
        else:
            raise Failure("check() returned a list for an unopenable path")


def check_one_line_with_both_shapes_is_reported_once():
    """A line that matches two shapes is reported once."""
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {
            "notes.md": f"the mesh is {PLANTED_ID}{PLANTED_COORD}R3km.ply\n"})
        hits = [h for h in C.scan(C.tracked_files(str(root)), str(root))
                if h[1] != C.PATH_LINE]
        if len(hits) != 1:
            raise Failure(f"one line matching both shapes produced {len(hits)} "
                          f"reports: {hits}")


def check_spice_text_kernels_are_read_as_text():
    """``.tf`` and ``.tpc`` are not binary suffixes, and a shape in a .tf file is found.

    SPICE text kernels are text, and a frame kernel can name a site frame.
    """
    for suffix in (".tf", ".tpc"):
        if suffix in C.BINARY_SUFFIXES:
            raise Failure(f"{suffix} is a SPICE TEXT kernel and must not be "
                          f"in BINARY_SUFFIXES")
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {
            "frames.tf": f"FRAME_{PLANTED_ID}_TOPO = -1000\n"})
        if not C.scan(C.tracked_files(str(root)), str(root)):
            raise Failure("an identifier shape inside a .tf text kernel was "
                          "not caught")


def check_the_inline_escape_hatch_exempts_one_line():
    """The inline marker exempts its own line and not the next one."""
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {
            "note.md": f"a coincidence {PLANTED_ID}  <!-- {C.INLINE_ALLOW} -->\n"
                       f"and a real one {PLANTED_ID}\n",
        })
        hits = C.scan(C.tracked_files(str(root)), str(root))
        lines = sorted(n for _p, n, _w in hits)
        if lines != [2]:
            raise Failure(f"expected only line 2 to be reported, got {lines}")


def check_allow_paths_exempts_a_named_file():
    """An ``ALLOW_PATHS`` entry exempts the file it names."""
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"vendor.py": f"# {PLANTED_ID}\n"})
        saved = dict(C.ALLOW_PATHS)
        try:
            C.ALLOW_PATHS["vendor.py"] = "test"
            hits = C.scan(C.tracked_files(str(root)), str(root))
        finally:
            C.ALLOW_PATHS.clear()
            C.ALLOW_PATHS.update(saved)
        if hits:
            raise Failure(f"ALLOW_PATHS did not exempt the file it names: {hits}")


def check_the_report_never_prints_the_matching_text():
    """A name hit is printed as ``<site-id>``, and the matching text is in neither stdout nor stderr."""
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"dirty.py": f'SITE = "{PLANTED_ID}"\n',
                                f"mesh_{PLANTED_ID}.ply": "clean\n"})
        _code, out, err = _run(["--root", str(root)], cwd=str(root))
        if "<site-id>.ply (name)" not in out:
            raise Failure(f"a NAME hit was not reported with the identifier "
                          f"redacted: {out!r}")
        if PLANTED_ID in out or PLANTED_ID in err:
            raise Failure("the report quoted the matching text; a CI log is "
                          "readable by everyone who can read the build")


def check_the_checker_and_this_file_are_clean_with_no_exemptions():
    """The checker, this file and the commit-msg hook match no pattern, with no exemption.

    ``ALLOW_PATHS`` is empty and ``ALLOW_LINES`` has no entry for these files.
    """
    if C.ALLOW_PATHS:
        raise Failure(f"ALLOW_PATHS is not empty: {sorted(C.ALLOW_PATHS)}; "
                      f"every entry is a hole, and neither of the gate's own "
                      f"files should need one")
    for name in ("scripts/check_site_id_patterns.py",
                 "scripts/test_check_site_id_patterns.py",
                 ".githooks/commit-msg"):
        if any(path == name for path, _d in C.ALLOW_LINES):
            raise Failure(f"ALLOW_LINES exempts a line of {name}")
        hits = C.check(name, str(REPO_ROOT))
        if hits:
            raise Failure(f"{name} matches its own patterns at lines "
                          f"{[n for n, _w in hits]}")


def check_ordinary_text_does_not_match():
    """Near misses are not flagged.

    They are the catalog prefix alone or followed by punctuation or by digits
    without a region code, a northern coordinate field, a decimal number, and
    the safe tag with a zero southern coordinate.
    """
    benign = [
        "A03 is the catalog, not an identifier",
        "the prefix A03-something appears in prose",
        # A northern field does not have the shape. The value is invented,
        # because a real one would fail the deny-list check.
        "core_89.999N_R3km_linear.ply",
        "a duration of 8.5 days",
        "version A0300 of the format",       # digits with no region code
        f"{SAFE_TAG}_00.000S_000.000E_R3km_linear.ply",
    ]
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"prose.md": "\n".join(benign) + "\n"})
        hits = C.scan(C.tracked_files(str(root)), str(root))
        if hits:
            raise Failure(f"ordinary text was flagged at lines "
                          f"{[n for _p, n, _w in hits]}: too broad")


def check_the_short_form_is_found_in_contents_names_and_lower_case():
    """The short form is found in contents, in lower case and in a file name.

    The run exits 1, does not quote the text, and does not flag a clean file.
    """
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {
            "comment.cpp": f"// profile of the {PLANTED_SHORT} window\n",
            "lower.md": f"see runs/{PLANTED_SHORT.lower()}_window3/\n",
            f"configs/{PLANTED_SHORT}_w6h.yaml": "clean: inside\n",
            "fine.md": f"{SAFE_TAG} only\n",
        })
        hits = C.scan(C.tracked_files(str(root)), str(root))
        names = {p for p, _n, _w in hits}
        for want in ("comment.cpp", "lower.md",
                     f"configs/{PLANTED_SHORT}_w6h.yaml"):
            if want not in names:
                raise Failure(f"the short form was not caught in {want}")
        if "fine.md" in names:
            raise Failure("a clean file was flagged")
        code, out, err = _run(["--root", str(root)], cwd=str(root))
        if code != 1:
            raise Failure(f"expected exit 1 on a short-form hit, got {code}")
        if PLANTED_SHORT in out + err or PLANTED_SHORT.lower() in out + err:
            raise Failure("the report quoted the short-form text")


def check_the_short_form_has_no_false_positives_on_near_misses():
    """The short form does not match after a letter, before a digit, with too few digits, or as the prefix alone."""
    benign = [
        "TE" + PLANTED_SHORT + " is a longer word",      # letter before it
        "a" + PLANTED_SHORT.lower() + " token",           # letter before it
        PLANTED_SHORT + "1 is a five-digit number",       # digit after it
        "an MP3 file, and MP04 has one digit too few",
        "the MP prefix alone",
    ]
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"prose.md": "\n".join(benign) + "\n"})
        hits = C.scan(C.tracked_files(str(root)), str(root))
        if hits:
            raise Failure(f"near-misses of the short form were flagged at "
                          f"lines {[n for _p, n, _w in hits]}: too broad")


def check_allow_lines_exempts_exactly_its_lines_and_counts_them():
    """An ``ALLOW_LINES`` entry exempts only the same line in the same file.

    The same line in another file and an edited copy are hits. The exemption
    is counted and reported, and the run exits 0.
    """
    line = f"    // measured on {PLANTED_SHORT} (2026-11-04)"
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {
            "src/a.cpp": f"int x;\n{line}\n",
            "src/b.cpp": f"{line}\n",                       # other path
            "src/c.cpp": f"{line} edited\n",                # edited line
        })
        saved = dict(C.ALLOW_LINES)
        try:
            C.ALLOW_LINES.clear()
            C.ALLOW_LINES[C.line_key("src/a.cpp", line)] = "test"
            seen = []
            hits = C.scan(C.tracked_files(str(root)), str(root), seen)
            code, out, _err = _run(["--root", str(root), "src/a.cpp"],
                                   cwd=str(root))
        finally:
            C.ALLOW_LINES.clear()
            C.ALLOW_LINES.update(saved)
        names = sorted({p for p, _n, _w in hits})
        if names != ["src/b.cpp", "src/c.cpp"]:
            raise Failure(f"ALLOW_LINES exempted the wrong lines: hits in "
                          f"{names}, expected only b.cpp and c.cpp")
        if len(seen) != 1:
            raise Failure(f"the exemption was not counted: {seen}")
        if code != 0 or "exempted by ALLOW_LINES" not in out:
            raise Failure(f"an exempted line passed silently or failed: "
                          f"exit {code}, {out!r}")


def check_allow_lines_entries_are_the_grandfathered_ones_only():
    """Each ``ALLOW_LINES`` entry carries the expected reason tag, a src/cpp/ path and a 64-character digest.

    There are at most five entries.
    """
    for (path, digest), why in C.ALLOW_LINES.items():
        if "PTM-820" not in why:
            raise Failure(f"ALLOW_LINES entry for {path} does not cite the "
                          f"ruling it rests on: {why!r}")
        if len(digest) != 64 or not path.startswith("src/cpp/"):
            raise Failure(f"malformed or unexpected ALLOW_LINES entry {path}")
    if len(C.ALLOW_LINES) > 5:
        raise Failure(f"ALLOW_LINES grew to {len(C.ALLOW_LINES)} entries; the "
                      f"ruling grandfathered five existing lines, not new ones")


def check_a_commit_message_file_is_checked():
    """``--message-file`` exits 1 on a short form and names the line without quoting it.

    It exits 0 when a shape appears only in comment lines or below the
    scissors line, and 2 for a missing file.
    """
    with tempfile.TemporaryDirectory() as td:
        dirty = Path(td) / "dirty.txt"
        dirty.write_text(f"perf: faster store loop\n\nMeasured on the "
                         f"{PLANTED_SHORT} production window.\n")
        clean = Path(td) / "clean.txt"
        # The comment block git appends names the branch and the files. A
        # shaped name there is for the tree check, not the message check.
        clean.write_text(f"perf: faster store loop\n\nMeasured on a "
                         f"production window.\n# On branch {PLANTED_SHORT}\n"
                         f"# ------------------------ >8 ------------------\n"
                         f"diff --git a/{PLANTED_ID}.md b/{PLANTED_ID}.md\n")
        code, out, err = _run(["--message-file", str(dirty)])
        if code != 1:
            raise Failure(f"a message with the short form exited {code}")
        if "message line 3" not in out:
            raise Failure(f"the hit did not name the message line: {out!r}")
        if PLANTED_SHORT in out + err:
            raise Failure("the report quoted the message text")
        code, out, _err = _run(["--message-file", str(clean)])
        if code != 0:
            raise Failure(f"a clean message (with comment lines) exited "
                          f"{code}: {out!r}")
        code, _out, _err = _run(["--message-file", str(Path(td) / "nope")])
        if code != 2:
            raise Failure(f"an unreadable message file exited {code}, not 2")


def check_a_commit_range_is_checked_and_only_that_range():
    """Only commits in the range are scanned, including one with a GitHub merge message.

    ``--commits`` exits 1 on a dirty range without quoting it, 0 on an empty
    range, and 2 on a range that does not resolve.
    """
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"README.md": "x\n"})
        old = _commit(root, f"old: carries {PLANTED_SHORT} (already on main)")
        base = _commit(root, "clean: a later commit")
        dirty = _commit(root, f"perf: measured on {PLANTED_SHORT.lower()}")
        head = _commit(root, f"Merge pull request #1 from o/{PLANTED_ID}-x")
        n, hits = C.scan_commits(f"{base}..{head}", str(root))
        if n != 2 or sorted(h[0] for h in hits) != sorted([dirty, head]):
            raise Failure(f"range scan: {n} commits, hits {hits}")
        n, hits = C.scan_commits(f"{old}..{base}", str(root))
        if n != 1 or hits:
            raise Failure(f"a clean range (old history excluded) reported "
                          f"{hits}")
        code, out, err = _run(["--root", str(root), "--commits",
                               f"{base}..{dirty}"], cwd=str(root))
        if code != 1 or PLANTED_SHORT.lower() in out + err:
            raise Failure(f"--commits on a dirty range: exit {code}, {out!r}")
        code, out, _err = _run(["--root", str(root), "--commits",
                                f"{dirty}..{dirty}"], cwd=str(root))
        if code != 0 or "clean (0 commit" not in out:
            raise Failure(f"an empty range: exit {code}, {out!r}")
        code, out, err = _run(["--root", str(root), "--commits",
                               "no-such-ref..HEAD"], cwd=str(root))
        if code != 2 or "clean" in out:
            raise Failure(f"an unresolvable range exited {code}, not 2")


def check_the_github_event_range_is_new_commits_only():
    """Each event gives the range of the commits it adds.

    Pull request: base..head. Push: before..after. A push with no usable
    ``before`` and no remote: the tip alone, with a warning. Other events:
    ``HEAD^!``, with a warning. Through ``--github-event``, a clean push range
    exits 0 despite dirty older history, a range holding the dirty commit
    exits 1, and an unreadable or missing payload exits 2.
    """
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"README.md": "x\n"})
        # A parent for ``old``, so that ``old~1`` below resolves.
        _commit(root, "clean: first")
        old = _commit(root, f"old: carries {PLANTED_SHORT}")
        base = _commit(root, "clean")
        head = _commit(root, "clean too")
        pr = {"pull_request": {"base": {"sha": base}, "head": {"sha": head}}}
        if C.range_from_github_event("pull_request", pr, str(root))[0] != \
                f"{base}..{head}":
            raise Failure("pull_request range is not base..head")
        rng, why = C.range_from_github_event(
            "push", {"before": base, "after": head}, str(root))
        if rng != f"{base}..{head}" or "WARNING" in why:
            raise Failure(f"push range: {rng} ({why})")
        # This fixture has no remote, so there is no default branch to compare
        # against and only the tip is scanned (``^!``).
        for before in (C.NULL_SHA, "1" * 40):
            rng, why = C.range_from_github_event(
                "push", {"before": before, "after": head}, str(root))
            if rng != f"{head}^!" or not why.startswith("WARNING"):
                raise Failure(f"a push with no usable before: {rng} ({why})")
            if C.scan_commits(rng, str(root))[0] != 1:
                raise Failure(f"'only the tip' scanned more than one commit")
        rng, why = C.range_from_github_event("workflow_dispatch", {}, str(root))
        if rng != "HEAD^!" or not why.startswith("WARNING"):
            raise Failure(f"dispatch: {rng} ({why})")
        if C.scan_commits(rng, str(root))[0] != 1:
            raise Failure("dispatch scanned more than the checked-out commit")

        event = Path(td) / "event.json"
        saved = {k: os.environ.get(k) for k in
                 ("GITHUB_EVENT_NAME", "GITHUB_EVENT_PATH")}
        try:
            os.environ["GITHUB_EVENT_NAME"] = "push"
            os.environ["GITHUB_EVENT_PATH"] = str(event)
            event.write_text(json.dumps({"before": base, "after": head}))
            code, out, _err = _run(["--root", str(root), "--github-event"],
                                   cwd=str(root))
            if code != 0:
                raise Failure(f"a clean push range with dirty OLD history "
                              f"exited {code}: {out!r}")
            event.write_text(json.dumps({"before": old + "~1",
                                         "after": head}))
            code, out, _err = _run(["--root", str(root), "--github-event"],
                                   cwd=str(root))
            if code != 1:
                raise Failure(f"a push range containing the dirty commit "
                              f"exited {code}")
            event.write_text("{not json")
            code, _out, _err = _run(["--root", str(root), "--github-event"],
                                    cwd=str(root))
            if code != 2:
                raise Failure(f"an unreadable event payload exited {code}")
            os.environ.pop("GITHUB_EVENT_PATH")
            code, _out, _err = _run(["--root", str(root), "--github-event"],
                                    cwd=str(root))
            if code != 2:
                raise Failure(f"no event payload exited {code}, not 2")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def _sh(root, *args):
    """Run git in ``root`` with a fixed identity and return its stdout."""
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid",
             "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false",
             "-c", "core.hooksPath=/dev/null", "-c", "init.defaultBranch=main"]
    return subprocess.run([_git(), "-C", str(root)] + ident + list(args),
                          capture_output=True, check=True,
                          text=True).stdout.strip()


def _clone_with_dirty_main(tmp: Path):
    """``(clone, old dirty sha, main tip)`` of an upstream with a short form in old history.

    The clone has full depth, so ``refs/remotes/origin/main`` is present.
    """
    up = tmp / "upstream"
    up.mkdir()
    _sh(up, "init", "-q")
    _sh(up, "checkout", "-q", "-b", "main")
    old = _commit(up, f"old: carries {PLANTED_SHORT} (already on main)")
    tip = _commit(up, "clean: later work on main")
    clone = tmp / "clone"
    _sh(tmp, "clone", "-q", str(up), str(clone))
    return clone, old, tip


def _event_run(root, event: dict, tmp: Path):
    """``(exit code, stdout+stderr)`` of ``--github-event`` on a push."""
    path = tmp / "event.json"
    path.write_text(json.dumps(event))
    saved = {k: os.environ.get(k) for k in
             ("GITHUB_EVENT_NAME", "GITHUB_EVENT_PATH")}
    try:
        os.environ["GITHUB_EVENT_NAME"] = "push"
        os.environ["GITHUB_EVENT_PATH"] = str(path)
        code, out, err = _run(["--root", str(root), "--github-event"],
                              cwd=str(root))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return code, out + err


def _created(ref, after):
    """A push event payload that creates ``ref`` at ``after``."""
    return {"ref": ref, "before": C.NULL_SHA, "after": after,
            "created": True, "repository": {"default_branch": "main"}}


def check_a_tag_push_on_main_does_not_scan_old_history():
    """A tag on a commit already on main scans no commits, exits 0 and says so.

    Annotated and lightweight tags alike. The annotated tag's own message is
    scanned.
    """
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clone, old, tip = _clone_with_dirty_main(tmp)
        _sh(clone, "tag", "-a", "v9.9.9", "-m", "Release v9.9.9", tip)
        _sh(clone, "tag", "v9.9.8", tip)
        annotated = _sh(clone, "rev-parse", "v9.9.9")
        for ref, after in (("refs/tags/v9.9.9", annotated),
                           ("refs/tags/v9.9.8", tip)):
            rng, why = C.range_from_github_event(
                "push", _created(ref, after), str(clone))
            if rng != [tip, f"^{tip}"] or why.startswith("WARNING"):
                raise Failure(f"{ref}: range {rng} ({why})")
            code, out = _event_run(clone, _created(ref, after), tmp)
            if code != 0 or "nothing new to scan" not in out \
                    or old[:12] in out:
                raise Failure(f"{ref} on main: exit {code}: {out!r}")
        if "1 annotated tag message" not in \
                _event_run(clone, _created("refs/tags/v9.9.9", annotated),
                           tmp)[1]:
            raise Failure("the annotated tag's message was not scanned")


def check_a_new_branch_push_scans_exactly_its_own_commits():
    """A new branch push scans its own two commits and fails on the dirty one only."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clone, old, tip = _clone_with_dirty_main(tmp)
        _sh(clone, "checkout", "-q", "-b", "feat")
        clean = _commit(clone, "feat: a clean commit")
        dirty = _commit(clone, f"feat: measured on {PLANTED_SHORT}")
        event = _created("refs/heads/feat", dirty)
        rng, _why = C.range_from_github_event("push", event, str(clone))
        n, hits = C.scan_commits(rng, str(clone))
        if n != 2 or [h[0] for h in hits] != [dirty]:
            raise Failure(f"new branch: {n} commits, hits on "
                          f"{[h[0][:12] for h in hits]}")
        code, out = _event_run(clone, event, tmp)
        if code != 1 or dirty[:12] not in out or old[:12] in out \
                or clean[:12] in out or PLANTED_SHORT in out:
            raise Failure(f"new branch via the event: exit {code}: {out!r}")


def check_an_annotated_tag_message_is_scanned():
    """A shape in an annotated tag message exits 1, reported by tag sha and line, not by text."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clone, old, tip = _clone_with_dirty_main(tmp)
        _sh(clone, "tag", "-a", "v9.9.7", "-m",
            f"Release\n\nValidated on {PLANTED_SHORT.lower()}", tip)
        tag = _sh(clone, "rev-parse", "v9.9.7")
        code, out = _event_run(clone, _created("refs/tags/v9.9.7", tag), tmp)
        if code != 1 or f"tag {tag[:12]} message line 3" not in out \
                or PLANTED_SHORT.lower() in out or old[:12] in out:
            raise Failure(f"dirty tag message: exit {code}: {out!r}")


def check_a_ref_creating_push_without_a_base_scans_only_the_peeled_tip():
    """Without a default branch to compare against, only the peeled tip commit is scanned, with a warning.

    Covered: a shallow clone, a clone without a remote, and a push that
    creates the default branch itself.
    """
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clone, old, tip = _clone_with_dirty_main(tmp)
        shallow = tmp / "shallow"
        _sh(tmp, "clone", "-q", "--depth", "1",
            f"file://{tmp / 'upstream'}", str(shallow))
        _sh(clone, "remote", "remove", "origin")
        for root in (clone, shallow):
            _sh(root, "tag", "-a", "v9.9.6", "-m", "Release", tip)
            tag = _sh(root, "rev-parse", "v9.9.6")
            rng, why = C.range_from_github_event(
                "push", _created("refs/tags/v9.9.6", tag), str(root))
            if rng != f"{tip}^!" or not why.startswith("WARNING"):
                raise Failure(f"{root.name}: {rng} ({why})")
            code, out = _event_run(root, _created("refs/tags/v9.9.6", tag),
                                   tmp)
            if code != 0 or "clean (1 commit message" not in out \
                    or "::warning::" not in out:
                raise Failure(f"{root.name}: exit {code}: {out!r}")
        # Creating the default branch itself: it cannot be its own base.
        again = tmp / "again"
        again.mkdir()
        clone2, _old, tip2 = _clone_with_dirty_main(again)
        rng, why = C.range_from_github_event(
            "push", _created("refs/heads/main", tip2), str(clone2))
        if rng != f"{tip2}^!" or not why.startswith("WARNING"):
            raise Failure(f"creating the default branch: {rng} ({why})")


def check_the_commit_msg_hook_refuses_and_accepts():
    """A real ``git commit`` with a short-form message fails in the hook, and a clean one is committed."""
    hook = REPO_ROOT / ".githooks" / "commit-msg"
    if not os.access(hook, os.X_OK):
        raise Failure(f"{hook} is missing or not executable")
    git = _git()
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"README.md": "x\n"})
        (root / "scripts").mkdir()
        for name in ("check_site_id_patterns.py",):
            (root / "scripts" / name).write_text(
                (HERE / name).read_text())
        (root / ".githooks").mkdir()
        (root / ".githooks" / "commit-msg").write_text(hook.read_text())
        os.chmod(root / ".githooks" / "commit-msg", 0o755)
        ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid",
                 "-c", "commit.gpgsign=false", "-c", "core.hooksPath=.githooks"]
        subprocess.run([git, "-C", str(root), "add", "-A"], check=True,
                       capture_output=True)
        bad = subprocess.run([git, "-C", str(root)] + ident +
                             ["commit", "-q", "-m",
                              f"perf: measured on {PLANTED_SHORT}"],
                             capture_output=True, text=True)
        if bad.returncode == 0:
            raise Failure("the hook let a short-form message through")
        good = subprocess.run([git, "-C", str(root)] + ident +
                              ["commit", "-q", "-m", "perf: measured"],
                              capture_output=True, text=True)
        if good.returncode != 0:
            raise Failure(f"the hook refused a clean message: {good.stdout}"
                          f"{good.stderr}")


def _png(chunks):
    """A minimal valid 1x1 PNG with extra ``(type, data)`` chunks after IHDR."""
    import struct
    import zlib

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    out = b"\x89PNG\r\n\x1a\n" + chunk(
        b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
    for kind, data in chunks:
        out += chunk(kind, data)
    return (out + chunk(b"IDAT", zlib.compress(b"\x00\x00")) +
            chunk(b"IEND", b""))


def _png_with_shape_in_base64():
    """Base64 of a valid PNG whose encoded text contains a planted shape.

    The bytes the shape decodes to go in a private chunk, aligned to a base64
    group so the encoder reproduces the shape. The image has no text chunk.
    """
    import base64
    encoded = PLANTED_ID + "AAA"                     # 12 base64 characters
    raw = base64.b64decode(encoded)
    prefix = _png([])[:33]                           # signature + IHDR
    # Chunk header (8 bytes) + padding must bring the raw bytes to a multiple
    # of 3 bytes from the start of the file, where base64 groups begin.
    pad = (-(len(prefix) + 8)) % 3
    png = _png([(b"prVt", b"\x00" * pad + raw)])
    text = base64.b64encode(png).decode("ascii")
    assert PLANTED_ID in text, "fixture: the shape did not land in the base64"
    return text


def _notebook(cells):
    """JSON text of an nbformat 4 notebook holding ``cells``."""
    return json.dumps({"cells": cells, "metadata": {}, "nbformat": 4,
                       "nbformat_minor": 5}, indent=1)


def _code_cell(source="x = 1\n", outputs=()):
    """A code cell with ``source`` and ``outputs``."""
    return {"cell_type": "code", "execution_count": 1, "metadata": {},
            "source": [source], "outputs": list(outputs)}


def _image_output(b64, mime="image/png"):
    """A display_data output holding an image and a text/plain entry."""
    return {"output_type": "display_data", "metadata": {},
            "data": {mime: b64, "text/plain": ["<Figure>"]}}


def check_a_notebook_image_payload_is_not_scanned_as_text():
    """A shape inside base64 image data, in an output or an attachment, does not fail a notebook.

    The same payload scanned as raw lines does match, which the check
    confirms first.
    """
    b64 = _png_with_shape_in_base64()
    body = _notebook([_code_cell(outputs=[_image_output(b64)])])
    if not any(rx.search(line) for rx, _why in C.COMPILED
               for line in body.splitlines()):
        raise Failure("fixture: the raw lines do not match, so this arm "
                      "would pass whether or not images are skipped")
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), {"nb.ipynb": body,
                                "attached.ipynb": _notebook([{
                                    "cell_type": "markdown", "metadata": {},
                                    "source": ["![x](attachment:fig.png)"],
                                    "attachments": {"fig.png": {
                                        "image/png": [b64]}}}])})
        code, out, _err = _run(["--root", str(root)], cwd=str(root))
        if code != 0:
            raise Failure(f"a shape occurring by chance inside base64 image "
                          f"data was flagged (exit {code}): {out!r}")


def check_a_notebook_shape_in_text_is_still_found():
    """A shape in notebook text or PNG text chunks is found and located by place.

    Covered: code and Markdown sources, stream and text/plain outputs, tEXt,
    zTXt and iTXt chunks, a payload that is not an image, and a notebook that
    is not JSON. A clean notebook is not flagged, the run exits 1, and the
    text is not quoted.
    """
    import base64
    import zlib
    clean_png = base64.b64encode(_png([])).decode("ascii")

    def png_b64(chunks):
        return base64.b64encode(_png(chunks)).decode("ascii")

    shape = PLANTED_ID.encode("ascii")
    cases = {
        "source.ipynb": [_code_cell(source=f"mesh = '{PLANTED_ID}.ply'\n")],
        "markdown.ipynb": [{"cell_type": "markdown", "metadata": {},
                            "source": ["intro\n", f"see {PLANTED_SHORT}\n"]}],
        "stream.ipynb": [_code_cell(outputs=[{
            "output_type": "stream", "name": "stdout",
            "text": ["loading\n", f"loaded {PLANTED_ID}\n"]}])],
        "plain.ipynb": [_code_cell(outputs=[{
            "output_type": "execute_result", "execution_count": 1,
            "metadata": {}, "data": {"text/plain": [f"'{PLANTED_ID}'"]}}])],
        "tEXt.ipynb": [_code_cell(outputs=[_image_output(
            png_b64([(b"tEXt", b"Title\0" + shape)]))])],
        "zTXt.ipynb": [_code_cell(outputs=[_image_output(
            png_b64([(b"zTXt", b"Title\0\0" + zlib.compress(shape))]))])],
        "iTXt.ipynb": [_code_cell(outputs=[_image_output(
            png_b64([(b"iTXt", b"Title\0\0\0en\0\0" + shape)]))])],
        "notpng.ipynb": [_code_cell(outputs=[_image_output(
            base64.b64encode(b"not an image " + shape).decode("ascii")
            + " " + PLANTED_ID)])],
        "clean.ipynb": [_code_cell(outputs=[_image_output(clean_png)])],
    }
    files = {name: _notebook(cells) for name, cells in cases.items()}
    files["broken.ipynb"] = "{ not json\n" + PLANTED_ID + "\n"
    with tempfile.TemporaryDirectory() as td:
        root = _repo(Path(td), files)
        hits = C.scan(C.tracked_files(str(root)), str(root))
        found = {p: n for p, n, _w in hits}
        for name in files:
            if name == "clean.ipynb":
                if name in found:
                    raise Failure(f"a clean notebook was flagged at "
                                  f"{found[name]}")
            elif name not in found:
                raise Failure(f"a shape in {name} was not caught")
        where = {"source.ipynb": "cells[0].source",
                 "stream.ipynb": "cells[0].outputs[0].text",
                 "tEXt.ipynb": '"image/png"] tEXt',
                 "iTXt.ipynb": '"image/png"] iTXt',
                 "broken.ipynb": 2}
        for name, want in where.items():
            got = found.get(name)
            if (got != want) if isinstance(want, int) else (want not in str(got)):
                raise Failure(f"{name}: hit reported at {got!r}, expected "
                              f"{want!r}")
        code, out, err = _run(["--root", str(root)], cwd=str(root))
        if code != 1:
            raise Failure(f"notebook hits exited {code}, not 1")
        if PLANTED_ID in out + err or PLANTED_SHORT in out + err:
            raise Failure("the report quoted the matching notebook text")


def check_a_usage_error_exits_2():
    """An unknown flag, two message modes, or a PATH with a message mode exits 2."""
    code, _out, _err = _run(["--nonsense"])
    if code != 2:
        raise Failure(f"expected exit 2 on an unrecognized flag, got {code}")
    code, _out, _err = _run(["--commits", "A..B", "--message-file", "m"])
    if code != 2:
        raise Failure(f"two message modes at once exited {code}, not 2")
    code, _out, _err = _run(["--commits", "A..B", "some/path.py"])
    if code != 2:
        raise Failure(f"a PATH with a message mode exited {code}, not 2")


CHECKS = [
    check_a_planted_catalog_identifier_is_found,
    check_a_planted_coordinate_field_is_found,
    check_a_site_shaped_FILENAME_is_found,
    check_the_patterns_are_case_insensitive,
    check_the_exit_code_is_1_on_a_hit_and_0_when_clean,
    check_git_failure_exits_2_and_never_reports_clean,
    check_an_unreadable_named_path_exits_2,
    check_one_line_with_both_shapes_is_reported_once,
    check_spice_text_kernels_are_read_as_text,
    check_the_inline_escape_hatch_exempts_one_line,
    check_allow_paths_exempts_a_named_file,
    check_the_report_never_prints_the_matching_text,
    check_the_checker_and_this_file_are_clean_with_no_exemptions,
    check_ordinary_text_does_not_match,
    check_the_short_form_is_found_in_contents_names_and_lower_case,
    check_the_short_form_has_no_false_positives_on_near_misses,
    check_allow_lines_exempts_exactly_its_lines_and_counts_them,
    check_allow_lines_entries_are_the_grandfathered_ones_only,
    check_a_commit_message_file_is_checked,
    check_a_commit_range_is_checked_and_only_that_range,
    check_the_github_event_range_is_new_commits_only,
    check_a_tag_push_on_main_does_not_scan_old_history,
    check_a_new_branch_push_scans_exactly_its_own_commits,
    check_an_annotated_tag_message_is_scanned,
    check_a_ref_creating_push_without_a_base_scans_only_the_peeled_tip,
    check_the_commit_msg_hook_refuses_and_accepts,
    check_a_notebook_image_payload_is_not_scanned_as_text,
    check_a_notebook_shape_in_text_is_still_found,
    check_a_usage_error_exits_2,
]


def main() -> int:
    """Run every check, print PASS or FAIL for each, and return 1 if any failed."""
    failed = 0
    for fn in CHECKS:
        try:
            fn()
        except SystemExit as exc:
            # _run catches argparse's SystemExit, so one reaching here is a
            # defect in the checker.
            failed += 1
            print(f"FAIL {fn.__name__}: escaped SystemExit({exc.code})")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}:\n  {exc}")
        else:
            print(f"PASS {fn.__name__}")
    print(f"\n[test_check_site_id_patterns] {len(CHECKS) - failed}/"
          f"{len(CHECKS)} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
