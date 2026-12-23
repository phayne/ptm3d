#!/usr/bin/env python3
"""Tests that no term on a local deny list appears in the tracked tree.

Some identifiers, coordinates and region names are kept out of the repository.
The terms live in a local JSON file outside the repository,
``~/.ptm3d/sensitive_identifiers.json`` (or ``$PTM3D_SENSITIVE_IDENTIFIERS``),
so this file never contains them. Every file ``git ls-files`` lists is checked
by name, and every file whose suffix is not in BINARY_SUFFIXES is also read as
text. Further checks plant terms in throwaway git repositories to confirm that
the scanner finds a term in contents, in a file name, in a coordinate written
with fewer decimals, and in SPICE text kernels, that it skips binary kernels
and untracked files, and that the files in KNOWN_BENIGN stay unreported.
Without a readable list every check is a SKIP. Run directly, the script
prints PASS, SKIP or FAIL per check and exits 1 if any check failed, 0
otherwise. This file is itself scanned, so it holds no real or example values.

List format::

    {
      "schema": "ptm3d.sensitive_identifiers/1",
      "note": "...",
      "literals":   ["EXACT-STRING", ...],
      "regexes":    ["PATTERN", ...],
      "allow_paths": ["some/tracked/file.txt"]
    }

``literals`` are matched case-insensitively as substrings and ``regexes`` with
``re.IGNORECASE``. A file in ``allow_paths`` is exempt from every term, for
example a data table whose digits coincide with a listed coordinate. Prefer
KNOWN_BENIGN for a single investigated near-miss.

Run directly::

    python3 src/python/tests/test_tracked_tree_hygiene.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

#: git binary for listing tracked files and building the throwaway repositories.
#: A nonzero exit from ``ls-files`` makes the checks skip, not pass.
GIT = "/Library/Developer/CommandLineTools/usr/bin/git"

SCHEMA = "ptm3d.sensitive_identifiers/1"

#: Suffixes whose contents are never read (their names are still checked).
#: This limits cost only, and every listed suffix is a gap in coverage. SPICE
#: ``.tf`` and ``.tpc`` kernels are text and must not be added. The binary
#: kernels ``.bsp`` and ``.bpc`` are listed.
BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".bsp", ".bpc",
    ".bin", ".fits", ".ply", ".vtk", ".obj", ".h5", ".hdf5", ".npy", ".npz",
    ".tif", ".tiff", ".zip", ".gz", ".ico", ".icns", ".woff", ".woff2",
}

#: Fewest decimals in a derived short form of a listed coordinate. A shorter
#: spelling is not a substring of the listed one, so it needs its own pattern.
#: Fewer than three decimals would match ordinary numbers in tracked files.
SHORT_FORM_MIN_DECIMALS = 3

#: Tracked files with investigated near-misses, mapped to the reason they are
#: benign. test_the_known_benign_files_stay_unreported asserts that none is
#: reported, so a change to the matching rules fails here rather than prompting
#: an edit of the file. Unlike ``allow_paths``, an entry exempts nothing.
KNOWN_BENIGN = {
    "docs/figures/architecture.svg": (
        "Two text-anchor coordinates share their first three decimals with a "
        "listed latitude and then diverge -- arithmetic coincidence in a "
        "generated drawing. Measured 2026-09-05; it is why the derived short "
        "forms are guarded by a digit boundary instead of being matched loosely."
    ),
    "scripts/property_maps/lookup_face_at_site.py": (
        "The usage example in the module docstring carries a latitude and "
        "longitude that sit close to a listed site but are NOT it. "
        "⛔ RULED BENIGN BY PAUL, 2026-09-06, verbatim: \"not the same site\". "
        "Do NOT scrub it, and do not add a numeric-PROXIMITY rule that would "
        "flag it -- the derived short forms deliberately match spellings of the "
        "same number, not neighborhoods of it."
    ),
}


class Skip(unittest.SkipTest):
    """A check that cannot run here, as distinct from one that failed.

    Derived from ``unittest.SkipTest`` so that pytest reports it as a skip.
    """


def deny_list_path():
    """Return the deny-list path.

    This is ``$PTM3D_SENSITIVE_IDENTIFIERS`` if set, else
    ``~/.ptm3d/sensitive_identifiers.json``.
    """
    override = os.environ.get("PTM3D_SENSITIVE_IDENTIFIERS", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".ptm3d" / "sensitive_identifiers.json"


def load_deny_list():
    """Return ``(literals, regexes, allow_paths)`` from the deny list.

    Raises :class:`Skip` if the file is missing, is not JSON, has another
    schema, or lists no literals and no regexes.
    """
    target = deny_list_path()
    if not target.is_file():
        raise Skip(f"there is no local identifier list at {target}, so there "
                   f"is nothing to check the tracked tree against; see this "
                   f"file's docstring for its shape")
    try:
        payload = json.loads(target.read_text())
    except (OSError, ValueError) as exc:
        raise Skip(f"{target} could not be read as JSON ({exc})")
    if payload.get("schema") != SCHEMA:
        raise Skip(f"{target} declares schema {payload.get('schema')!r} and "
                   f"this check reads {SCHEMA!r}")
    literals = [str(x) for x in payload.get("literals", []) if str(x).strip()]
    regexes = [str(x) for x in payload.get("regexes", []) if str(x).strip()]
    allow = {str(x) for x in payload.get("allow_paths", [])}
    if not literals and not regexes:
        raise Skip(f"{target} lists no identifiers")
    return literals, regexes, allow


def tracked_files(root=REPO_ROOT):
    """Return every path ``git ls-files`` lists under ``root``.

    Raises :class:`Skip` if git is missing or fails.
    """
    if not Path(GIT).exists():                            # pragma: no cover
        raise Skip(f"the working git binary is not at {GIT}")
    result = subprocess.run([GIT, "-C", str(root), "ls-files", "-z"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise Skip(f"git could not list the tracked files in {root}: "
                   f"{result.stderr.strip()}")
    return [name for name in result.stdout.split("\0") if name]


_DECIMAL = re.compile(r"-?(\d+)\.(\d+)$")


def short_form_patterns(literals, min_decimals=SHORT_FORM_MIN_DECIMALS):
    """Derive patterns for shorter spellings of each listed decimal coordinate.

    For each literal of the form ``[-]digits.digits`` with more than
    ``min_decimals`` decimals, the spellings are the value truncated and
    rounded (``%.Nf``) to every N from ``min_decimals`` to one less than its
    own decimal count. Its full spelling is not included, since it is already
    matched as a literal. The sign is dropped. A match must not be preceded by
    a digit or a point nor followed by a digit, so a longer number that begins
    with the same digits is not a hit.

    Parameters
    ----------
    literals : iterable of str
        Deny-list literals. Non-decimal entries are ignored.
    min_decimals : int, optional
        Fewest decimals in a derived spelling. Default SHORT_FORM_MIN_DECIMALS.

    Returns
    -------
    list of tuple
        ``(label, compiled regex)``, label ``"<literal> (short form)"``.
    """
    out = []
    for term in literals:
        match = _DECIMAL.fullmatch(str(term).strip())
        if not match:
            continue
        whole, frac = match.group(1), match.group(2)
        if len(frac) <= min_decimals:
            continue                       # nothing shorter left to derive
        full = whole + "." + frac
        # Every spelling has fewer decimals than the literal. Rounding may
        # carry into the integer part, which is still the same value.
        spellings = set()
        for places in range(min_decimals, len(frac)):
            spellings.add(whole + "." + frac[:places])            # truncated
            spellings.add(("%." + str(places) + "f") % float(full))  # rounded
        # Sorted so the pattern is the same on every run. The digit guards
        # already make the alternation order irrelevant to matching.
        alternation = "|".join(re.escape(s) for s in
                               sorted(spellings, key=lambda s: (-len(s), s)))
        out.append((f"{term} (short form)",
                    re.compile(r"(?<![\d.])(?:" + alternation + r")(?!\d)")))
    return out


def scan(root=REPO_ROOT, literals=(), regexes=(), allow=()):
    """Scan the tracked files under ``root`` for deny-list terms.

    Every tracked name is checked, including files whose contents are not
    read. Contents are read as text unless the suffix is in BINARY_SUFFIXES or
    decoding fails. Hits report the term, not the matching text, so a failure
    message does not repeat the identifier.

    Parameters
    ----------
    root : Path, optional
        Repository root. Default REPO_ROOT.
    literals, regexes : sequence of str, optional
        Deny-list terms. Short forms are derived from ``literals``.
    allow : collection of str, optional
        Tracked paths skipped entirely.

    Returns
    -------
    list of tuple
        ``(path, line number, term)``. Line number 0 means the file name.

    Raises
    ------
    Skip
        If a regex does not compile or git cannot list the files.
    """
    folded = [(term, term.lower()) for term in literals]
    compiled = []
    for pattern in regexes:
        try:
            compiled.append((pattern, re.compile(pattern, re.IGNORECASE)))
        except re.error as exc:
            # Skip rather than drop the pattern, which would pass with one term
            # left unchecked.
            raise Skip(f"{deny_list_path()}: the pattern {pattern!r} does not "
                       f"compile ({exc}); this check cannot run until it does")
    compiled += short_form_patterns(literals)

    hits = []
    for name in tracked_files(root):
        if name in allow:
            continue
        low_name = name.lower()
        for term, needle in folded:
            if needle in low_name:
                hits.append((name, 0, term))
        for pattern, rx in compiled:
            if rx.search(name):
                hits.append((name, 0, pattern))

        path = root / name
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        lowered = text.lower()
        if not (any(needle in lowered for _term, needle in folded)
                or any(rx.search(text) for _pattern, rx in compiled)):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            low = line.lower()
            for term, needle in folded:
                if needle in low:
                    hits.append((name, number, term))
            for pattern, rx in compiled:
                if rx.search(line):
                    hits.append((name, number, pattern))
    return hits


def _throwaway_repo(tmp):
    """Initialize a git repository at ``tmp``, or raise :class:`Skip`."""
    setup = subprocess.run([GIT, "init", "-q", str(tmp)],
                           capture_output=True, text=True)
    if setup.returncode != 0:                             # pragma: no cover
        raise Skip(f"git init failed: {setup.stderr.strip()}")


def _add_all(tmp):
    """Stage every file in the throwaway repository so that ``git ls-files`` lists it."""
    subprocess.run([GIT, "-C", str(tmp), "add", "-A"],
                   capture_output=True, text=True, check=True)


def test_no_sensitive_identifier_is_in_the_tracked_tree():
    """No deny-list term appears in any tracked file name or text content outside ``allow_paths``.

    The failure message lists up to 40 hits by file, line and term.
    """
    literals, regexes, allow = load_deny_list()
    hits = scan(REPO_ROOT, literals, regexes, allow)
    if hits:
        shown = "\n".join(
            f"    {name}  (in the FILE NAME, matched: {term!r})" if number == 0
            else f"    {name}:{number}  (matched: {term!r})"
            for name, number, term in hits[:40])
        more = ("\n    ... and %d more" % (len(hits) - 40)) if len(hits) > 40 else ""
        raise AssertionError(
            f"{len(hits)} sensitive identifier(s) are in the TRACKED tree.\n"
            f"These terms are kept out of this repository on purpose; see "
            f"{deny_list_path()} for the list and the reason.\n"
            f"{shown}{more}\n"
            f"Remove them, or -- if a hit is arithmetic coincidence in a data "
            f"file -- add that path to 'allow_paths' in the list, with a note "
            f"saying why.")


def test_the_check_can_actually_fail():
    """A planted literal in a tracked file is found and a clean file is not.

    ``allow_paths`` exempts the planted file.
    """
    literals, regexes, _allow = load_deny_list()
    term = literals[0] if literals else None
    if term is None:
        raise Skip("the list has no literal term to plant")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _throwaway_repo(tmp)
        planted = tmp / "note.md"
        planted.write_text(f"a comment mentioning {term} in passing\n")
        (tmp / "clean.md").write_text("nothing to see here\n")
        _add_all(tmp)

        hits = scan(tmp, literals, regexes, set())
        assert any(name == "note.md" for name, _n, _t in hits), (
            "the scanner did not find a term planted in a tracked file; it "
            "cannot fail, so its passing says nothing")
        assert not any(name == "clean.md" for name, _n, _t in hits), (
            "the scanner flagged a file with none of the terms in it")

        # The allow list must exempt the file it names.
        exempted = scan(tmp, literals, regexes, {"note.md"})
        assert not any(name == "note.md" for name, _n, _t in exempted), (
            "allow_paths did not exempt the file it names")


def test_a_file_NAME_carrying_a_term_is_found():
    """A ``.ply`` whose name contains a literal is reported at line 0.

    A generically named one is not.
    The ``.ply`` contents are never read, so only the name check can find it.
    Skips when no literal is a legal file-name fragment.
    """
    literals, regexes, _allow = load_deny_list()
    # Use a term that is already a legal file-name fragment, unchanged, so the
    # assertion matches the planted name on any local list.
    usable = [t for t in literals
              if t and re.fullmatch(r"[A-Za-z0-9._-]+", str(t))]
    if not usable:
        raise Skip("no term in the list is a legal file-name fragment on its "
                   "own, so none can be planted in a name without altering it")
    term = usable[0]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _throwaway_repo(tmp)
        named = f"mesh_{term}_R3km.ply"
        (tmp / named).write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
        (tmp / "mesh_generic_R3km.ply").write_bytes(b"ply\n")
        _add_all(tmp)

        hits = scan(tmp, literals, regexes, set())
        assert any(name == named and number == 0
                   for name, number, _t in hits), (
            "a tracked file NAMED after a forbidden term was not reported. Its "
            "contents are clean and its suffix is one this check never opens, "
            "so nothing else in this suite can see it")
        assert not any(name == "mesh_generic_R3km.ply" for name, _n, _t in hits), (
            "a generically named file of the same kind was reported; the name "
            "check is matching something other than the term")


def test_a_coordinate_written_SHORT_is_found_and_a_longer_number_is_not():
    """A listed coordinate shortened to three decimals is found.

    Truncated to three decimals it is found in contents and in a file name,
    rounded to three decimals in contents.
    A longer number that begins with the same three decimals is not reported
    by a short-form pattern. The values are built from the list at run time.
    Skips when every multi-decimal literal already has its three-decimal form
    listed.
    """
    literals, regexes, _allow = load_deny_list()
    listed = {str(t).strip() for t in literals}

    def _shortenable(t):
        """True for a decimal literal with more than three decimals.

        Its three-decimal truncation must not itself be listed.
        A listed short form would be found by the plain literal matcher, and
        the test would then pass without the derived patterns.
        """
        match = _DECIMAL.fullmatch(str(t).strip())
        if not match or len(match.group(2)) <= SHORT_FORM_MIN_DECIMALS:
            return False
        short = match.group(1) + "." + match.group(2)[:SHORT_FORM_MIN_DECIMALS]
        return short not in listed and ("-" + short) not in listed

    sources = [t for t in literals if _shortenable(t)]
    if not sources:
        raise Skip("every multi-decimal coordinate in the list already carries "
                   "its own short form as a literal, so this arm could not "
                   "tell the derived patterns from the plain ones")
    term = sources[0]
    match = _DECIMAL.fullmatch(str(term).strip())
    whole, frac = match.group(1), match.group(2)
    short = whole + "." + frac[:SHORT_FORM_MIN_DECIMALS]
    # The same coordinate rounded with %.3f, which differs from the truncation
    # when the fourth decimal is 5 or more.
    rounded = ("%." + str(SHORT_FORM_MIN_DECIMALS) + "f") % float(whole + "." + frac)
    # A different number that starts with the same three decimals: each later
    # digit is shifted by 5, so it cannot equal the literal.
    tail = "".join(str((int(c) + 5) % 10) for c in frac[SHORT_FORM_MIN_DECIMALS:])
    coincidence = short + (tail or "5")
    assert coincidence != str(term).strip().lstrip("-"), (
        "the negative control was built equal to the term itself")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _throwaway_repo(tmp)
        (tmp / "short.md").write_text(f"the site sits near {short}S in the map\n")
        (tmp / "rounded.md").write_text(f"printed with %.3f it is {rounded}\n")
        (tmp / "coincidence.svg").write_text(f'<text x="{coincidence}"/>\n')
        (tmp / ("site_" + short + "S_R3km.txt")).write_text("nothing here\n")
        _add_all(tmp)
        hits = scan(tmp, literals, regexes, set())

    assert any(name == "short.md" for name, _n, _t in hits), (
        f"a coordinate TRUNCATED to {SHORT_FORM_MIN_DECIMALS} decimals was not "
        f"found; the list carries the long spelling and the short one is not a "
        f"substring of it")
    assert any(name == "rounded.md" for name, _n, _t in hits), (
        f"a coordinate ROUNDED to {SHORT_FORM_MIN_DECIMALS} decimals was not "
        f"found. That is the spelling `%.3f` produces, so it is the commoner "
        f"one; a truncation-only rule looks straight past it")
    assert any(name.startswith("site_") and number == 0
               for name, number, _t in hits), (
        "the short form was not matched in a file NAME, which is where it "
        "actually appeared in the case that prompted this")
    # Only short-form hits count here. The plain literal matcher is an
    # unbounded substring search and may match this file through a listed
    # three-decimal literal.
    assert not any(name == "coincidence.svg" and "short form" in str(term)
                   for name, _n, term in hits), (
        "a longer number that merely begins with the same three decimals was "
        "reported BY A DERIVED SHORT FORM. That is arithmetic coincidence, it "
        "is already present in this repository twice, and flagging it would "
        "make the check unusable")


def test_the_known_benign_files_stay_unreported():
    """No KNOWN_BENIGN file present in the checkout is reported by the scanner.

    A failure means the matching rules changed and should be fixed, not the
    file. The message carries each file's recorded reason. Skips when none of
    the files is present.
    """
    literals, regexes, allow = load_deny_list()
    present = {name: why for name, why in KNOWN_BENIGN.items()
               if (REPO_ROOT / name).is_file()}
    if not present:
        raise Skip("none of the known-benign files is in this checkout")
    hits = [h for h in scan(REPO_ROOT, literals, regexes, allow)
            if h[0] in present]
    if hits:
        by_file = {}
        for name, number, term in hits:
            by_file.setdefault(name, []).append((number, term))
        report = "\n".join(
            f"  {name}: {len(v)} hit(s) -- "
            + ", ".join(("the FILE NAME" if n == 0 else f"line {n}") + f" ({t!r})"
                        for n, t in v[:5])
            + f"\n    RULING: {present[name]}"
            for name, v in by_file.items())
        raise AssertionError(
            "a file that was already investigated and ruled benign is being "
            "reported again. The matching rules changed; fix them rather than "
            "the file.\n" + report)


def test_a_spice_text_kernel_is_read():
    """A literal inside ``.tf`` and ``.tpc`` text kernels is found by content.

    Inside ``.bsp`` and ``.bpc`` it is not.
    """
    literals, regexes, _allow = load_deny_list()
    term = literals[0] if literals else None
    if term is None:
        raise Skip("the list has no literal term to plant")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _throwaway_repo(tmp)
        for name in ("frames.tf", "constants.tpc"):
            (tmp / name).write_text(f"\\begindata\nCOMMENT = '{term}'\n")
        (tmp / "ephemeris.bsp").write_bytes(term.encode() + b"\x00\xff")
        (tmp / "orientation.bpc").write_bytes(term.encode() + b"\x00\xff")
        _add_all(tmp)
        hits = scan(tmp, literals, regexes, set())

    found = {name for name, number, _t in hits if number > 0}
    assert "frames.tf" in found and "constants.tpc" in found, (
        f"a term inside a SPICE text kernel was not read; found {sorted(found)}")
    assert "ephemeris.bsp" not in found and "orientation.bpc" not in found, (
        "a binary SPICE kernel was opened as text; the suffix list is a cost "
        "control and the binary siblings must stay on it")


def test_the_untracked_working_tree_is_not_scanned():
    """In a throwaway repository, a literal in an untracked file produces no hit.

    Local overlays and run directories inside a checkout may hold the terms.
    """
    literals, regexes, _allow = load_deny_list()
    term = literals[0] if literals else None
    if term is None:
        raise Skip("the list has no literal term to plant")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _throwaway_repo(tmp)
        (tmp / "tracked.md").write_text("clean\n")
        _add_all(tmp)
        (tmp / "untracked.md").write_text(f"{term}\n")
        assert not scan(tmp, literals, regexes, set()), (
            "an UNTRACKED file was reported; the boundary is the tracked tree")


CHECKS = [
    test_no_sensitive_identifier_is_in_the_tracked_tree,
    test_the_check_can_actually_fail,
    test_a_file_NAME_carrying_a_term_is_found,
    test_a_coordinate_written_SHORT_is_found_and_a_longer_number_is_not,
    test_the_known_benign_files_stay_unreported,
    test_a_spice_text_kernel_is_read,
    test_the_untracked_working_tree_is_not_scanned,
]


def main():
    """Run every check, print PASS, SKIP or FAIL and a summary.

    Returns 1 if any check failed, else 0.
    """
    failed = skipped = 0
    for check in CHECKS:
        try:
            check()
        except Skip as exc:
            skipped += 1
            print(f"SKIP {check.__name__}: {exc}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {check.__name__}:\n  {exc}")
        else:
            print(f"PASS {check.__name__}")
    total = len(CHECKS)
    print(f"\n[test_tracked_tree_hygiene] {total - failed - skipped}/{total} "
          f"passed, {skipped} skipped, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
