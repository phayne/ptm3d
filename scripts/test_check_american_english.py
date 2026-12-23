#!/usr/bin/env python3
"""Self-test for scripts/check_american_english.py. No pytest, no dependencies.

The cases run at import and print ok or FAIL each:

  * British spellings in Markdown and Python comments are reported, and
    ``cancellation``, ``analyses``, ``canceled`` and ``canceling`` are not.
  * Base64 image data in a notebook is not scanned (it contains ``GReY``),
    while the same bytes in a plain text file are reported.
  * Markdown and code cells, stream, text/plain, text/html and error outputs
    of a notebook are still read. Non-textual and unknown MIME bundles and
    data URIs are not, and an unparsable notebook is not raw-scanned.
  * The inline and block allow markers suppress only their lines, and the
    checker and this file are exempt.
  * Exit status: 0 clean, 1 on a hit, 2 on an unrecognized flag, 0 for
    --help, 3 when the tracked files cannot be listed. --exclude works in
    both spellings and with paths after it.

Usage:  python3 scripts/test_check_american_english.py

Exit 0 when every case holds, 1 otherwise. Under pytest,
``test_american_english_checker`` asserts the same result.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "check_american_english.py")

spec = importlib.util.spec_from_file_location("chk", TARGET)
chk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chk)

_fail = 0


def check(cond, what):
    """Print ok or FAIL for one case and count failures."""
    global _fail
    print(("ok:   " if cond else "FAIL: ") + what)
    if not cond:
        _fail += 1


def write(tmp, name, text):
    """Write ``text`` to ``tmp/name`` (creating directories) and return the path."""
    path = os.path.join(tmp, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def hits(path):
    """Matched words the checker reports for ``path``."""
    return [h[1] for h in chk.check(path)]


def notebook(cells):
    """JSON text of an nbformat 4 notebook holding ``cells``."""
    return json.dumps({"cells": cells, "metadata": {}, "nbformat": 4,
                       "nbformat_minor": 5}, indent=1)


def md_cell(source):
    """A Markdown cell with ``source``."""
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def code_cell(source, outputs=None):
    """A code cell with ``source`` and ``outputs``."""
    return {"cell_type": "code", "metadata": {}, "execution_count": 1,
            "source": source, "outputs": outputs or []}


# A base64 PNG prefix and a byte run that contains "GReY", which the rule
# for "grey" matches when the payload is scanned as text.
B64_WITH_GREY = (
    "iVBORw0KGgoAAAANSUhEUgAABdsAAAGHCAYAAABI74s6AAAAOXRFWHRTb2Z0d2FyZQBN"
    "YXRwbG90bGliIHZlcnNpb24zLjcuNSwgaHR0cH"
    "vDyurZeemymEI4EqXLZe2ZjOStkrfC61SfACrGReYZMCj6b0BZKIhi"
    "cmiaIH8P3DevZrDyGy6c5SDvYVtu8XJn6aWu0XRKEgrEYExeej9VTmDQWKxVdTD3"
)

tmp = tempfile.mkdtemp(prefix="ae_selftest_")

# --- 1. plain text ----------------------------------------------------------
p = write(tmp, "clean.md", "The color of the gray sphere, normalized.\n")
check(hits(p) == [], "a clean markdown file reports nothing")

p = write(tmp, "dirty.md", "The colour of the grey sphere.\n")
check(sorted(h.lower() for h in hits(p)) == ["colour", "grey"],
      "a British spelling in markdown is reported")

p = write(tmp, "behaviour.py", "# legacy behaviour is normalised here\n")
check(sorted(h.lower() for h in hits(p)) == ["behaviour", "normalised"],
      "British spellings in a Python comment are reported")

# --- 2. words that are ALREADY American -------------------------------------
p = write(tmp, "correct.md",
          "Cancellation keeps both L's. These analyses are plural.\n"
          "The run was canceled and is not canceling again.\n")
check(hits(p) == [],
      "`cancellation` and `analyses` are NOT flagged (already American)")

# --- 3. notebooks: the base64 regression ------------------------------------
nb = notebook([code_cell(
    ["import matplotlib.pyplot as plt\n", "plt.plot([1, 2, 3])\n"],
    [{"output_type": "display_data", "metadata": {},
      "data": {"image/png": B64_WITH_GREY,
               "text/plain": ["<Figure size 640x480 with 1 Axes>"]}}])])
p = write(tmp, "nb_image.ipynb", nb)
check(hits(p) == [],
      "base64 image/png payload containing 'GReY' is NOT reported")
check("GReY" in B64_WITH_GREY,
      "  (guard: the payload really does contain the byte run that fired)")

# The same bytes in a plain text file are reported, so the case above tests
# the notebook parser and not a weak rule.
p_raw = write(tmp, "payload.txt", B64_WITH_GREY + "\n")
check(len(hits(p_raw)) > 0,
      "  (guard: those same bytes DO fire when not parsed as a notebook)")

# --- 4. notebooks: the scanner must still read ------------------------------
p = write(tmp, "nb_md.ipynb",
          notebook([md_cell(["# Colour and behaviour\n"])]))
check(sorted(h.lower() for h in hits(p)) == ["behaviour", "colour"],
      "British spelling in a markdown cell IS reported")

p = write(tmp, "nb_code.ipynb",
          notebook([code_cell(["# normalise the flux\n", "x = 1\n"])]))
check([h.lower() for h in hits(p)] == ["normalise"],
      "British spelling in a code cell comment IS reported")

p = write(tmp, "nb_stream.ipynb", notebook([code_cell(
    ["print('x')\n"],
    [{"output_type": "stream", "name": "stdout",
      "text": ["computing the colour scale\n"]}])]))
check([h.lower() for h in hits(p)] == ["colour"],
      "British spelling PRINTED in a stream output IS reported")

p = write(tmp, "nb_plain.ipynb", notebook([code_cell(
    ["r\n"],
    [{"output_type": "execute_result", "execution_count": 1, "metadata": {},
      "data": {"text/plain": ["Run(mesh centred at origin)"]}}])]))
check([h.lower() for h in hits(p)] == ["centred"],
      "British spelling in a text/plain result IS reported")

p = write(tmp, "nb_err.ipynb", notebook([code_cell(
    ["boom\n"],
    [{"output_type": "error", "ename": "ValueError",
      "evalue": "unrecognised body", "traceback": ["  colour failed\n"]}])]))
check(sorted(h.lower() for h in hits(p)) == ["colour", "unrecognised"],
      "British spelling in an error output IS reported")

# --- 5. notebooks: non-textual and embedded payloads stay out ---------------
p = write(tmp, "nb_pdf.ipynb", notebook([code_cell(
    ["f\n"],
    [{"output_type": "display_data", "metadata": {},
      "data": {"application/pdf": B64_WITH_GREY}}])]))
check(hits(p) == [], "application/pdf payload is not scanned")

p = write(tmp, "nb_unknown_mime.ipynb", notebook([code_cell(
    ["f\n"],
    [{"output_type": "display_data", "metadata": {},
      "data": {"application/vnd.plotly.v1+json": B64_WITH_GREY}}])]))
check(hits(p) == [],
      "an unknown output MIME type defaults to NOT scanned")

p = write(tmp, "nb_datauri.ipynb", notebook([code_cell(
    ["f\n"],
    [{"output_type": "display_data", "metadata": {},
      "data": {"text/html": [
          '<img src="data:image/png;base64,' + B64_WITH_GREY + '">']}}])]))
check(hits(p) == [],
      "a base64 data URI inside text/html is stripped before scanning")

p = write(tmp, "nb_html.ipynb", notebook([code_cell(
    ["f\n"],
    [{"output_type": "display_data", "metadata": {},
      "data": {"text/html": ["<b>the colour scale</b>"]}}])]))
check([h.lower() for h in hits(p)] == ["colour"],
      "  (guard: real prose in text/html IS still reported)")

# --- 6. an unparsable notebook is skipped, not raw-scanned -----------------
p = write(tmp, "nb_broken.ipynb", "{not json at all " + B64_WITH_GREY)
check(hits(p) == [],
      "an unparseable .ipynb is not raw-scanned (no base64 false positives)")

# --- 7. escape hatches ------------------------------------------------------
p = write(tmp, "inline.md", "the colour scale  <!-- american-english: allow -->\n")
check(hits(p) == [], "an inline allow marker suppresses the line")

p = write(tmp, "block.md",
          "colour one\n"
          "<!-- american-english: allow-begin -->\n"
          "colour two\ncolour three\n"
          "<!-- american-english: allow-end -->\n"
          "colour four\n")
check(len(hits(p)) == 2, "allow-begin/allow-end suppresses only the block")

check(chk.check(TARGET) == [],
      "the checker exempts its own rule table")

# This file's fixtures are British spellings, so it must be exempt.
check(chk.check(os.path.abspath(__file__)) == [],
      "the checker exempts this self-test's fixtures")

# --- 8. exit codes (the checker run as a subprocess) ------------------------
clean = write(tmp, "exit_clean.md", "color, gray, normalized\n")
dirty = write(tmp, "exit_dirty.md", "colour\n")
rc_clean = subprocess.run([sys.executable, TARGET, clean],
                          capture_output=True).returncode
rc_dirty = subprocess.run([sys.executable, TARGET, dirty],
                          capture_output=True).returncode
check(rc_clean == 0, f"exit code is 0 on a clean tree (got {rc_clean})")
check(rc_dirty != 0,
      f"exit code is NON-ZERO when a British spelling is present "
      f"(got {rc_dirty})")

out = subprocess.run([sys.executable, TARGET, dirty], capture_output=True)
check(b"colour" in out.stdout and out.returncode == 1,
      "the run that PRINTS a hit also FAILS (prints and returns 0 is the bug)")

# --- 9. the argument parser is strict --------------------------------------
# --help prints usage and an unrecognized flag exits 2. Neither may be taken
# for a PATH and reported clean.
out = subprocess.run([sys.executable, TARGET, "--help"], capture_output=True)
check(out.returncode == 0 and b"usage:" in out.stdout,
      f"--help prints usage and exits 0 (got {out.returncode})")
check(b"check_american_english: clean" not in out.stdout,
      "--help does not report a verdict on a file called '--help'")

out = subprocess.run([sys.executable, TARGET, "--bogus"], capture_output=True)
check(out.returncode == 2,
      f"an unrecognized flag exits 2, not 0 (got {out.returncode})")
check(b"usage:" in out.stderr and b"--bogus" in out.stderr,
      "an unrecognized flag prints usage naming the flag")
check(b"check_american_english: clean" not in out.stdout,
      "an unrecognized flag never reports a clean tree")

# --exclude in both spellings. Both files are under the excluded directory,
# so nothing is scanned and the exit status is 0.
rc = subprocess.run([sys.executable, TARGET, "--exclude", os.path.dirname(dirty),
                     clean, dirty], capture_output=True).returncode
check(rc == 0, f"--exclude <dir> still excludes (got {rc})")
rc = subprocess.run([sys.executable, TARGET,
                     "--exclude=" + os.path.dirname(dirty), clean, dirty],
                    capture_output=True).returncode
check(rc == 0, f"--exclude=<dir> still excludes (got {rc})")

# Flags and paths interleaved, which parse_intermixed_args accepts.
out = subprocess.run([sys.executable, TARGET, clean, "--exclude", "nowhere/",
                      dirty], capture_output=True)
check(out.returncode == 1 and b"colour" in out.stdout,
      f"a PATH after --exclude's value is still a path, not a usage error "
      f"(got {out.returncode})")

# --- 10. "I could not look" is not "nothing to find" ------------------------
# Outside a repository the default scan exits 3 and says nothing was
# checked. Inside one, the same call lists the tracked tree.
norepo = tempfile.mkdtemp()
out = subprocess.run([sys.executable, TARGET], cwd=norepo, capture_output=True)
check(out.returncode == 3,
      f"a whole-tree scan where git cannot answer exits 3, not 0 "
      f"(got {out.returncode})")
check(b"clean" not in out.stdout,
      "a run that could not list the tracked files never reports a clean tree")
check(b"NOTHING was checked" in out.stderr,
      "...and says so, in the message, not only in the exit code")

# tracked_files reads the process working directory, so change into the
# repository and restore the directory afterward.
repo = os.path.dirname(HERE)
_was = os.getcwd()
try:
    os.chdir(repo)
    listed = chk.tracked_files()
except chk.GitUnavailable as exc:               # pragma: no cover
    listed = []
    print(f"note: {repo} is not a usable checkout here ({exc})")
finally:
    os.chdir(_was)
check(len(listed) > 100
      and "scripts/check_american_english.py" in listed,
      f"from a real checkout the same call lists the tracked tree, including "
      f"the checker itself (got {len(listed)} file(s))")

# --exclude does not turn a failed tree listing into exit 0. (An explicit
# path list emptied by --exclude exits 0, section 9.)
out = subprocess.run([sys.executable, TARGET, "--exclude", ""], cwd=norepo,
                     capture_output=True)
check(out.returncode == 3,
      f"--exclude does not turn a failed tree listing into a pass "
      f"(got {out.returncode})")

if _fail == 0:
    print("\nALL AMERICAN-ENGLISH CHECKER TESTS PASSED")
else:
    print(f"\n{_fail} AMERICAN-ENGLISH CHECKER TEST(S) FAILED")


def test_american_english_checker():
    """Every case above held (the result for pytest).

    The cases run at import, and ``sys.exit`` is called only under
    ``__main__``, because a SystemExit during collection aborts a pytest
    session.
    """
    assert _fail == 0, f"{_fail} American-English checker self-test(s) failed"


if __name__ == "__main__":
    sys.exit(1 if _fail else 0)
