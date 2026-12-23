#!/usr/bin/env python3
"""Check the repository for British spellings in prose, comments and UI text.

PTM3D is written in American English: documentation, tutorials, code comments,
docstrings and anything a user can see. This checker reports a British
spelling (``RULES``) anywhere in a text file, except where the British form is
the correct text:

1. ``ALLOW``, a table of (path suffix, substring) pairs for external strings
   (OGC WKT unit names, quoted paper titles) and for code identifiers that
   cannot be renamed without breaking callers or saved data.
2. The end-of-line marker ``american-english: allow`` on the line.
3. Lines between ``american-english: allow-begin`` and
   ``american-english: allow-end`` markers, for documentation that quotes the
   spellings it forbids (in Markdown, inside an HTML comment).

This file and its self-test are not scanned: the rule table and the test
fixtures are lists of British spellings. Binary and SPICE kernel extensions,
third_party/ and the SPICE data directories are skipped. Jupyter notebooks are
parsed as JSON and only cell sources and textual outputs are read, because
base64 image data matches these patterns by chance. A notebook that cannot be
parsed is reported on stderr and not scanned.

A word that is correct in American English must never enter ``RULES``:
``cancellation`` keeps its double L, and ``analyses`` is the plural of
``analysis``.

Usage::

    python3 scripts/check_american_english.py            # whole tracked tree
    python3 scripts/check_american_english.py PATH ...   # specific paths
    python3 scripts/check_american_english.py --exclude docs/tutorials/notebooks/

Exit status: 0 clean (also when --exclude removes every PATH named), 1 when a
British spelling is found, 2 on a usage error such as an unrecognized flag,
and 3 when the default scan has nothing to scan (git could not list the
tracked files, listed none, or --exclude removed them all).
``scripts/test_check_american_english.py`` tests these cases.
"""

import argparse
import json
import os
import re
import subprocess
import sys

# --- the rule table ---------------------------------------------------------
# (regex, suggestion). Each regex is matched case-insensitively between word
# boundaries. Most include \w* on either side, so they match inflections too.
RULES = [
    # -our -> -or
    (r"\w*colour\w*", "color"),
    (r"\w*behaviour\w*", "behavior"),
    (r"\w*favour\w*", "favor"),
    (r"\w*flavour\w*", "flavor"),
    (r"\w*honour\w*", "honor"),
    (r"\w*labour\w*", "labor"),
    (r"\w*neighbour\w*", "neighbor"),
    (r"\w*vapour\w*", "vapor"),
    (r"\w*odour\w*", "odor"),
    (r"\w*armour\w*", "armor"),
    (r"\w*endeavour\w*", "endeavor"),
    (r"(rigour|vigour|humour|rumour|harbour|savour|clamour|splendour|candour"
     r"|ardour|fervour|valour|tumour|parlour)s?", "-or"),
    # -re -> -er
    (r"\w*centre\w*", "center"),
    (r"\w*metres?", "meter"),
    (r"\w*litres?", "liter"),
    (r"\w*fibre\w*", "fiber"),
    (r"(theatre|calibre|sombre|sceptre|spectre|lustre|meagre|manoeuvre)\w*",
     "-er"),
    # -ise / -isation / -yse -> -ize / -ization / -yze
    # `optimis` takes a lookahead so that "optimistic", which is correct
    # American English, does not match. The verb forms still do.
    (r"\w*(normalis|initialis|optimis(?=e|ed|es|ing|ation|er|ers)"
     r"|minimis|maximis|summaris|recognis"
     r"|organis|discretis|parameteris|visualis|utilis|stabilis|synchronis"
     r"|serialis|randomis|quantis|linearis|penalis|prioritis|standardis"
     r"|specialis|generalis|centralis|modularis|vectoris|factoris|digitis"
     r"|sanitis|authoris|itemis|criticis|magnetis|ionis|equalis|idealis"
     r"|localis|globalis|regularis|rasteris|memoris|systematis|tokenis"
     r"|vaporis|harmonis|homogenis|customis|finalis|formalis|mobilis"
     r"|modernis|neutralis|oxidis|popularis|pressuris|publicis|scrutinis"
     r"|sterilis|symbolis|theoris|verbalis|marginalis|apologis|legitimis"
     r"|characteris(?=e|ed|es|ing|ation)|realis(?=e|ed|es|ing)"
     r"|polaris(?=e|ed|es|ing|ation)|emphasis(?=e|ed|es|ing)"
     r"|synthesis(?=e|ed|es|ing)|hypothesis(?=e|ed|es|ing))\w*", "-ize"),
    # `analyses` is excluded: it is the plural of `analysis`. Only the verb
    # forms are British.
    (r"\w*(analyse(?!s)|analysed|analysing|analyser|paralys(e(?!s)|ed|ing)"
     r"|catalys(e(?!s)|ed|ing)|hydrolys(e(?!s)|ed|ing))\w*", "-yze"),
    # doubled consonant before a suffix
    (r"\w*(modelling|modelled|modeller|labelling|labelled|labeller"
     r"|cancelling|cancelled|travelling|travelled|traveller|signalling"
     r"|signalled|fuelling|fuelled|levelling|levelled|totalling|totalled"
     r"|counselling|counselled|channelling|channelled|dialling|dialled)", "one L"),
    # single consonant where American doubles it
    (r"(fulfil|fulfils|fulfilment|instal|skilful|skilfully|wilful|wilfully"
     r"|enrol|enrols|enrolment|appal|appals|distil|distils|instil|instils)",
     "double L"),
    # -gue / -ce / misc
    (r"\w*artefact\w*", "artifact"),
    (r"\w*catalogue\w*", "catalog"),
    (r"analogues?", "analog"),
    (r"(defence|offence|pretence|licence|practise|practised|practising)s?",
     "-nse / -ice"),
    (r"programmes?", "program"),
    (r"orientat(ed|es|ing|e)", "oriented / orient"),
    (r"\w*grey\w*", "gray"),
    (r"(aluminium|sulphur|sulphide|sulphate|sulphuric|sulphurous|caesium)\w*",
     "US element name"),
    (r"(storey|storeys|plough|ploughed|ploughing|draught|draughts|kerb|kerbs"
     r"|tyre|tyres|gaol|aeroplane|jewellery|pyjamas|gramme|grammes|cheque"
     r"|cheques|chequered|connexion|inflexion|cypher)", "US spelling"),
    (r"(judgement|acknowledgement|ageing|enquiry|enquiries|enquire|sceptic"
     r"|sceptical|scepticism|mould|moulded|moulding|smoulder|smouldering)s?",
     "US spelling"),
    (r"(whilst|amongst|spelt|learnt|dreamt|leapt)", "US usage"),
]

_COMPILED = [(re.compile(r"\b(?:" + pat + r")\b", re.IGNORECASE), hint)
             for pat, hint in RULES]

# --- exceptions ----------------------------------------------------------------
# (path suffix, substring that must appear on the line, why).
# A line matches an entry only if BOTH the path and the substring match, so an
# allowlist entry cannot accidentally silence an unrelated hit in the same file.
ALLOW = [
    # OGC WKT and EPSG spell the SI base unit "metre". GDAL and other tools
    # parse these strings, so they stay as written.
    ("gui/gui_core/data_exporter.py", 'UNIT["metre",1]',
     "OGC WKT unit name"),
    ("src/python/ptm_cog.py", 'UNIT["metre",1]',
     "OGC WKT unit name"),
    # Quoted titles from the cited literature.
    ("docs/appendix-d-exosphere-model.md", "Murphy, D.M. & Koop",
     "quoted paper title"),
    ("docs/appendix-d-exosphere-model-full.md", "Murphy, D.M. & Koop",
     "quoted paper title"),
    # Code identifiers. Renaming these would break callers or saved data.
    ("src/cpp/gpu/bvh_gpu_pool.cpp", "honourPause",
     "function identifier; never renamed"),
    ("gui/gui_core/data_exporter.py", "self._cancelled",
     "attribute identifier; never renamed"),
    ("gui/gui_panels/visualization_panel.py", "was_cancelled",
     "local identifier; never renamed"),
    ("src/python/radiation_exchange_schematic.py", "centre_window",
     "local identifier; never renamed"),
    ("src/python/tests/test_results_api.py", "test_same_geometry_in_metres",
     "test function identifier; never renamed"),
    ("src/python/tests/test_results_api.py", "test_forced_mesh_units_are_honoured",
     "test function identifier; never renamed"),
]

INLINE_ALLOW = "american-english: allow"
BLOCK_BEGIN = "american-english: allow-begin"
BLOCK_END = "american-english: allow-end"

# This file (its rule table) and its self-test (its fixtures) are lists of
# British spellings, so they are not scanned.
SELF_EXEMPT = {
    os.path.abspath(__file__),
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "test_check_american_english.py"),
}

SKIP_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".ttf", ".zip",
    ".bin", ".fits", ".npy", ".npz", ".mp4", ".gz",
    # SPICE kernels and other binary/vendor data
    ".bsp", ".bpc", ".tpc", ".tls", ".bds", ".tf", ".ti", ".tsc", ".tm",
}

SKIP_PREFIXES = ("third_party/", "data/spice/", "data/kernels/")


class GitUnavailable(RuntimeError):
    """git could not list the tracked files, so the default scan cannot run.

    ``main`` turns this into exit status 3, which is distinct from a clean
    result.
    """


def tracked_files():
    """Every tracked file at or below the current directory.

    The CommandLineTools git is tried first, then ``git`` on PATH, because on
    some macOS machines ``/usr/bin/git`` is a shim that exits 1.

    Returns
    -------
    list of str
        Tracked paths at or below the current directory, relative to it (the
        whole tree when run from the repository root). May be empty.

    Raises
    ------
    GitUnavailable
        If no candidate git ran successfully. The message holds what each
        one reported.
    """
    attempts = []
    for git in ("/Library/Developer/CommandLineTools/usr/bin/git", "git"):
        try:
            out = subprocess.check_output([git, "ls-files"],
                                          stderr=subprocess.PIPE)
        except OSError as exc:
            attempts.append(f"{git}: {exc}")
            continue
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or b"").decode(errors="replace").strip()
            attempts.append(f"{git}: exit {exc.returncode}"
                            + (f" ({detail.splitlines()[0]})" if detail else ""))
            continue
        return [p for p in out.decode().split("\n") if p]
    raise GitUnavailable("; ".join(attempts) or "no git binary was tried")


def walk(paths):
    """Yield each file path, and every file under each directory path.

    ``.git`` and ``__pycache__`` directories are not entered.
    """
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
                for n in names:
                    yield os.path.join(root, n)
        else:
            yield p


def allowed(path, line):
    """True if ``ALLOW`` or the inline marker exempts this line of ``path``."""
    for suffix, needle, _why in ALLOW:
        if path.endswith(suffix) and needle in line:
            return True
    return INLINE_ALLOW in line


# --- notebooks --------------------------------------------------------------
# A notebook carries base64 image data on single lines, in which these
# patterns match by chance (`...SfACrGReYZMCj...` contains `grey`), and such
# hits move each time the figure is redrawn. Only the text a person wrote or
# the kernel printed is read. Output MIME types are listed as textual, so any
# other bundle (image/webp, application/vnd.plotly.v1+json) is not scanned.
TEXTUAL_MIME = ("text/plain", "text/html", "text/markdown", "text/latex")

# text/html can carry <img src="data:image/png;base64,...">, so data URIs are
# removed from the textual bundles too.
_DATA_URI = re.compile(r"data:[\w.+-]+/[\w.+-]+;base64,[A-Za-z0-9+/=\s]*")


def _as_lines(value):
    """Lines of an nbformat text field, stored as one string or a list of strings.

    Any other value gives an empty list.
    """
    if isinstance(value, str):
        return value.split("\n")
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, str):
                out.extend(item.split("\n"))
        return out
    return []


def notebook_lines(text):
    """Text lines of a notebook, in file order.

    Yields cell sources, stream outputs, the ``TEXTUAL_MIME`` entries of
    execute_result and display_data outputs (data URIs removed), and the name,
    value and traceback of error outputs. A British spelling a notebook prints
    is a hit.

    Parameters
    ----------
    text : str
        Contents of the .ipynb file.

    Yields
    ------
    str
        One line of text.

    Raises
    ------
    ValueError
        If the text is not JSON (json.JSONDecodeError) or has no ``cells``.
    """
    nb = json.loads(text)
    if not isinstance(nb, dict) or "cells" not in nb:
        raise ValueError("not an nbformat notebook")
    for cell in nb.get("cells", []):
        if not isinstance(cell, dict):
            continue
        for line in _as_lines(cell.get("source")):
            yield line
        for out in cell.get("outputs", []) or []:
            if not isinstance(out, dict):
                continue
            kind = out.get("output_type")
            if kind == "stream":
                for line in _as_lines(out.get("text")):
                    yield line
            elif kind in ("execute_result", "display_data"):
                data = out.get("data") or {}
                for mime in TEXTUAL_MIME:
                    if mime in data:
                        for line in _as_lines(data[mime]):
                            yield _DATA_URI.sub("", line)
            elif kind == "error":
                yield str(out.get("ename", ""))
                yield str(out.get("evalue", ""))
                for line in _as_lines(out.get("traceback")):
                    yield line


def _number_against_source(lines, raw):
    """Approximate raw-file line numbers for text taken from a notebook.

    nbformat writes each source line as its own JSON string on its own file
    line, so the JSON-escaped text is searched for in the raw file. The search
    only moves forward, because notebook order is file order. A blank line, or
    one that cannot be found, gets line number 0.

    Parameters
    ----------
    lines : list of str
        Output of :func:`notebook_lines`.
    raw : str
        Contents of the .ipynb file.

    Returns
    -------
    list of tuple
        ``(line number, line)`` for each entry of ``lines``.
    """
    raw_lines = raw.split("\n")
    out, ptr = [], 0
    for line in lines:
        lineno = 0
        if line.strip():
            needle = json.dumps(line)[1:-1]
            for i in range(ptr, len(raw_lines)):
                if needle in raw_lines[i]:
                    lineno, ptr = i + 1, i
                    break
        out.append((lineno, line))
    return out


def check(path):
    """British spellings in one file.

    Parameters
    ----------
    path : str
        File to scan.

    Returns
    -------
    list of tuple
        ``(line number, matched word, suggestion, first 120 characters of
        the stripped line)``, each distinct word once per line. Empty for this
        file and its self-test, skipped extensions and prefixes, a file that
        cannot be opened, a file with a NUL byte in its first 4096
        characters, and a notebook that cannot be parsed.
    """
    if os.path.abspath(path) in SELF_EXEMPT:
        return []
    if os.path.splitext(path)[1].lower() in SKIP_EXTENSIONS:
        return []
    norm = path.replace(os.sep, "/")
    if any(norm.startswith(p) or ("/" + p) in norm for p in SKIP_PREFIXES):
        return []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except (OSError, UnicodeError):
        return []
    if "\x00" in text[:4096]:          # binary payload with a text extension
        return []

    if norm.endswith(".ipynb"):
        try:
            lines = list(notebook_lines(text))
        except (ValueError, json.JSONDecodeError) as exc:
            # A raw scan would report base64 matches, so the notebook is
            # reported on stderr and skipped. The exit status is unaffected.
            print(f"{norm}: cannot parse as a notebook ({exc}); NOT scanned",
                  file=sys.stderr)
            return []
        numbered = _number_against_source(lines, text)
    else:
        numbered = list(enumerate(text.split("\n"), 1))

    found = []
    in_block = False
    for lineno, line in numbered:
        if BLOCK_BEGIN in line:
            in_block = True
            continue
        if BLOCK_END in line:
            in_block = False
            continue
        if in_block or allowed(norm, line):
            continue
        # Repeats are removed on the exact text, so "Cancelled" and
        # "cancelled" on one line are reported separately.
        seen = set()
        for rx, hint in _COMPILED:
            for m in rx.finditer(line):
                if m.group(0) in seen:
                    continue
                seen.add(m.group(0))
                found.append((lineno, m.group(0), hint, line.strip()[:120]))
    return found


def _parser():
    """The command-line parser."""
    p = argparse.ArgumentParser(
        prog="check_american_english.py",
        description="Report British spellings in prose, comments and UI text.",
        epilog="Exit status: 0 clean, 1 British spelling(s) found, 2 usage "
               "error, 3 the tracked-file list could not be obtained (git "
               "failed, or reported no tracked files) so NOTHING was scanned. "
               "A path that begins with '-' must be given after '--'.")
    p.add_argument("paths", nargs="*", metavar="PATH",
                   help="files or directories to check "
                        "(default: every git-tracked file)")
    p.add_argument("--exclude", action="append", default=[], metavar="PREFIX",
                   help="skip ARGUMENTS whose path starts with PREFIX; "
                        "repeatable. Applied to the argument list, NOT to the "
                        "files found inside a directory argument -- so it "
                        "filters the default whole-tracked-tree scan, and it "
                        "cannot exclude a subdirectory of a PATH you name")
    return p


def main(argv):
    """Scan the named paths or the tracked tree and return the exit status."""
    # argparse exits 2 on an unrecognized flag, so a mistyped flag is never
    # taken for a path. parse_intermixed_args accepts flags and paths in any
    # order (`a.py --exclude docs/ b.py`), which parse_args would reject.
    args = _parser().parse_intermixed_args(argv[1:])
    excludes = args.exclude
    # The default scan is the whole tracked tree. Failing to list it is exit
    # status 3, distinct from a clean result.
    if args.paths:
        paths = args.paths
        scanning_tracked_tree = False
    else:
        scanning_tracked_tree = True
        try:
            paths = tracked_files()
        except GitUnavailable as exc:
            print(f"check_american_english: FAILED TO RUN -- the tracked-file "
                  f"list could not be obtained, so NOTHING was checked. "
                  f"git said: {exc}", file=sys.stderr)
            return 3
        if not paths:
            print("check_american_english: FAILED TO RUN -- git listed no "
                  "tracked files, so NOTHING was checked. Run this from inside "
                  "the checkout, or name the paths to scan.", file=sys.stderr)
            return 3
    if excludes:
        paths = [p for p in paths
                 if not any(p.replace(os.sep, "/").startswith(x)
                            for x in excludes if x)]
    if not paths:
        # --exclude removed every path. For PATHs named on the command line
        # that is the caller's choice (exit 0). For the default scan nothing
        # was checked (exit 3).
        if scanning_tracked_tree:
            print("check_american_english: FAILED TO RUN -- --exclude removed "
                  "every tracked file, so NOTHING was checked.", file=sys.stderr)
            return 3
        print("check_american_english: no files to check "
              "(--exclude removed every path named)", file=sys.stderr)
        return 0
    total = 0
    for path in sorted(set(walk(paths))):
        for lineno, word, hint, line in check(path):
            total += 1
            print(f"{path}:{lineno}: '{word}' -> {hint}\n    {line}")
    if total:
        print(f"\n{total} British spelling(s) found. PTM3D uses American "
              f"English in docs, comments, docstrings and user-visible text.")
        print("If a hit is correct as written (a quoted title, an external "
              "format literal, a code identifier), add it to ALLOW in "
              "scripts/check_american_english.py or put "
              f"'{INLINE_ALLOW}' on the line.")
        return 1
    print("check_american_english: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
