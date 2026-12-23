#!/usr/bin/env python3
"""Refuse the shape of a private site identifier in the tracked tree.

PTM3D is used on sites whose identifiers, coordinates and region names are
not published with the model. ``src/python/tests/test_tracked_tree_hygiene.py``
checks the tree against a deny list of the actual terms, kept outside the
repository (``~/.ptm3d/sensitive_identifiers.json``), and skips on a machine
without that list, which includes every CI runner. This check carries no
identifiers, only their shapes, so it runs anywhere:

* the catalog form: a fixed three-character prefix, one to three letters of
  region code, and two to four digits.
* the file-name form: an underscore, a southern latitude in degrees between
  80 and 90 with three decimals, ``S``, and an underscore.
* the short form: a two-letter prefix, a zero and two digits, with no letter
  or digit before it and no digit after it.

Matching ignores case. Neither the patterns nor this file contain a real
identifier, coordinate or place name. The check is weaker than the deny list:
it cannot see a bare region code, an unprefixed site number or a northern
coordinate. Run the deny-list check too on a machine that has the list::

    python3 src/python/tests/test_tracked_tree_hygiene.py

The same shapes are checked in commit messages, which the tree scan cannot
see:

* ``--commits RANGE`` scans the message of every commit in a git revision
  range (``BASE..HEAD``).
* ``--github-event`` derives the range from the GitHub Actions event (the pull
  request's commits, or the push's ``before..after``), so CI scans only new
  commits. A push that creates a ref scans the commits not already on the
  default branch, or, if the clone cannot tell, the pushed commit alone with a
  warning. The message of an annotated tag in a push is scanned too.
* ``--message-file FILE`` scans one message before it is committed, as
  ``.githooks/commit-msg`` does.

A Jupyter notebook is parsed as JSON and every string in it is scanned,
except the base64 data of ``image/png``, ``image/jpeg`` and ``image/gif``
entries, where short shapes occur by chance. Of an image, only its text
metadata is scanned (PNG text chunks, JPEG comment and application segments,
GIF comment and application blocks). A notebook that is not valid JSON, or an
image entry that does not decode as its format, is scanned as plain text. A
notebook hit is reported by its place in the notebook (cell, output, field,
line).

Usage::

    python3 scripts/check_site_id_patterns.py            # whole tracked tree
    python3 scripts/check_site_id_patterns.py PATH ...   # specific paths
    python3 scripts/check_site_id_patterns.py --commits origin/main..HEAD
    python3 scripts/check_site_id_patterns.py --github-event   # in CI
    python3 scripts/check_site_id_patterns.py --message-file .git/COMMIT_EDITMSG

Exit 0 clean, 1 on a hit, and 2 on a usage error or when the tracked file
list, a named file, the message file, the GitHub event or the commit range
cannot be read.
``scripts/test_check_site_id_patterns.py`` tests these cases, including that
this file does not match its own patterns.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import os
import re
import subprocess
import sys
import zlib

# --- the patterns -----------------------------------------------------------
# Shapes only: nothing here names a site, a coordinate or a region. Actual
# terms belong on the local deny list, which is not in this repository. The
# patterns are narrow so that ordinary text does not match.
PATTERNS = [
    (
        r"A03[A-Z]{1,3}[0-9]{2,4}",
        "a landing-site catalog identifier (prefix + region code + number)",
    ),
    (
        r"_8[0-9]\.[0-9]{3}S_",
        "a site-mesh filename's high-southern-latitude coordinate field",
    ),
    # No letter or digit may precede it and no digit may follow it, so it does
    # not match inside a longer word, number or run of base64 text. An
    # underscore does not block a match, so a "<tag>_" or "_<tag>" file-name
    # field is caught.
    (
        r"(?<![A-Za-z0-9])MP0[0-9]{2}(?![0-9])",
        "a short landing-site identifier (MP prefix + zero + two digits)",
    ),
]

#: Lines exempt by content, keyed on ``(path, sha256 of the stripped line)``.
#: A hash keeps the identifier out of this table, and keying on content means
#: an entry stops applying once its line is edited. The table is empty: fix the
#: text instead of adding an entry. The whole-tree scan names stale entries.
ALLOW_LINES: dict[tuple[str, str], str] = {}


def line_key(path, line):
    """The ``ALLOW_LINES`` key ``(path with / separators, sha256 hex)`` for one line."""
    return (path.replace(os.sep, "/"),
            hashlib.sha256(line.strip().encode("utf-8")).hexdigest())

#: Files exempt by path, each with its reason. The table is empty. This file
#: and its self-test are scanned like any other: a regex for a shape does not
#: have the shape (a character class follows each fixed part), and the
#: self-test assembles its shaped strings at run time.
ALLOW_PATHS: dict[str, str] = {}

#: Suffixes whose contents are not read. The path of such a file is still
#: checked, because a mesh or matrix named after its site is a likely way an
#: identifier is committed. ``.tf`` and ``.tpc`` are absent, unlike in the
#: table of ``src/python/tests/test_tracked_tree_hygiene.py``: SPICE text
#: kernels are text, and a frame kernel can define a site-fixed frame.
BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".bsp", ".bpc",
    ".bin", ".fits", ".ply", ".vtk", ".obj", ".h5", ".hdf5", ".npy", ".npz",
    ".tif", ".tiff", ".zip", ".gz", ".ico", ".icns", ".woff", ".woff2",
}

#: Marker that exempts the line it is on, for a coincidental match in text
#: that must stay. There is no marker for a path: a file whose name carries
#: one of these shapes has to be renamed.
INLINE_ALLOW = "site-id-shape: allow"

#: Case-insensitive, as is the deny list in ``test_tracked_tree_hygiene.py``,
#: so a lowercased file name or fixture key is caught in CI too.
COMPILED = [(re.compile(p, re.IGNORECASE), why) for p, why in PATTERNS]


class GitUnavailable(RuntimeError):
    """The tracked file list could not be obtained (exit status 2)."""


def tracked_files(root="."):
    """Every tracked path in the repository at ``root``.

    ``PTM3D_GIT`` names the git binary if set. Otherwise the CommandLineTools
    git is tried first, then ``git`` on PATH, because on some macOS machines
    ``/usr/bin/git`` is a shim that exits 1, as it does outside a repository.

    Parameters
    ----------
    root : str, optional
        Repository directory. Default the current directory.

    Returns
    -------
    list of str
        Tracked paths relative to ``root``, never empty.

    Raises
    ------
    GitUnavailable
        If no candidate git listed at least one file.
    """
    override = os.environ.get("PTM3D_GIT", "").strip()
    candidates = [override] if override else [
        "/Library/Developer/CommandLineTools/usr/bin/git", "git"]
    problems = []
    for git in candidates:
        try:
            out = subprocess.run([git, "-C", root, "ls-files", "-z"],
                                 capture_output=True, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            problems.append(f"{git}: {exc}")
            continue
        names = [n for n in out.stdout.decode("utf-8", "replace").split("\0")
                 if n]
        if not names:
            problems.append(f"{git}: listed no tracked files")
            continue
        return names
    raise GitUnavailable(
        "could not list the tracked files, so this check has nothing to scan "
        "and will NOT report clean: " + "; ".join(problems))


#: Line number ``check()`` reports for a hit in the file's own path.
PATH_LINE = 0


class Unreadable(RuntimeError):
    """A path was named but could not be read (exit status 2)."""


def check(path, root=".", grandfathered=None):
    """Hits in one file's path and contents.

    The path is always checked, and reported as line ``PATH_LINE``. Contents
    are not read for a ``BINARY_SUFFIXES`` file or a file that is not UTF-8.
    A notebook is scanned through :func:`notebook_text`. Only the place and
    the shape that matched are returned, never the matching text, because CI
    logs are public.

    Parameters
    ----------
    path : str
        File path relative to ``root``.
    root : str, optional
        Repository directory. Default the current directory.
    grandfathered : list, optional
        If given, receives the ``ALLOW_LINES`` key of every exempted line.

    Returns
    -------
    list of tuple
        ``(line, why)``. ``line`` is an int for a text file and a string
        naming the place for a notebook. At most one hit per line.

    Raises
    ------
    Unreadable
        If the file cannot be opened.
    """
    hits = []
    normalized = path.replace(os.sep, "/")
    for rx, why in COMPILED:
        if rx.search(normalized):
            hits.append((PATH_LINE, f"{why}, in the file's own NAME"))
            break

    full = os.path.join(root, path) if root != "." else path
    if os.path.splitext(path)[1].lower() in BINARY_SUFFIXES:
        return hits
    try:
        with open(full, "r", encoding="utf-8") as handle:
            text = handle.read()
    except UnicodeDecodeError:
        # Not text. The path was checked above.
        return hits
    except OSError as exc:
        raise Unreadable(f"{path} could not be read ({exc})") from exc
    if os.path.splitext(path)[1].lower() == ".ipynb":
        pieces = notebook_text(text)
        if pieces is not None:
            for where, piece in pieces:
                for number, why in _check_lines(path, piece, grandfathered):
                    hits.append((f"{where} line {number}", why))
            return hits
        # Not valid JSON: scan it as plain text, line by line, as below.
    hits.extend(_check_lines(path, text, grandfathered))
    return hits


def _check_lines(path, text, grandfathered):
    """``[(line number, why), ...]`` for the lines of one piece of text.

    Lines carrying ``INLINE_ALLOW`` or listed in ``ALLOW_LINES`` are skipped,
    and each line is reported at most once.
    """
    hits = []
    for number, line in enumerate(text.splitlines(), start=1):
        if INLINE_ALLOW in line:
            continue
        for rx, why in COMPILED:
            if rx.search(line):
                key = line_key(path, line)
                if key in ALLOW_LINES:
                    # Exempt. The caller counts these and reports the number.
                    if grandfathered is not None:
                        grandfathered.append(key)
                    break
                # One report per line, even when several patterns match.
                hits.append((number, why))
                break
    return hits


# --- Jupyter notebooks ---------------------------------------------------------

#: Output and attachment entries whose value is a base64-encoded image. Only
#: the image's text metadata is scanned (``image_text``), because long base64
#: text contains these short shapes by chance.
IMAGE_MIMES = {"image/png", "image/jpeg", "image/gif"}


def _join(value):
    """A notebook string field: one string, or a list of line strings."""
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "".join(value)
    return value if isinstance(value, str) else None


def notebook_text(text):
    """Every piece of text in a notebook, with its place.

    Every string value and every dictionary key is returned, except the value
    of an ``IMAGE_MIMES`` entry, for which the text metadata of the image is
    returned instead (or the value itself if it does not decode as that
    image).

    Parameters
    ----------
    text : str
        Contents of the .ipynb file.

    Returns
    -------
    list of tuple or None
        ``(where, text)``, where ``where`` is a path into the JSON with
        zero-based indices (``notebook.cells[3].outputs[0].data["text/plain"]``).
        None if ``text`` is not a JSON object, so the caller scans the raw
        lines.
    """
    try:
        nb = json.loads(text)
    except ValueError:
        return None
    if not isinstance(nb, dict):
        return None
    pieces = []

    def walk(node, where):
        if isinstance(node, str):
            pieces.append((where, node))
        elif isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, f"{where}[{i}]")
        elif isinstance(node, dict):
            for key, value in node.items():
                here = (f"{where}.{key}" if key.isidentifier()
                        else f"{where}[{json.dumps(key)}]")
                pieces.append((f"{here} (key)", key))
                payload = _join(value) if key in IMAGE_MIMES else None
                if payload is None:
                    walk(value, here)
                    continue
                found = image_text(key, payload)
                if found is None:
                    # Not decodable as the image it claims to be: scan it as
                    # text.
                    pieces.append((here, payload))
                else:
                    for label, chunk in found:
                        pieces.append((f"{here} {label}", chunk))

    walk(nb, "notebook")
    return pieces


def image_text(mime, payload):
    """The text metadata in one base64-encoded image.

    PNG: the ``tEXt``, ``zTXt`` and ``iTXt`` chunks (keyword and text,
    decompressed where compressed). JPEG: comment (``COM``) and application
    (``APPn``) segments before the start of scan, which carry EXIF and XMP
    text. GIF: comment and application extension blocks. Pixel data is not
    returned.

    Parameters
    ----------
    mime : str
        One of ``IMAGE_MIMES``. Any value other than PNG or JPEG is parsed as
        GIF.
    payload : str
        Base64 text, whitespace allowed.

    Returns
    -------
    list of tuple or None
        ``(label, text)`` per metadata block, or None if the payload does not
        decode as that format.

    Raises
    ------
    zlib.error
        A PNG compressed text chunk does not inflate.
    """
    try:
        data = base64.b64decode("".join(payload.split()), validate=True)
    except (binascii.Error, ValueError):
        return None
    try:
        if mime == "image/png":
            return _png_text(data)
        if mime == "image/jpeg":
            return _jpeg_text(data)
        return _gif_text(data)
    except (IndexError, ValueError, UnicodeDecodeError):
        return None


def _png_text(data):
    """``[(chunk type, text)]`` of the text chunks of a PNG.

    Raises ValueError if malformed, zlib.error if a compressed chunk does not
    inflate.
    """
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    found, pos = [], 8
    while pos < len(data):
        if pos + 8 > len(data):
            raise ValueError("truncated PNG chunk header")
        length = int.from_bytes(data[pos:pos + 4], "big")
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if len(body) != length:
            raise ValueError("truncated PNG chunk")
        pos += 12 + length
        name = kind.decode("latin-1")
        if kind == b"tEXt":
            keyword, _, value = body.partition(b"\0")
            found.append((name, (keyword + b"\n" + value).decode("latin-1")))
        elif kind == b"zTXt":
            keyword, _, rest = body.partition(b"\0")
            value = zlib.decompress(rest[1:])
            found.append((name, (keyword + b"\n" + value).decode("latin-1")))
        elif kind == b"iTXt":
            keyword, _, rest = body.partition(b"\0")
            compressed = rest[0]
            language, _, rest = rest[2:].partition(b"\0")
            translated, _, value = rest.partition(b"\0")
            if compressed:
                value = zlib.decompress(value)
            found.append((name, "\n".join(
                part.decode("utf-8", "replace")
                for part in (keyword, language, translated, value))))
        elif kind == b"IEND":
            break
    return found


def _jpeg_text(data):
    """``[(label, text)]`` of the COM and APPn segments of a JPEG. Raises ValueError if malformed."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    found, pos = [], 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            raise ValueError("bad JPEG marker")
        marker = data[pos + 1]
        if marker == 0xDA:               # start of scan: pixel data follows
            break
        length = int.from_bytes(data[pos + 2:pos + 4], "big")
        if length < 2:
            raise ValueError("bad JPEG segment length")
        body = data[pos + 4:pos + 2 + length]
        if marker == 0xFE or 0xE0 <= marker <= 0xEF:
            label = "COM" if marker == 0xFE else f"APP{marker - 0xE0}"
            found.append((label, body.decode("latin-1")))
        pos += 2 + length
    return found


def _gif_text(data):
    """``[(label, text)]`` of the comment and application blocks of a GIF. Raises ValueError if malformed."""
    if data[:6] not in (b"GIF87a", b"GIF89a"):
        raise ValueError("not a GIF")
    found = []
    flags = data[10]
    pos = 13 + (3 * 2 ** ((flags & 7) + 1) if flags & 0x80 else 0)

    def blocks(p):
        """Concatenated GIF data sub-blocks from ``p`` and the offset after them."""
        out = bytearray()
        while data[p]:
            out += data[p + 1:p + 1 + data[p]]
            p += 1 + data[p]
        return bytes(out), p + 1

    while pos < len(data):
        tag = data[pos]
        if tag == 0x3B:                  # trailer
            break
        if tag == 0x21:                  # extension
            label = data[pos + 1]
            body, pos = blocks(pos + 2)
            if label in (0xFE, 0xFF):    # comment, application
                found.append(("comment" if label == 0xFE else "application",
                              body.decode("latin-1")))
        elif tag == 0x2C:                # image descriptor
            flags = data[pos + 9]
            pos += 10 + (3 * 2 ** ((flags & 7) + 1) if flags & 0x80 else 0)
            _pixels, pos = blocks(pos + 1)   # skip the LZW code size byte
        else:
            raise ValueError("bad GIF block")
    return found


def redact(text):
    """``text`` with every matching span replaced by ``<site-id>``.

    Used to print a path whose name matched, so the identifier stays out of
    the log and the rest of the path still locates the file.
    """
    for rx, _why in COMPILED:
        text = rx.sub("<site-id>", text)
    return text


def scan(paths, root=".", grandfathered=None):
    """Hits over the given paths, in sorted path order.

    Parameters
    ----------
    paths : iterable of str
        Paths relative to ``root``. Paths in ``ALLOW_PATHS`` are skipped.
    root : str, optional
        Repository directory. Default the current directory.
    grandfathered : list, optional
        If given, receives the ``ALLOW_LINES`` key of every exempted line.

    Returns
    -------
    list of tuple
        ``(path, line, why)``, as from :func:`check`.

    Raises
    ------
    Unreadable
        If a path cannot be opened.
    """
    hits = []
    for path in sorted(set(paths)):
        if path in ALLOW_PATHS:
            continue
        for number, why in check(path, root, grandfathered):
            hits.append((path, number, why))
    return hits


# --- commit messages ---------------------------------------------------------

#: The hash git reports for "no commit": the ``before`` of a push that created
#: a ref. There is no range to scan from it.
NULL_SHA = "0" * 40


class RangeUnavailable(RuntimeError):
    """The commits to scan could not be listed. Never a pass."""


def _git_candidates():
    """git binaries to try: ``PTM3D_GIT`` if set, else CommandLineTools git, then ``git``."""
    override = os.environ.get("PTM3D_GIT", "").strip()
    return [override] if override else [
        "/Library/Developer/CommandLineTools/usr/bin/git", "git"]


def _git(args, root="."):
    """stdout of the first git that runs ``args``. Raises RangeUnavailable if none does."""
    problems = []
    for git in _git_candidates():
        try:
            out = subprocess.run([git, "-C", root] + args,
                                 capture_output=True, check=True)
        except OSError as exc:
            problems.append(f"{git}: {exc}")
            continue
        except subprocess.CalledProcessError as exc:
            err = exc.stderr.decode("utf-8", "replace").strip()
            problems.append(f"{git}: exit {exc.returncode}: {err}")
            continue
        return out.stdout.decode("utf-8", "replace")
    raise RangeUnavailable("; ".join(problems))


def message_lines(text):
    """The lines git would store for a message being edited.

    ``#`` comment lines become empty lines (so line numbers match the
    editor), and everything from the ``--verbose`` scissors line on is
    dropped, as git's default cleanup does. Those lines name the branch and
    the changed files, which the tree scan covers.
    """
    kept = []
    for line in text.splitlines():
        if line.startswith("# ------------------------ >8"):
            break
        if line.startswith("#"):
            kept.append("")          # keep numbering aligned with the editor
            continue
        kept.append(line)
    return kept


def check_message(lines):
    """``[(line number, why), ...]`` for the lines of one commit message.

    Unlike a file, a message has no inline exemption: it is reworded instead.
    """
    hits = []
    for number, line in enumerate(lines, start=1):
        for rx, why in COMPILED:
            if rx.search(line):
                hits.append((number, why))
                break
    return hits


def scan_commits(rev_range, root="."):
    """Hits in the messages of the commits in a revision range.

    A bare sha is not one commit: ``git rev-list SHA`` lists everything
    reachable from it, so use ``SHA^!``. Merge commits are included, because
    GitHub's merge message carries the branch name.

    Parameters
    ----------
    rev_range : str or list of str
        One ``git rev-list`` argument (``A..B``, ``A^!``) or a list of them
        (``[TIP, "^BASE"]``).
    root : str, optional
        Repository directory. Default the current directory.

    Returns
    -------
    n_commits : int
        Number of commits scanned.
    hits : list of tuple
        ``(sha, line number, why)``.

    Raises
    ------
    RangeUnavailable
        If git cannot list the range or read a message.
    """
    revs = list(rev_range) if isinstance(rev_range, (list, tuple)) \
        else [rev_range]
    try:
        shas = _git(["rev-list"] + revs + ["--"], root).split()
    except RangeUnavailable as exc:
        raise RangeUnavailable(
            f"could not list the commits in {rev_range!r}, so this check has "
            f"nothing to scan and will NOT report clean: {exc}") from exc
    hits = []
    for sha in shas:
        body = _git(["log", "-1", "--format=%B", sha], root)
        for number, why in check_message(body.splitlines()):
            hits.append((sha, number, why))
    return len(shas), hits


def _peel_to_commit(obj, root="."):
    """The commit sha an object (commit, annotated tag) points at."""
    try:
        return _git(["rev-parse", "--verify", "--quiet", f"{obj}^{{commit}}"],
                    root).strip()
    except RangeUnavailable as exc:
        raise RangeUnavailable(f"the pushed object {obj} does not resolve to "
                               f"a commit in this clone: {exc}") from exc


def _comparison_base(event, root="."):
    """Base commit against which a ref-creating push is compared.

    The base is ``refs/remotes/origin/<default>``, with the default branch
    taken from the event payload, else ``main``. Other refs in the clone are
    not used: a branch or tag pushed in the same ``git push`` is already in
    the clone, and excluding its commits would leave them unscanned.

    Parameters
    ----------
    event : dict
        The push event payload.
    root : str, optional
        Repository directory. Default the current directory.

    Returns
    -------
    tuple
        ``(base sha, ref name)``, or ``(None, reason)`` when the pushed ref is
        the default branch, the clone is shallow or git cannot say whether it
        is, or the remote ref is missing.
    """
    default = ((event.get("repository") or {}).get("default_branch")
               or "main")
    ref = f"refs/heads/{default}"
    if event.get("ref") == ref:
        return None, (f"the pushed ref IS the default branch {default!r}, so "
                      f"it cannot be its own comparison base")
    try:
        shallow = _git(["rev-parse", "--is-shallow-repository"], root).strip()
    except RangeUnavailable as exc:
        return None, f"could not ask whether the clone is shallow ({exc})"
    if shallow == "true":
        return None, "the clone is shallow, so reachability is unknown"
    remote = f"refs/remotes/origin/{default}"
    try:
        base = _git(["rev-parse", "--verify", "--quiet",
                     f"{remote}^{{commit}}"], root).strip()
    except RangeUnavailable:
        return None, f"{remote} is not in this clone"
    return base, remote


def _new_ref_range(event, after, reason, root="."):
    """``(range, explanation)`` for a push with no usable ``before``.

    The range is the commits not on the default branch, or the peeled tip
    alone, with an explanation starting "WARNING", when there is no base.
    """
    tip = _peel_to_commit(after, root)
    base, where = _comparison_base(event, root)
    if base is None:
        return f"{tip}^!", (f"WARNING: {reason} and {where}; only the pushed "
                            f"tip commit is scanned")
    return [tip, f"^{base}"], (f"the commits this push adds that are not "
                               f"already on {where} ({reason})")


def range_from_github_event(event_name, event, root="."):
    """Revision range of the commits one GitHub Actions event adds.

    Only added commits are scanned, so older messages on the default branch
    never fail the check.

    * ``pull_request``: ``base.sha..head.sha``.
    * ``push``: ``before..after``.
    * A push that created the ref (``before`` all zeros), or whose ``before``
      is not in the clone (a force push): the commits reachable from the
      peeled ``after`` but not from the default branch. A tag on a commit
      already on the default branch scans nothing. Without a usable base
      (:func:`_comparison_base`), the peeled tip commit alone, with a warning.
    * Any other event: ``HEAD^!``, with a warning.

    Annotated tag messages are scanned separately (:func:`tag_messages`).

    Parameters
    ----------
    event_name : str
        ``GITHUB_EVENT_NAME``.
    event : dict
        The event payload.
    root : str, optional
        Repository directory. Default the current directory.

    Returns
    -------
    rev_range : str or list of str
        Argument(s) for :func:`scan_commits`.
    explanation : str
        What is scanned. Starts with "WARNING" when only one commit is
        scanned for lack of a range.

    Raises
    ------
    RangeUnavailable
        For a pull request without base or head sha, a push without an
        ``after`` sha (a deleted ref), or a pushed object that does not
        resolve to a commit.
    """
    if event_name == "pull_request":
        pr = event.get("pull_request") or {}
        base = (pr.get("base") or {}).get("sha")
        head = (pr.get("head") or {}).get("sha")
        if not base or not head:
            raise RangeUnavailable("pull_request event without base/head sha")
        return f"{base}..{head}", "the commits of this pull request"
    if event_name == "push":
        before, after = event.get("before"), event.get("after")
        if not after or after == NULL_SHA:
            raise RangeUnavailable("push event without an 'after' sha "
                                   "(a deleted ref has nothing to scan)")
        if not before or before == NULL_SHA:
            return _new_ref_range(
                event, after, "this push created the ref, so there is no "
                "before..after range", root)
        try:
            _git(["cat-file", "-e", f"{before}^{{commit}}"], root)
        except RangeUnavailable:
            return _new_ref_range(
                event, after, "the push's 'before' commit is not in this "
                "clone (force push?)", root)
        return f"{before}..{after}", "the commits this push added"
    return "HEAD^!", (f"WARNING: event {event_name!r} has no commit range; "
                      f"only the checked-out commit is scanned")


def tag_messages(obj, root="."):
    """Messages of the annotated tags met while peeling ``obj`` to a commit.

    Returns ``[(tag sha, message lines), ...]``, empty for a commit or a
    lightweight tag. A signature block below the
    message is not returned, because short shapes occur by chance in its
    base64.
    """
    found, seen = [], set()
    while obj not in seen:
        seen.add(obj)
        kind = _git(["cat-file", "-t", obj], root).strip()
        if kind != "tag":
            break
        raw = _git(["cat-file", "tag", obj], root)
        header, _, body = raw.partition("\n\n")
        lines = []
        for line in body.splitlines():
            if line.startswith("-----BEGIN "):
                break
            lines.append(line)
        found.append((obj, lines))
        target = [h for h in header.splitlines() if h.startswith("object ")]
        if not target:
            break
        obj = target[0].split()[1]
    return found


def _describe(rev_range):
    """A revision range as one printable string."""
    return " ".join(rev_range) if isinstance(rev_range, (list, tuple)) \
        else rev_range


def _report_message_hits(hits, label):
    """Print each message hit, labeled by ``label(where)``, and a summary."""
    for where, number, why in hits:
        print(f"{label(where)} message line {number}: matches {why}")
    print(f"\n{len(hits)} commit-message line(s) carry the SHAPE of a "
          f"landing-site identifier.\n"
          f"This project does not publish those, in a file or in a commit "
          f"message. Reword the message (git commit --amend, or an "
          f"interactive rebase for an older commit) before it is merged. "
          f"There is no escape hatch for a message.")


def _parser():
    """The command-line parser."""
    p = argparse.ArgumentParser(
        prog="check_site_id_patterns.py",
        description="Refuse landing-site identifier SHAPES in the tracked tree.")
    p.add_argument("paths", nargs="*", metavar="PATH",
                   help="specific tracked paths; default is the whole tracked tree")
    p.add_argument("--root", default=".",
                   help="repository root to scan (default: the current directory)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--commits", metavar="RANGE",
                      help="scan the commit MESSAGES in a git revision range "
                           "(e.g. origin/main..HEAD) instead of the tree")
    mode.add_argument("--github-event", action="store_true",
                      help="scan the commit messages of the GitHub Actions "
                           "event in GITHUB_EVENT_NAME/GITHUB_EVENT_PATH "
                           "(the PR range, or the push before..after)")
    mode.add_argument("--message-file", metavar="FILE",
                      help="scan one commit message file (the commit-msg hook)")
    return p


def _main_messages(args):
    """Run a commit-message mode and return the exit status (0, 1 or 2)."""
    if args.message_file:
        try:
            with open(args.message_file, "r", encoding="utf-8",
                      errors="replace") as handle:
                lines = message_lines(handle.read())
        except OSError as exc:
            print(f"check_site_id_patterns: {args.message_file} could not be "
                  f"read ({exc}); refusing to report clean", file=sys.stderr)
            return 2
        hits = [("", n, w) for n, w in check_message(lines)]
        if hits:
            _report_message_hits(hits, lambda _w: "commit message:")
            return 1
        return 0

    try:
        if args.github_event:
            name = os.environ.get("GITHUB_EVENT_NAME", "")
            path = os.environ.get("GITHUB_EVENT_PATH", "")
            if not name or not path:
                raise RangeUnavailable("GITHUB_EVENT_NAME / GITHUB_EVENT_PATH "
                                       "are not set (not a GitHub Actions run?)")
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    event = json.load(handle)
            except (OSError, ValueError) as exc:
                raise RangeUnavailable(f"could not read the event payload "
                                       f"{path}: {exc}") from exc
            rev_range, why = range_from_github_event(name, event, args.root)
            print(f"check_site_id_patterns: event {name!r}: scanning {why} "
                  f"({_describe(rev_range)})")
            if why.startswith("WARNING"):
                print(f"::warning::{why}")
        else:
            rev_range = args.commits
        count, commit_hits = scan_commits(rev_range, args.root)
        hits = [(f"commit {sha[:12]}", n, w) for sha, n, w in commit_hits]
        tags = []
        if args.github_event and name == "push":
            tags = tag_messages(event["after"], args.root)
            for sha, lines in tags:
                hits.extend((f"tag {sha[:12]}", n, w)
                            for n, w in check_message(lines))
    except RangeUnavailable as exc:
        print(f"check_site_id_patterns: {exc}", file=sys.stderr)
        return 2
    if hits:
        _report_message_hits(hits, lambda where: where)
        return 1
    if count == 0 and isinstance(rev_range, list):
        print("check_site_id_patterns: this push adds no commits that are "
              "not already on the default branch; nothing new to scan")
    tag_note = (f" and {len(tags)} annotated tag message(s)" if tags else "")
    print(f"check_site_id_patterns: clean ({count} commit message(s) in "
          f"{_describe(rev_range)}{tag_note})")
    return 0


def main(argv):
    """Run the tree scan or a commit-message mode and return the exit status."""
    # argparse exits 2 on an unrecognized flag, so a mistyped flag is never
    # taken for a path.
    args = _parser().parse_intermixed_args(argv[1:])
    if args.commits or args.github_event or args.message_file:
        if args.paths:
            print("check_site_id_patterns: PATH arguments cannot be combined "
                  "with a commit-message mode", file=sys.stderr)
            return 2
        return _main_messages(args)
    try:
        paths = args.paths or tracked_files(args.root)
    except GitUnavailable as exc:
        print(f"check_site_id_patterns: {exc}", file=sys.stderr)
        return 2
    grandfathered = []
    try:
        hits = scan(paths, args.root, grandfathered)
    except Unreadable as exc:
        print(f"check_site_id_patterns: {exc}; refusing to report clean on a "
              f"file this check could not open", file=sys.stderr)
        return 2
    for path, number, why in hits:
        shown = redact(path)
        where = f"{shown}:{number}" if number != PATH_LINE else f"{shown} (name)"
        print(f"{where}: matches {why}")
    if hits:
        files = len({p for p, _n, _w in hits})
        print(f"\n{len(hits)} line(s) in {files} file(s) carry the SHAPE of a "
              f"landing-site identifier.\n"
              f"This project does not publish those. Remove them, or -- for a "
              f"genuine coincidence on a LINE -- put '{INLINE_ALLOW}' on it. A "
              f"hit in a file's NAME has no escape hatch: rename the file.\n"
              f"For test fixtures, invent a tag that does not match these "
              f"shapes; for real local paths, register them in "
              f"~/.ptm3d/test_fixtures.json and look them up through "
              f"src/python/tests/local_fixtures.py.\n"
              f"This is the shape-only half of the gate. On a machine with the "
              f"local identifier list, also run "
              f"src/python/tests/test_tracked_tree_hygiene.py.")
        return 1
    print(f"check_site_id_patterns: clean ({len(paths)} tracked files)")
    _report_grandfathered(grandfathered, whole_tree=not args.paths)
    return 0


def _report_grandfathered(seen, whole_tree):
    """Report how many lines ALLOW_LINES exempted, and name stale entries.

    An entry is stale when its line was not found in a whole-tree scan. This
    is a notice and does not change the exit status.
    """
    if seen:
        print(f"check_site_id_patterns: {len(seen)} matching line(s) exempted "
              f"by ALLOW_LINES (PTM-820 grandfathered; see the table)")
    if whole_tree:
        missing = sorted(set(ALLOW_LINES) - set(seen))
        if missing:
            print(f"check_site_id_patterns: notice: {len(missing)} ALLOW_LINES "
                  f"entr{'y is' if len(missing) == 1 else 'ies are'} not "
                  f"present in this tree; remove an entry once its line is "
                  f"gone for good:")
            for path, digest in missing:
                print(f"  {path} sha256:{digest[:12]}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
