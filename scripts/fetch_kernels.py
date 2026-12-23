#!/usr/bin/env python3
"""Fetch the SPICE kernels PTM3D needs into data/kernels/.

Standard-library only (urllib). The engine reads kernels from the directory
compiled in as SPICE_KERNELS_DIR (CMake cache variable, default
<repo>/data/kernels): lsk/naif0012.tls, which every run needs, one metakernel
per body (moon.tm, europa.tm, mercury.tm, bennu.tm, shipped with the
repository) and the pck/, spk/ and fk/ kernels the metakernels name. The
metakernels set PATH_VALUES = 'data/kernels', which SPICE resolves against the
working directory, so ptm_thermal_sim runs from the repository root (INSTALL.md,
"SPICE kernel data"). Interrupted downloads resume from a .part file, the
SHA-256 of every file is printed and checked against the pinned value where
one exists, and the exit code is 1 when any kernel fails to download, verify or
link.

The core set (Moon and Mercury, about 44 MB) is naif0012.tls, pck00011.tpc,
de440s.bsp, moon_pa_de440_200625.bpc and moon_de440_250416.tf. europa.tm also
needs jup365.bsp (1.1 GB) and bennu.tm needs sb-101955-118_long.bsp (80.7 MB).
The default --bodies auto adds the body kernel of each of these metakernels
present in the kernel directory, so a bare run fetches what the installed
metakernels name (about 1.23 GB with both present). The engine's
missing-kernel messages suggest that bare command.

The kernel subdirectories are gitignored, so a new git worktree has the
metakernels but none of the kernels. --link-from symlinks them from another
checkout after checking each pinned sha256.

Usage:
    python3 scripts/fetch_kernels.py                 # auto: core + whatever the .tm files name
    python3 scripts/fetch_kernels.py --bodies moon   # force Moon/Mercury core only
    python3 scripts/fetch_kernels.py --bodies europa # force core + Galilean ephemeris
    python3 scripts/fetch_kernels.py --bodies bennu  # force core + Bennu ephemeris
    python3 scripts/fetch_kernels.py --bodies all
    python3 scripts/fetch_kernels.py --dest /path/to/kernels
    python3 scripts/fetch_kernels.py --link-from /path/to/ptm3d   # worktree: link, do not download
"""

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request

# Attempts per file for network failures (connect timeout, reset, HTTP error).
# Each attempt resumes from the .part file. A sha256 mismatch is not retried.
FETCH_RETRIES = 5
FETCH_RETRY_DELAY = 10  # seconds between attempts

#: User-Agent header of every request. The PDS Small Bodies Node at PSI answers
#: urllib's default agent (``Python-urllib/3.x``) with HTTP 403, which
#: ``download`` would retry as a network failure.
USER_AGENT = ("PTM3D/1.0 (planetary thermophysical model; "
              "https://github.com/phayne/ptm)")

NAIF = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels"

# (subdir, filename, url, pinned sha256 or None). NAIF versioned filenames do
# not change, so a mismatch means a corrupt download.
KERNELS_CORE = [
    ("lsk", "naif0012.tls", f"{NAIF}/lsk/naif0012.tls",
     "678e32bdb5a744117a467cd9601cd6b373f0e9bc9bbde1371d5eee39600a039b"),
    ("pck", "pck00011.tpc", f"{NAIF}/pck/pck00011.tpc",
     "3dff7b1dbeceaa01f25467767d3fa25816051c85d162d1edf04acb310ee28bb1"),
    ("spk", "de440s.bsp", f"{NAIF}/spk/planets/de440s.bsp",
     "c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2"),
    # Lunar principal-axes orientation (high-accuracy MOON_PA / MOON_ME frames).
    ("pck", "moon_pa_de440_200625.bpc", f"{NAIF}/pck/moon_pa_de440_200625.bpc",
     "60cd55aa401ea2ea97360636f567554bfe4e37bb829f901b4460a455dfaf783f"),
    ("fk", "moon_de440_250416.tf", f"{NAIF}/fk/satellites/moon_de440_250416.tf",
     "a47c71e9c9f33796bdafb2c9d69a7ee447b6016ecad80f71cd6f3e479f9cf768"),
]

KERNELS_EUROPA = [
    # Galilean satellite ephemeris (Europa position for europa.tm). Large.
    ("spk", "jup365.bsp", f"{NAIF}/spk/satellites/jup365.bsp", None),
]

# (101955) Bennu's heliocentric ephemeris, for bennu.tm: JPL small-body
# solution 118 (Farnocchia et al., 2021), long-span variant, body 2101955
# relative to the Sun from 1900-01-01 to 2135-10-01, 80.7 MB. Horizons does not
# generate an SPK for Bennu and points to this file instead. NAIF's copy of
# solution 118 (sb-101955-118.bsp) covers only 2015-2023.
#
# /ftp/xfr/ is a transfer directory, not a versioned archive, so JPL may
# replace the file under the same name. A sha256 mismatch can mean that.
SSD_XFR = "https://ssd.jpl.nasa.gov/ftp/xfr"

KERNELS_BENNU = [
    ("spk", "sb-101955-118_long.bsp", f"{SSD_XFR}/sb-101955-118_long.bsp",
     "2e25094e62542f388071b43e6f7b794024ca3fa4e399306976ac62a1a5c3b48f"),
]

#: Body-specific kernel sets, keyed by the ``--bodies`` value that fetches them.
#: The GUI's curated-source registry (``gui/gui_core/curated_sources.py``)
#: imports this table, so each URL and pinned sha256 is kept only here, and the
#: key is the ``--bodies`` value its missing-kernel message prints.
BODY_KERNELS = {
    "europa": KERNELS_EUROPA,
    "bennu": KERNELS_BENNU,
}


def human(nbytes):
    """Format a byte count with binary prefixes, for example ``"1.1 GB"``.

    Parameters
    ----------
    nbytes : int or float
        Size [bytes].

    Returns
    -------
    str
        ``"<n> B"`` below 1024, else one decimal in KB, MB or GB (powers of 1024).
    """
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024.0 or unit == "GB":
            return f"{nbytes:.1f} {unit}" if unit != "B" else f"{int(nbytes)} B"
        nbytes /= 1024.0


def sha256_of(path):
    """SHA-256 of a file as a hex string, read in 1 MiB blocks.

    Parameters
    ----------
    path : str
        File to hash.

    Returns
    -------
    str
        Lowercase hex digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_size(url):
    """Content-Length of a URL from an HTTP HEAD request.

    Parameters
    ----------
    url : str
        Remote file.

    Returns
    -------
    int or None
        Size [bytes], or None when the server sends no Content-Length.

    Raises
    ------
    urllib.error.URLError, OSError
        When the server cannot be reached or answers with an HTTP error.
    """
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        cl = resp.headers.get("Content-Length")
        return int(cl) if cl is not None else None


class ChecksumMismatch(Exception):
    """A complete file whose sha256 is not the pinned one.

    Not retried: the file is already complete on disk, so a retry would skip
    the download and hash the same bytes again.
    """


def download(url, dest, expected_sha=None,
             retries=FETCH_RETRIES, delay=FETCH_RETRY_DELAY):
    """Download a file with resume, retry and an optional sha256 check.

    Each attempt calls ``_download_once``, which resumes from ``dest + ".part"``.
    A failed attempt is retried after ``delay`` seconds. A sha256 mismatch
    stops at once and the file is renamed to ``dest + ".sha256-mismatch"``,
    so the next run downloads it again instead of skipping it.

    Parameters
    ----------
    url : str
        Source URL.
    dest : str
        Destination path.
    expected_sha : str or None, optional
        Pinned sha256 hex digest. None prints the digest without checking it.
    retries : int, optional
        Maximum number of attempts. Default FETCH_RETRIES (5).
    delay : float, optional
        Pause between attempts [s]. Default FETCH_RETRY_DELAY (10).

    Returns
    -------
    bool
        True when ``dest`` is complete and passes the check.
    """
    for attempt in range(1, retries + 1):
        try:
            if _download_once(url, dest, expected_sha):
                return True
        except ChecksumMismatch:
            kept = dest + ".sha256-mismatch"
            try:
                os.replace(dest, kept)
                print(f"  the file that failed is kept at {kept}")
            except OSError as e:
                print(f"  WARNING: could not move the failed file aside: {e}")
            print(f"  NOT RETRYING {url}: what failed is the checksum, not "
                  f"the transfer.")
            return False
        if attempt < retries:
            print(f"  retry {attempt}/{retries - 1} in {delay}s "
                  f"(transient failure fetching {url})")
            time.sleep(delay)
    print(f"  giving up on {url} after {retries} attempts.")
    return False


def _download_once(url, dest, expected_sha=None):
    """One download attempt with resume from ``dest + ".part"``.

    A file already at ``dest`` whose size equals the remote size (or whose
    remote size is unknown) is not downloaded again, only verified. A file of
    another size is deleted and fetched again. A partial ``.part`` file is
    continued with an HTTP Range request, or restarted when the server ignores
    the range.

    Parameters
    ----------
    url : str
        Source URL.
    dest : str
        Destination path.
    expected_sha : str or None, optional
        Pinned sha256 hex digest, or None.

    Returns
    -------
    bool
        True on success. False when the server cannot be reached, the
        transfer is interrupted or the byte count is short (the ``.part`` file
        is kept for the next attempt).

    Raises
    ------
    ChecksumMismatch
        From ``verify`` when the complete file does not match ``expected_sha``.
    """
    part = dest + ".part"
    try:
        total = remote_size(url)
    except (urllib.error.URLError, OSError) as e:
        print(f"  ERROR: cannot reach {url}: {e}")
        return False

    if os.path.exists(dest):
        local = os.path.getsize(dest)
        if total is None or local == total:
            print(f"  already present ({human(local)}) — skipping download")
            return verify(dest, expected_sha)
        print(f"  size mismatch (local {human(local)} vs remote {human(total)}) — re-fetching")
        os.remove(dest)

    offset = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {"User-Agent": USER_AGENT}
    mode = "wb"
    if offset and total and offset < total:
        headers["Range"] = f"bytes={offset}-"
        mode = "ab"
        print(f"  resuming at {human(offset)} of {human(total)}")
    elif offset:
        offset = 0  # remote size unknown, or .part not shorter: restart

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(part, mode) as out:
            if offset and resp.status != 206:
                # The server ignored the Range request. Start over.
                out.seek(0)
                out.truncate()
                offset = 0
            done = offset
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100.0 * done / total
                    print(f"\r  {human(done)} / {human(total)} ({pct:5.1f}%)",
                          end="", flush=True)
            print()
    except (urllib.error.URLError, OSError) as e:
        print(f"\n  INTERRUPTED: {e}")
        print(f"  partial file kept at {part}; re-run to resume.")
        return False

    if total is not None and os.path.getsize(part) != total:
        print(f"  ERROR: got {os.path.getsize(part)} bytes, expected {total}. "
              f"Partial kept; re-run to resume.")
        return False
    os.replace(part, dest)
    return verify(dest, expected_sha)


def verify(dest, expected_sha):
    """Print a file's size and sha256 and check it against a pinned digest.

    Parameters
    ----------
    dest : str
        File to check.
    expected_sha : str or None
        Pinned sha256 hex digest. None or empty skips the comparison.

    Returns
    -------
    bool
        True when the digest matches or no digest is pinned.

    Raises
    ------
    ChecksumMismatch
        When ``expected_sha`` is given and differs from the file's digest.
    """
    digest = sha256_of(dest)
    size = os.path.getsize(dest)
    print(f"  {os.path.basename(dest)}: {human(size)}  sha256={digest}")
    if expected_sha and digest != expected_sha:
        print(f"  ERROR: sha256 mismatch (expected {expected_sha}).")
        print("  The file is corrupt, or the provider replaced it: NAIF's "
              "versioned filenames are")
        print("  documented as immutable, but JPL's /ftp/xfr/ transfer area "
              "(Bennu) is not.")
        print(f"  Re-run to fetch it again; if the same digest comes back "
              f"twice, the file changed at the source.")
        raise ChecksumMismatch(dest)
    return True


def link_from(src_root, dest, kernels):
    """Symlink downloaded kernels from another checkout into ``dest``.

    Each requested kernel is taken from ``<src_root>/data/kernels/<subdir>/``.
    A kernel with a pinned sha256 is linked only when its digest matches. Every
    other regular file in the source lsk/, pck/, spk/ and fk/ directories is
    linked as well, since a shipped metakernel may name a kernel that has no
    pin. Those links are labeled UNPINNED with their digest. An existing file,
    directory or symlink to another target at the destination is left in
    place and counts as a failure. A symlink to the same target is accepted.

    Parameters
    ----------
    src_root : str
        Root of the checkout that holds the kernels.
    dest : str
        Kernel directory to link into.
    kernels : list of tuple
        ``(subdir, filename, url, sha256 or None)`` entries from
        ``select_kernels``.

    Returns
    -------
    bool
        True when every requested kernel and every extra file was linked or
        already linked. False when the source has no data/kernels, is the same
        directory as ``dest``, lacks a requested kernel, fails a pinned digest,
        or a destination path is taken.
    """
    src = os.path.join(src_root, "data", "kernels")
    if not os.path.isdir(src):
        print(f"ERROR: --link-from {src_root} has no data/kernels directory.")
        return False
    if os.path.realpath(src) == os.path.realpath(dest):
        print(f"ERROR: --link-from source and destination are the same "
              f"directory ({os.path.realpath(dest)}). Nothing to do.")
        return False

    wanted = {(sub, name): sha for sub, name, _url, sha in kernels}
    ok = True

    # Pass 1: the kernels the caller asked for, pinned-hash checked.
    for (sub, name), sha in sorted(wanted.items()):
        s = os.path.join(src, sub, name)
        d = os.path.join(dest, sub, name)
        if not os.path.exists(s):
            print(f"MISSING in source: {sub}/{name}")
            print(f"  {src_root} does not have it either. Fetch it there first:")
            print(f"    python3 scripts/fetch_kernels.py   # in {src_root}")
            ok = False
            continue
        digest = sha256_of(s)
        if sha and digest != sha:
            print(f"REFUSING to link {sub}/{name}: sha256 {digest}")
            print(f"  does not match the pinned {sha}.")
            print(f"  The source copy is corrupt or was replaced. Do not "
                  f"borrow it; fetch a fresh one.")
            ok = False
            continue
        label = "verified" if sha else "UNPINNED (no hash in this script's table)"
        ok = _link_one(s, d, f"{sub}/{name}", digest, label) and ok

    # Pass 2: everything else the source has under the kernel subdirectories.
    for sub in ("lsk", "pck", "spk", "fk"):
        sdir = os.path.join(src, sub)
        if not os.path.isdir(sdir):
            continue
        for name in sorted(os.listdir(sdir)):
            if (sub, name) in wanted or name.startswith("."):
                continue
            s = os.path.join(sdir, name)
            if not os.path.isfile(s):
                continue
            ok = _link_one(s, os.path.join(dest, sub, name), f"{sub}/{name}",
                           sha256_of(s),
                           "UNPINNED (not in this script's table; linked "
                           "because a shipped metakernel may name it)") and ok
    return ok


def _link_one(src_file, dest_file, label, digest, note):
    """Symlink one kernel to the resolved source path, never replacing a file.

    Parameters
    ----------
    src_file, dest_file : str
        Source kernel and link path.
    label : str
        ``subdir/name`` for the printed line.
    digest : str
        sha256 of the source, printed.
    note : str
        Verification label printed with the link (verified or UNPINNED).

    Returns
    -------
    bool
        True when the link was made or already points at the same file.
    """
    os.makedirs(os.path.dirname(dest_file), exist_ok=True)
    if os.path.islink(dest_file):
        if os.path.realpath(dest_file) == os.path.realpath(src_file):
            print(f"  {label}: already linked to the same file — left alone")
            return True
        print(f"ERROR: {dest_file} is a symlink to something else "
              f"({os.path.realpath(dest_file)}). Remove it deliberately; this "
              f"script will not repoint an existing link.")
        return False
    if os.path.exists(dest_file):
        print(f"ERROR: {dest_file} already exists as a real file. Not "
              f"replacing it with a link — if you meant to, delete it first.")
        return False
    os.symlink(os.path.realpath(src_file), dest_file)
    print(f"  linked {label}  sha256={digest}  [{note}]")
    return True


def select_kernels(bodies, dest):
    """Kernels to fetch for a ``--bodies`` value.

    "auto" gives the core set plus jup365.bsp when europa.tm is in ``dest`` and
    sb-101955-118_long.bsp when bennu.tm is, and prints a line for each
    addition. "moon", "europa", "bennu" and "all" give their set whatever .tm
    files are present ("moon" is the core set alone).

    Parameters
    ----------
    bodies : {"auto", "moon", "europa", "bennu", "all"}
        Selector from the command line.
    dest : str
        Kernel directory searched for europa.tm and bennu.tm.

    Returns
    -------
    list of tuple
        ``(subdir, filename, url, sha256 or None)`` entries, core set first.
    """
    kernels = list(KERNELS_CORE)
    if bodies in ("europa", "all"):
        kernels += BODY_KERNELS["europa"]
    elif bodies == "auto" and os.path.exists(os.path.join(dest, "europa.tm")):
        print("europa.tm present in kernel directory -> also fetching the "
              "Galilean ephemeris jup365.bsp (europa.tm requires it).")
        kernels += BODY_KERNELS["europa"]
    if bodies in ("bennu", "all"):
        kernels += BODY_KERNELS["bennu"]
    elif bodies == "auto" and os.path.exists(os.path.join(dest, "bennu.tm")):
        print("bennu.tm present in kernel directory -> also fetching Bennu's "
              "ephemeris sb-101955-118_long.bsp (bennu.tm requires it).")
        kernels += BODY_KERNELS["bennu"]
    return kernels


def main():
    """Fetch or link the selected kernels. Returns 0 when all succeed, else 1."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", default=os.path.join(repo_root, "data", "kernels"),
                    help="kernel directory (default: <repo>/data/kernels)")
    ap.add_argument("--bodies", default="auto",
                    choices=["auto", "moon", "europa", "bennu", "all"],
                    help="auto (default) = core set, plus the Galilean "
                         "ephemeris when europa.tm is present and Bennu's when "
                         "bennu.tm is present; moon = core only; europa adds "
                         "jup365.bsp, bennu adds sb-101955-118_long.bsp, all "
                         "adds both -- unconditionally")
    ap.add_argument("--link-from", metavar="REPO", default=None,
                    help="symlink the kernels from another PTM3D checkout's "
                         "data/kernels instead of downloading them, after "
                         "checking each pinned sha256. For git worktrees, "
                         "where data/kernels is gitignored and re-fetching "
                         "1.2 GB per worktree is absurd.")
    args = ap.parse_args()

    kernels = select_kernels(args.bodies, args.dest)

    print(f"Kernel directory: {args.dest}")
    if args.link_from:
        print(f"Linking from: {args.link_from}  (no downloads)")
        ok = link_from(args.link_from, args.dest, kernels)
    else:
        ok = True
        for subdir, name, url, sha in kernels:
            outdir = os.path.join(args.dest, subdir)
            os.makedirs(outdir, exist_ok=True)
            dest = os.path.join(outdir, name)
            print(f"[{subdir}/{name}] <- {url}")
            ok = download(url, dest, sha) and ok

    tm_present = [f for f in ("moon.tm", "europa.tm", "mercury.tm", "bennu.tm")
                  if os.path.exists(os.path.join(args.dest, f))]
    print()
    print(f"Metakernels present in {args.dest}: {', '.join(tm_present) or 'NONE'}")
    if not tm_present:
        print("WARNING: no metakernel templates found — expected them to ship "
              "with the repo in data/kernels/.")
    # Warn when a shipped metakernel names a body kernel that is still missing,
    # for example after --bodies moon. These warnings do not change the exit code.
    if "europa.tm" in tm_present and not os.path.exists(
            os.path.join(args.dest, "spk", "jup365.bsp")):
        print("WARNING: europa.tm is present but spk/jup365.bsp is missing — a "
              "Europa simulation will fail with an unresolved-kernel error.\n"
              "         Fetch it with:  python3 scripts/fetch_kernels.py "
              "--bodies europa")
    if "bennu.tm" in tm_present and not os.path.exists(
            os.path.join(args.dest, "spk", "sb-101955-118_long.bsp")):
        print("WARNING: bennu.tm is present but spk/sb-101955-118_long.bsp is "
              "missing — a Bennu simulation will fail with an "
              "unresolved-kernel error.\n"
              "         Fetch it with:  python3 scripts/fetch_kernels.py "
              "--bodies bennu")
    print("NOTE: the shipped metakernels use repo-root-relative paths "
          "(PATH_VALUES = 'data/kernels'); run ptm_thermal_sim from the "
          "repository root, or edit PATH_VALUES to an absolute path.")
    if not ok:
        verb = "link/verify" if args.link_from else "download/verify"
        print(f"\nOne or more kernels FAILED to {verb} — see above.")
        return 1
    print("\nAll kernels present and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
