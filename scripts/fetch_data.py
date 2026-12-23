#!/usr/bin/env python3
"""Fetch PTM3D's large science datasets into data/.

Standard-library only. Downloads the datasets listed in
data/data_manifest.json (lunar topography, property and albedo maps,
validation crater meshes and DEMs, the Moon3D testbed crater mesh, and
optional Bennu and Europa shape and terrain data) with the resumable,
SHA-256-checked download of scripts/fetch_kernels.py. Files go under --dest,
else $PTM_DATA_ROOT, else <repo>/data. Archives are kept in <dest>/_downloads/
and unpacked into the directory the manifest names (for example
data/topo/moon/). The exit code is 1 when nothing or an unknown dataset is
selected or any file fails to download or verify.

A dataset whose URL holds the ZENODO_PLACEHOLDER marker (a record not yet
published) is not downloaded. The script prints a message and counts the
dataset as failed. --base-url replaces the base URLs with a staging copy
(https://... or file:///...).

Usage (from the repository root):

    python3 scripts/fetch_data.py --list             # show the catalog
    python3 scripts/fetch_data.py --core             # every tier="core" dataset (about 1.5 GB)
    python3 scripts/fetch_data.py --dataset moon-topo --dataset albedo-maps
    python3 scripts/fetch_data.py --verify --core    # re-hash archives and unpacked files
"""

import argparse
import hashlib
import json
import os
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_kernels import download, human, sha256_of  # noqa: E402  (shared machinery)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLACEHOLDER = "ZENODO_PLACEHOLDER"


def data_root(cli_dest):
    """Data root: ``--dest``, else $PTM_DATA_ROOT, else <repo>/data (absolute path)."""
    if cli_dest:
        return os.path.abspath(cli_dest)
    env = os.environ.get("PTM_DATA_ROOT")
    if env:
        return os.path.abspath(env)
    return os.path.join(REPO_ROOT, "data")


def load_manifest(path):
    """Read the data manifest JSON. Exits with a message unless manifest_version is 1."""
    with open(path) as f:
        m = json.load(f)
    if m.get("manifest_version") != 1:
        sys.exit(f"ERROR: unsupported manifest_version in {path}")
    return m


def dataset_target(root, rel_unpack_to):
    """Path of a manifest ``unpack_to`` entry under the chosen data root.

    A leading ``data/`` is replaced by ``root``. Other paths are joined to it.
    """
    rel = rel_unpack_to
    if rel.startswith("data/"):
        rel = rel[len("data/"):]
    return os.path.join(root, rel)


def safe_members(tf, dest):
    """Yield the members of a tar archive, exiting on an unsafe path.

    A member name that starts with ``/`` or has a ``..`` component stops the
    script with an error before anything outside ``dest`` is written.
    """
    for m in tf.getmembers():
        name = m.name
        if name.startswith("/") or ".." in name.split("/"):
            sys.exit(f"ERROR: unsafe path in archive: {name!r} — refusing to unpack.")
        yield m


def dataset_base_url(ds, cli_base_url, manifest_base_url):
    """Base URL of a dataset's files.

    ``--base-url`` comes first, then the dataset's own "base_url", then the
    manifest-level one. A file entry's own "url" overrides all three.
    """
    return cli_base_url or ds.get("base_url") or manifest_base_url


def fetch_dataset(name, ds, root, base_url, verify_full, unverifiable=None):
    """Download, check and unpack the files of one dataset.

    An archive whose ``<archive>.unpacked`` marker holds the manifest sha256
    and whose target directory is not empty is skipped. A plain file whose
    size matches the manifest is skipped. With ``verify_full`` both are hashed
    again, and an archive's unpacked files are compared with the archive.

    Parameters
    ----------
    name : str
        Dataset key in the manifest.
    ds : dict
        Manifest entry, with a "files" list of dicts holding "name", "sha256",
        "size", "unpack_to" and optional "archive" and "url".
    root : str
        Data root.
    base_url : str
        Base URL for files without their own "url".
    verify_full : bool
        Re-hash files already present (``--verify``).
    unverifiable : list of str, optional
        Appended with ``"<dataset>/<file>"`` for each archive whose unpacked
        files could not be checked.

    Returns
    -------
    bool
        False when the URL is a placeholder (no further file of the dataset is
        tried), or when any file fails to download or verify.
    """
    print(f"\n=== {name} ({ds.get('tier', 'core')}): {ds.get('description', '')}")
    if unverifiable is None:
        unverifiable = []
    ok = True
    for fe in ds["files"]:
        fname = fe["name"]
        url = fe.get("url") or (base_url.rstrip("/") + "/" + fname)
        if PLACEHOLDER in url:
            print(f"  {fname}: the public data deposit is not published yet "
                  f"(manifest URL is a placeholder).\n"
                  f"  Use --base-url to point at a staging copy, or check for "
                  f"an updated repository revision.")
            return False
        target_dir = dataset_target(root, fe["unpack_to"])
        if fe.get("archive"):
            dl_dir = os.path.join(root, "_downloads")
            os.makedirs(dl_dir, exist_ok=True)
            tarball = os.path.join(dl_dir, fname)
            marker = tarball + ".unpacked"
            need_unpack = True
            if os.path.exists(marker) and open(marker).read().strip() == fe["sha256"]:
                if os.path.isdir(target_dir) and os.listdir(target_dir):
                    print(f"  {fname}: already unpacked into {target_dir} — skipping")
                    if verify_full:
                        archive_ok = True
                        if os.path.exists(tarball):
                            archive_ok = verify_download(tarball, fe)
                            if not archive_ok:
                                ok = False
                        # The marker records only that an unpack happened. Compare the
                        # files now on disk with the archive.
                        status = report_unpacked(name, fname, tarball, target_dir,
                                                 archive_ok)
                        if status == "stale":
                            ok = False
                        elif status == "unknown":
                            unverifiable.append(f"{name}/{fname}")
                    continue
            print(f"  [{fname}] <- {url}")
            if not download(url, tarball, fe["sha256"]):
                ok = False
                continue
            os.makedirs(target_dir, exist_ok=True)
            with tarfile.open(tarball, "r:gz") as tf:
                tf.extractall(target_dir, members=safe_members(tf, target_dir))
            with open(marker, "w") as mf:
                mf.write(fe["sha256"] + "\n")
            print(f"  unpacked -> {target_dir}")
        else:
            os.makedirs(target_dir, exist_ok=True)
            dest = os.path.join(target_dir, fname)
            if os.path.exists(dest) and os.path.getsize(dest) == fe["size"]:
                print(f"  {fname}: present ({human(fe['size'])}) — "
                      + ("verifying" if verify_full else "skipping (size matches)"))
                if verify_full and not verify_download(dest, fe):
                    ok = False
                continue
            print(f"  [{fname}] <- {url}")
            if not download(url, dest, fe["sha256"]):
                ok = False
    return ok


def verify_download(path, fe):
    """Hash a file, print OK or MISMATCH, and return whether it matches ``fe["sha256"]``."""
    digest = sha256_of(path)
    good = digest == fe["sha256"]
    print(f"  {os.path.basename(path)}: sha256 "
          + ("OK" if good else f"MISMATCH (expected {fe['sha256']}, got {digest})"))
    return good


def _stream_sha256(fh):
    """sha256 hex digest of an open binary stream, read in 1 MiB blocks."""
    h = hashlib.sha256()
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def verify_unpacked(tarball, target_dir):
    """Compare the unpacked files on disk with the archive they came from.

    The ``.unpacked`` marker shows only that an unpack happened, so files
    changed or left stale since then are found only by this comparison. Each
    regular member is compared by size, then by sha256.

    Parameters
    ----------
    tarball : str
        The gzip-compressed tar archive.
    target_dir : str
        Directory it was unpacked into.

    Returns
    -------
    ok : bool
        True when no member is missing or different.
    n_checked : int
        Number of regular-file members.
    mismatched, missing : list of str
        Member names that differ on disk or are absent.

    Raises
    ------
    OSError, tarfile.TarError
        When the archive cannot be read. The caller reports this as not
        verified, not as a pass.
    """
    mismatched, missing, n = [], [], 0
    with tarfile.open(tarball, "r:gz") as tf:
        # Iterate in archive order. Seeking backward in a gzip stream decompresses
        # again from the start, so random access would cost one pass per member.
        for m in tf:
            if not m.isfile():
                continue
            n += 1
            on_disk = os.path.join(target_dir, m.name)
            if not os.path.exists(on_disk):
                missing.append(m.name)
                continue
            if os.path.getsize(on_disk) != m.size:
                mismatched.append(m.name)
                continue
            src = tf.extractfile(m)
            if src is None:
                continue
            if _stream_sha256(src) != sha256_of(on_disk):
                mismatched.append(m.name)
    return (not mismatched and not missing), n, mismatched, missing


def report_unpacked(dataset, fname, tarball, target_dir, archive_ok):
    """Check an archive's unpacked files and print the outcome with a remedy.

    Parameters
    ----------
    dataset : str
        Dataset name, used in the printed re-fetch command.
    fname : str
        Archive file name.
    tarball : str
        Archive path in _downloads/.
    target_dir : str
        Directory the archive was unpacked into.
    archive_ok : bool
        Whether the archive passed its own sha256 check.

    Returns
    -------
    {"ok", "stale", "unknown"}
        "stale" when files differ or are missing. "unknown" when the check
        could not be made (archive absent, corrupt or unreadable). The caller
        counts "stale" as a failure and "unknown" as neither pass nor failure.
    """
    def remedy(*paths):
        return (f"\n      rm -f {' '.join(repr(p) for p in paths)} && "
                f"python3 scripts/fetch_data.py --dataset {dataset}")

    def unknown(reason, *paths):
        print(f"  {fname}: unpacked content NOT VERIFIED — {reason}{remedy(*paths)}")
        return "unknown"

    if not os.path.exists(tarball):
        return unknown(
            f"the archive is no longer in _downloads/ (cache reclaimed?), so "
            f"{target_dir} cannot be checked against it. To audit it, re-fetch "
            f"the archive:", f"{tarball}.unpacked")
    if not archive_ok:
        # A corrupt archive is no reference for the unpacked files.
        return unknown(
            "the archive in _downloads/ is itself corrupt, so it is not a valid "
            "reference. Re-download it:", tarball, f"{tarball}.unpacked")
    try:
        ok, n, mismatched, missing = verify_unpacked(tarball, target_dir)
    except (OSError, tarfile.TarError) as e:
        return unknown(
            f"cannot read the archive ({e.__class__.__name__}: {e}). Re-download it:",
            tarball, f"{tarball}.unpacked")
    if ok:
        print(f"  {fname}: unpacked content OK ({n} files match the archive)")
        return "ok"
    bad = mismatched + missing
    print(f"  {fname}: unpacked content MISMATCH in {target_dir} — "
          f"{len(mismatched)} differ, {len(missing)} missing, of {n} files.")
    for nm in bad[:12]:
        print(f"      {nm}")
    if len(bad) > 12:
        print(f"      ... and {len(bad) - 12} more")
    print(f"  These files are STALE or locally modified. Re-fetch with:"
          f"{remedy(f'{tarball}.unpacked')}")
    return "stale"


def main():
    """Fetch the selected datasets. Returns 0 on success, 1 on failure or bad selection."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default=os.path.join(REPO_ROOT, "data", "data_manifest.json"))
    ap.add_argument("--list", action="store_true", help="list datasets and exit")
    ap.add_argument("--dataset", action="append", default=[], help="dataset name (repeatable)")
    ap.add_argument("--core", action="store_true", help='fetch every tier="core" dataset')
    ap.add_argument("--dest", default=None, help="data root (default: $PTM_DATA_ROOT or <repo>/data)")
    ap.add_argument("--base-url", default=None,
                    help="override the manifest base URL (staging: https://... or file:///...)")
    ap.add_argument("--verify", action="store_true",
                    help="re-hash the downloaded archives AND the files they were "
                         "unpacked to, catching a stale or locally modified data tree")
    args = ap.parse_args()

    m = load_manifest(args.manifest)
    datasets = m["datasets"]

    if args.list:
        print(f"{'dataset':24} {'tier':9} {'size':>9}  description")
        for name, ds in datasets.items():
            total = sum(f["size"] for f in ds["files"])
            print(f"{name:24} {ds.get('tier', 'core'):9} {human(total):>9}  {ds.get('description', '')}")
        return 0

    selected = list(args.dataset)
    if args.core:
        selected += [n for n, d in datasets.items() if d.get("tier") == "core" and n not in selected]
    if not selected:
        print("Nothing selected. Use --list, --core, or --dataset NAME.")
        return 1
    unknown = [n for n in selected if n not in datasets]
    if unknown:
        print(f"ERROR: unknown dataset(s): {', '.join(unknown)} (see --list)")
        return 1

    root = data_root(args.dest)
    print(f"Data root: {root}")

    all_ok = True
    unverifiable = []
    for name in selected:
        base_url = dataset_base_url(datasets[name], args.base_url,
                                    m.get("base_url", PLACEHOLDER))
        all_ok = fetch_dataset(name, datasets[name], root, base_url, args.verify,
                               unverifiable) and all_ok

    if not all_ok:
        print("\nOne or more datasets FAILED — see above.")
        return 1
    if unverifiable:
        # Exit 0, but name the datasets whose unpacked files were not checked.
        print(f"\nAll selected datasets present. NOTE: the unpacked content of "
              f"{len(unverifiable)} could not be checked "
              f"({', '.join(unverifiable)}) — see above.")
        return 0
    print("\nAll selected datasets present and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
