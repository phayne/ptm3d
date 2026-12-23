#!/usr/bin/env python3
"""Live probe of the Horizons SPK endpoint, run by hand (not a test).

Sends real requests to ssd.jpl.nasa.gov to check how the Horizons SPK service
answers each COMMAND form in ``FORMS``, or downloads one kernel through the
production client (``horizons.HorizonsClient``). Nothing in the test suite
imports or runs it. The unit tests use stubs built from these answers
(src/python/tests/test_gui_body_autopopulate.py), and this probe shows whether
Horizons still answers that way. The matrix run exits 1 when any form gives
an answer other than the one recorded in ``FORMS``. A network failure, or a
downloaded file without an SPK header, stops it with a traceback.

Horizons reads a bare number before the semicolon as a small-body record
number, which for a numbered asteroid is its IAU number (``'623;'``). An SPK
ID in that slot is out of range and must carry ``DES=`` (``'DES=2000623;'``).
(101955) Bennu is served pre-computed from the major-body index, so Horizons
generates no SPK for it in any form, while VECTORS for it are served.

Usage::

    python3 scripts/probe_horizons_spk.py                 # the whole matrix
    python3 scripts/probe_horizons_spk.py --fetch 623     # a real download
    python3 scripts/probe_horizons_spk.py --fetch 623 --verify   # + spkcov

``--verify`` needs spiceypy. Without it the coverage check is reported as
skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src" / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "src" / "python"))

HORIZONS_API_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"

#: (COMMAND, recorded answer, note) for each form probed. A rerun flags every
#: form whose answer differs from the recorded one.
FORMS = [
    ("'623;'", "kernel", "IAU record number -- the documented form"),
    ("'DES=2000623;'", "kernel", "SPK ID via DES=, 2000000+N convention"),
    ("'DES=20000623;'", "kernel", "SPK ID via DES=, 20000000+N convention"),
    ("'Chimaera;'", "kernel", "name search"),
    ("'DES=A907 BC;'", "kernel", "provisional designation via DES="),
    ("'2000623;'", "out of bounds", "SPK ID in the RECORD slot -- the bug"),
    ("'20000623;'", "out of bounds", "the exact string fetch_spk used to send"),
    ("'2101955;'", "out of bounds", "Bennu, the same way"),
    ("'101955;'", "pre-computed", "Bennu resolved correctly, still refused"),
    ("'DES=2101955;'", "pre-computed", "Bennu by SPK ID, still refused"),
    ("'DES=1999 RQ36;'", "pre-computed", "Bennu by designation, still refused"),
    ("'DES=101955;'", "no match", "DES= takes a designation, not a number"),
    ("'599'", "pre-computed", "a MAJOR body: Jupiter, refused as one"),
    ("'599;'", "kernel", "the same digits with ';' are asteroid 599 Luisa"),
    ("'ZZZNOTABODY;'", "no match", "garbage designation"),
]


def ask(command, start="2025-01-01", stop="2025-02-01", timeout=60):
    """Send one SPK request to the Horizons API and return the parsed JSON.

    Parameters
    ----------
    command : str
        COMMAND value, including its quotes (for example ``"'623;'"``).
    start, stop : str, optional
        Time span. The defaults in the signature span one month.
    timeout : float, optional
        Socket timeout [s]. Default 60.

    Returns
    -------
    dict
        The JSON response. Network and HTTP errors propagate.
    """
    params = {
        "format": "json", "COMMAND": command, "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES", "EPHEM_TYPE": "SPK", "CENTER": "'500@0'",
        "START_TIME": f"'{start}'", "STOP_TIME": f"'{stop}'",
    }
    url = HORIZONS_API_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url)
    request.add_header("User-Agent", "PTM3D-HorizonsProbe/1.0")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def classify(payload):
    """Classify a Horizons SPK response with the labels used in ``FORMS``.

    Parameters
    ----------
    payload : dict
        JSON response from ``ask``.

    Returns
    -------
    str
        "kernel" when the response holds an "spk" field, else "out of bounds",
        "pre-computed" or "no match" by the error text, else "UNCLASSIFIED".
    """
    if payload.get("spk"):
        return "kernel"
    text = str(payload.get("error") or payload.get("result") or "")
    if "out of bounds" in text:
        return "out of bounds"
    if "pre-computed objects in the major body index" in text:
        return "pre-computed"
    if "No matches found" in text:
        return "no match"
    return "UNCLASSIFIED"


def run_matrix(args):
    """Probe every form in ``FORMS``. Returns 1 when any answer differs from its record, else 0."""
    print(f"{'COMMAND':<20} {'measured':<14} {'2026-08-27':<14} note")
    drifted = 0
    for command, expected, note in FORMS:
        payload = ask(command, timeout=args.timeout)
        got = classify(payload)
        flag = "" if got == expected else "   <<< CHANGED"
        drifted += got != expected
        extra = ""
        if got == "kernel":
            extra = f" (spk_file_id {payload.get('spk_file_id')})"
        print(f"{command:<20} {got:<14} {expected:<14} {note}{extra}{flag}")
        if got == "UNCLASSIFIED":
            print("    raw: "
                  + " ".join(str(payload.get("error")
                                 or payload.get("result") or "").split())[:300])
    print()
    if drifted:
        print(f"{drifted} form(s) no longer behave as measured on 2026-08-27. "
              f"The stubs in src/python/tests/test_gui_body_autopopulate.py "
              f"were built from those measurements and need re-checking.")
    else:
        print("All 15 forms behave exactly as measured on 2026-08-27.")
    return 1 if drifted else 0


def run_fetch(args):
    """Download one asteroid SPK with ``HorizonsClient`` and optionally check it.

    The kernel goes to ``--out``, else build/probe_spk/<id>.bsp, and must start
    with the DAF/SPK header. With ``--verify`` the coverage is read with spkcov
    and one position is computed with spkpos. The spkpos step is skipped without
    the leapseconds kernel, and both are skipped without spiceypy. Returns 0.
    """
    from horizons.horizons_client import HorizonsClient, small_body_spk_command

    command = small_body_spk_command(args.fetch, "asteroid")
    print(f"identifier {args.fetch!r} -> COMMAND='{command}'")
    print(f"window {args.start} to {args.stop}")

    # The identifier becomes a file name: keep letters, digits, '-' and '_'.
    safe = "".join(c if (c.isalnum() or c in "-_") else "_"
                   for c in str(args.fetch))
    target = Path(args.out or (REPO / "build" / "probe_spk" / f"{safe}.bsp"))
    target.parent.mkdir(parents=True, exist_ok=True)
    HorizonsClient(timeout=args.timeout).download_spk(
        args.fetch, args.start, args.stop, str(target))
    size = target.stat().st_size
    header = target.read_bytes()[:8]
    print(f"wrote {target} ({size} bytes), header {header!r}")
    assert header == b"DAF/SPK ", "that is not an SPK"

    if not args.verify:
        print("coverage NOT checked (--verify not given)")
        return 0
    try:
        import spiceypy
    except ImportError:
        print("coverage SKIPPED: spiceypy is not installed in this "
              "interpreter")
        return 0

    # Reading the coverage needs no leapseconds kernel. Without it the coverage
    # is printed as TDB calendar dates (etcal) and the spkpos probe is skipped.
    lsk = REPO / "data" / "kernels" / "lsk" / "naif0012.tls"
    have_lsk = lsk.exists()
    if have_lsk:
        spiceypy.furnsh(str(lsk))
    else:
        print(f"note: {lsk} is absent, so dates below are etcal (TDB) rather "
              f"than UTC")

    def when(seconds):
        """Format an ephemeris time [s past J2000] as UTC, or TDB without a leapseconds kernel."""
        if have_lsk:
            return spiceypy.timout(seconds, "YYYY-MM-DDTHR:MN:SC ::UTC") + " UTC"
        return spiceypy.etcal(seconds) + " TDB"

    ids = spiceypy.spkobj(str(target))
    print(f"bodies in the kernel: {[i for i in ids]}")
    spans = []
    for body in ids:
        cell = spiceypy.stypes.SPICEDOUBLE_CELL(2000)
        spiceypy.spkcov(str(target), body, cell)
        for i in range(spiceypy.wncard(cell)):
            begin, end = spiceypy.wnfetd(cell, i)
            spans.append((begin, end))
            print(f"  spkcov body {body}: {when(begin)} to {when(end)}")

    # spkcov reports the declared coverage. spkpos checks that the file returns
    # a state. A Horizons small-body SPK is centered on the Sun (body 10)
    # whatever CENTER was requested, so a position relative to the solar
    # system barycenter (0) needs de440s.bsp loaded as well. Without it the
    # observer is the Sun, and the printed line names the observer used.
    spiceypy.furnsh(str(target))
    if not have_lsk:
        print("spkpos probe SKIPPED: no leapseconds kernel to build an epoch")
        return 0
    planetary = REPO / "data" / "kernels" / "spk" / "de440s.bsp"
    observer = "10"
    if planetary.exists():
        spiceypy.furnsh(str(planetary))
        observer = "0"
    else:
        print(f"note: {planetary} is absent, so the probe asks for a position "
              f"relative to the Sun rather than the barycenter")
    # Default epoch: the midpoint of the first coverage interval, which is
    # inside the window whatever its length.
    if args.probe_epoch:
        epoch = spiceypy.str2et(args.probe_epoch)
        label = args.probe_epoch
    else:
        epoch = 0.5 * (spans[0][0] + spans[0][1])
        label = when(epoch) + " (the midpoint of the coverage)"
    position, light_time = spiceypy.spkpos(
        str(ids[0]), epoch, "J2000", "NONE", observer)
    where = "the solar system barycenter" if observer == "0" else "the Sun"
    print(f"  spkpos {ids[0]} at {label} relative to {where}: "
          f"[{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}] km, "
          f"one-way light time {light_time:.3f} s")
    return 0


def main(argv=None):
    """Run the matrix, or the download with --fetch. Returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fetch", default="",
                        help="download a real kernel for this identifier")
    parser.add_argument("--out", default="", help="where to write it")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--stop", default="2028-01-01")
    parser.add_argument("--verify", action="store_true",
                        help="read the coverage back with spkcov, furnsh the "
                             "kernel and ask it for a state")
    parser.add_argument("--probe-epoch", default="",
                        help="the epoch the spkpos probe asks for (default: "
                             "the midpoint of the kernel's own coverage)")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args(argv)

    print("LIVE NETWORK PROBE -- this contacts JPL. It is not a test.\n")
    return run_fetch(args) if args.fetch else run_matrix(args)


if __name__ == "__main__":
    raise SystemExit(main())
