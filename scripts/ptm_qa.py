#!/usr/bin/env python3
"""Correctness checks for PTM3D outputs, with machine-readable verdicts.

The check subcommands print one line per check (ok, warn or FAIL), write the
same results as a JSON report, and exit non-zero when a check fails, so that a
result can be cited from a file. The thresholds were set on archived runs, and
`selftest` replays those runs against them.

Subcommands:
  thermal   RUN_DIR               statistics/*.bin: face count, NaN, uncomputed
                                  faces, Tmin bound, never-lit faces against the
                                  indirect flux they absorb, inversions
  derived   --parent P --derived D   a derived FITS product differs from its parent
  signal    PATH                  an on-body FITS field is nonzero and varied
  manifest  OUT_DIR               record commit, binary and library md5s
  liveness  DIR                   job state from DIR/progress.json
  figure    FIGURE                record, or --check, what produced a figure
  precommit --snapshot | --verify   find staged hunks older than the snapshot
  precommit-selftest              exercise precommit on scratch repositories
  selftest                        run the checks on the archived runs

Exit status: 0 when every check passes (warnings allowed), 1 when a check fails,
2 for a usage error or a precommit that could not run. liveness exits 0 for
RUNNING and DONE, 1 for FAILED, SIM_DOWN and WEDGE_SUSPECT, and 3 for UNKNOWN.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

try:
    import numpy as np
except ModuleNotFoundError:  # exit 2 with an install hint
    sys.stderr.write(
        "ptm_qa.py needs NumPy, which is not installed in this interpreter\n"
        f"  ({sys.executable}).\n"
        "Install the repository's Python environment:\n"
        "    python3 -m pip install -r requirements.txt\n"
    )
    raise SystemExit(2)

# --- thresholds of the thermal checks ---------------------------------------------
# Largest standard deviation of Tmin [K] allowed among never-lit faces that
# receive no indirect flux. Such faces have identical forcing, so scatter among
# them points to an initial-condition or forcing defect. On the 623 Chimaera
# selftest run (no radiation coupling) a healthy field gives 0.96 K and a field
# with scrambled shadowed-face seeds 18 K. Never-lit faces that do receive
# indirect flux differ legitimately and are judged against their own
# equilibrium bracket instead (`_never_lit_checks`). An empty view-factor
# matrix gives zero scatter, so this threshold alone cannot detect it.
COHERENCE_MAX_K = 3.0
CMB_K = 2.7          # a face with Tmin at or below this [K] counts as uncomputed
TMAX_K = 500.0       # a computed face with Tmin above this [K] fails
INVALID_FRAC_FAIL = 1e-3   # uncomputed fraction at which the check fails (smaller warns)
INVERSION_TOL_K = 0.5      # margin [K] of the inversion and bracket comparisons

SIGMA = 5.670374419e-8     # Stefan-Boltzmann constant [W m^-2 K^-4]
#: Emissivity for converting absorbed flux into an equilibrium temperature
#: (--emissivity). T_eq scales at most as eps^(-1/4), so any value from 0.85 to
#: 1.00 moves the bracket by less than 3 % from this default.
DEFAULT_EMISSIVITY = 0.95
#: A never-lit face is unforced when its largest absorbed indirect flux over
#: the statistics window is at most this value [W m^-2], that is, zero at every
#: step. Any nonzero forcing is handled by the bracket check.
UNFORCED_FLUX_W = 0.0
#: Fraction of forced never-lit faces above the high end of their bracket
#: above which the bracket check warns. A face above the bracket is still cooling
#: from an earlier lit period (thermal lag), which is not an energy violation.
LAG_FRAC_WARN = 0.01


class Report:
    """Results of one subcommand, printed and written as a JSON report.

    Parameters
    ----------
    subject : str
        What is checked, for example a run directory.
    kind : str
        Report type stored in the JSON, for example ``"thermal-statistics"``.
    """

    def __init__(self, subject: str, kind: str):
        self.d = {"tool": "ptm_qa", "kind": kind, "subject": subject,
                  "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "checks": []}

    def add(self, name, status, measured=None, threshold=None, note=""):
        """Append one check result.

        The arguments are the check name, its status (``"PASS"``, ``"WARN"``
        or ``"FAIL"``), the value found and the threshold it was compared
        with (both optional, printed as given), and a note printed under the
        check.
        """
        self.d["checks"].append({"check": name, "status": status, "measured": measured,
                                 "threshold": threshold, "note": note})

    @property
    def failed(self):
        """Checks with status FAIL."""
        return [c for c in self.d["checks"] if c["status"] == "FAIL"]

    def finish(self, out_path):
        """Set the verdict, write the JSON report and print every check.

        Parameters
        ----------
        out_path : str or None
            JSON file to write. None or empty writes no file.

        Returns
        -------
        int
            1 if any check failed, else 0.
        """
        self.d["verdict"] = "FAIL" if self.failed else "PASS"
        self.d["n_fail"] = len(self.failed)
        if out_path:
            with open(out_path, "w") as fh:
                json.dump(self.d, fh, indent=2)
            self.d["written_to"] = out_path
        for c in self.d["checks"]:
            mark = {"PASS": "  ok  ", "FAIL": " FAIL ", "WARN": " warn "}[c["status"]]
            m = "" if c["measured"] is None else f"  measured={c['measured']}"
            t = "" if c["threshold"] is None else f"  threshold={c['threshold']}"
            print(f"[{mark}] {c['check']}{m}{t}" + (f"\n         {c['note']}" if c["note"] else ""))
        print(f"\nverdict: {self.d['verdict']}" + (f"   -> {out_path}" if out_path else ""))
        return 1 if self.failed else 0


# ------------------------------------------------------------------ helpers
def mesh_face_count(run_dir):
    """Face count from the ``element face`` line of ``run_dir/mesh.ply``.

    Returns None when the file is absent or its header has no such line.
    """
    p = os.path.join(run_dir, "mesh.ply")
    if not os.path.exists(p):
        return None
    with open(p, "rb") as fh:
        for line in fh:
            m = re.match(rb"element face (\d+)", line)
            if m:
                return int(m.group(1))
            if line.strip() == b"end_header":
                break
    return None


def stat(run_dir, name):
    """Read one per-face statistics file of a run.

    The file holds a 4-byte little-endian face count followed by that many
    little-endian float32 values. The count is read here as int32. The engine
    writes it as uint32, which has the same bytes for any count below 2^31.
    Reading the file as float32 from the first byte would take the count for a
    value and shift every face by one.

    Parameters
    ----------
    run_dir : str
        Run output directory.
    name : str
        File name under ``statistics/``, for example ``temperature_min.bin``.

    Returns
    -------
    numpy.ndarray or None
        Values, shape ``(n_faces,)``, float32, or None if the file is absent.

    Raises
    ------
    ValueError
        If the count differs from the number of values.
    """
    p = os.path.join(run_dir, "statistics", name)
    if not os.path.exists(p):
        return None
    n = int(np.fromfile(p, dtype="<i4", count=1)[0])
    body = np.fromfile(p, dtype="<f4")[1:]
    if n != len(body):
        raise ValueError(f"{p}: header says {n} faces but body holds {len(body)} floats")
    return body


def stat_header(run_dir, name):
    """Face count in the header of ``run_dir/statistics/name``, or None if absent."""
    p = os.path.join(run_dir, "statistics", name)
    return int(np.fromfile(p, dtype="<i4", count=1)[0]) if os.path.exists(p) else None


def md5(path):
    """MD5 hex digest of a file."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def indirect_absorbed(run_dir, which):
    """Absorbed indirect flux per face, summed over the two radiosity bands.

    The engine stores ``indirect_solar`` and ``indirect_ir`` as absorbed fluxes,
    (1 - A) sum_j F_ij B_vis,j and eps sum_j F_ij B_ir,j, so their sum is the
    indirect flux coupled into the surface boundary condition. Runs without
    radiation exchange, gray runs, and runs whose multi-GPU pool returned no
    bands do not write these files.

    Parameters
    ----------
    run_dir : str
        Run output directory.
    which : {"min", "avg", "max"}
        Statistic to read.

    Returns
    -------
    numpy.ndarray or None
        ``indirect_solar_<which>.bin + indirect_ir_<which>.bin``, shape
        ``(n_faces,)``, float64 [W m^-2], or None if either file is absent.

    Raises
    ------
    ValueError
        If the two files hold different face counts, or a file's count
        disagrees with its values.
    """
    s = stat(run_dir, f"indirect_solar_{which}.bin")
    i = stat(run_dir, f"indirect_ir_{which}.bin")
    if s is None or i is None:
        return None
    if len(s) != len(i):
        raise ValueError(f"{run_dir}: indirect_solar_{which}.bin has {len(s)} "
                         f"faces but indirect_ir_{which}.bin has {len(i)}")
    return s.astype(np.float64) + i.astype(np.float64)


def radiation_declared(run_dir):
    """Whether the configuration saved with a run enables radiation exchange.

    Looks for ``config_used.yaml``, ``config.yaml`` and ``run_config.yaml`` in
    the run directory, in that order, and reads the first indented
    ``enabled:`` line under a top-level ``radiation:`` line. The file is read as
    text, so no YAML library is needed. ``true``, ``yes``, ``on`` and ``1`` in
    any case count as enabled.

    Parameters
    ----------
    run_dir : str
        Run output directory.

    Returns
    -------
    bool or None
        The setting, or None when no readable file has such a line.
    """
    for name in ("config_used.yaml", "config.yaml", "run_config.yaml"):
        p = os.path.join(run_dir, name)
        if not os.path.exists(p):
            continue
        try:
            with open(p, "r", errors="replace") as fh:
                inside = False
                for line in fh:
                    if re.match(r"^radiation:\s*(#.*)?$", line):
                        inside = True
                        continue
                    if inside:
                        if re.match(r"^\S", line):      # next top-level key
                            break
                        m = re.match(r"\s+enabled:\s*(\w+)", line)
                        if m:
                            return m.group(1).lower() in ("true", "yes", "on", "1")
        except OSError:
            continue
    return None


def equilibrium_bracket(f_lo, f_hi, floor_k, emissivity):
    """Equilibrium temperatures of a face without direct sunlight at its lowest and highest forcing.

    At equilibrium the surface emits what it absorbs plus the heat conducted
    from below, eps sigma T^4 = F + Q_b, with Q_b written as
    eps sigma T_floor^4, so T_eq(F) = (T_floor^4 + F/(eps sigma))^(1/4). The
    surface relaxes toward the instantaneous T_eq. A minimum temperature below
    T_eq of the lowest forcing therefore violates the energy balance once the
    column has reached its periodic state. A column still colder than that
    from its initial condition can also lie there. A minimum above T_eq of the
    highest forcing is thermal lag, a face still cooling from an earlier lit
    period or from a warmer column.

    Parameters
    ----------
    f_lo, f_hi : numpy.ndarray
        Lowest and highest absorbed flux of each face [W m^-2].
    floor_k : float
        T_floor [K].
    emissivity : float
        Surface emissivity.

    Returns
    -------
    tuple of numpy.ndarray
        T_eq(f_lo) and T_eq(f_hi) [K].
    """
    a = emissivity * SIGMA
    base = float(floor_k) ** 4
    return ((base + f_lo / a) ** 0.25, (base + f_hi / a) ** 0.25)


def _fits_frames(path):
    """The ``*.fits`` files of a directory sorted by name, or ``[path]`` for a file."""
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.fits")))
    return [path]


def _read(fp, ext):
    """Read one HDU of a FITS frame, with its FACE_IDX HDU when present.

    Parameters
    ----------
    fp : str
        FITS file. Needs astropy.
    ext : str
        HDU name, for example ``"TEMP_K"``.

    Returns
    -------
    data : numpy.ndarray
        The HDU data as float.
    face : numpy.ndarray or None
        Facet index of each pixel (negative off the body), or None without a
        FACE_IDX HDU.

    Raises
    ------
    KeyError
        If the file has no HDU named ``ext``.
    """
    from astropy.io import fits
    with fits.open(fp) as h:
        names = [x.name for x in h]
        if ext not in names:
            raise KeyError(f"{fp}: no HDU {ext!r} (have {names})")
        data = np.asarray(h[ext].data, dtype=float)
        face = np.asarray(h["FACE_IDX"].data) if "FACE_IDX" in names else None
    return data, face


# ------------------------------------------------------------------ thermal
def _never_lit_checks(r, run, args, valid, tv, never):
    """Add the never-lit face checks to a thermal report.

    Never-lit faces (``direct_solar_max == 0``) are judged against the indirect
    flux they absorb, from the ``indirect_solar`` and ``indirect_ir`` statistics.
    Faces whose largest absorbed indirect flux is zero (unforced) have identical
    forcing, so the standard deviation of their Tmin must not exceed
    ``args.coherence_max_k``. With fewer than 8 such faces this check gives a
    WARN. Faces with indirect flux (forced) fail when Tmin lies more than
    INVERSION_TOL_K below T_eq of their lowest forcing (`equilibrium_bracket`).
    Temperatures computed without the indirect flux that the bands record
    (flux recorded but not coupled into the boundary condition) put nearly
    all of them there. An empty view-factor matrix gives zero bands, so
    every never-lit face is then unforced. Forced faces
    more than INVERSION_TOL_K above T_eq of their highest forcing are counted,
    with a WARN when they exceed the fraction LAG_FRAC_WARN. T_floor is the
    lowest Tmin of the unforced faces, or 0 K when there are none.

    The bracket uses the sum of the two bands' minima and the sum of their
    maxima. These lie at or below the minimum, and at or above the maximum, of
    the total, so the bracket is never narrower than the true one.

    Without usable band statistics (absent, or a face count different from
    ``temperature_min.bin``) the result depends on the saved configuration
    (`radiation_declared`). If radiation is enabled, the scatter of all
    never-lit faces is reported as a WARN without a verdict. Otherwise every
    never-lit face is taken as unforced and the coherence threshold applies to
    all of them. Solar and IR band files that disagree on the face count give
    a WARN, and a face whose band minimum exceeds its band maximum gives a
    FAIL. In both cases no further never-lit check runs.

    Parameters
    ----------
    r : Report
        Report to add to.
    run : str
        Run output directory.
    args : argparse.Namespace
        Options of the ``thermal`` subcommand. ``coherence_max_k`` is used, and
        ``emissivity`` when present (default DEFAULT_EMISSIVITY).
    valid : numpy.ndarray of bool
        Faces with a computed temperature, shape ``(n_faces,)``.
    tv : numpy.ndarray
        Tmin of the valid faces [K].
    never : numpy.ndarray of bool
        Never-lit mask over ``tv``.
    """
    t_never = tv[never].astype(np.float64)
    n_never = int(never.sum())
    # getattr: a caller may build a namespace without this option.
    emissivity = getattr(args, "emissivity", DEFAULT_EMISSIVITY)

    # The forcing, if the run recorded it. `valid` selects the same faces the
    # temperatures were selected with, so every array here is face-aligned.
    try:
        f_lo = indirect_absorbed(run, "min")
        f_hi = indirect_absorbed(run, "max")
    except ValueError as exc:
        r.add("never-lit face coherence (std of Tmin)", "WARN",
              measured=f"{float(t_never.std()):.2f} K",
              note=f"the indirect-band statistics are inconsistent ({exc}), so "
                   f"the never-lit faces could not be attributed to their "
                   f"forcing; the scatter above is reported, not judged")
        return
    have_bands = f_lo is not None and f_hi is not None
    if have_bands and (len(f_lo) != len(valid) or len(f_hi) != len(valid)):
        have_bands = False
        r.add("indirect-band statistics face count", "WARN",
              measured=f"{len(f_lo)} vs {len(valid)} in temperature_min.bin",
              note="the indirect-band files do not cover the same mesh, so they "
                   "were not used")

    if not have_bands:
        declared = radiation_declared(run)
        std = float(t_never.std())
        if declared:
            # Radiation coupled but no bands recorded (gray radiosity, or a
            # multi-GPU pool without bands): the scatter cannot be attributed
            # to the forcing, so it is reported without a verdict.
            r.add("never-lit face coherence (std of Tmin)", "WARN",
                  measured=f"{std:.2f} K", threshold=f"<= {args.coherence_max_k} K",
                  note="this run declares radiation coupling but wrote no "
                       "indirect_solar/indirect_ir statistics, so the tight "
                       "threshold cannot be applied and the scatter cannot be "
                       "attributed. Re-run with band-separated indirect output "
                       "to get a verdict.")
            return
        r.add("never-lit face coherence (std of Tmin)",
              "PASS" if std <= args.coherence_max_k else "FAIL",
              measured=f"{std:.2f} K", threshold=f"<= {args.coherence_max_k} K",
              note="no indirect flux in this run, so every never-lit face is "
                   "unforced and must agree with the others. High scatter means "
                   "an initial-condition or forcing defect, not physics."
                   + ("" if declared is False else
                      " (No config beside the output; taken from the absence of "
                      "any indirect-flux record.)"))
        return

    fl, fh = f_lo[valid][never], f_hi[valid][never]
    # A minimum above the maximum means the files are not from the same window,
    # and the bracket they give is inverted.
    n_inverted = int((fl > fh).sum())
    if n_inverted:
        r.add("indirect-band min/max are a matched pair", "FAIL",
              measured=f"{n_inverted} never-lit faces have "
                       f"indirect_min > indirect_max", threshold="0 faces",
              note="the *_min and *_max statistics are not from the same "
                   "window, so no equilibrium bracket can be formed from them")
        return
    unforced = fh <= UNFORCED_FLUX_W
    forced = ~unforced

    # 1. Unforced faces, on the coherence threshold.
    n_un = int(unforced.sum())
    if n_un >= 8:
        std = float(t_never[unforced].std())
        r.add("unforced never-lit face coherence (std of Tmin)",
              "PASS" if std <= args.coherence_max_k else "FAIL",
              measured=f"{std:.2f} K over {n_un} faces",
              threshold=f"<= {args.coherence_max_k} K",
              note="faces that receive neither direct sun nor indirect flux have "
                   "identical forcing and must therefore agree. Scatter here is "
                   "an initial-condition defect (Chimaera 623: 18.00 K broken, "
                   "0.96 K fixed).")
    else:
        r.add("unforced never-lit face coherence (std of Tmin)", "WARN",
              measured=f"{n_un} faces",
              note="fewer than 8 never-lit faces receive zero indirect flux, so "
                   "the coherence threshold has too small a sample; the bracket "
                   "check below carries this run")

    # 2. Forced faces, against their own equilibrium bracket.
    n_fo = int(forced.sum())
    if n_fo == 0:
        return
    # T_floor is the coldest unforced never-lit face of this run, its
    # zero-forcing temperature. Without one it is 0 K, which lowers the low end
    # of the bracket and can only reduce the number of failures.
    if n_un:
        floor_k = float(t_never[unforced].min())
        floor_src = f"measured from this run's {n_un} unforced never-lit faces"
    else:
        floor_k = 0.0
        floor_src = ("0 K: this run has no unforced never-lit face to measure "
                     "the geothermal floor from, so the low end omits the "
                     "internal heat flux and is a weaker bound")
    lo, hi = equilibrium_bracket(fl[forced], fh[forced], floor_k, emissivity)
    t_fo = t_never[forced]
    below = t_fo < lo - INVERSION_TOL_K
    above = t_fo > hi + INVERSION_TOL_K
    n_below, n_above = int(below.sum()), int(above.sum())
    worst = float((lo - t_fo)[below].max()) if n_below else 0.0
    r.add("forced never-lit faces are not colder than their own equilibrium",
          "PASS" if n_below == 0 else "FAIL",
          measured=f"{n_below} of {n_fo} below by more than {INVERSION_TOL_K} K"
                   + (f" (worst {worst:.2f} K)" if n_below else ""),
          threshold="0 faces",
          note=f"T_eq(F) = (T_floor^4 + F/(eps*sigma))^(1/4) with eps="
               f"{emissivity} and T_floor={floor_k:.4f} K, {floor_src}. F is "
               f"the ABSORBED indirect flux the solver itself coupled in. A face "
               f"colder than equilibrium with the LEAST forcing it ever receives "
               f"is energy-forbidden. An empty view-factor matrix puts every one "
               f"of these faces below the bracket, which is the failure the old "
               f"std-only check passed.")
    frac_above = n_above / float(n_fo)
    r.add("forced never-lit faces sit inside the equilibrium bracket",
          "PASS" if frac_above <= LAG_FRAC_WARN else "WARN",
          measured=f"{100.0 * (n_fo - n_below - n_above) / n_fo:.3f}% inside, "
                   f"{n_above} above ({100.0 * frac_above:.2f}%)",
          threshold=f"<= {100.0 * LAG_FRAC_WARN:.0f}% above",
          note="above the high end is thermal lag, not an energy violation: a "
               "face still cooling from a season when it was lit, or from a "
               "column warmer than the surface. Reported so a large lag "
               "population is visible; it is not a failure.")


def cmd_thermal(args):
    """Check the statistics of one run and write the JSON report.

    Reads ``statistics/temperature_min.bin`` and ``direct_solar_max.bin``
    (FAIL if either is absent) and ``mesh.ply`` when present. Checks that the
    header face count equals the mesh face count (not checked without
    ``mesh.ply``), that Tmin has no NaN or inf, that no
    face is uncomputed (Tmin non-finite or at most CMB_K: WARN below the
    fraction INVALID_FRAC_FAIL, FAIL at or above it), and that no computed face
    has Tmin above TMAX_K. With at least 8 never-lit faces it adds the
    never-lit checks (`_never_lit_checks`) and the inversion check: a lit face
    colder than the coldest never-lit face by more than INVERSION_TOL_K is a
    WARN, or a FAIL with ``--strict-inversion``. Fewer never-lit faces give a
    WARN. Uncomputed faces are left out of the later checks. A file whose
    header count differs from its number of values raises ValueError
    (`stat`) before any report is written.

    Parameters
    ----------
    args : argparse.Namespace
        ``run_dir``, ``out`` (default ``RUN_DIR/qa_thermal.json``),
        ``coherence_max_k``, and optionally ``emissivity`` and
        ``strict_inversion``.

    Returns
    -------
    int
        1 if any check failed, else 0.
    """
    run = args.run_dir
    r = Report(run, "thermal-statistics")

    n_mesh = mesh_face_count(run)
    tmin, ds = stat(run, "temperature_min.bin"), stat(run, "direct_solar_max.bin")
    if tmin is None or ds is None:
        r.add("statistics present", "FAIL", note="temperature_min.bin / direct_solar_max.bin missing")
        return r.finish(args.out or os.path.join(run, "qa_thermal.json"))

    n_hdr = stat_header(run, "temperature_min.bin")
    r.add("statistics header face-count matches mesh.ply",
          "PASS" if (n_mesh is None or n_hdr == n_mesh == len(tmin)) else "FAIL",
          measured=f"header={n_hdr}, body={len(tmin)}", threshold=n_mesh,
          note="" if n_mesh else "no mesh.ply; count unverified")

    nan = int((~np.isfinite(tmin)).sum())
    r.add("no NaN/inf in temperature_min", "PASS" if nan == 0 else "FAIL", measured=nan, threshold=0)

    invalid = ~np.isfinite(tmin) | (tmin <= CMB_K)
    frac = float(invalid.sum()) / len(tmin)
    r.add("uncomputed faces (Tmin <= 2.7 K)",
          "PASS" if frac == 0 else ("WARN" if frac < INVALID_FRAC_FAIL else "FAIL"),
          measured=f"{int(invalid.sum())} ({frac:.2e})", threshold=f"< {INVALID_FRAC_FAIL:.0e}",
          note="excluded from the checks below" if invalid.any() else "")

    hot = int((tmin[~invalid] > TMAX_K).sum())
    r.add("temperatures below the 500 K clamp", "PASS" if hot == 0 else "FAIL", measured=hot, threshold=0)

    v = ~invalid
    tv, dv = tmin[v], ds[v]
    never, lit = dv <= 0, dv > 0
    if never.sum() < 8:
        r.add("never-lit coherence", "WARN", note=f"only {int(never.sum())} never-lit faces; not evaluated")
    else:
        _never_lit_checks(r, run, args, v, tv, never)

        floor = float(tv[never].min())
        viol = int((tv[lit] < floor - INVERSION_TOL_K).sum())
        # `direct_solar_max == 0` means not lit during the statistics window, not
        # permanently shadowed. On a window shorter than one rotation, night-side
        # faces still warm from earlier sunlight can be warmer than lit polar
        # slopes. The inversion is therefore a WARN unless --strict-inversion
        # asserts that the window spans at least one full rotation.
        strict = getattr(args, "strict_inversion", False)
        status = "PASS" if viol == 0 else ("FAIL" if strict else "WARN")
        r.add("no forbidden inversion (lit face colder than the shadow floor)",
              status, measured=viol, threshold=0,
              note=f"shadow floor = {floor:.2f} K. "
                   + ("" if viol == 0 else
                      "Only a real violation if the window spans >= 1 full rotation, so that "
                      "'never lit' means permanently shadowed rather than merely nightside. "
                      "Pass --strict-inversion to make this a hard failure."))

    return r.finish(args.out or os.path.join(run, "qa_thermal.json"))


# ------------------------------------------------------------------ derived
def cmd_derived(args):
    """Check that a derived FITS product differs from its parent.

    Frames of ``--parent`` and ``--derived`` are paired in name order, and the
    first ``--max-frames`` pairs are compared in HDU ``--ext`` on on-body
    pixels (FACE_IDX >= 0, or every pixel without FACE_IDX). FAIL when either
    side has no frames, when the frame counts differ, or when any compared
    frame is unchanged (max |delta| = 0, a transform that did nothing).

    Returns
    -------
    int
        1 if any check failed, else 0.
    """
    r = Report(f"{args.derived} vs {args.parent}", "derived-product")
    pf, df = _fits_frames(args.parent), _fits_frames(args.derived)
    if not pf or not df:
        r.add("frames present", "FAIL", note=f"parent={len(pf)} derived={len(df)}")
        return r.finish(args.out)

    r.add("frame count matches parent", "PASS" if len(pf) == len(df) else "FAIL",
          measured=len(df), threshold=len(pf))

    n = min(len(pf), len(df), args.max_frames)
    deltas, identical = [], 0
    for a, b in zip(pf[:n], df[:n]):
        pa, face = _read(a, args.ext)
        da, _ = _read(b, args.ext)
        on = (face >= 0) if face is not None else np.ones_like(pa, bool)
        d = float(np.abs(da[on] - pa[on]).max()) if on.any() else 0.0
        deltas.append(d)
        identical += (d == 0.0)

    worst, med = float(np.max(deltas)), float(np.median(deltas))
    r.add(f"derived {args.ext} differs from parent",
          "PASS" if identical == 0 else "FAIL",
          measured=f"{identical}/{n} frames identical, median max|delta|={med:.4g}",
          threshold="0 identical frames",
          note="max|delta| == 0 means the transform was a NO-OP. A camera-noise "
               "post-processor once perturbed the wrong HDU and shipped clean frames as 'noisy' for months.")
    r.d["max_abs_delta"] = worst
    return r.finish(args.out)


# ------------------------------------------------------------------ signal
def cmd_signal(args):
    """Check that an on-body FITS field holds data.

    Reads HDU ``--ext`` of the first ``--max-frames`` frames of PATH (a FITS
    file or a directory of them). FAIL when there are no frames or every
    on-body pixel is zero. WARN when no frame has at least ``--min-distinct``
    distinct on-body values. With ``--degeneracy-ext``, that HDU of the first
    frame is tested for values that are constant over each facet: for up to
    200 facets (lowest index first) covering at least max(8, 95th percentile)
    pixels, the number of distinct values per pixel is computed, and a median
    below ``--quantization-ratio`` gives a WARN. A frame without FACE_IDX
    gives a WARN for that test.

    Returns
    -------
    int
        1 if any check failed, else 0.
    """
    r = Report(args.path, "signal")
    frames = _fits_frames(args.path)[: args.max_frames]
    if not frames:
        r.add("frames present", "FAIL", note="no .fits found")
        return r.finish(args.out)

    tot_on, tot_nz, distinct, vmax = 0, 0, 0, 0.0
    for fp in frames:
        d, face = _read(fp, args.ext)
        on = (face >= 0) if face is not None else np.ones_like(d, bool)
        tot_on += int(on.sum())
        tot_nz += int((d[on] != 0).sum())
        distinct = max(distinct, int(np.unique(d[on]).size))
        vmax = max(vmax, float(np.abs(d[on]).max()) if on.any() else 0.0)

    r.add(f"on-body {args.ext} is not all-zero",
          "PASS" if tot_nz > 0 else "FAIL",
          measured=f"{tot_nz}/{tot_on} non-zero px, max={vmax:.4g}", threshold="> 0 non-zero",
          note="an all-zero on-body field means this product was never rendered. Four EMA "
               "asteroids shipped 'noisy IR' that was Gaussian noise on nothing.")

    r.add(f"{args.ext} is not degenerate (distinct values)",
          "PASS" if distinct >= args.min_distinct else "WARN",
          measured=distinct, threshold=f">= {args.min_distinct}",
          note="a near-constant field is usually a fill value, not data")

    if args.degeneracy_ext:
        d, face = _read(frames[0], args.degeneracy_ext)
        if face is None:
            r.add("per-facet degeneracy", "WARN", note="no FACE_IDX")
        else:
            ids, cnt = np.unique(face[face >= 0], return_counts=True)
            big = ids[cnt >= max(8, int(np.percentile(cnt, 95)))]
            ratios = []
            for b in big[:200]:
                m = face == b
                ratios.append(np.unique(d[m]).size / m.sum())
            med = float(np.median(ratios)) if ratios else 1.0
            r.add(f"{args.degeneracy_ext} varies per pixel, not per facet",
                  "PASS" if med >= args.quantization_ratio else "WARN",
                  measured=f"median distinct/px = {med:.3f} over {len(ratios)} large facets",
                  threshold=f">= {args.quantization_ratio}",
                  note="a low ratio means the field is FACET-QUANTIZED, not per-pixel. "
                       "Camera LATITUDE/LONGITUDE were facet-centroid values; six rounds of "
                       "renderer rework chased that before anyone histogrammed the input.")
    return r.finish(args.out)


# ------------------------------------------------------------------ manifest
def cmd_manifest(args):
    """Record what produced an output directory in ``OUT_DIR/manifest.json``.

    Records the UTC time, the commit, branch and dirty state of the
    repository (``$PTM``, or the parent of this script's directory), the
    ``--cmdline`` text, the ``mesh.ply`` face count, and with ``--binary`` the
    binary's md5. When the binary lies under a directory whose name starts with
    ``build``, the md5s of up to 24 ``.dylib`` files below it (first in path
    order) are recorded too. ``--expected-cells``, ``--expected-timesteps`` and
    ``--expected-frames`` are stored as given. A git command that fails is
    recorded as null, and as not dirty. Prints the manifest and warns on
    stderr when the tree is dirty.

    Returns
    -------
    int
        0.
    """
    out = os.path.join(args.out_dir, "manifest.json")
    git = "/Library/Developer/CommandLineTools/usr/bin/git"
    repo = os.environ.get("PTM", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def sh(cmd):
        """Stdout of a command run in the repository, or None if empty or failed."""
        try:
            return subprocess.run(cmd, cwd=repo, capture_output=True, text=True,
                                  timeout=120).stdout.strip() or None
        except Exception:
            return None

    man = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "commit": sh([git, "rev-parse", "HEAD"]),
           "branch": sh([git, "rev-parse", "--abbrev-ref", "HEAD"]),
           "dirty": bool(sh([git, "status", "--porcelain"])),
           "cmdline": args.cmdline,
           "mesh_face_count": mesh_face_count(args.out_dir)}

    if args.binary and os.path.exists(args.binary):
        man["binary"] = {"path": args.binary, "md5": md5(args.binary)}
        # The executable links the engine libraries dynamically, so a change
        # confined to a library leaves its md5 unchanged. The libraries are
        # found by walking the build tree rather than by asking otool.
        build = os.path.dirname(os.path.abspath(args.binary))
        while build != "/" and not os.path.basename(build).startswith("build"):
            build = os.path.dirname(build)
        if os.path.basename(build).startswith("build"):
            man["build_dir"] = build
            libs = sorted(glob.glob(os.path.join(build, "**", "*.dylib"), recursive=True))[:24]
            man["libs"] = {os.path.relpath(l, build): md5(l) for l in libs}
    for k in ("expected_cells", "expected_timesteps", "expected_frames"):
        v = getattr(args, k)
        if v is not None:
            man[k] = v

    os.makedirs(args.out_dir, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(man, fh, indent=2)
    print(json.dumps(man, indent=2))
    print(f"\nwrote {out}")
    if man["dirty"]:
        print("WARNING: the working tree is dirty -- this output is not reproducible "
              "from `commit` alone.", file=sys.stderr)
    return 0


# ------------------------------------------------------------------ liveness
def cmd_liveness(args):
    """Report the state of a job from its own heartbeat file.

    Reads ``DIR/progress.json`` (written by ``scripts/ptm_progress.py``) and
    prints a JSON record with the state, the progress counters, whether the
    recorded pid exists, and the minutes since ``last_advance_utc``. A stall is
    judged only from the heartbeat, never from process listings or file times.
    The state is decided in this order:

    UNKNOWN (exit 3): there is no ``progress.json``, so the job writes no
    heartbeat and its state cannot be determined.
    FAILED (exit 1): the ``failed`` field is set.
    DONE (exit 0): the ``finished`` field is set.
    SIM_DOWN (exit 1): a ``pid`` is recorded and no process has that pid.
    WEDGE_SUSPECT (exit 1): ``last_advance_utc`` is more than ``--stall-min``
    minutes old (default 60).
    RUNNING (exit 0): otherwise, including when no pid is recorded.

    A pid owned by another user counts as alive, and the pid is not checked to
    belong to the job.

    Returns
    -------
    int
        The exit status above.
    """
    p = os.path.join(args.dir, "progress.json")
    if not os.path.exists(p):
        print(json.dumps({"state": "UNKNOWN", "reason": "no progress.json; this job writes no "
                                                        "heartbeat. Liveness cannot be determined -- "
                                                        "say so, do not guess from `ps`."}, indent=2))
        return 3
    hb = json.load(open(p))
    now = datetime.now(timezone.utc)
    last = datetime.fromisoformat(hb["last_advance_utc"].replace("Z", "+00:00"))
    age_min = (now - last).total_seconds() / 60.0

    alive = None
    if hb.get("pid"):
        try:
            os.kill(int(hb["pid"]), 0)
            alive = True
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True

    # A finished job and a dead one both have a stopped heartbeat and no
    # process. Only the job can tell them apart, through `finished` and `failed`.
    if hb.get("failed"):
        state, rc = "FAILED", 1
    elif hb.get("finished"):
        state, rc = "DONE", 0
    elif alive is False:
        state, rc = "SIM_DOWN", 1
    elif age_min > args.stall_min:
        state, rc = "WEDGE_SUSPECT", 1
    else:
        state, rc = "RUNNING", 0

    out = {"state": state, "unit": hb.get("unit"), "unit_total": hb.get("unit_total"),
           "unit_label": hb.get("unit_label"), "pid": hb.get("pid"), "pid_alive": alive,
           "minutes_since_advance": round(age_min, 2), "stall_min": args.stall_min}
    if hb.get("unit") and hb.get("unit_total"):
        out["percent"] = round(100.0 * hb["unit"] / hb["unit_total"], 1)
    print(json.dumps(out, indent=2))
    return rc


# ------------------------------------------------------------------ figure provenance
def _sha256(path, limit=None):
    """SHA-256 hex digest of a file. ``limit`` is not used."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def cmd_figure(args):
    """Record, or check, what produced a figure.

    Without ``--check``, writes ``FIGURE.provenance.json`` with the figure's
    sha256, the UTC time, the repository commit and dirty state, the md5 of
    ``--script`` and whether git tracks it, and the md5 and size of each
    ``--input`` that exists (inputs that do not exist are left out). Warns on
    stderr when the script is not tracked.

    With ``--check``, compares the md5 of the recorded script and inputs with
    the files now on disk. A recorded file that has been deleted is not
    reported.

    Returns
    -------
    int
        1 if the figure does not exist (recording), or if the provenance file
        is absent or a recorded file changed (checking), else 0.
    """
    prov = args.figure + ".provenance.json"
    if args.check:
        if not os.path.exists(prov):
            print(f"FAIL: {args.figure} has no provenance. A reported figure must record its "
                  f"generating script, that script's hash, and its input hashes.")
            return 1
        d = json.load(open(prov))
        stale = []
        s = d.get("script")
        if s and os.path.exists(s["path"]) and md5(s["path"]) != s["md5"]:
            stale.append(f"script changed: {s['path']}")
        for i in d.get("inputs", []):
            if os.path.exists(i["path"]) and md5(i["path"]) != i["md5"]:
                stale.append(f"input changed: {i['path']}")
        for m in stale:
            print(f"STALE: {m}")
        print("PASS: provenance present and current" if not stale
              else "FAIL: figure is stale w.r.t. its recorded provenance")
        return 1 if stale else 0

    if not os.path.exists(args.figure):
        print(f"FAIL: no such figure {args.figure}", file=sys.stderr)
        return 1
    git = "/Library/Developer/CommandLineTools/usr/bin/git"
    repo = os.environ.get("PTM", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def sh(c):
        """Stdout of a command run in the repository, or None if empty or failed."""
        try:
            return subprocess.run(c, cwd=repo, capture_output=True, text=True,
                                  timeout=120).stdout.strip() or None
        except Exception:
            return None

    d = {"figure": os.path.abspath(args.figure), "sha256": _sha256(args.figure),
         "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "commit": sh([git, "rev-parse", "HEAD"]),
         "dirty": bool(sh([git, "status", "--porcelain"]))}
    if args.script:
        d["script"] = {"path": os.path.abspath(args.script), "md5": md5(args.script),
                       "tracked": bool(sh([git, "ls-files", args.script]))}
        if not d["script"]["tracked"]:
            print("WARNING: the generating script is UNTRACKED. It is one `rm` from gone, and "
                  "this figure is then unregenerable.", file=sys.stderr)
    d["inputs"] = [{"path": os.path.abspath(i), "md5": md5(i), "bytes": os.path.getsize(i)}
                   for i in (args.input or []) if os.path.exists(i)]
    with open(prov, "w") as fh:
        json.dump(d, fh, indent=2)
    print(json.dumps(d, indent=2))
    print(f"\nwrote {prov}")
    return 0


# ------------------------------------------------------------------ precommit
GIT = "/Library/Developer/CommandLineTools/usr/bin/git"


def _git_env():
    """Copy of ``os.environ`` without the ``GIT_*`` variables.

    With ``GIT_DIR`` or ``GIT_WORK_TREE`` exported, as inside a hook,
    ``git rebase -x`` or ``git bisect run``, git works on that repository
    whatever directory it is run in. Every git call here uses this
    environment, so the working directory selects the repository.
    """
    env = dict(os.environ)
    for k in [k for k in env if k.startswith("GIT_")]:
        del env[k]
    return env


def _git(argv, cwd):
    """Run git and return its standard output.

    A failure raises, so that a git error is never read as an empty diff.

    Parameters
    ----------
    argv : list of str
        git arguments.
    cwd : str
        Directory to run in.

    Returns
    -------
    str
        Standard output.

    Raises
    ------
    RuntimeError
        If git exits non-zero.
    subprocess.TimeoutExpired
        If git runs longer than 600 s.
    """
    out = subprocess.run([GIT] + argv, cwd=cwd, capture_output=True, text=True,
                         env=_git_env(), timeout=600)
    if out.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(argv)} failed in {cwd} (exit {out.returncode}): "
            + (out.stderr.strip() or "<no stderr>"))
    return out.stdout


def _hunks(argv, repo):
    """Hash every hunk of a ``git diff``, per file.

    Parameters
    ----------
    argv : list of str
        ``git diff`` arguments. Callers pass ``-U0`` so that a hunk holds only
        changed lines and its hash does not depend on the lines around it.
    repo : str
        Checkout to run in.

    Returns
    -------
    dict
        ``{path: [md5 of the hunk's added and removed lines, ...]}``.

    Raises
    ------
    RuntimeError
        If git fails (`_git`).
    """
    out = _git(argv, repo)
    files, cur, buf = {}, None, []

    def flush():
        """Store the md5 of the current hunk, if any."""
        if cur and buf:
            files.setdefault(cur, []).append(hashlib.md5("\n".join(buf).encode()).hexdigest())

    for line in out.split("\n"):
        if line.startswith("diff --git "):
            flush(); buf = []
            cur = line.split(" b/")[-1]
        elif line.startswith("@@"):
            flush(); buf = []
        # A tuple, not `in "+-"`: `"" in "+-"` is True, which would fold empty
        # lines into the hunk and make its hash depend on what follows it.
        elif line[:1] in ("+", "-") and not line.startswith(("+++", "---")):
            buf.append(line)
    flush()
    return files


def _toplevel(path):
    """Top-level directory of the git checkout that contains a path.

    git returns the path as the file system stores it: symlinks resolved, and
    on a case-insensitive volume the stored letter case, which can differ from
    the spelling in ``$PTM``. Callers therefore compare directories with
    ``os.path.samefile``, not with ``==``.

    Parameters
    ----------
    path : str
        Directory to ask about.

    Returns
    -------
    str or None
        ``git rev-parse --show-toplevel``, or None if ``path`` is not a
        directory inside a checkout or git fails.
    """
    if not path or not os.path.isdir(path):
        return None
    try:
        out = subprocess.run([GIT, "rev-parse", "--show-toplevel"], cwd=path,
                             capture_output=True, text=True,
                             env=_git_env(), timeout=60)
    except Exception:                                        # noqa: BLE001
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def _resolve_repo():
    """Checkout that precommit works on, cross-checked with the current directory.

    The checkout is ``$PTM``, or else the parent of this script's directory.
    precommit stops (exit 2) when that directory is not a git checkout, when
    the two checkouts cannot be compared, or when the current directory lies
    in a different checkout, since a diff of one tree is no evidence about the
    other. When the current directory is in no checkout, the named one is used
    and the note states that it could not be cross-checked.

    Returns
    -------
    repo : str or None
        Top-level directory of the checkout, or None when precommit must stop.
    note : str
        The error message or the note, or ``""``.
    """
    env = os.environ.get("PTM")
    asked = env or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = "$PTM" if env else "the script's own parent directory"
    asked_top = _toplevel(asked)
    if asked_top is None:
        return None, (f"REFUSED: {asked!r} (from {source}) is not a git "
                      f"checkout, so there is nothing to verify. Point $PTM at "
                      f"the working tree you mean.")
    here_top = _toplevel(os.getcwd())
    if here_top is None:
        # Not run from inside a checkout: nothing to cross-check, so proceed
        # with a note.
        return asked_top, (f"NOTE: the current directory {os.getcwd()!r} is not "
                           f"inside a git checkout, so the repository below "
                           f"could not be cross-checked. Verifying {asked_top} "
                           f"(from {source}).")
    try:
        same = os.path.samefile(asked_top, here_top)
    except OSError as exc:                                   # pragma: no cover
        return None, (f"REFUSED: {asked_top} and {here_top} could not be "
                      f"compared ({exc}). Not proceeding on a repository this "
                      f"tool cannot identify.")
    if not same:
        return None, (
            f"REFUSED: this command would verify a DIFFERENT checkout than the "
            f"one you are in.\n"
            f"  {source} resolves to : {asked_top}\n"
            f"  the current directory: {here_top}\n"
            f"A diff of the first tree says nothing about the second, and that "
            f"silence is what shipped false PASSes. Re-run with "
            f"PTM={here_top} , or cd into the tree you meant.")
    return asked_top, ""


def _git_path(repo, rel):
    """Path of a file inside the git directory of a checkout.

    In a linked worktree ``.git`` is a file, not a directory, so the location
    is taken from ``git rev-parse --git-path`` (``.git/<rel>`` in a normal
    checkout, ``<main>/.git/worktrees/<name>/<rel>`` in a worktree).

    Parameters
    ----------
    repo : str
        Checkout.
    rel : str
        Path relative to the git directory.

    Returns
    -------
    str
        The path git gives, joined to ``repo`` when relative, or
        ``<repo>/.git/<rel>`` if git fails.
    """
    try:
        out = subprocess.run([GIT, "rev-parse", "--git-path", rel], cwd=repo,
                             capture_output=True, text=True,
                             env=_git_env(), timeout=60)
        p = out.stdout.strip()
        if out.returncode == 0 and p:
            return p if os.path.isabs(p) else os.path.join(repo, p)
    except Exception:
        pass
    return os.path.join(repo, ".git", rel)


def cmd_precommit(args):
    """Find staged hunks that were already in the working tree before editing began.

    ``git add <path>`` stages every change in that path, including changes
    that were there before. ``--snapshot`` hashes every hunk of
    ``git diff HEAD -U0`` (staged and unstaged changes) and stores the hashes,
    with the checkout path, in ``ptm_precommit_snapshot.json`` in the git
    directory, or in ``--snapshot-file``. ``--verify`` hashes the hunks of
    ``git diff --cached -U0`` and reports, per file, the staged hunks whose hash
    is in the snapshot. A hunk is known by its added and removed lines only, so
    a pre-existing hunk that was edited further, or that an adjacent new edit
    merged into, is not recognized.

    Usage:  precommit --snapshot     before editing
            precommit --verify       after ``git add``, before ``git commit``

    Returns
    -------
    int
        0 when no pre-existing hunk is staged (including staged paths without
        a content hunk, reported with a caveat), and after a snapshot. 1 when
        pre-existing hunks are staged, there is no snapshot, or nothing is
        staged. 2 when the checkout is rejected (`_resolve_repo`), the snapshot
        was taken in another checkout or cannot be read or written, or git
        fails.
    """
    repo, note = _resolve_repo()
    if repo is None:
        print(note, file=sys.stderr)
        return 2
    if note:
        print(note, file=sys.stderr)
    snap = args.snapshot_file or _git_path(repo, "ptm_precommit_snapshot.json")

    def verdict(**kw):
        """Print the verdict JSON, with every key present on every path."""
        d = {"repo": repo, "snapshot": snap, "staged_files": 0,
             "staged_paths": [], "staged_path_count": 0,
             "your_hunks": 0, "pre_existing_hunks_staged": {}}
        d.update(kw)
        print(json.dumps(d, indent=2))

    try:
        if args.snapshot:
            pre = _hunks(["diff", "HEAD", "-U0"], repo)
            with open(snap, "w") as fh:
                json.dump({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "repo": repo, "pre_existing": pre}, fh, indent=2)
            n = sum(len(v) for v in pre.values())
            print(f"snapshot: {n} pre-existing hunks across {len(pre)} files "
                  f"in {repo} -> {snap}")
            return 0

        if not os.path.exists(snap):
            print("FAIL: no snapshot. Run `precommit --snapshot` before you start editing, so the "
                  "tool can tell your hunks from ones that were already there.", file=sys.stderr)
            return 1
        with open(snap) as fh:
            recorded = json.load(fh)
        pre = recorded["pre_existing"]
        # A snapshot records its checkout, and one taken in another checkout
        # (possible with --snapshot-file) gives exit 2. A snapshot without a
        # `repo` key is accepted.
        snap_repo = recorded.get("repo")
        if snap_repo and not (os.path.isdir(snap_repo)
                              and os.path.samefile(snap_repo, repo)):
            print(f"REFUSED: the snapshot {snap} was taken in {snap_repo}, not "
                  f"{repo}. Scoring one tree's staged hunks against another "
                  f"tree's baseline says nothing about either. Take a snapshot "
                  f"in this checkout.", file=sys.stderr)
            return 2
        # Staged paths by name first: a rename or a mode change has no content
        # hunk and would otherwise look like an empty index.
        names = [n for n in _git(["diff", "--cached", "--name-only"], repo).split("\n") if n]
        staged = _hunks(["diff", "--cached", "-U0"], repo)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"REFUSED: git could not be consulted: {exc}", file=sys.stderr)
        return 2
    except (ValueError, KeyError, OSError) as exc:
        # ValueError includes json.JSONDecodeError. An unreadable snapshot
        # means the check could not run.
        print(f"REFUSED: the snapshot {snap} could not be read "
              f"({type(exc).__name__}: {exc}). Take a fresh one.", file=sys.stderr)
        return 2

    if not names:
        verdict()
        print("\nREFUSED: nothing staged -- nothing verified.\n"
              "         `git diff --cached` is empty in this checkout, so there is no\n"
              "         commit here for this gate to have an opinion about. Stage the\n"
              "         files you mean to commit and run this again.", file=sys.stderr)
        return 1

    bad, mine = {}, 0
    for f, hs in staged.items():
        already = set(pre.get(f, []))
        carried = [h for h in hs if h in already]
        mine += len(hs) - len(carried)
        if carried:
            bad[f] = len(carried)

    # `staged_files` counts files with content hunks, `staged_path_count` every
    # staged path.
    verdict(staged_files=len(staged), staged_paths=names,
            staged_path_count=len(names), your_hunks=mine,
            pre_existing_hunks_staged=bad)
    if bad:
        print("\nFAIL: the staged diff contains hunks that existed BEFORE this session.\n"
              "      They are not yours. Unstage them (`git restore --staged <file>`), or\n"
              "      disclose them explicitly in the commit message.", file=sys.stderr)
        return 1
    if not staged:
        # Paths are staged but none has a content hunk (a rename, a mode change
        # or an empty file), so nothing was compared line by line.
        print(f"\nPASS with a caveat: {len(names)} path(s) are staged but none carries a\n"
              f"      content hunk (a rename, a mode change or an empty file). Nothing\n"
              f"      pre-existing rode along, and nothing was line-by-line verified.")
        return 0
    print("\nPASS: every staged hunk was authored after the snapshot.")
    return 0


# ------------------------------------------------- precommit selftest (hermetic)
def _pc_run(tool, argv, cwd, ptm=None):
    """Run ``tool precommit argv`` in a scratch checkout.

    Parameters
    ----------
    tool : str
        The ``ptm_qa.py`` to run.
    argv : list of str
        Arguments after ``precommit``.
    cwd : str
        Directory to run in.
    ptm : str, optional
        Value of ``$PTM`` for the child. Unset when None.

    Returns
    -------
    tuple of (int, str)
        Exit code, and standard output followed by standard error.
    """
    env = _git_env()          # no GIT_* from the caller's environment
    env.pop("PTM", None)      # $PTM only as given
    if ptm is not None:
        env["PTM"] = ptm
    out = subprocess.run([sys.executable, tool, "precommit"] + argv, cwd=cwd,
                         env=env, capture_output=True, text=True, timeout=600)
    return out.returncode, (out.stdout + out.stderr)


def _pc_git(argv, cwd):
    """Run git in a scratch repository, independent of the user's git setup.

    ``GIT_*`` variables are removed so that the commands cannot reach the
    user's repository, and commit signing and hooks are turned off so that a
    global setting cannot make the scratch commit fail.

    Raises
    ------
    subprocess.CalledProcessError
        If git exits non-zero.
    """
    subprocess.run([GIT, "-c", "commit.gpgsign=false",
                    "-c", "core.hooksPath=/dev/null"] + argv,
                   cwd=cwd, env=_git_env(), check=True,
                   capture_output=True, text=True)


def _pc_repo(root, name):
    """Create a git repository at ``root/name`` with one commit of ``tracked.txt`` and return its path."""
    path = os.path.join(root, name)
    os.makedirs(path)
    _pc_git(["init", "-q"], path)
    _pc_git(["config", "user.email", "selftest@example.invalid"], path)
    _pc_git(["config", "user.name", "ptm_qa selftest"], path)
    with open(os.path.join(path, "tracked.txt"), "w") as fh:
        fh.write("original\n")
    _pc_git(["add", "tracked.txt"], path)
    _pc_git(["commit", "-qm", "base"], path)
    return path


def cmd_precommit_selftest(args):
    """Run ``precommit`` against scratch git repositories and check its verdicts.

    Five cases: nothing staged (exit 1), ``$PTM`` naming a checkout other than
    the current directory (exit 2), the same checkout named in another letter
    case (exit 0, skipped on a case-sensitive file system), a staged edit made
    after the snapshot (exit 0), and a staged hunk that predates the snapshot
    (exit 1). Each case is checked by its exit code and by a phrase of its
    output, since exit 1 has more than one cause, and every ``--snapshot`` call
    must succeed. ``--tool`` selects another copy of ``ptm_qa.py`` to test.
    Needs no PTM3D output.

    Returns
    -------
    int
        1 if any case fails or the repositories cannot be built, else 0.
    """
    import shutil
    import tempfile
    tool = os.path.abspath(args.tool or __file__)
    root = tempfile.mkdtemp(prefix="ptm_qa_pc_")
    cases, bad = [], 0

    def snapshot(path):
        """Take a snapshot in ``path``. Raises RuntimeError if it fails."""
        rc, out = _pc_run(tool, ["--snapshot"], path, ptm=path)
        if rc != 0:
            raise RuntimeError(f"--snapshot failed in {path} (exit {rc}): {out}")

    try:
        def stage_a_new_hunk(path, text):
            """Append a line to tracked.txt in ``path`` and stage it."""
            with open(os.path.join(path, "tracked.txt"), "w") as fh:
                fh.write("original\n" + text + "\n")
            _pc_git(["add", "tracked.txt"], path)

        # 1. Nothing staged. A snapshot exists, so the exit 1 must come from
        # the empty index and not from a missing snapshot.
        a = _pc_repo(root, "empty_index")
        snapshot(a)
        rc, out = _pc_run(tool, ["--verify"], a, ptm=a)
        cases.append(("empty index must be REFUSED, not passed", rc, 1,
                      "nothing staged", out))

        # 2. $PTM names another checkout. Both carry a snapshot, as a main
        # checkout often does from an earlier session.
        b = _pc_repo(root, "the_tree_you_are_in")
        c = _pc_repo(root, "the_other_tree")
        snapshot(b)
        snapshot(c)
        stage_a_new_hunk(b, "a hunk in the tree you are actually in")
        rc, out = _pc_run(tool, ["--verify"], b, ptm=c)
        cases.append(("a repo that disagrees with the cwd must be REFUSED",
                      rc, 2, "DIFFERENT checkout", out))

        # 3. The same checkout named in another letter case must still pass.
        # git returns both paths in the stored spelling, so this case shows
        # that the cross-check does not stop a valid run. It does not show
        # that samefile is needed in place of ==.
        cs = _pc_repo(root, "Case_Spelling")
        other_case = os.path.join(root, "case_spelling")
        if os.path.isdir(other_case) and os.path.samefile(other_case, cs):
            snapshot(cs)
            stage_a_new_hunk(cs, "mine, written after the snapshot")
            rc, out = _pc_run(tool, ["--verify"], cs, ptm=other_case)
            cases.append(("do-no-harm: the same tree spelled in another case "
                          "must PASS", rc, 0, "PASS: every staged hunk", out))
        else:
            print("  [skip] this filesystem is case-SENSITIVE; the case arm "
                  "cannot be built here")

        # 4. An edit made after the snapshot and staged passes.
        d = _pc_repo(root, "genuine")
        snapshot(d)
        stage_a_new_hunk(d, "mine, written after the snapshot")
        rc, out = _pc_run(tool, ["--verify"], d, ptm=d)
        cases.append(("a genuine staged edit must PASS", rc, 0,
                      "PASS: every staged hunk", out))

        # 5. An edit made before the snapshot and then staged fails.
        e = _pc_repo(root, "foreign_hunk")
        with open(os.path.join(e, "tracked.txt"), "w") as fh:
            fh.write("someone else's held edit\n")
        snapshot(e)                                 # after the pre-existing edit
        _pc_git(["add", "tracked.txt"], e)
        rc, out = _pc_run(tool, ["--verify"], e, ptm=e)
        cases.append(("a hunk that predates the snapshot must FAIL", rc, 1,
                      "existed BEFORE this session", out))
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        # A case that cannot be built counts as a failure.
        print(f"[ FAIL ] the selftest could not build its fixtures: "
              f"{type(exc).__name__}: {exc}")
        bad += 1
    finally:
        shutil.rmtree(root, ignore_errors=True)

    for title, rc, want, needle, out in cases:
        ok = (rc == want) and (needle in out)
        bad += not ok
        print(f"[{'  ok  ' if ok else ' FAIL '}] {title}\n"
              f"         exit {rc} (expected {want}), message "
              f"{'carries' if needle in out else 'MISSING'} {needle!r}")
        if not ok:
            print("         " + "\n         ".join(out.strip().split("\n")[-6:]))
    print(f"\nprecommit-selftest: {len(cases)-bad}/{len(cases)} cases behave as "
          f"specified  [tool: {tool}]")
    return 1 if bad else 0


# ------------------------------------------------------------------ selftest
def _registered_run(name):
    """Run directory registered under a name in the local fixture registry.

    The registry is ``~/.ptm3d/test_fixtures.json`` (or the file named by
    ``$PTM3D_TEST_FIXTURES``), read through ``src/python/tests/local_fixtures.py``.

    Parameters
    ----------
    name : str
        Fixture name.

    Returns
    -------
    str or pathlib.Path or None
        The run directory, or None when the name is not registered, the path
        is not a directory, or the helper cannot be imported (a note is
        printed in that case).
    """
    tests_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "src", "python", "tests")
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    try:
        import local_fixtures
    except ImportError as exc:
        # Printed, so that "could not look" is not mistaken for "not registered".
        print(f"NOTE: the local test-fixture helper could not be imported "
              f"from {tests_dir} ({exc}); registered runs are unavailable.")
        return None
    path = local_fixtures.optional_fixture(name)
    return path if path is not None and os.path.isdir(str(path)) else None


def cmd_selftest(args):
    """Run the thermal, signal and derived checks on archived runs and compare exit codes.

    Inputs are asteroid runs and renders under ``$PTM_EMA_ROOT`` (default
    ``output/ema``, relative to the current directory), a global lunar run
    without radiation at a fixed path under the home directory, and the run
    registered as ``lunar_radiation_run`` (`_registered_run`). Each case
    expects a given exit code, including cases that must fail. A case whose
    input is absent is dropped and listed. Reports go to ``/tmp/_qa_*.json``.

    Returns
    -------
    int
        1 if no case ran or any case gave an unexpected exit code, else 0.
    """
    E = os.environ.get("PTM_EMA_ROOT", "output/ema")
    C = f"{E}/thermal/623chimaera"
    cases = [
        ("thermal: archived BROKEN field (5bfbdbe) must FAIL",
         ["thermal", f"{C}/flyby_preTerminatorFix_20260704_142231", "--out", "/tmp/_qa_bad.json"], 1),
        ("thermal: current GOOD field (79f091e) must PASS",
         ["thermal", f"{C}/flyby", "--out", "/tmp/_qa_good.json"], 0),
        ("signal: Rockox clean IR (all-zero on-body) must FAIL",
         ["signal", f"{E}/camera/13294rockox/flyby/visible/anim", "--ext", "TEMP_K",
          "--max-frames", "2", "--out", "/tmp/_qa_null.json"], 1),
        ("signal: Chimaera IR (real) must PASS",
         ["signal", f"{E}/camera/623chimaera/flyby/anim", "--ext", "TEMP_K",
          "--max-frames", "2", "--out", "/tmp/_qa_real.json"], 0),
        # Noise added to Rockox's all-zero IR field still differs from its parent,
        # so the derived check passes. Only the signal check finds that the
        # parent field was empty.
        ("derived: Rockox noisy-vs-clean PASSES the no-op gate -- which is why `signal` exists",
         ["derived", "--parent", f"{E}/camera/13294rockox/flyby/visible/anim",
          "--derived", f"{E}/camera/13294rockox/flyby/visible/anim/noisy",
          "--ext", "TEMP_K", "--max-frames", "2", "--out", "/tmp/_qa_rocknoise.json"], 0),
        ("derived: Chimaera noisy vs clean must PASS (genuinely noised)",
         ["derived", "--parent", f"{E}/camera/623chimaera/flyby/anim",
          "--derived", f"{E}/camera/623chimaera/flyby/anim/noisy",
          "--ext", "TEMP_K", "--max-frames", "3", "--out", "/tmp/_qa_noise.json"], 0),
        # The thermal checks must pass healthy runs of other bodies, meshes and
        # code paths. The lunar run has inversions from a window shorter than
        # one rotation, which must stay a WARN.
        ("cross-body: Moon3D global 509k must PASS (5 'inversions' are a short-window artifact)",
         ["thermal", os.path.expanduser("~/dev/heat3d/moon3d_verify/radoff"),
          "--out", "/tmp/_qa_moon3d.json"], 0),
        ("derived: clean vs ITSELF must FAIL (the no-op we shipped for months)",
         ["derived", "--parent", f"{E}/camera/623chimaera/flyby/anim",
          "--derived", f"{E}/camera/623chimaera/flyby/anim",
          "--ext", "TEMP_K", "--max-frames", "3", "--out", "/tmp/_qa_noop.json"], 1),
    ]
    # The large lunar production run is not published, so its path comes from
    # the local fixture registry. When it is not registered the case is
    # dropped and that is printed.
    a3gt_run = _registered_run("lunar_radiation_run")
    if a3gt_run is not None:
        cases.insert(-1, (
            "cross-body: a large lunar production run must PASS",
            ["thermal", str(a3gt_run), "--out", "/tmp/_qa_a3gt.json"], 0))
    else:
        print("NOTE: the cross-body lunar production case was DROPPED -- no "
              "'lunar_radiation_run' is registered in "
              "~/.ptm3d/test_fixtures.json. This selftest ran one case fewer.")

    # A case whose input is absent would report the missing input as a check
    # failure, so it is dropped and listed. A selftest that ran nothing fails.
    def _inputs(argv):
        """Input paths named in a case's arguments."""
        out = []
        if argv and argv[0] in ("thermal", "signal") and len(argv) > 1:
            out.append(argv[1])
        for flag in ("--parent", "--derived"):
            if flag in argv:
                out.append(argv[argv.index(flag) + 1])
        return out
    runnable, dropped = [], []
    for case in cases:
        missing = [p for p in _inputs(case[1]) if not os.path.exists(p)]
        (dropped if missing else runnable).append((case, missing))
    for (title, _argv, _want), missing in dropped:
        print(f"NOTE: DROPPED (input absent: {missing[0]}): {title}")
    cases = [case for case, _missing in runnable]
    if not cases:
        print(f"selftest: NOTHING RAN -- all {len(dropped)} cases need inputs that "
              f"are not on this machine (set PTM_EMA_ROOT). Not a pass.")
        return 1

    bad = 0
    for title, argv, want in cases:
        print("\n" + "=" * 78 + f"\n{title}\n  expect exit {want}\n" + "-" * 78)
        rc = main(argv)
        ok = rc == want
        bad += not ok
        print(f"  --> exit {rc}  [{'OK' if ok else 'SELFTEST FAILURE'}]")
    print("\n" + "=" * 78)
    print(f"selftest: {len(cases)-bad}/{len(cases)} gates behave as specified"
          + (f"; {len(dropped)} case(s) DROPPED for absent inputs (listed above)"
             if dropped else ""))
    return 1 if bad else 0


# ------------------------------------------------------------------ cli
def main(argv=None):
    """Parse the command line, run the subcommand and return its exit status."""
    p = argparse.ArgumentParser(prog="ptm_qa.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("thermal"); t.add_argument("run_dir")
    t.add_argument("--coherence-max-k", type=float, default=COHERENCE_MAX_K)
    t.add_argument("--emissivity", type=float, default=DEFAULT_EMISSIVITY,
                   help="emissivity used to turn absorbed indirect flux into an "
                        "equilibrium temperature for the never-lit bracket "
                        f"(default {DEFAULT_EMISSIVITY}; the bracket verdict is "
                        "insensitive to it over 0.85-1.00)")
    t.add_argument("--strict-inversion", action="store_true",
                   help="treat a forbidden inversion as FAIL (only valid when the "
                        "output window spans >= 1 full rotation)")
    t.add_argument("--out"); t.set_defaults(fn=cmd_thermal)

    d = sub.add_parser("derived")
    d.add_argument("--parent", required=True); d.add_argument("--derived", required=True)
    d.add_argument("--ext", default="TEMP_K"); d.add_argument("--max-frames", type=int, default=8)
    d.add_argument("--out"); d.set_defaults(fn=cmd_derived)

    s = sub.add_parser("signal"); s.add_argument("path")
    s.add_argument("--ext", default="TEMP_K"); s.add_argument("--max-frames", type=int, default=4)
    s.add_argument("--min-distinct", type=int, default=16)
    s.add_argument("--degeneracy-ext", default=None)
    s.add_argument("--quantization-ratio", type=float, default=0.5)
    s.add_argument("--out"); s.set_defaults(fn=cmd_signal)

    m = sub.add_parser("manifest"); m.add_argument("out_dir")
    m.add_argument("--binary"); m.add_argument("--cmdline")
    m.add_argument("--expected-cells", type=int); m.add_argument("--expected-timesteps", type=int)
    m.add_argument("--expected-frames", type=int); m.set_defaults(fn=cmd_manifest)

    lv = sub.add_parser("liveness"); lv.add_argument("dir")
    lv.add_argument("--stall-min", type=float, default=60.0); lv.set_defaults(fn=cmd_liveness)

    fg = sub.add_parser("figure"); fg.add_argument("figure")
    fg.add_argument("--script"); fg.add_argument("--input", action="append")
    fg.add_argument("--check", action="store_true"); fg.set_defaults(fn=cmd_figure)

    pc = sub.add_parser("precommit")
    # Exactly one mode is required, so a missing or mistyped flag cannot run
    # the other mode.
    mode = pc.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    pc.add_argument("--snapshot-file"); pc.set_defaults(fn=cmd_precommit)

    ps = sub.add_parser("precommit-selftest")
    ps.add_argument("--tool", help="the ptm_qa.py to measure (default: this one)")
    ps.set_defaults(fn=cmd_precommit_selftest)

    st = sub.add_parser("selftest"); st.set_defaults(fn=cmd_selftest)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
