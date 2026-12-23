#!/usr/bin/env python3
"""Primary phase law (illumination.primary_phase_function): config and engine checks.

Runs ``ptm_thermal_sim`` on small generated configs in a temporary directory
(or ``--keep DIR``) and checks:

  P1  EARTH_EMPIRICAL_PHASE_COEFFS in scripts/ptm_primary_flux_check.py equals
      the array in src/cpp/illumination/primary_disk.h.
  C1  --validate-config exits 1 on an unknown law and names the value.
  C2  auto, lambert and earth_empirical are accepted by --validate-config.
  C3  A run with earth_empirical on Europa, whose primary is Jupiter, exits 1
      with a message naming the primary and the override key
      primary_phase_function_force_any_primary.
  C4  With that key set to true the C3 message is absent and the run warns
      that Earth's phase curve and Bond albedo 0.294 are applied to JUPITER.
  C5  --validate-config exits 1 on an unknown --primary-phase-function value
      and names the value.
  E1  Four Moon runs over one synodic month (709 steps, about 1 h apart), each
      law with the per-face ray budget on and off, must complete (E0). The two
      runs with the budget on are compared with an independent closed-form
      evaluation from spiceypy
      geometry (the engine's kernels and its LT+S, IAU_MOON convention, no
      engine code). On every face whose view of Earth is clear at every step
      (cosine to Earth above sin(alpha_max) + 0.02, alpha_max the largest
      angular radius of Earth), primary_reflected agrees to 1e-6 relative
      wherever the evaluation exceeds 1e-6 W m^-2, for both laws. At least 5
      such faces are required.
  E2  The run-mean ratio earth_empirical / lambert over those faces matches
      the independent ratio to 1e-3.
  E3  Only Earth's reflected light changes with the law. direct_solar is
      identical byte for byte between the laws with the per-face ray budget
      on and off. primary_ir is identical with the budget off
      (PTM_PRIMARY_DISK_BUDGET=0), and with it on it differs by at most 2 dq,
      where dq is the flux of a 0.163 K rise above the geothermal floor
      temperature. primary_reflected changes only at face-steps where
      primary_ir is positive.
  E4  provenance.txt records the requested law and has a
      primary_phase_function_effect line.
  E5  A Moon run that does not set the key (auto) writes every .bin file
      identical to the earth_empirical run, and its provenance records that
      auto resolved to earth_empirical. The same config run with
      --primary-phase-function lambert matches the lambert run and its
      provenance records lambert.

E1-E5 need the Moon SPICE kernels (python3 scripts/fetch_kernels.py --bodies
moon) and spiceypy. Without either they are skipped with the reason printed,
and the verdict line reports the skip. The last line is "[test_earth_phase_function]"
followed by PASS or FAIL. The exit status is 1 if any check fails and 0
otherwise.

Usage: python3 scripts/test_earth_phase_function.py [--binary build/bin/ptm_thermal_sim]
                                                    [--threads N] [--keep DIR]
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import ptm_primary_flux_check as pfc  # noqa: E402

# Engine constants (src/cpp/constants/constants.cpp), restated here so that the
# independent evaluation of E1 does not call engine code.
S0, KM_PER_AU, R_EARTH, A_BOND_EARTH = 1361.0, 149597870.7, 6371.0, 0.306
FAILS = []
SKIPS = []


def check(name, ok, detail=""):
    """Print one check result and record a failure."""
    print(f"  [{name}] {'PASS' if ok else 'FAIL'}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def header_coeffs():
    """EARTH_EMPIRICAL_PHASE_COEFFS as written in primary_disk.h."""
    text = (REPO / "src/cpp/illumination/primary_disk.h").read_text()
    m = re.search(r"EARTH_EMPIRICAL_PHASE_COEFFS\[3\]\s*=\s*\{([^}]*)\}", text)
    return tuple(float(x) for x in m.group(1).split(","))


def write_cfg(path, body, law=None, force=False, days=2.0, steps=4, out="out"):
    """Write a minimal config: ico level 2 mesh, no thermal model or radiation.

    Parameters
    ----------
    path : pathlib.Path
        Config file to write.
    body : str
        simulation.body.
    law : str, optional
        illumination.primary_phase_function. Not written when None.
    force : bool, optional
        Write primary_phase_function_force_any_primary: true. Default False.
    days : float, optional
        simulation.duration_days. Default 2.0.
    steps : int, optional
        simulation.timesteps. Default 4.
    out : str, optional
        output.directory. Default "out".

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    il = "illumination:\n  include_primary_reflection: true\n  use_albedo_map: false\n"
    if law is not None:
        il += f"  primary_phase_function: {law}\n"
    if force:
        il += "  primary_phase_function_force_any_primary: true\n"
    path.write_text(
        f"simulation:\n  start_time: '2026-04-05T00:00:00'\n  duration_days: {days}\n"
        f"  timesteps: {steps}\n  body: {body}\n"
        "mesh:\n  resolution: 2\n"
        "thermal:\n  run_thermal_mesh: false\n"
        "radiation:\n  enabled: false\n"
        f"{il}"
        f"output:\n  directory: {out}\n  format: binary\n")
    return path


def run(binary, cfg, extra=(), threads=None, timeout=900, env_extra=None):
    """Run the engine on a config from the repository root.

    Returns the exit code and the combined stdout and stderr. ``threads`` sets
    OMP_NUM_THREADS and ``env_extra`` adds environment variables. The timeout
    is in seconds.
    """
    env = dict(os.environ)
    env.update(env_extra or {})
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
    p = subprocess.run([str(binary), "--config", str(cfg), *extra], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def read_frames(run_dir, comp):
    """All frames of a component, as an array (n_steps, n_faces) and as raw bytes per file."""
    d = Path(run_dir) / comp
    files = sorted(d.glob(f"{comp}_*.bin"))
    out = []
    for f in files:
        b = f.read_bytes()
        n = struct.unpack("<i", b[:4])[0]
        out.append(np.frombuffer(b[4:4 + 4 * n], dtype="<f4").astype(np.float64))
    return np.array(out), [f.read_bytes() for f in files]


def read_ets(run_dir):
    """Ephemeris times [s past J2000] from the first column of time_steps.txt."""
    ets = []
    for line in (Path(run_dir) / "time_steps.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        ets.append(float(line.split()[0]))
    return np.array(ets)


def independent(spice, ets, cent, norm, law):
    """Closed-form reflected irradiance from spiceypy geometry.

    E = F (2/3) A (R_E/d)^2 Phi_L(a) max(cos theta, 0), with A = 0.306 for
    lambert and the apparent albedo A*(a) for earth_empirical.

    Parameters
    ----------
    spice : module
        spiceypy, with the Moon metakernel loaded.
    ets : sequence of float
        Ephemeris times [s past J2000].
    cent : numpy.ndarray
        Face centroids in IAU_MOON [km], shape (n_faces, 3).
    norm : numpy.ndarray
        Unit face normals, shape (n_faces, 3).
    law : str
        "lambert", or any other value for earth_empirical.

    Returns
    -------
    E : numpy.ndarray
        Irradiance [W m^-2], shape (n_steps, n_faces).
    cth : numpy.ndarray
        cos theta between the face normal and the direction to Earth's
        center, same shape.
    """
    c0, c1, c2 = pfc.EARTH_EMPIRICAL_PHASE_COEFFS
    E = np.zeros((len(ets), len(cent)))
    cth_all = np.zeros_like(E)
    for k, et in enumerate(ets):
        # The engine's convention (illumination_model.cpp getPrimaryPosition /
        # getSunPosition): apparent positions seen from the Moon's center,
        # LT+S, in IAU_MOON.
        earth, _ = spice.spkpos("EARTH", et, "IAU_MOON", "LT+S", "MOON")
        sun, _ = spice.spkpos("SUN", et, "IAU_MOON", "LT+S", "MOON")
        rel = earth[None, :] - cent
        d = np.linalg.norm(rel, axis=1)
        u = rel / d[:, None]
        cth = np.einsum("ij,ij->i", norm, u)
        es = sun - earth
        F = S0 / (np.linalg.norm(es) / KM_PER_AU) ** 2
        sdir = es / np.linalg.norm(es)
        a = np.arccos(np.clip(-(u @ sdir), -1.0, 1.0))
        phi = (np.sin(a) + (np.pi - a) * np.cos(a)) / np.pi
        if law == "lambert":
            A = A_BOND_EARTH
        else:
            ca = np.cos(a)
            A = c0 + c1 * ca + c2 * ca * ca
        E[k] = F * (2.0 / 3.0) * A * (R_EARTH / d) ** 2 * phi * np.clip(cth, 0.0, None)
        cth_all[k] = cth
    return E, cth_all


def engine_arms(a, work):
    """Run the Moon runs and checks E1-E5, or record why they are skipped."""
    try:
        import spiceypy as spice
    except ImportError:
        SKIPS.append("E1-E5: spiceypy is not installed (pip install spiceypy)")
        return
    mk = REPO / "data/kernels/moon.tm"
    need = ["lsk/naif0012.tls", "pck/pck00011.tpc", "spk/de440s.bsp"]
    missing = [n for n in need if not (REPO / "data/kernels" / n).exists()]
    if missing:
        SKIPS.append("E1-E5: Moon SPICE kernels missing (" + ", ".join(missing)
                     + "); run python3 scripts/fetch_kernels.py --bodies moon")
        return

    runs, runs_nb = {}, {}
    for law in ("lambert", "earth_empirical"):
        for tag, store, env in (("", runs, None),
                                ("_nobudget", runs_nb, {"PTM_PRIMARY_DISK_BUDGET": "0"})):
            out = work / f"moon_{law}{tag}"
            cfg = write_cfg(work / f"moon_{law}{tag}.yaml", "Moon", law=law, days=29.53,
                            steps=709, out=str(out))
            rc, log = run(a.binary, cfg, threads=a.threads, env_extra=env)
            if rc != 0:
                check(f"E0 Moon run ({law}{tag}) completes", False, log[-600:])
                return
            store[law] = out
    check("E0 Moon runs (2 laws x ray budget on/off) complete", True)

    cwd = os.getcwd()
    os.chdir(REPO)                       # metakernel paths are repo-relative
    try:
        spice.furnsh(str(mk))
        ets = read_ets(runs["lambert"])
        cent, _ = pfc.read_mesh(str(runs["lambert"] / "mesh.ply"))
        if np.linalg.norm(cent[0]) > 10000.0:
            cent = cent / 1000.0
        # The engine's icosphere uses the radial direction of each centroid as
        # the face normal (mesh_utils.cpp, analytic_radial_normals). The
        # geometric normal differs from it by up to about 1.2 deg on ico2,
        # which changes cos theta by up to 0.02.
        norm = cent / np.linalg.norm(cent, axis=1)[:, None]
        pred = {law: independent(spice, ets, cent, norm, law) for law in runs}
    finally:
        spice.kclear()
        os.chdir(cwd)

    eng = {law: read_frames(runs[law], "primary_reflected") for law in runs}
    alpha_max = np.arcsin(R_EARTH / 356000.0)
    cth = pred["lambert"][1]
    clear = np.all(cth > np.sin(alpha_max) + 0.02, axis=0)     # whole disk above the plane, all steps
    n_clear = int(clear.sum())
    check("E1 clear-view faces exist", n_clear >= 5, f"{n_clear} faces")
    for law in runs:
        e = eng[law][0]
        if e.shape != pred[law][0].shape:
            check(f"E1 {law}: frame count", False, f"{e.shape} vs {pred[law][0].shape}")
            continue
        p = pred[law][0][:, clear]
        g = e[:, clear]
        m = p > 1e-6
        rel = np.abs(g[m] / p[m] - 1.0)
        check(f"E1 {law}: engine / independent, {int(m.sum())} face-steps",
              rel.max() <= 1e-6, f"max |ratio - 1| = {rel.max():.2e} (tol 1e-6)")
    # E2 run-mean ratio
    rn = eng["earth_empirical"][0][:, clear].mean() / eng["lambert"][0][:, clear].mean()
    ri = pred["earth_empirical"][0][:, clear].mean() / pred["lambert"][0][:, clear].mean()
    check("E2 run-mean new/old, engine vs independent", abs(rn / ri - 1.0) <= 1e-3,
          f"engine {rn:.6f}, independent {ri:.6f}")
    # E3 only Earth's reflected light changes. The law reaches primary_ir only
    # through the per-face ray budget (primary_disk.h), which sets the number
    # of terrain rays from the face's full Earth flux, reflected light
    # included. With the budget off, primary_ir must be identical byte for
    # byte. With it on, every difference must stay within what the budget
    # allows each law, |dIR| <= 2 dq.
    for comp in ("direct_solar", "primary_ir"):
        _, b0 = read_frames(runs_nb["lambert"], comp)
        _, b1 = read_frames(runs_nb["earth_empirical"], comp)
        check(f"E3 {comp} byte-identical across laws (ray budget off)",
              len(b0) == len(b1) and b0 == b1)
    _, b0 = read_frames(runs["lambert"], "direct_solar")
    _, b1 = read_frames(runs["earth_empirical"], "direct_solar")
    check("E3 direct_solar byte-identical across laws (ray budget on)", b0 == b1)
    eps_sigma = 0.95 * 5.670374419e-8                  # Moon: emissivity 0.95, Qb 0.018 W m^-2
    t_f = (0.018 / eps_sigma) ** 0.25
    dq = eps_sigma * ((t_f + 0.163) ** 4 - t_f ** 4)   # PRIMARY_DISK_TEMPERATURE_BUDGET_K
    ir = read_frames(runs["lambert"], "primary_ir")[0]
    ir1 = read_frames(runs["earth_empirical"], "primary_ir")[0]
    d_ir = np.abs(ir - ir1)
    check("E3 primary_ir differences inside the ray budget, |dIR| <= 2 dq (ray budget on)",
          d_ir.max() <= 2.0 * dq * (1 + 1e-5),
          f"{int((d_ir > 0).sum())} face-steps differ, max {d_ir.max():.3e} W m^-2, "
          f"dq {dq:.3e}")
    dif = eng["lambert"][0] != eng["earth_empirical"][0]
    check("E3 changed primary_reflected only where Earth is above the horizon",
          not np.any(dif & (ir <= 0.0)), f"{int(dif.sum())} face-steps changed")
    for law in runs:
        prov = (runs[law] / "provenance.txt").read_text()
        check(f"E4 provenance records {law}", f"primary_phase_function={law}" in prov
              and "primary_phase_function_effect=" in prov)

    # E5 the default, and the command-line kill switch.
    for tag, extra, ref, prov_must in (
            ("auto", (), "earth_empirical", "primary_phase_function=auto (resolves to earth_empirical)"),
            ("auto_cli_lambert", ("--primary-phase-function", "lambert"), "lambert",
             "primary_phase_function=lambert\n")):
        out = work / f"moon_{tag}"
        cfg = write_cfg(work / f"moon_{tag}.yaml", "Moon", law=None, days=29.53, steps=709,
                        out=str(out))
        rc, log = run(a.binary, cfg, extra, threads=a.threads)
        if rc != 0:
            check(f"E5 Moon run ({tag}) completes", False, log[-600:])
            continue
        same, n, first = run_bytes_equal(out, runs[ref])
        check(f"E5 {tag} byte-identical to {ref} ({n} output files)", same, first)
        prov = (out / "provenance.txt").read_text()
        check(f"E5 {tag}: provenance records the resolved law", prov_must in prov)


def run_bytes_equal(run_a, run_b):
    """Compare every .bin file of two runs byte for byte.

    Returns
    -------
    same : bool
        True if both runs have the same .bin files with the same bytes.
    n : int
        Number of .bin files in ``run_b``.
    detail : str
        The first differing file or the two file counts, "" if same.
    """
    rel = sorted(str(f.relative_to(run_b)) for f in Path(run_b).rglob("*.bin"))
    for r in rel:
        fa = Path(run_a) / r
        if not fa.exists() or fa.read_bytes() != (Path(run_b) / r).read_bytes():
            return False, len(rel), f"first difference: {r}"
    n_a = sum(1 for _ in Path(run_a).rglob("*.bin"))
    if n_a != len(rel):
        return False, len(rel), f"{n_a} vs {len(rel)} files"
    return True, len(rel), ""


def main():
    """Run the checks, print the verdict and exit 1 if any check failed, else 0."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=str(REPO / "build/bin/ptm_thermal_sim"))
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--keep", default=None, help="keep the run directories here")
    a = ap.parse_args()
    a.binary = Path(a.binary).resolve()

    check("P1 Python coefficients == primary_disk.h",
          header_coeffs() == tuple(pfc.EARTH_EMPIRICAL_PHASE_COEFFS),
          f"{header_coeffs()} vs {pfc.EARTH_EMPIRICAL_PHASE_COEFFS}")

    ctx = tempfile.TemporaryDirectory(prefix="ptm_earth_phase_") if a.keep is None else None
    work = Path(ctx.name if ctx else a.keep).resolve()
    work.mkdir(parents=True, exist_ok=True)
    try:
        rc, out = run(a.binary, write_cfg(work / "bad.yaml", "Moon", law="earth_emperical"),
                      ["--validate-config"])
        check("C1 unknown law refused by --validate-config",
              rc == 1 and "primary_phase_function = 'earth_emperical' is not one of" in out,
              f"rc={rc}")
        for law in ("auto", "lambert", "earth_empirical"):
            rc, out = run(a.binary, write_cfg(work / f"ok_{law}.yaml", "Moon", law=law),
                          ["--validate-config"])
            check(f"C2 {law} accepted by --validate-config", rc == 0 and "ACCEPTED" in out,
                  f"rc={rc}")
        rc, out = run(a.binary, write_cfg(work / "cli_bad.yaml", "Moon"),
                      ["--primary-phase-function", "earth_emperical", "--validate-config"])
        check("C5 unknown --primary-phase-function refused",
              rc == 1 and "--primary-phase-function must be auto | lambert | earth_empirical; "
                          "got 'earth_emperical'" in out, f"rc={rc}")
        rc, out = run(a.binary, write_cfg(work / "europa.yaml", "Europa", law="earth_empirical",
                                          out=str(work / "europa_out")))
        check("C3 earth_empirical refused for primary JUPITER",
              rc == 1 and "this body's primary is JUPITER" in out
              and "primary_phase_function_force_any_primary" in out, f"rc={rc}")
        rc, out = run(a.binary, write_cfg(work / "europa_f.yaml", "Europa", law="earth_empirical",
                                          force=True, out=str(work / "europa_f_out")))
        check("C4 forced: not refused, and warned",
              "this body's primary is JUPITER" not in out
              and "Earth's measured phase curve and Bond albedo 0.294 are applied to primary "
                  "'JUPITER'" in out, f"rc={rc}")
        engine_arms(a, work)
    finally:
        if ctx:
            ctx.cleanup()

    for s in SKIPS:
        print(f"  [SKIP] {s}")
    verdict = "FAIL" if FAILS else ("PASS" + (" (engine arms SKIPPED)" if SKIPS else ""))
    print(f"[test_earth_phase_function] {verdict}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
