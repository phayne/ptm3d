#!/usr/bin/env python3
"""Tests of the Python lateral-conduction advisor (ptm.lateral_advisor).

Checks the critical length D*(T) for lunar regolith against Hayne et al.
(2027), JGR-Planets, Section 2, and against the values pinned in the engine's
``test_lateral_advisor``. Also checks that the advisor constants equal those in
the C++ headers (read as text), the verdicts on synthetic meshes,
``advise_config`` on configs written to a temporary directory, and the
``ptm advise`` command. Needs NumPy and PyYAML but no engine. Prints PASS or
FAIL per test and exits 1 if any test fails.

Run directly (no pytest needed)::

    python3 src/python/tests/test_lateral_advisor.py
"""

from __future__ import annotations

import math
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

import numpy as np  # noqa: E402

from ptm import lateral_advisor as la  # noqa: E402
from ptm.body_table import BODY_CAPABILITIES  # noqa: E402


def _moon():
    """Surface material of the Moon from the body table, with chi = 2.7."""
    p = BODY_CAPABILITIES["Moon"]
    return la.SurfaceMaterial(ks=p["ks"], rhos=p["rhos"], cp0=p["cp0"],
                              cp_coeff=tuple(p["cpCoeff"]), emissivity=p["emissivity"],
                              chi=2.7, day_s=p["solar_day_days"] * 86400.0)


def _grid(L, s, x0=0.0):
    """Flat square mesh of right triangles in the plane z = 0.

    Parameters
    ----------
    L : float
        Side of the square [m].
    s : float
        Grid spacing [m]. Each triangle has legs ``s`` and a mean edge length
        of about 1.14 ``s``.
    x0 : float, optional
        Offset of the square along x [m], default 0.0.

    Returns
    -------
    V : numpy.ndarray, shape (n_vertices, 3)
        Vertex coordinates [m].
    F : numpy.ndarray, shape (n_faces, 3)
        Vertex indices of each triangle.
    """
    n = int(round(L / s))
    xs = x0 + np.arange(n + 1) * s
    X, Y = np.meshgrid(xs, np.arange(n + 1) * s)
    V = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    i, j = np.meshgrid(np.arange(n), np.arange(n))
    a = (j * (n + 1) + i).ravel()
    F = np.vstack([np.column_stack([a, a + 1, a + n + 2]),
                   np.column_stack([a, a + n + 2, a + n + 1])])
    return V, F


def _verdict(V, F, m):
    """Advisor result for mesh ``V``, ``F`` (in meters) and material ``m``."""
    return la.evaluate(*la.facet_sizes(V, F), m)


def test_paper_values():
    """D* at 300, 110, 70 and 50 K is 0.9 mm, 6.5 mm, 2 cm and 4 cm, and the pinned values to 1e-6.

    The pinned values (0.8650 mm, 6.5289 mm, 2.0493 cm and 4.3531 cm) are
    those of the engine's test_lateral_advisor, and 1e-6 is a relative
    tolerance.
    """
    m = _moon()
    d = {T: la.critical_length(m, T) for T in (300.0, 110.0, 70.0, 50.0)}
    assert round(d[300.0] * 1e4) == 9, d          # 0.9 mm
    assert round(d[110.0] * 1e4) == 65, d         # 6.5 mm
    assert round(d[70.0] * 1e2) == 2, d           # 2 cm
    assert round(d[50.0] * 1e2) == 4, d           # 4 cm
    for T, pin in ((300.0, 8.650237e-4), (110.0, 6.528925e-3),
                   (70.0, 2.049285e-2), (50.0, 4.353098e-2)):
        assert abs(d[T] / pin - 1.0) < 1e-6, (T, d[T], pin)


def _header_constants(path, names):
    """Values of ``constexpr double`` constants read from a C++ header.

    Parameters
    ----------
    path : str
        Header path relative to the repository root.
    names : sequence of str
        Constant names. Each must be defined in the header.

    Returns
    -------
    dict
        Value of each constant, by name.
    """
    text = (REPO_ROOT / path).read_text()
    out = {}
    for name in names:
        hit = re.search(r"constexpr\s+double\s+" + name + r"\s*=\s*([-+0-9.eE]+)\s*;", text)
        assert hit, f"{path}: {name} not found"
        out[name] = float(hit.group(1))
    return out


def test_constants_match_engine():
    """Advisor thresholds, temperatures and Martinez coefficients equal the C++ constants."""
    c = _header_constants("src/cpp/thermal/lateral_advisor.h", (
        "kAdvisorColdT", "kAdvisorIceT", "kAdvisorSunlitT", "kAdvisorRecommendAreaFraction",
        "kAdvisorBorderlineFloor", "kAdvisorBorderlineFactor", "kAdvisorRockCaveatFactor"))
    assert c["kAdvisorColdT"] == la.ADVISOR_COLD_T
    assert c["kAdvisorIceT"] == la.ADVISOR_ICE_T
    assert c["kAdvisorSunlitT"] == la.ADVISOR_SUNLIT_T
    assert c["kAdvisorRecommendAreaFraction"] == la.RECOMMEND_AREA_FRACTION
    assert c["kAdvisorBorderlineFloor"] == la.BORDERLINE_FLOOR
    assert c["kAdvisorBorderlineFactor"] == la.BORDERLINE_FACTOR
    assert c["kAdvisorRockCaveatFactor"] == la.ROCK_CAVEAT_FACTOR
    names9 = ("kMartinezAc", "kMartinezBc", "kMartinezCc", "kMartinezDc", "kMartinezEc",
              "kMartinezFc", "kMartinezGc", "kMartinezHc", "kMartinezIc")
    names10 = ("kMartinezA1", "kMartinezA2", "kMartinezB1", "kMartinezB2")
    m = _header_constants("src/cpp/thermal/conductivity_model.h", names9 + names10 + ("kMartinezTMin",))
    assert tuple(m[n] for n in names9) == la._MARTINEZ_EQ9
    assert tuple(m[n] for n in names10) == la._MARTINEZ_EQ10
    assert m["kMartinezTMin"] == la._MARTINEZ_TMIN


def test_synthetic_verdicts():
    """Verdicts on synthetic meshes, by facet size (mean edge length).

    2.5 mm facets give RECOMMENDED, 250 m and 1 m facets give "not needed"
    (the 1 m case with the rock caveat), a 1 m mesh with a fine patch of 0.5%
    of its area gives BORDERLINE, and no facets give UNMEASURED with a first
    line saying the advisor did not run.
    """
    m = _moon()
    assert _verdict(*_grid(0.3, 2.2e-3), m).verdict == "RECOMMENDED"
    assert _verdict(*_grid(50000.0, 220.0), m).verdict == "not needed"
    r = _verdict(*_grid(300.0, 0.88), m)
    assert r.verdict == "not needed"
    assert any("In rock" in line for line in la.format_advice(r, m))
    V1, F1 = _grid(20.0, 0.88)
    V2, F2 = _grid(1.42, 0.0176, x0=25.0)
    V = np.vstack([V1, V2])
    F = np.vstack([F1, F2 + len(V1)])
    rb = _verdict(V, F, m)
    assert rb.verdict == "BORDERLINE", (rb.frac_cold, rb.frac_cold_x2)
    re_ = la.evaluate([], [], m)
    assert re_.verdict == "UNMEASURED"
    assert "did NOT run" in la.format_advice(re_, m)[0]


def _write_ply(path, V, F):
    """Write vertices ``V`` and triangles ``F`` as an ASCII PLY file."""
    with open(path, "w") as fh:
        fh.write("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
                 "property float z\nelement face %d\nproperty list uchar int vertex_indices\n"
                 "end_header\n" % (len(V), len(F)))
        for v in V:
            fh.write("%.9g %.9g %.9g\n" % tuple(v))
        for f in F:
            fh.write("3 %d %d %d\n" % tuple(f))


def test_advise_config_end_to_end():
    """advise_config reads a config and its PLY mesh and words its advice by case.

    A mesh of 2.5 mm facets is RECOMMENDED and the verdict for the mesh read
    in kilometers is stated. With lateral conduction on, the first line states that it is on and
    appropriate.
    An unrecognized conductivity law is reported. Constant thermal inertia I
    gives chi = 0, no cp polynomial and cp0 = I^2 / (ks rhos). A procedural
    icosphere is "not needed".
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        V, F = _grid(0.1, 2.2e-3)
        _write_ply(tmp / "fine.ply", V, F)
        cfg = {"simulation": {"body": "Moon"}, "mesh": {"import_file": "fine.ply"},
               "thermal": {"run_thermal_mesh": True}}
        import yaml
        (tmp / "fine.yaml").write_text(yaml.safe_dump(cfg))
        a = la.advise_config(tmp / "fine.yaml")
        assert a.verdict == "RECOMMENDED", a.lines
        assert a.lines[0].startswith("[lateral-advisor] RECOMMENDED")
        # The 0.1 m patch has a corner at the origin, far from the body radius
        # in either unit, so no body radius confirms its unit. It is read as
        # meters and the verdict in kilometers is stated.
        assert any("Read as kilometers instead" in line for line in a.lines), a.lines

        cfg["thermal"]["lateral_conduction"] = True
        (tmp / "on.yaml").write_text(yaml.safe_dump(cfg))
        assert "is ON, and appropriate" in la.advise_config(tmp / "on.yaml").lines[0]

        cfg["thermophysical"] = {"conductivity_model": "not_a_law"}
        (tmp / "bad.yaml").write_text(yaml.safe_dump(cfg))
        assert any("is not recognized" in line for line in la.advise_config(tmp / "bad.yaml").lines)

        cfg["thermophysical"] = {"constant_thermal_inertia": 50.0}
        mat, _ = la.surface_material_from_config(cfg)
        assert mat.chi == 0.0 and mat.cp_coeff == ()
        assert abs(mat.cp0 - 50.0 ** 2 / (mat.ks * mat.rhos)) < 1e-9

    ico = la.advise_config({"simulation": {"body": "Moon"}, "mesh": {"resolution": 6}})
    assert ico.verdict == "not needed", ico.lines
    assert "procedural icosphere" in ico.lines[3]


def test_cli():
    """``ptm advise CONFIG`` and ``ptm advise CONFIG --json`` return 0."""
    from ptm import cli
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        V, F = _grid(10.0, 1.0)
        _write_ply(tmp / "m.ply", V, F)
        (tmp / "c.yaml").write_text("simulation: {body: Moon}\nmesh: {import_file: m.ply}\n")
        assert cli.main(["advise", str(tmp / "c.yaml")]) == 0
        assert cli.main(["advise", str(tmp / "c.yaml"), "--json"]) == 0


def main():
    """Run every test_* function and return 1 if any fails, 0 otherwise."""
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed" + ("" if not failed else " -- FAIL"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
