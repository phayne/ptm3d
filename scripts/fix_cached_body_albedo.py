#!/usr/bin/env python3
"""Rewrite cached ``body_config.yaml`` albedos from geometric p_V to Bond.

The engine reads ``generic_body.surface.albedo`` as a Bond albedo and absorbs
a fraction 1 - albedo of the insolation. Cached body files written from SBDB
hold the geometric albedo p_V in that field. For every
``<cache>/bodies/*/body_config.yaml`` this script converts it with
``horizons.albedo.bond_albedo_from_pv``, A_B = p_V (0.290 + 0.684 G) (Bowell et
al., 1989), and rewrites the file in place with ``albedo`` (the Bond value),
``albedo_type: bond``, ``albedo_geometric_pv``, ``albedo_slope_parameter_g``
and ``albedo_provenance``, which records where G came from.

G is the SBDB value for the body, or the default 0.15 when SBDB publishes none
or ``--offline`` is given. A file that already has ``albedo_type: bond`` is
left alone, and a body whose SBDB lookup fails or whose albedo is not a usable
p_V is reported and not rewritten. Other tools may read ``surface.albedo`` as
a geometric albedo, so the default target is this repository's cache and any
other cache must be named with ``--cache-dir``. A table of every body is
printed. The exit status is 0, or 2 when ``<cache>/bodies`` is not a directory.

Usage::

    python3 scripts/fix_cached_body_albedo.py --dry-run
    python3 scripts/fix_cached_body_albedo.py
    python3 scripts/fix_cached_body_albedo.py --offline
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src" / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "src" / "python"))

from horizons.albedo import bond_albedo_from_pv          # noqa: E402

SBDB_API_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"


def sbdb_slope_parameter(query, timeout=20):
    """Slope parameter G of a body from the JPL SBDB API.

    Parameters
    ----------
    query : str
        SBDB search string (``sstr``), such as an asteroid number.
    timeout : float, optional
        Network timeout [s], default 20.

    Returns
    -------
    float or None
        The published G, or None when SBDB lists no G or its value is not a
        number. None is kept distinct from the default 0.15 so that the
        caller can record that the default was assumed.

    Raises
    ------
    Exception
        Network and JSON errors from the request propagate to the caller.
    """
    url = SBDB_API_URL + "?" + urllib.parse.urlencode(
        {"sstr": str(query), "phys-par": "1"})
    with urllib.request.urlopen(url, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    for parameter in payload.get("phys_par", []) or []:
        if str(parameter.get("name")) == "G":
            try:
                return float(parameter.get("value"))
            except (TypeError, ValueError):
                return None
    return None


def body_query(generic, directory_name):
    """SBDB search string for a cached body.

    The leading asteroid number of the body name (or of the directory name,
    with underscores read as spaces) when there is one, otherwise the whole
    name.

    Parameters
    ----------
    generic : dict
        The ``generic_body`` section of the file.
    directory_name : str
        Name of the body's cache directory, used when the section has no name.

    Returns
    -------
    str
        The query.
    """
    name = str(generic.get("name") or directory_name).strip()
    head = name.replace("_", " ").split()
    if head and head[0].isdigit():
        return head[0]
    return name


def rewrite(path, online=True, dry_run=False):
    """Convert the albedo of one cached ``body_config.yaml``.

    The file is written to ``body_config.yaml.part`` and then moved into
    place, so an interrupted run leaves the old file whole.

    Parameters
    ----------
    path : pathlib.Path
        The ``body_config.yaml`` file.
    online : bool, optional
        Ask SBDB for G (default True). Otherwise G = 0.15 is assumed.
    dry_run : bool, optional
        Compute the conversion but write nothing, default False.

    Returns
    -------
    dict
        Row of the report: ``body``, ``status`` and, when the albedo was
        converted or could be, ``p_v``, ``bond``, ``G``, ``G_source`` and the
        phase integral ``q``.
    """
    import yaml

    text = path.read_text()
    data = yaml.safe_load(text) or {}
    generic = data.get("generic_body")
    if not isinstance(generic, dict):
        return {"body": path.parent.name, "status": "no generic_body section"}
    surface = generic.get("surface")
    if not isinstance(surface, dict):
        return {"body": path.parent.name, "status": "no surface block"}

    row = {"body": str(generic.get("name") or path.parent.name),
           "path": str(path)}
    declared = str(surface.get("albedo_type") or "").strip().lower()
    if declared == "bond":
        row["status"] = "already bond, left alone"
        row["albedo"] = surface.get("albedo")
        return row

    p_v = surface.get("albedo")
    row["p_v"] = p_v
    slope, slope_source = None, "IAU default (offline)"
    if online:
        query = body_query(generic, path.parent.name)
        try:
            slope = sbdb_slope_parameter(query)
        except Exception as exc:                             # noqa: BLE001
            row["status"] = f"SBDB lookup failed ({exc}); NOT rewritten"
            return row
        slope_source = ("SBDB" if slope is not None
                        else "IAU default (SBDB publishes none)")

    conversion = bond_albedo_from_pv(p_v, slope)
    if conversion is None:
        row["status"] = f"albedo {p_v!r} is not a usable p_V; NOT rewritten"
        return row

    row.update({
        "bond": round(conversion["bond"], 6),
        "G": conversion["slope_parameter"],
        "G_source": slope_source,
        "q": round(conversion["q"], 4),
        "status": "converted" if not dry_run else "would convert",
    })
    if dry_run:
        return row

    surface["albedo"] = round(conversion["bond"], 6)
    surface["albedo_type"] = "bond"
    surface["albedo_geometric_pv"] = conversion["geometric_albedo"]
    surface["albedo_slope_parameter_g"] = conversion["slope_parameter"]
    surface["albedo_provenance"] = (
        conversion["provenance"]
        + f" Rewritten from the geometric value by "
          f"scripts/fix_cached_body_albedo.py on "
          f"{datetime.now().strftime('%Y-%m-%d')}; G from {slope_source}.")

    # Write to a scratch file and move it into place
    scratch = path.with_suffix(".yaml.part")
    scratch.write_text(yaml.dump(data, default_flow_style=False,
                                 sort_keys=False))
    scratch.replace(path)
    return row


def main(argv=None):
    """Command-line entry point. Returns 0, or exits with 2 on a bad cache."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--cache-dir", default=str(REPO / "data" / "horizons_cache"),
        help="the horizons_cache to rewrite (default: this repository's)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the table and write nothing")
    parser.add_argument("--offline", action="store_true",
                        help="do not ask SBDB for G; assume the IAU default")
    args = parser.parse_args(argv)

    bodies = Path(args.cache_dir) / "bodies"
    if not bodies.is_dir():
        parser.error(f"{bodies} is not a directory")

    rows = [rewrite(path, online=not args.offline, dry_run=args.dry_run)
            for path in sorted(bodies.glob("*/body_config.yaml"))]

    print(f"{'body':<32} {'p_V':>8} {'->':^4} {'A_B':>10} {'G':>8}  "
          f"{'G source':<34} status")
    for row in rows:
        print(f"{row.get('body', '?'):<32} "
              f"{row.get('p_v', ''):>8} {'->':^4} {row.get('bond', ''):>10} "
              f"{row.get('G', ''):>8}  {row.get('G_source', ''):<34} "
              f"{row.get('status', '')}")
    changed = sum(1 for r in rows if r.get("status") == "converted")
    print(f"\n{changed} of {len(rows)} cached bodies rewritten in "
          f"{args.cache_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
