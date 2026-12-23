from __future__ import annotations

"""
Data cache manager for PTM3D HORIZONS/DAMIT integration.

Manages local storage of downloaded ephemeris files, shape models,
and generated body configuration YAML files.

Cache structure:
    data/horizons_cache/
        index.json              # Master index of cached bodies
        bodies/<name>/
            body_config.yaml    # Complete generic_body config for C++
            ephemeris.spk       # Binary SPK file from HORIZONS
            metakernel.tm       # Auto-generated meta-kernel
            shape.obj           # DAMIT shape model (optional)
            horizons_raw.json   # Raw API data (for debugging)
"""

import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class CachedBody:
    """Index entry of one cached body.

    Paths are as stored in ``index.json``. ``cache_date`` is the local time of
    storing in ISO format, and ``spk_start`` and ``spk_stop`` are the requested
    SPK coverage. Fields missing from the entry are empty strings, False or 0.
    """
    name: str
    naif_id: str = ""
    body_type: str = ""
    cache_date: str = ""
    config_path: str = ""
    spk_path: str = ""
    metakernel_path: str = ""
    shape_path: str = ""
    spk_start: str = ""
    spk_stop: str = ""
    has_damit_shape: bool = False
    damit_id: int = 0


class DataManager:
    """Local cache of HORIZONS and DAMIT downloads and the body configurations made from them.

    Each body has a directory ``bodies/<name>/``, with spaces and slashes in the
    name replaced by underscores, and an entry in ``index.json`` keyed by its
    name. Lookups by name ignore case. Paths in the index are used as
    stored, so relative paths, as in the index kept in the repository, resolve
    against the current working directory.
    """

    def __init__(self, cache_dir: str = ""):
        """
        Parameters
        ----------
        cache_dir : str
            Cache directory. The default is ``data/horizons_cache`` under the
            nearest directory above this file that holds ``CMakeLists.txt``, or
            under the current working directory if there is none.
        """
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            here = Path(__file__).resolve().parent
            for parent in [here] + list(here.parents):
                if (parent / "CMakeLists.txt").exists():
                    self.cache_dir = parent / "data" / "horizons_cache"
                    break
            else:
                self.cache_dir = Path("data") / "horizons_cache"

        self.bodies_dir = self.cache_dir / "bodies"
        self.index_path = self.cache_dir / "index.json"

    def initialize(self) -> None:
        """Create the cache and ``bodies`` directories and an empty index if there is none."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bodies_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            self._save_index({})

    def _load_index(self) -> dict:
        """Index as a dict of body name to entry, empty if ``index.json`` does not exist."""
        if not self.index_path.exists():
            return {}
        with open(self.index_path) as f:
            return json.load(f)

    def _save_index(self, index: dict) -> None:
        """Write the index to ``index.json``."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, "w") as f:
            json.dump(index, f, indent=2)

    def _body_dir(self, name: str) -> Path:
        """Directory of a body, with spaces and slashes in the name replaced by underscores."""
        safe_name = name.replace(" ", "_").replace("/", "_")
        return self.bodies_dir / safe_name

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def is_cached(self, name: str) -> bool:
        """True if the index has an entry of this name, ignoring case."""
        index = self._load_index()
        return name.lower() in {k.lower() for k in index}

    def get_config_path(self, name: str) -> Optional[str]:
        """Path of the cached ``body_config.yaml``.

        Returns None if the body has no configuration or the file does not exist.
        """
        index = self._load_index()
        for k, v in index.items():
            if k.lower() == name.lower():
                config_path = v.get("config_path", "")
                if config_path and os.path.exists(config_path):
                    return config_path
        return None

    def get_cached_body(self, name: str) -> Optional[CachedBody]:
        """Index entry of a body as a CachedBody, or None if it is not cached."""
        index = self._load_index()
        for k, v in index.items():
            if k.lower() == name.lower():
                return CachedBody(
                    name=k,
                    naif_id=v.get("naif_id", ""),
                    body_type=v.get("body_type", ""),
                    cache_date=v.get("cache_date", ""),
                    config_path=v.get("config_path", ""),
                    spk_path=v.get("spk_path", ""),
                    metakernel_path=v.get("metakernel_path", ""),
                    shape_path=v.get("shape_path", ""),
                    spk_start=v.get("spk_start", ""),
                    spk_stop=v.get("spk_stop", ""),
                    has_damit_shape=v.get("has_damit_shape", False),
                    damit_id=v.get("damit_id", 0),
                )
        return None

    def list_cached(self) -> list[CachedBody]:
        """All cached bodies.

        Only name, naif_id, body_type, cache_date, config_path and
        has_damit_shape are filled in.
        """
        index = self._load_index()
        return [
            CachedBody(
                name=k,
                naif_id=v.get("naif_id", ""),
                body_type=v.get("body_type", ""),
                cache_date=v.get("cache_date", ""),
                config_path=v.get("config_path", ""),
                has_damit_shape=v.get("has_damit_shape", False),
            )
            for k, v in index.items()
        ]

    # ------------------------------------------------------------------
    # Store methods
    # ------------------------------------------------------------------

    def store_body(
        self,
        name: str,
        naif_id: str = "",
        body_type: str = "",
        config_yaml: str = "",
        spk_data: Optional[bytes] = None,
        metakernel_content: str = "",
        shape_obj: str = "",
        horizons_raw: Optional[dict] = None,
        spk_start: str = "",
        spk_stop: str = "",
        damit_id: int = 0,
    ) -> CachedBody:
        """
        Write a body's files to its cache directory and record it in the index.

        Each file is written only when its content is given:
        ``body_config.yaml``, ``ephemeris.spk``, ``metakernel.tm``,
        ``shape.obj`` and ``horizons_raw.json``. The index entry replaces any
        previous entry of the same name and records every path except that of
        ``horizons_raw.json``.

        Parameters
        ----------
        name : str
            Body name, the index key.
        naif_id : str
            NAIF id of the body.
        body_type : str
            Body type, such as "asteroid" or "comet".
        config_yaml : str
            Text of ``body_config.yaml``.
        spk_data : bytes, optional
            Contents of the SPK file.
        metakernel_content : str
            Text of the SPICE metakernel.
        shape_obj : str
            Text of the OBJ shape model. Sets ``has_damit_shape``.
        horizons_raw : dict, optional
            HORIZONS response, written as JSON.
        spk_start, spk_stop : str
            SPK coverage.
        damit_id : int
            DAMIT model id, 0 for none.

        Returns
        -------
        CachedBody
            Metadata for the stored body.
        """
        body_dir = self._body_dir(name)
        body_dir.mkdir(parents=True, exist_ok=True)

        entry = {
            "naif_id": naif_id,
            "body_type": body_type,
            "cache_date": datetime.now().isoformat(),
            "spk_start": spk_start,
            "spk_stop": spk_stop,
            "has_damit_shape": bool(shape_obj),
            "damit_id": damit_id,
        }

        if config_yaml:
            config_path = str(body_dir / "body_config.yaml")
            with open(config_path, "w") as f:
                f.write(config_yaml)
            entry["config_path"] = config_path

        if spk_data:
            spk_path = str(body_dir / "ephemeris.spk")
            with open(spk_path, "wb") as f:
                f.write(spk_data)
            entry["spk_path"] = spk_path

        if metakernel_content:
            mk_path = str(body_dir / "metakernel.tm")
            with open(mk_path, "w") as f:
                f.write(metakernel_content)
            entry["metakernel_path"] = mk_path

        if shape_obj:
            shape_path = str(body_dir / "shape.obj")
            with open(shape_path, "w") as f:
                f.write(shape_obj)
            entry["shape_path"] = shape_path

        if horizons_raw:
            raw_path = str(body_dir / "horizons_raw.json")
            with open(raw_path, "w") as f:
                json.dump(horizons_raw, f, indent=2)

        index = self._load_index()
        index[name] = entry
        self._save_index(index)

        logger.info("Cached body '%s' at %s", name, body_dir)

        return CachedBody(name=name, **{k: v for k, v in entry.items() if k != "name"})

    def clear_cache(self, name: str) -> bool:
        """Delete a body's directory and index entry. Returns False if it is not cached."""
        index = self._load_index()
        key_to_remove = None
        for k in index:
            if k.lower() == name.lower():
                key_to_remove = k
                break

        if key_to_remove is None:
            return False

        body_dir = self._body_dir(key_to_remove)
        if body_dir.exists():
            shutil.rmtree(body_dir)

        del index[key_to_remove]
        self._save_index(index)

        logger.info("Removed '%s' from cache", name)
        return True

    def clear_all(self) -> int:
        """Delete every body directory and empty the index.

        Returns the number of index entries removed.
        """
        index = self._load_index()
        count = len(index)

        if self.bodies_dir.exists():
            shutil.rmtree(self.bodies_dir)
            self.bodies_dir.mkdir(parents=True, exist_ok=True)

        self._save_index({})
        logger.info("Cleared %d cached bodies", count)
        return count

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_spk_coverage(
        self, name: str, sim_start: str, sim_stop: str
    ) -> bool:
        """
        Check if the cached SPK covers the requested simulation window.

        Parameters
        ----------
        name : str
            Body name.
        sim_start, sim_stop : str
            Simulation window, ISO 8601 times.

        Returns
        -------
        bool
            True if the recorded SPK coverage contains the window. False if the
            body is not cached, has no recorded coverage, or a time cannot be
            parsed.
        """
        cached = self.get_cached_body(name)
        if not cached or not cached.spk_start or not cached.spk_stop:
            return False

        try:
            spk_start = datetime.fromisoformat(cached.spk_start)
            spk_stop = datetime.fromisoformat(cached.spk_stop)
            req_start = datetime.fromisoformat(sim_start)
            req_stop = datetime.fromisoformat(sim_stop)

            return spk_start <= req_start and spk_stop >= req_stop
        except ValueError:
            return False

    def check_offline_ready(self, name: str) -> dict[str, bool]:
        """
        Whether each cached file of a body exists.

        Parameters
        ----------
        name : str
            Body name.

        Returns
        -------
        dict of str to bool
            Keys ``config``, ``spk``, ``metakernel`` and ``shape``. All False if
            the body is not cached.
        """
        cached = self.get_cached_body(name)
        if not cached:
            return {"config": False, "spk": False, "metakernel": False, "shape": False}

        return {
            "config": bool(cached.config_path) and os.path.exists(cached.config_path),
            "spk": bool(cached.spk_path) and os.path.exists(cached.spk_path),
            "metakernel": bool(cached.metakernel_path) and os.path.exists(cached.metakernel_path),
            "shape": bool(cached.shape_path) and os.path.exists(cached.shape_path),
        }


def read_spk_body_id(
    spk_path: str, fallback_naif_id: str = ""
) -> Optional[str]:
    """Target body id stored in an SPK file.

    HORIZONS writes a small body under the id 2000000 + number or
    20000000 + number, and SPICE finds no data under the other one. The id is
    therefore read from the segment summaries of the file, with spiceypy if it
    is available and otherwise from the DAF records directly. Targets 0
    (solar-system barycenter) and 10 (Sun) are ignored unless no other target
    is present. If several targets remain, the largest is returned and a
    warning is logged.

    Parameters
    ----------
    spk_path : str
        Path to the binary SPK file.
    fallback_naif_id : str
        Id to return if the file does not exist or cannot be read.

    Returns
    -------
    str or None
        The body id, or ``fallback_naif_id``, or None if that is empty.
    """
    if not spk_path or not os.path.exists(spk_path):
        return fallback_naif_id or None

    ids: list[int] = []
    try:
        import spiceypy as sp

        cell = sp.spkobj(spk_path)
        ids = [cell[i] for i in range(len(cell))]
    except Exception:
        try:
            ids = _daf_spk_body_ids(spk_path)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not read body id from SPK %s: %s", spk_path, exc)
            return fallback_naif_id or None

    body_ids = [i for i in ids if i not in (0, 10)]
    if not body_ids:
        body_ids = ids

    if not body_ids:
        return fallback_naif_id or None

    if len(set(body_ids)) > 1:
        logger.warning(
            "SPK %s contains multiple body ids %s; using %s",
            spk_path, sorted(set(body_ids)), max(body_ids),
        )

    # Small-body ids are larger than any planetary or barycenter id
    return str(max(body_ids))


def _daf_spk_body_ids(spk_path: str) -> list[int]:
    """Target body ids of the segments of an SPK file, read from its DAF records.

    Used by read_spk_body_id when spiceypy is not available or fails. The
    summary records are followed from the file record, and the target of each
    segment is the first integer of its descriptor, after the ND doubles.

    Parameters
    ----------
    spk_path : str
        SPK file.

    Returns
    -------
    list of int
        One target id per segment.

    Raises
    ------
    ValueError
        If the file does not start with ``DAF/SPK``.
    """
    import struct

    with open(spk_path, "rb") as f:
        file_record = f.read(1024)
        if not file_record.startswith(b"DAF/SPK"):
            raise ValueError("not a DAF/SPK file")

        # File record: ND at bytes 8-11, NI at 12-15, the first summary record at
        # 76-79, and the binary format ("LTL-IEEE" or "BIG-IEEE") at 88-95
        bff = file_record[88:96].rstrip(b"\x00 ").decode("ascii", "replace")
        endian = "<" if bff.startswith("LTL") else ">"

        nd = struct.unpack(endian + "i", file_record[8:12])[0]
        ni = struct.unpack(endian + "i", file_record[12:16])[0]
        fward = struct.unpack(endian + "i", file_record[76:80])[0]

        # 8-byte words per descriptor: ND doubles, then NI integers packed two per word
        ss = nd + (ni + 1) // 2

        body_ids: list[int] = []
        record_no = fward
        while record_no != 0:
            f.seek((record_no - 1) * 1024)
            rec = f.read(1024)
            next_rec = struct.unpack(endian + "d", rec[0:8])[0]
            nsum = int(struct.unpack(endian + "d", rec[16:24])[0])
            offset = 24
            for _ in range(nsum):
                desc = rec[offset : offset + ss * 8]
                offset += ss * 8
                # SPK descriptor integers: target, center, frame, type, begin and end address
                int_off = nd * 8
                target = struct.unpack(
                    endian + "i", desc[int_off : int_off + 4]
                )[0]
                body_ids.append(target)
            record_no = int(next_rec)

    return body_ids


def fetch_and_cache_body(
    query: str,
    cache_dir: str = "",
    spk_start: str = "2020-01-01",
    spk_stop: str = "2030-01-01",
    fetch_damit: bool = True,
    ephemeris_source: str = "keplerian",
    kernels_base_dir: str = "",
    equilibration_orbits: int = 10,
) -> Optional[str]:
    """
    Look up a body in HORIZONS, download its data and cache a body configuration.

    If the cache has an entry named ``query`` with an existing configuration,
    that path is returned without checking its SPK coverage or ephemeris
    source. Otherwise the orbital and physical elements come from HORIZONS.
    With ``ephemeris_source="spice"`` an SPK is downloaded, and its body id is
    read from the file, or is the HORIZONS id if the file cannot be read. If the
    download raises RuntimeError, the body falls back to Keplerian elements.
    With ``fetch_damit`` the first DAMIT model found is used, with its spin
    state, unless its asteroid number differs from the HORIZONS record.
    The configuration is written by ``horizons.body_config_writer`` and stored
    under the HORIZONS name of the body. Progress is printed.

    Parameters
    ----------
    query : str
        Body name or number for the HORIZONS search.
    cache_dir : str
        Cache directory. Empty selects the DataManager default.
    spk_start, spk_stop : str
        SPK coverage, ISO dates (defaults in the signature).
    fetch_damit : bool
        Search DAMIT for a shape model. Default True.
    ephemeris_source : str
        "keplerian" (default) or "spice".
    kernels_base_dir : str
        SPICE kernels directory for the metakernel.
    equilibration_orbits : int
        Diurnal cycles of spin-up the simulation will use, default 10. It is
        not written to the configuration. With "spice" and a known rotation
        period, spk_start moves earlier by 1.2 equilibration_orbits rotation
        periods and is truncated to a date.

    Returns
    -------
    str or None
        Path of ``body_config.yaml``, or None if HORIZONS gives no semi-major
        axis.
    """
    from horizons import HorizonsClient
    from horizons.spk_generator import SPKGenerator
    from horizons.body_config_writer import BodyConfigWriter

    dm = DataManager(cache_dir)
    dm.initialize()

    if dm.is_cached(query):
        config_path = dm.get_config_path(query)
        if config_path:
            logger.info("Using cached config for '%s': %s", query, config_path)
            return config_path

    client = HorizonsClient()
    print(f"Searching HORIZONS for '{query}'...")
    body = client.get_body(query)

    if not body.elements.semi_major_axis_au:
        print(f"Could not get orbital elements for '{query}'")
        return None

    print(f"Found: {body.name} (NAIF ID: {body.naif_id})")
    print(f"  a = {body.elements.semi_major_axis_au:.4f} AU, "
          f"e = {body.elements.eccentricity:.4f}, "
          f"P = {body.elements.orbital_period_days:.1f} days")
    if body.physical.diameter_km > 0:
        print(f"  Diameter: {body.physical.diameter_km:.1f} km")
    if body.physical.rotation_period_hours > 0:
        print(f"  Rotation period: {body.physical.rotation_period_hours:.3f} hours")

    # The engine spins up on the ephemeris before the output window, so the SPK
    # must start earlier by the spin-up time (the synodic day is close to the
    # rotation period for an asteroid)
    if ephemeris_source == "spice" and equilibration_orbits > 0:
        rot_hours = body.physical.rotation_period_hours
        if rot_hours > 0:
            rot_days = rot_hours / 24.0
            eq_days = equilibration_orbits * rot_days * 1.2
            from datetime import datetime, timedelta
            try:
                start_dt = datetime.fromisoformat(
                    spk_start.replace("T", " ").split(".")[0]
                )
                adjusted = start_dt - timedelta(days=eq_days)
                spk_start = adjusted.strftime("%Y-%m-%d")
                print(f"  SPK start extended to {spk_start} "
                      f"({eq_days:.1f} days before sim start "
                      f"for {equilibration_orbits} equil. cycles "
                      f"x {rot_hours:.1f}h rotation)")
            except Exception:
                pass  # keep original spk_start

    spk_data = None
    spk_path = ""
    # Id written to the configuration. With "spice" it is the id read from the SPK,
    # or the HORIZONS id if the file cannot be read.
    spk_naif_id = body.naif_id
    if ephemeris_source == "spice":
        try:
            print(f"Downloading SPK ephemeris ({spk_start} to {spk_stop})...")
            body_dir = dm._body_dir(body.name)
            body_dir.mkdir(parents=True, exist_ok=True)
            spk_path = str(body_dir / "ephemeris.spk")
            # A trailing ";" makes HORIZONS read the id as a small-body record number
            spk_cmd = body.naif_id or query
            if body.body_type in ("asteroid", "comet"):
                spk_cmd = spk_cmd.rstrip(";") + ";"
            client.download_spk(spk_cmd, spk_start, spk_stop, spk_path)
            with open(spk_path, "rb") as f:
                spk_data = f.read()
            print(f"  SPK downloaded: {len(spk_data)} bytes")

            spk_body_id = read_spk_body_id(spk_path, fallback_naif_id=body.naif_id)
            if spk_body_id:
                spk_naif_id = spk_body_id
                print(f"  SPK body id (read from file): {spk_naif_id}")
            else:
                print(f"  WARNING: could not read body id from SPK; "
                      f"using HORIZONS record number {body.naif_id}")
        except RuntimeError as e:
            print(f"  SPK download failed: {e}")
            print("  Falling back to Keplerian ephemeris")
            ephemeris_source = "keplerian"

    shape_obj_content = ""
    shape_path = ""
    damit_id = 0
    damit_spin = None
    if fetch_damit:
        try:
            from damit import DAMITClient, ShapeConverter

            print(f"Searching DAMIT for shape model...")
            damit = DAMITClient(verify_ssl=False)
            # Search by the HORIZONS name, then require the same asteroid number
            damit_query = body.name if body.name else query
            results = damit.search_asteroid(damit_query)

            _body_number = None
            if body.naif_id:
                try:
                    _body_number = int(body.naif_id.rstrip(";").strip())
                except ValueError:
                    pass

            if results:
                if _body_number is not None and results[0].get("number") != _body_number:
                    print(f"  DAMIT result mismatch: got ({results[0].get('number')}) "
                          f"{results[0].get('name', '')}, expected ({_body_number}). "
                          f"Skipping DAMIT shape.")
                    results = []

            if results:
                print(f"  Found {len(results)} DAMIT model(s)")
                damit_id = results[0]["damit_id"]
                print(f"  Using DAMIT asteroid ID {damit_id}: "
                      f"({results[0].get('number', '?')}) "
                      f"{results[0].get('name', '')}")
                model = damit.get_model(damit_id)

                if model.vertices:
                    radius_km = body.physical.diameter_km / 2 if body.physical.diameter_km > 0 else 0
                    body_dir = dm._body_dir(body.name)
                    body_dir.mkdir(parents=True, exist_ok=True)
                    shape_path = str(body_dir / "shape.obj")

                    ShapeConverter.damit_to_obj(
                        model.vertices, model.faces, shape_path,
                        radius_km=radius_km, body_name=body.name
                    )
                    with open(shape_path) as f:
                        shape_obj_content = f.read()
                    print(f"  Shape model: {model.num_vertices} vertices, "
                          f"{model.num_faces} faces")

                    # The shape is defined in the frame of its own spin
                    # solution, so the period, pole and phase all come from
                    # DAMIT (see damit.rotation).
                    if model.spin.period_hours > 0:
                        damit_spin = model.spin
                        if damit_spin.has_phase:
                            print(f"  Spin from DAMIT: pole ({damit_spin.lambda_ecl_deg:g}, "
                                  f"{damit_spin.beta_ecl_deg:g}) ecliptic, period "
                                  f"{damit_spin.period_hours} h, phase "
                                  f"{damit_spin.phi0_deg:g} deg at JD {damit_spin.epoch_jd}")
                        else:
                            print("  WARNING: the DAMIT model gives no initial rotation "
                                  "angle, so the prime meridian is left at 0 deg at J2000.")
                    else:
                        print("  WARNING: no DAMIT spin state was read, so the period "
                              "and pole come from HORIZONS and do not belong to this shape.")
                else:
                    print("  No shape data in DAMIT model")
            else:
                print("  No DAMIT models found")
        except Exception as e:
            print(f"  DAMIT fetch failed: {e}")

    metakernel_content = ""
    if ephemeris_source == "spice" and spk_path:
        spk_gen = SPKGenerator(kernels_base_dir)
        body_dir = dm._body_dir(body.name)
        mk_path = str(body_dir / "metakernel.tm")
        spk_gen.create_metakernel(mk_path, spk_path, body.name)
        with open(mk_path) as f:
            metakernel_content = f.read()

    writer = BodyConfigWriter()
    body_dir = dm._body_dir(body.name)
    body_dir.mkdir(parents=True, exist_ok=True)
    config_path = str(body_dir / "body_config.yaml")

    shape_type = "spherical"
    if shape_path:
        shape_type = "custom_mesh"

    mk_path_for_config = str(body_dir / "metakernel.tm") if metakernel_content else ""

    writer.write_config(
        output_path=config_path,
        name=body.name,
        elements=body.elements,
        physical=body.physical,
        ephemeris_source=ephemeris_source,
        spk_file=spk_path,
        metakernel_file=mk_path_for_config,
        shape_mesh_file=shape_path,
        shape_type=shape_type,
        naif_id=spk_naif_id,
        body_type=body.body_type,
        damit_spin=damit_spin,
    )

    with open(config_path) as f:
        config_yaml = f.read()

    dm.store_body(
        name=body.name,
        naif_id=spk_naif_id,
        body_type=body.body_type,
        config_yaml=config_yaml,
        spk_data=spk_data,
        metakernel_content=metakernel_content,
        shape_obj=shape_obj_content,
        spk_start=spk_start,
        spk_stop=spk_stop,
        damit_id=damit_id,
    )

    print(f"\nBody config written to: {config_path}")
    print(f"Use with PTM3D: --generic-body-config {config_path}")

    return config_path
