"""Write a ``generic_body`` configuration file for PTM3D.

Combines Horizons orbital elements, SBDB physical parameters and, optionally,
a DAMIT shape and spin state into the ``generic_body`` YAML section read by
the engine's configuration parser. The SBDB geometric albedo is converted to
the Bond albedo the engine uses, and the spectral type selects the
thermophysical properties.
"""
from __future__ import annotations

"""
Generate PTM3D-compatible YAML body configuration files.

Combines HORIZONS orbital elements, SBDB physical parameters, and
optional DAMIT shape data into the generic_body YAML format that the
C++ config_parser reads.
"""

import logging
import os
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from damit.damit_client import DAMITSpinParams

logger = logging.getLogger(__name__)

try:
    import yaml
except ImportError:
    yaml = None


def _jd_to_iso(jd: float) -> str:
    """Calendar date and time ``YYYY-MM-DDTHH:MM:SS`` of a Julian date.

    The time scale is kept, so a TDB Julian date gives a TDB calendar time,
    the scale of ``generic_body.orbit.epoch``. Fractions of a second are
    truncated.
    """
    # J2000.0 = JD 2451545.0 = 2000-01-01T12:00:00
    from datetime import datetime, timedelta
    j2000 = datetime(2000, 1, 1, 12, 0, 0)
    dt = j2000 + timedelta(days=(jd - 2451545.0))
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


class BodyConfigWriter:
    """Writer of ``generic_body`` YAML configuration files."""

    def write_config(
        self,
        output_path: str,
        name: str,
        elements: "OrbitalElements",
        physical: "PhysicalParams",
        ephemeris_source: str = "keplerian",
        spk_file: str = "",
        metakernel_file: str = "",
        shape_mesh_file: str = "",
        shape_type: str = "spherical",
        semi_axes_km: Optional[tuple[float, float, float]] = None,
        surface_overrides: Optional[dict] = None,
        naif_id: str = "",
        body_type: str = "",
        damit_spin: "Optional[DAMITSpinParams]" = None,
        spin_overrides: Optional[dict] = None,
    ) -> str:
        """Write a ``generic_body`` configuration file.

        The file holds the keys ``name``, ``ephemeris_source``, ``naif_id``
        (if given), ``shape``, ``orbit``, ``spin``, ``surface`` and, when
        ``ephemeris_source`` is ``"spice"``, ``spice_metakernel`` and
        ``spk_file`` (if given). ``spk_file`` is not read by the engine,
        which loads kernels through ``spice_metakernel``. Without a DAMIT
        spin, the spin period is the SBDB period or 6 h if none is
        published, the pole is the SBDB pole when present, and
        ``prime_meridian_deg`` is 0. YAML is written with PyYAML when it is
        installed, else by a minimal writer.

        Parameters
        ----------
        output_path : str
            YAML file to write. Its directory is created if needed.
        name : str
            Body name.
        elements : OrbitalElements
            Osculating heliocentric elements. ``orbit.epoch`` is written as
            the TDB calendar time of ``elements.epoch_jd``.
        physical : PhysicalParams
            SBDB physical parameters. ``shape.radius_km`` is half the
            diameter when the diameter is positive.
        ephemeris_source : str, optional
            ``"keplerian"`` (default) or ``"spice"``.
        spk_file : str, optional
            SPK file, written for ``"spice"`` only.
        metakernel_file : str, optional
            SPICE meta-kernel, written for ``"spice"`` only.
        shape_mesh_file : str, optional
            Mesh file for a ``custom_mesh`` shape.
        shape_type : str, optional
            ``"spherical"`` (default), ``"ellipsoidal"`` or ``"custom_mesh"``.
        semi_axes_km : tuple of float, optional
            Semi-axes (a, b, c) of an ellipsoidal shape [km].
        surface_overrides : dict, optional
            ``generic_body.surface`` keys that replace the defaults of
            :meth:`_default_surface`.
        naif_id : str, optional
            NAIF ID of the body as stored in the SPK file. Trailing
            semicolons are removed.
        body_type : str, optional
            Not used.
        damit_spin : DAMITSpinParams, optional
            Spin state of the DAMIT model whose shape is used. The period,
            pole, prime meridian and spin epoch are then taken from it,
            because a DAMIT shape is defined in the frame of its own spin
            solution (see :mod:`damit.rotation`). Without a phase,
            ``prime_meridian_deg`` is 0 and a warning is logged.
        spin_overrides : dict, optional
            ``generic_body.spin`` keys written over those from either source.

        Returns
        -------
        str
            ``output_path``.
        """
        # Build the config dictionary
        config = {"generic_body": {}}
        gb = config["generic_body"]

        gb["name"] = name
        gb["ephemeris_source"] = ephemeris_source

        # NAIF ID for SPK lookups. It must be the ID stored in the downloaded
        # SPK: small-body SPK IDs exist as 2000000 + N and 20000000 + N, and an
        # ID computed from the asteroid number can fail in spkpos with
        # SPKINSUFFDATA. The caller passes the ID read from the kernel.
        if naif_id:
            gb["naif_id"] = str(naif_id).rstrip(";").strip()

        # Shape
        shape = {}
        shape["type"] = shape_type
        if physical.diameter_km > 0:
            shape["radius_km"] = round(physical.diameter_km / 2.0, 3)
        if semi_axes_km:
            shape["semi_axes_km"] = list(semi_axes_km)
        if shape_mesh_file:
            shape["mesh_file"] = shape_mesh_file
        gb["shape"] = shape

        # Orbit
        orbit = {}
        orbit["semi_major_axis_au"] = round(elements.semi_major_axis_au, 8)
        orbit["eccentricity"] = round(elements.eccentricity, 8)
        orbit["inclination_deg"] = round(elements.inclination_deg, 6)
        orbit["lon_ascending_node_deg"] = round(elements.lon_ascending_node_deg, 6)
        orbit["arg_perihelion_deg"] = round(elements.arg_perihelion_deg, 6)
        orbit["mean_anomaly_deg"] = round(elements.mean_anomaly_deg, 6)
        orbit["epoch"] = _jd_to_iso(elements.epoch_jd)
        gb["orbit"] = orbit

        # Spin
        spin = {}
        if damit_spin is not None:
            spin = damit_spin.generic_body_spin()
            if "prime_meridian_deg" not in spin:
                logger.warning(
                    "The DAMIT model gives no epoch and initial rotation "
                    "angle, so generic_body.spin.prime_meridian_deg is "
                    "written as 0 at J2000 and the shape is not oriented "
                    "correctly at any particular date. Set prime_meridian_deg "
                    "and spin.epoch if the phase is known from elsewhere.")
                spin["prime_meridian_deg"] = 0.0
        else:
            if physical.rotation_period_hours > 0:
                spin["period_hours"] = round(physical.rotation_period_hours, 6)
            else:
                spin["period_hours"] = 6.0  # Default for unknown
            if physical.pole_ra_deg >= 0:
                spin["pole_ra_deg"] = round(physical.pole_ra_deg, 3)
            if physical.pole_dec_deg >= -90 and physical.pole_dec_deg != -1.0:
                spin["pole_dec_deg"] = round(physical.pole_dec_deg, 3)
            spin["prime_meridian_deg"] = 0.0
        if spin_overrides:
            spin.update(spin_overrides)
        gb["spin"] = spin

        # Surface properties
        surface = self._default_surface(physical)
        if surface_overrides:
            surface.update(surface_overrides)
        gb["surface"] = surface

        # SPICE configuration
        if ephemeris_source == "spice":
            if metakernel_file:
                gb["spice_metakernel"] = metakernel_file
            if spk_file:
                gb["spk_file"] = spk_file

        # Write YAML
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        if yaml is not None:
            with open(output_path, "w") as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        else:
            # Fallback: write manually formatted YAML
            self._write_yaml_manual(output_path, config)

        logger.info("Wrote body config: %s", output_path)
        return output_path

    def _default_surface(self, physical: "PhysicalParams") -> dict:
        """Default ``generic_body.surface`` keys for a body.

        ``albedo`` is the Bond albedo A_B = q p_V from the SBDB geometric
        albedo, with q = 0.290 + 0.684 G (Bowell et al., 1989, see
        :mod:`horizons.albedo`). The engine absorbs (1 - albedo) of the
        incident sunlight, so writing p_V instead would make a bright body
        too cold (p_V = 0.42 and G = 0.32 give A_B = 0.214). The inputs and the
        conversion are recorded in ``albedo_type``, ``albedo_geometric_pv``,
        ``albedo_slope_parameter_g`` and ``albedo_provenance``, which the
        engine does not read. Without a usable p_V the albedo is a
        placeholder of 0.1 and a warning is logged.

        The emissivity is 0.95. ks, kd [W m^-1 K^-1] and rhos, rhod
        [kg m^-3] follow the first letter of the Tholen spectral type (C or B,
        S or V, other), and H = 0.05 m, cp0 = 800 J kg^-1 K^-1 and
        Qb = 0 W m^-2 are fixed.

        Parameters
        ----------
        physical : PhysicalParams
            SBDB physical parameters.

        Returns
        -------
        dict
            The ``surface`` keys.
        """
        from horizons.albedo import bond_albedo_from_pv

        surface = {}

        conversion = bond_albedo_from_pv(
            getattr(physical, "albedo", None),
            getattr(physical, "slope_parameter_g", None))
        if conversion is not None:
            surface["albedo"] = round(conversion["bond"], 6)
            surface["albedo_type"] = "bond"
            surface["albedo_geometric_pv"] = conversion["geometric_albedo"]
            surface["albedo_slope_parameter_g"] = conversion["slope_parameter"]
            surface["albedo_provenance"] = conversion["provenance"]
            if conversion["slope_assumed"]:
                logger.warning(
                    "SBDB publishes no slope parameter G for this body, so the "
                    "Bond albedo %.6g was computed with the IAU default G = "
                    "%.2f (q = %.4f). The value used is recorded in "
                    "surface.albedo_slope_parameter_g.",
                    conversion["bond"], conversion["slope_parameter"],
                    conversion["q"])
        else:
            surface["albedo"] = 0.1  # Placeholder, not a measurement
            surface["albedo_type"] = "bond"
            surface["albedo_provenance"] = (
                "PLACEHOLDER 0.1 -- SBDB published no usable geometric albedo "
                "for this body. Not a measurement.")
            logger.warning(
                "No albedo was published for this body, so "
                "generic_body.surface.albedo is a PLACEHOLDER of 0.1, not a "
                "measurement. Set it before trusting a temperature.")

        surface["emissivity"] = 0.95

        # Thermophysical properties by the first letter of the spectral type
        spec = physical.spectral_type.upper() if physical.spectral_type else ""
        if spec.startswith("C") or spec.startswith("B"):
            # Carbonaceous
            surface["ks"] = 0.005
            surface["kd"] = 0.1
            surface["rhos"] = 1300.0
            surface["rhod"] = 1800.0
        elif spec.startswith("S") or spec.startswith("V"):
            # Stony (S) and Vestoid (V)
            surface["ks"] = 0.01
            surface["kd"] = 0.5
            surface["rhos"] = 1500.0
            surface["rhod"] = 2500.0
        else:
            # All other types
            surface["ks"] = 0.01
            surface["kd"] = 0.5
            surface["rhos"] = 1500.0
            surface["rhod"] = 2000.0

        surface["H"] = 0.05
        surface["cp0"] = 800.0
        surface["Qb"] = 0.0

        return surface

    def _write_yaml_manual(self, path: str, config: dict) -> None:
        """Write nested dicts as block YAML without PyYAML.

        Lists are written in flow style and strings in double quotes without
        escaping, so a string that contains a double quote gives invalid YAML.
        """
        lines = []

        def _write_dict(d: dict, indent: int = 0) -> None:
            """Append the lines of ``d`` at two spaces per ``indent`` level."""
            prefix = "  " * indent
            for k, v in d.items():
                if isinstance(v, dict):
                    lines.append(f"{prefix}{k}:")
                    _write_dict(v, indent + 1)
                elif isinstance(v, list):
                    lines.append(f"{prefix}{k}: [{', '.join(str(x) for x in v)}]")
                elif isinstance(v, str):
                    lines.append(f'{prefix}{k}: "{v}"')
                elif isinstance(v, float):
                    lines.append(f"{prefix}{k}: {v}")
                elif isinstance(v, int):
                    lines.append(f"{prefix}{k}: {v}")
                else:
                    lines.append(f"{prefix}{k}: {v}")

        _write_dict(config)

        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
