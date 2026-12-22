"""Client for the JPL Horizons and Small-Body Database (SBDB) APIs.

Searches Horizons for a body, reads its osculating heliocentric elements,
reads physical parameters (diameter, geometric albedo, rotation period, pole,
H and G) from SBDB, and downloads a binary SPK kernel for a small body. A
failed Horizons request raises a subclass of :class:`HorizonsError`, so a
caller can tell an unreachable service from a refusal, a missing body or an
unreadable reply. A failed SBDB request gives default parameters, and an
invalid identifier or epoch raises ValueError.
"""
from __future__ import annotations

"""
JPL HORIZONS REST API client.

Provides search, orbital element retrieval, physical parameter lookup,
and SPK ephemeris file download for solar system bodies.

API documentation: https://ssd-api.jpl.nasa.gov/doc/horizons.html
SBDB documentation: https://ssd-api.jpl.nasa.gov/doc/sbdb.html
"""

import base64
import json
import logging
import math
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

HORIZONS_API_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
SBDB_API_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"

#: Mean obliquity of the ecliptic at J2000.0 [deg], 84381.406 arcsec
#: (IAU 2006 precession).
J2000_OBLIQUITY_DEG = 23.439279


def ecliptic_pole_to_equatorial(lambda_deg, lat_deg,
                                obliquity_deg=J2000_OBLIQUITY_DEG):
    """Convert a pole direction from ecliptic to equatorial coordinates.

    The rotation about the vernal equinox by the obliquity eps gives
    sin(dec) = sin(beta) cos(eps) + cos(beta) sin(eps) sin(lambda) and
    tan(ra) = (cos(beta) sin(lambda) cos(eps) - sin(beta) sin(eps)) /
    (cos(beta) cos(lambda)). The right ascension is taken with atan2, so a
    pole at beta = +-90 deg gives a finite result. DAMIT spin poles are
    ecliptic, and ``generic_body.spin.pole_ra_deg`` and ``pole_dec_deg`` are
    equatorial, so a DAMIT pole is converted with this function before it is
    written. ``gui_core.body_properties`` imports this function.

    Parameters
    ----------
    lambda_deg, lat_deg : float
        Ecliptic longitude and latitude of the pole [deg].
    obliquity_deg : float, optional
        Obliquity of the ecliptic [deg], default ``J2000_OBLIQUITY_DEG``.

    Returns
    -------
    ra_deg : float
        Right ascension [deg], in [0, 360).
    dec_deg : float
        Declination [deg].
    """
    lam = math.radians(float(lambda_deg))
    bet = math.radians(float(lat_deg))
    eps = math.radians(float(obliquity_deg))

    sin_dec = (math.sin(bet) * math.cos(eps)
               + math.cos(bet) * math.sin(eps) * math.sin(lam))
    dec = math.degrees(math.asin(max(-1.0, min(1.0, sin_dec))))

    y = (math.cos(bet) * math.sin(lam) * math.cos(eps)
         - math.sin(bet) * math.sin(eps))
    x = math.cos(bet) * math.cos(lam)
    ra = math.degrees(math.atan2(y, x)) % 360.0
    return ra, dec


# Private alias of the same function.
_ecliptic_pole_to_equatorial = ecliptic_pole_to_equatorial


def _parse_sbdb_pole(value):
    """Parse SBDB's ``pole`` parameter into right ascension and declination.

    SBDB gives the pole as ``"RA/Dec"`` in equatorial J2000 coordinates, the
    frame of ``generic_body.spin.pole_ra_deg`` and ``pole_dec_deg``, so no
    conversion is applied. The SBDB poles of Vesta, Ceres, Eros and Lutetia
    match the IAU right ascension and declination (Archinal et al., 2018)
    within 1.2 deg. When the field holds two
    solutions separated by a comma, only the first is read.

    Parameters
    ----------
    value : str or None
        The SBDB ``pole`` value, e.g. ``"309.03/42.23"``.

    Returns
    -------
    ra_deg, dec_deg : float or None
        Right ascension in [0, 360) and declination [deg], or
        ``(None, None)`` if the text is empty, has no ``/``, does not parse,
        or gives a declination outside [-90, 90].

    References
    ----------
    Archinal, B. A., et al. (2018). Report of the IAU Working Group on
    Cartographic Coordinates and Rotational Elements: 2015. Celestial
    Mechanics and Dynamical Astronomy, 130, 22.
    """
    text = str(value or "").strip()
    if not text:
        return None, None
    text = text.split(",")[0].strip()
    if "/" not in text:
        return None, None
    ra_text, _, dec_text = text.partition("/")
    try:
        ra = float(ra_text.strip())
        dec = float(dec_text.strip())
    except ValueError:
        return None, None
    if not (-90.0 <= dec <= 90.0):
        return None, None
    return ra % 360.0, dec


@dataclass
class BodySearchResult:
    """A body returned by a Horizons search.

    Attributes
    ----------
    name : str
        Body name as Horizons prints it.
    naif_id : str
        Horizons identifier: the NAIF ID of a major body, or the small-body
        record number.
    body_type : str
        ``"asteroid"`` or ``"comet"`` for a small body, empty otherwise.
    designation : str
        Provisional designation. Not filled in by this client.
    """
    name: str
    naif_id: str
    body_type: str = ""
    designation: str = ""


@dataclass
class OrbitalElements:
    """Osculating heliocentric elements from Horizons.

    The elements are referred to the J2000 ecliptic and equinox.

    Attributes
    ----------
    semi_major_axis_au : float
        Semi-major axis [au].
    eccentricity : float
        Eccentricity.
    inclination_deg : float
        Inclination [deg].
    lon_ascending_node_deg : float
        Longitude of the ascending node [deg].
    arg_perihelion_deg : float
        Argument of perihelion [deg].
    mean_anomaly_deg : float
        Mean anomaly [deg].
    epoch_jd : float
        Requested epoch, Julian date (TDB), default J2000.0.
    epoch_iso : str
        Not filled in by this client.
    orbital_period_days : float
        Sidereal orbital period [d].
    mean_motion_deg_per_day : float
        Mean motion [deg d^-1].
    """
    semi_major_axis_au: float = 0.0
    eccentricity: float = 0.0
    inclination_deg: float = 0.0
    lon_ascending_node_deg: float = 0.0
    arg_perihelion_deg: float = 0.0
    mean_anomaly_deg: float = 0.0
    epoch_jd: float = 2451545.0  # J2000.0
    epoch_iso: str = "2000-01-01T12:00:00"
    orbital_period_days: float = 0.0
    mean_motion_deg_per_day: float = 0.0


@dataclass
class PhysicalParams:
    """Physical parameters of a small body from SBDB.

    ``albedo`` is SBDB's visual geometric albedo p_V, not a Bond albedo.
    ``generic_body.surface.albedo`` is a Bond albedo, so p_V is converted with
    :func:`horizons.albedo.bond_albedo_from_pv` before it is written to a
    configuration.

    Attributes
    ----------
    name : str
        Full SBDB name.
    diameter_km : float
        Diameter [km], 0 if not published.
    albedo : float
        Geometric albedo p_V, -1 if not published.
    rotation_period_hours : float
        Rotation period [h], 0 if not published.
    spectral_type : str
        Tholen spectral type (SBDB ``spec_T``).
    gm_km3_s2 : float
        GM [km^3 s^-2].
    density_g_cm3 : float
        Bulk density [g cm^-3].
    pole_ra_deg, pole_dec_deg : float
        Spin pole in equatorial J2000 coordinates [deg], -1 if not
        published.
    absolute_magnitude_h : float
        Absolute magnitude H, 0 if not published.
    slope_parameter_g : float or None
        Slope parameter G of the IAU H, G system. None if not published,
        which differs from a fitted G of 0.
    pole_ecliptic_lon_deg, pole_ecliptic_lat_deg : float
        Ecliptic spin pole [deg], -999 if unknown. Not filled in from SBDB.
    albedo_is_geometric : bool
        True: ``albedo`` holds p_V.
    """
    name: str = ""
    diameter_km: float = 0.0
    albedo: float = -1.0
    rotation_period_hours: float = 0.0
    spectral_type: str = ""
    gm_km3_s2: float = 0.0
    density_g_cm3: float = 0.0
    pole_ra_deg: float = -1.0
    pole_dec_deg: float = -1.0
    absolute_magnitude_h: float = 0.0
    slope_parameter_g: Optional[float] = None
    pole_ecliptic_lon_deg: float = -999.0
    pole_ecliptic_lat_deg: float = -999.0
    albedo_is_geometric: bool = True


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
#
# Each kind of failure has its own class, so a caller can tell an unreachable
# service from a refusal or an unknown body. All derive from RuntimeError, so
# `except RuntimeError` still catches them.


class HorizonsError(RuntimeError):
    """Base class of the exceptions raised by this client.

    Parameters
    ----------
    message : str
        Error message.
    server_text : str, optional
        Full text of the service's reply, default empty.

    Attributes
    ----------
    server_text : str
        Full text of the reply. The message may carry a shortened form.
    """

    def __init__(self, message, server_text=""):
        super().__init__(message)
        self.server_text = str(server_text or "")


class HorizonsNetworkError(HorizonsError):
    """The service could not be reached or did not answer in time."""


class HorizonsHTTPError(HorizonsError):
    """The service answered with an HTTP error status.

    Parameters
    ----------
    message : str
        Error message.
    status : int, optional
        HTTP status code, default 0.
    server_text : str, optional
        Body of the reply, default empty.

    Attributes
    ----------
    status : int
        HTTP status code.
    """

    def __init__(self, message, status=0, server_text=""):
        super().__init__(message, server_text)
        self.status = int(status or 0)


class HorizonsRefusalError(HorizonsError):
    """Horizons resolved the body and declined the request.

    For example, Horizons does not generate an SPK for an object whose
    ephemeris it serves pre-computed from its major-body index. A retry does
    not help.
    """


class HorizonsNotFoundError(HorizonsError):
    """Horizons answered, and no body matched the identifier."""


class HorizonsParseError(HorizonsError):
    """Horizons answered with a reply this client cannot interpret.

    This points to a change in the service's reply format, not to a refusal.
    """


# ---------------------------------------------------------------------------
# Horizons COMMAND strings for small bodies
# ---------------------------------------------------------------------------

#: Highest IAU asteroid number in the Horizons small-body record index, as
#: stated in its own error text ("IAU numbered asteroids: 1- 895910"). It grows
#: as asteroids are numbered. It only separates record numbers from SPK IDs,
#: which lie far above it, so an outdated value does no harm.
SMALL_BODY_RECORD_MAX = 895910

#: Horizons record ranges of unnumbered asteroids and of comets, from the same
#: error text. A number inside either is sent as a record number.
UNNUMBERED_RECORD_RANGE = (50000001, 50663878)
COMET_RECORD_RANGE = (90000001, 90004975)


def small_body_spk_command(body_id, body_type="asteroid"):
    """Horizons ``COMMAND`` string that selects a small body.

    A number followed by a semicolon is a small-body record number, which for
    a numbered asteroid is its IAU number (``'623;'``). An SPK ID must carry
    the ``DES=`` keyword (``'DES=2000623;'``), and in the record-number form
    it is out of range. Small-body SPK IDs are 2000000 + N in the older
    convention and 20000000 + N in the current one. Both are mapped back to
    the IAU number N, because a record number is a unique match. A
    provisional or survey designation gets ``DES=``, and a name is sent with
    a semicolon. Any other ``body_type`` is returned unchanged, because a
    semicolon would select a different object (``'599'`` is Jupiter and
    ``'599;'`` is asteroid 599 Luisa). Such an identifier is returned with
    only the surrounding whitespace removed.

    Parameters
    ----------
    body_id : str or int
        SPK ID, IAU number, record number, designation (with or without
        ``DES=``) or name. For an asteroid or comet a trailing semicolon is
        ignored.
    body_type : str, optional
        ``"asteroid"`` or ``"comet"`` (case-insensitive) for the small-body
        forms, default ``"asteroid"``.

    Returns
    -------
    str
        The COMMAND value, without the enclosing quotes.

    Raises
    ------
    ValueError
        If ``body_id`` is empty or only semicolons. A bare semicolon would
        tell Horizons that user-supplied elements follow.
    """
    text = str(body_id or "").strip().rstrip(";").strip()
    if not text:
        raise ValueError(
            "There is no body identifier to ask HORIZONS about. A NAIF id, an "
            "asteroid number, a designation or a name is required.")

    if str(body_type or "").strip().lower() not in ("asteroid", "comet"):
        # Major body or other type: sent as given.
        return str(body_id or "").strip()

    if text.upper().startswith("DES="):
        return text + ";"

    if text.isdigit():
        value = int(text)
        if 1 <= value <= SMALL_BODY_RECORD_MAX:
            return f"{value};"                      # IAU record number
        for base in (20000000, 2000000):
            # An SPK ID of either convention maps back to the IAU number it
            # encodes when the remainder is a valid record number. Other
            # large numbers are sent with DES=.
            if base < value < base + SMALL_BODY_RECORD_MAX:
                return f"{value - base};"
        for low, high in (UNNUMBERED_RECORD_RANGE, COMET_RECORD_RANGE):
            if low <= value <= high:
                return f"{value};"
        return f"DES={value};"

    # Text. A provisional or survey designation ("1999 RQ36", "2116 T-2",
    # "A907 BC") needs the DES= keyword. A name such as "Chimaera;" is
    # resolved by Horizons without it.
    if re.match(r"^(?:[A-Z]?\d{4}|A\d{3})\s+[A-Za-z]{1,2}[-\d]*$", text):
        return f"DES={text};"
    return f"{text};"


#: Number of characters of the Horizons reply quoted in an error message.
#: 600 holds the longest refusal (the record-range table) whole. The full
#: reply is kept in ``server_text``.
SERVER_TEXT_LIMIT = 600


def _tidy(text):
    """Reply text with whitespace collapsed, cut to SERVER_TEXT_LIMIT."""
    body = " ".join(str(text or "").split())
    if len(body) <= SERVER_TEXT_LIMIT:
        return body
    return body[:SERVER_TEXT_LIMIT] + f" [... {len(body)} characters total]"


def _spk_failure(body_id, command, data):
    """Exception for an SPK reply that carries no kernel.

    A reply with an ``error`` field gives :class:`HorizonsRefusalError`. A
    ``result`` containing "No matches found" (the small-body index has no
    such designation) gives :class:`HorizonsNotFoundError`. Any other reply
    gives :class:`HorizonsParseError`.

    Parameters
    ----------
    body_id : str
        Identifier the caller asked for.
    command : str
        COMMAND string sent to Horizons.
    data : dict
        Decoded JSON reply.

    Returns
    -------
    HorizonsError
        The exception, for the caller to raise.
    """
    error = data.get("error")
    result = data.get("result", "")
    if error:
        return HorizonsRefusalError(
            f"HORIZONS resolved COMMAND='{command}' (asked for {body_id!r}) "
            f"and refused to build an SPK. HORIZONS said: {_tidy(error)}",
            server_text=str(error))
    if "No matches found" in str(result):
        return HorizonsNotFoundError(
            f"HORIZONS' small-body index has no match for COMMAND='{command}' "
            f"(asked for {body_id!r}). HORIZONS said: {_tidy(result)}",
            server_text=str(result))
    return HorizonsParseError(
        f"HORIZONS answered COMMAND='{command}' (asked for {body_id!r}) with "
        f"no 'spk' payload, no 'error' and no index-search miss, so this "
        f"client does not know what happened. Keys returned: "
        f"{sorted(data)}. HORIZONS said: {_tidy(result)}",
        server_text=str(result))


@dataclass
class HorizonsBody:
    """Search result, elements and physical parameters of one body.

    Attributes
    ----------
    name : str
        Body name.
    naif_id : str
        Identifier from the Horizons search (see :class:`BodySearchResult`).
    body_type : str
        ``"asteroid"``, ``"comet"`` or empty.
    elements : OrbitalElements
        Osculating heliocentric elements.
    physical : PhysicalParams
        SBDB physical parameters.
    raw_horizons, raw_sbdb : dict
        Not filled in by this client.
    """
    name: str = ""
    naif_id: str = ""
    body_type: str = ""
    elements: OrbitalElements = field(default_factory=OrbitalElements)
    physical: PhysicalParams = field(default_factory=PhysicalParams)
    raw_horizons: dict = field(default_factory=dict)
    raw_sbdb: dict = field(default_factory=dict)


class HorizonsClient:
    """Client for the JPL Horizons and SBDB APIs.

    Parameters
    ----------
    timeout : int, optional
        Time limit of each HTTP request [s], default 30.
    """

    def __init__(self, timeout: int = 30):
        self.timeout = timeout

    def _fetch_json(self, url: str, params: dict) -> dict:
        """GET a URL with query parameters and decode the JSON reply.

        Raises HorizonsHTTPError on an HTTP error status,
        HorizonsNetworkError when the service is unreachable or times out,
        and HorizonsParseError when the reply is not JSON.
        """
        query = urllib.parse.urlencode(params)
        full_url = f"{url}?{query}"
        logger.debug("Fetching: %s", full_url)

        req = urllib.request.Request(full_url)
        req.add_header("User-Agent", "PTM3D-HorizonsClient/1.0")

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise HorizonsHTTPError(
                f"HORIZONS API error {e.code}: {body[:500]}",
                status=e.code, server_text=body) from e
        except urllib.error.URLError as e:
            raise HorizonsNetworkError(
                f"Network error contacting HORIZONS: {e.reason}") from e
        except socket.timeout as e:                          # pragma: no cover
            raise HorizonsNetworkError(
                f"HORIZONS did not answer within {self.timeout} s") from e
        try:
            return json.loads(raw)
        except ValueError as e:
            # A reply that is not JSON is a format problem, not a network fault
            raise HorizonsParseError(
                f"HORIZONS answered with something that is not JSON "
                f"({e}): {raw[:300]}", server_text=raw) from e

    def _fetch_raw(self, url: str, params: dict) -> str:
        """GET a URL with query parameters and return the reply as text.

        Raises HorizonsHTTPError or HorizonsNetworkError as
        :meth:`_fetch_json` does. A read timeout is not converted.
        """
        query = urllib.parse.urlencode(params)
        full_url = f"{url}?{query}"
        logger.debug("Fetching raw: %s", full_url)

        req = urllib.request.Request(full_url)
        req.add_header("User-Agent", "PTM3D-HorizonsClient/1.0")

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise HorizonsHTTPError(
                f"HORIZONS API error {e.code}: {body[:500]}",
                status=e.code, server_text=body) from e
        except urllib.error.URLError as e:
            raise HorizonsNetworkError(
                f"Network error contacting HORIZONS: {e.reason}") from e

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search_body(self, query: str) -> list[BodySearchResult]:
        """Search Horizons for a body by name, number or designation.

        The query is sent as the COMMAND with ``OBJ_DATA=YES`` and
        ``MAKE_EPHEM=NO``. A unique match is read from the object-data header,
        and a multiple-match reply from its table of major bodies or small
        bodies.

        Parameters
        ----------
        query : str
            Horizons COMMAND value. A trailing semicolon restricts the search
            to small bodies.

        Returns
        -------
        list of BodySearchResult
            Matching bodies, empty if the reply could not be parsed.

        Raises
        ------
        HorizonsError
            If the request fails (see :meth:`_fetch_json`).
        """
        params = {
            "format": "json",
            "COMMAND": f"'{query}'",
            "OBJ_DATA": "YES",
            "MAKE_EPHEM": "NO",
        }

        data = self._fetch_json(HORIZONS_API_URL, params)

        # Only the 'result' text is parsed, both for a unique match and for a
        # table of candidates
        results = []

        if "result" in data:
            result_text = data["result"]

            # Check for "Multiple major-bodies match" or similar
            if "multiple" in result_text.lower() and "ID#" in result_text:
                results = self._parse_major_body_list(result_text)
            elif "small-body" in result_text.lower() and "Record #" in result_text:
                results = self._parse_small_body_list(result_text)
            else:
                # Single match: try the header forms in turn
                result = self._parse_single_body(result_text)
                if result:
                    results.append(result)

        return results

    def _parse_single_body(self, text: str) -> Optional[BodySearchResult]:
        """Read the body from a single-match Horizons reply, or None.

        Three header forms are recognized: ``Target body name: Mars (499)``
        or with the ID in braces, ``JPL/HORIZONS  4 Vesta (A807 FA)`` with
        ``Rec #: 4`` (a small body, whose record number becomes ``naif_id``),
        and a ``Revised:`` line ending in the name and ID (major bodies and
        barycenters).
        """
        # Format 1: "Target body name: <name> {ID}" (major bodies with ephemeris)
        m = re.search(
            r"Target body name:\s*(.+?)(?:\s*\{(\d+)\}|\s*\((\d+)\))", text
        )
        if m:
            name = m.group(1).strip()
            naif_id = m.group(2) or m.group(3) or ""
            return BodySearchResult(name=name, naif_id=naif_id)

        # Format 2: "JPL/HORIZONS  <number> <name> (<designation>)"
        # with "Rec #:  <number>"  (small bodies like asteroids)
        m = re.search(
            r"JPL/HORIZONS\s+(\d+)\s+(\S.*?)\s+\(", text
        )
        rec_m = re.search(r"Rec\s*#:\s*(\d+)", text)
        if m:
            number = m.group(1)
            name = f"{number} {m.group(2).strip()}"
            naif_id = rec_m.group(1) if rec_m else number
            body_type = "asteroid"
            # Classed as a comet if the word appears anywhere in the reply
            if "comet" in text.lower():
                body_type = "comet"
            return BodySearchResult(
                name=name, naif_id=naif_id, body_type=body_type
            )

        # Format 3: "Revised:" header (major planets / barycenters)
        # e.g. "Revised: April 12, 2021        Mars Barycenter              4"
        if "Revised" in text:
            # Try "Target body name:" first
            name_m = re.search(
                r"Target body name:\s*(.+?)(?:\(|\{|\n)", text
            )
            id_m = re.search(r"\{(\d+)\}", text)
            if name_m:
                return BodySearchResult(
                    name=name_m.group(1).strip(),
                    naif_id=id_m.group(1) if id_m else "",
                )

            # Try "Revised: ... <Name>  <ID> / <barycenter>" or
            #      "Revised: ... <Name>  <ID>" format
            rev_m = re.search(
                r"Revised[^\n]*?\s{2,}(\S.*?)\s{2,}(\d+)\s*(?:/\s*\d+)?\s*$",
                text, re.MULTILINE
            )
            if rev_m:
                return BodySearchResult(
                    name=rev_m.group(1).strip(),
                    naif_id=rev_m.group(2),
                )

        return None

    def _parse_major_body_list(self, text: str) -> list[BodySearchResult]:
        """Read the candidates from a Horizons multiple-match table of major bodies.

        Every line that starts with an integer gives one candidate: the
        integer is the NAIF ID and the text up to the next double space is
        the name.
        """
        results = []
        # Lines like: "  199      Mercury                 Mercury
        for line in text.split("\n"):
            m = re.match(r"\s*(\d+)\s+(\S.*?)(?:\s{2,}|\s*$)", line)
            if m:
                naif_id = m.group(1).strip()
                name = m.group(2).strip()
                results.append(BodySearchResult(name=name, naif_id=naif_id))
        return results

    def _parse_small_body_list(self, text: str) -> list[BodySearchResult]:
        """Read the candidates from a Horizons multiple-match table of small bodies.

        The table starts after the ``Record #`` heading. Each row gives the
        record number (returned as ``naif_id``), and the column after it
        (text up to the next double space) is taken as the name. All
        candidates are labeled asteroids.
        """
        results = []
        # Heading line: "Record #  Epoch-yr  Primary Coverage ...  >DIFFCORR"
        in_table = False
        for line in text.split("\n"):
            if "Record #" in line:
                in_table = True
                continue
            if in_table:
                if line.strip() == "" or line.startswith("----"):
                    if results:
                        break
                    continue
                m = re.match(r"\s*(\d+)\s+(.*)", line)
                if m:
                    rec = m.group(1).strip()
                    rest = m.group(2).strip()
                    # Extract name/designation from the rest of the line
                    name = rest.split("  ")[0].strip() if rest else f"Record {rec}"
                    results.append(BodySearchResult(
                        name=name,
                        naif_id=rec,
                        body_type="asteroid",
                    ))
        return results

    # ------------------------------------------------------------------
    # Orbital elements
    # ------------------------------------------------------------------

    def get_orbital_elements(
        self, body_id: str, epoch: str = "2451545.0"
    ) -> OrbitalElements:
        """Osculating heliocentric elements of a body.

        Requests an ELEMENTS table centered on the Sun (``500@10``) in the
        J2000 ecliptic frame, in au and days, from ``epoch`` to ``epoch`` + 1 d
        with ``STEP_SIZE`` 1. Horizons gives element epochs in TDB.

        Parameters
        ----------
        body_id : str
            Horizons COMMAND value (NAIF ID, name or designation). For a small
            body use ``DES=<designation>;`` or the record number with a
            semicolon.
        epoch : str, optional
            Julian date (TDB) of the elements, default ``"2451545.0"``
            (J2000.0).

        Returns
        -------
        OrbitalElements
            The elements, all zero except ``epoch_jd`` if the reply has no
            ``$$SOE`` data block.

        Raises
        ------
        HorizonsError
            If the request fails (see :meth:`_fetch_json`).
        ValueError
            If ``epoch`` is not a number.

        Notes
        -----
        A unitless ``STEP_SIZE`` sets the number of intervals, so the reply
        holds two records, at ``epoch`` and at ``epoch`` + 1 d. The parser
        keeps the values of the second, while ``epoch_jd`` is the requested
        epoch, so the mean anomaly is ahead by the mean motion times 1 d
        (0.21 deg for Ceres).
        """
        params = {
            "format": "json",
            "COMMAND": f"'{body_id}'",
            "OBJ_DATA": "YES",
            "MAKE_EPHEM": "YES",
            "EPHEM_TYPE": "ELEMENTS",
            "CENTER": "'500@10'",  # Sun (heliocentric)
            "START_TIME": f"JD{epoch}",
            "STOP_TIME": f"JD{float(epoch) + 1}",
            "STEP_SIZE": "1",
            "REF_PLANE": "ECLIPTIC",
            "REF_SYSTEM": "J2000",
            "OUT_UNITS": "AU-D",
        }

        data = self._fetch_json(HORIZONS_API_URL, params)
        result_text = data.get("result", "")

        return self._parse_elements(result_text, epoch)

    def _parse_elements(self, text: str, epoch: str) -> OrbitalElements:
        """Read the ``KEY= value`` elements between ``$$SOE`` and ``$$EOE``.

        ``epoch_jd`` is set from the requested ``epoch``, not from the reply.
        A later record in the block overwrites an earlier one.
        """
        elems = OrbitalElements()
        elems.epoch_jd = float(epoch)

        # Find the data block between $$SOE and $$EOE
        soe_idx = text.find("$$SOE")
        eoe_idx = text.find("$$EOE")
        if soe_idx < 0 or eoe_idx < 0:
            logger.warning("Could not find element data in HORIZONS response")
            return elems

        data_block = text[soe_idx + 5 : eoe_idx].strip()

        # Horizons element labels, in au, deg and days (OUT_UNITS AU-D)
        patterns = {
            "EC": "eccentricity",
            "QR": None,  # perihelion distance [au], not stored
            "IN": "inclination_deg",
            "OM": "lon_ascending_node_deg",
            "W": "arg_perihelion_deg",
            "MA": "mean_anomaly_deg",
            "A": "semi_major_axis_au",
            "N": "mean_motion_deg_per_day",
            "PR": "orbital_period_days",
        }

        for line in data_block.split("\n"):
            for key, attr in patterns.items():
                # Match patterns like "EC= 7.607126566E-02" or "A = 2.767..."
                pattern = rf"\b{re.escape(key)}\s*=\s*([Ee0-9.+-]+)"
                m = re.search(pattern, line)
                if m and attr is not None:
                    try:
                        setattr(elems, attr, float(m.group(1)))
                    except ValueError:
                        pass

        return elems

    # ------------------------------------------------------------------
    # Physical parameters (SBDB)
    # ------------------------------------------------------------------

    def get_physical_params(self, body_id: str) -> PhysicalParams:
        """Physical parameters of a small body from SBDB.

        Requests ``sstr=<body_id>`` with ``phys-par=true`` and reads the
        diameter, geometric albedo, rotation period, GM, density, H, G,
        Tholen spectral type and spin pole. The pole is kept in equatorial
        coordinates as published.

        Parameters
        ----------
        body_id : str
            Body name, number or designation.

        Returns
        -------
        PhysicalParams
            The parameters. If the SBDB request fails (for example for a
            major body), only ``name`` is set, to ``body_id``.
        """
        params = {
            "sstr": body_id,
            "phys-par": "true",
        }

        try:
            data = self._fetch_json(SBDB_API_URL, params)
        except RuntimeError:
            logger.info("SBDB lookup failed for '%s' (may be a major body)", body_id)
            return PhysicalParams(name=body_id)

        phys = PhysicalParams()

        obj = data.get("object", {})
        phys.name = obj.get("fullname", obj.get("shortname", body_id))

        pp = data.get("phys_par", [])
        for entry in pp:
            name = entry.get("name", "")
            value_str = entry.get("value", "")

            # `pole` ("RA/Dec") and `spec_T` are text, so they are read before
            # the numeric parameters
            if name == "pole":
                ra, dec = _parse_sbdb_pole(value_str)
                if ra is not None:
                    # Equatorial as published, no conversion
                    phys.pole_ra_deg, phys.pole_dec_deg = ra, dec
                continue
            if name == "spec_T":
                phys.spectral_type = value_str
                continue

            try:
                value = float(value_str) if value_str else 0.0
            except ValueError:
                continue

            if name == "diameter":
                phys.diameter_km = value
            elif name == "albedo":
                # Geometric albedo p_V, stored as published. The writer of a
                # configuration converts it to a Bond albedo.
                phys.albedo = value
            elif name == "rot_per":
                phys.rotation_period_hours = value
            elif name == "GM":
                phys.gm_km3_s2 = value
            elif name == "density":
                phys.density_g_cm3 = value
            elif name == "H":
                phys.absolute_magnitude_h = value
            elif name == "G":
                # A fitted G of 0.0 is a value. Only None means not published.
                phys.slope_parameter_g = value

        return phys

    # ------------------------------------------------------------------
    # SPK download
    # ------------------------------------------------------------------

    def download_spk(
        self,
        body_id: str,
        start_time: str,
        stop_time: str,
        output_path: str,
        body_type: str = "asteroid",
    ) -> str:
        """Download a binary SPK kernel for a small body from Horizons.

        Horizons generates SPK files for asteroids and comets only, and not
        for an object whose ephemeris it serves pre-computed from its
        major-body index, such as (101955) Bennu. The identifier is turned
        into a COMMAND string by :func:`small_body_spk_command`. The kernel
        arrives base64-encoded in the ``spk`` field of the JSON reply and is
        written only if it starts with the SPK file identification word
        ``DAF/SPK``.

        Parameters
        ----------
        body_id : str
            SPK ID, IAU number, designation or name.
        start_time, stop_time : str
            Start and end of the kernel's coverage, as ``YYYY-MM-DD`` or
            ``YYYY-MM-DDTHH:MM:SS``. A ``T`` is replaced by a space.
        output_path : str
            File to write.
        body_type : str, optional
            ``"asteroid"`` or ``"comet"`` select the small-body COMMAND forms.
            Any other value sends ``body_id`` unchanged. Default
            ``"asteroid"``.

        Returns
        -------
        str
            ``output_path``.

        Raises
        ------
        ValueError
            If ``body_id`` is empty.
        HorizonsRefusalError
            If Horizons declines to build the kernel.
        HorizonsNotFoundError
            If no small body matches the identifier.
        HorizonsParseError
            If the reply has no kernel and no recognized error, or the
            payload is not base64, or it is not an SPK file.
        HorizonsHTTPError, HorizonsNetworkError
            If the request fails.
        """
        command = small_body_spk_command(body_id, body_type)

        # Horizons SPK requests do not accept the ISO "T" separator between
        # date and time, so it becomes a space
        clean_start = start_time.replace("T", " ")
        clean_stop = stop_time.replace("T", " ")

        params = {
            "format": "json",
            "COMMAND": f"'{command}'",
            "OBJ_DATA": "NO",
            "MAKE_EPHEM": "YES",
            "EPHEM_TYPE": "SPK",
            "CENTER": "'500@0'",  # Solar System Barycenter
            "START_TIME": f"'{clean_start}'",
            "STOP_TIME": f"'{clean_stop}'",
        }

        logger.info("HORIZONS SPK request: COMMAND='%s' (from %r), %s to %s",
                    command, body_id, clean_start, clean_stop)
        data = self._fetch_json(HORIZONS_API_URL, params)

        spk_b64 = data.get("spk")
        if not spk_b64:
            raise _spk_failure(body_id, command, data)

        try:
            spk_bytes = base64.b64decode(spk_b64)
        except Exception as exc:                             # noqa: BLE001
            raise HorizonsParseError(
                f"HORIZONS returned an 'spk' payload for {command!r} that is "
                f"not valid base64 ({exc}). Nothing was written.") from exc

        # An SPK file starts with the identification word "DAF/SPK " (NAIF DAF
        # Required Reading). Anything else is rejected here rather than in
        # SPICE at run time.
        if not spk_bytes.startswith(b"DAF/SPK "):
            raise HorizonsParseError(
                f"HORIZONS returned {len(spk_bytes)} bytes for {command!r} that "
                f"do not begin with the SPK file signature 'DAF/SPK ' (got "
                f"{spk_bytes[:16]!r}). Nothing was written.")

        with open(output_path, "wb") as f:
            f.write(spk_bytes)

        logger.info("Wrote SPK file (%d bytes, HORIZONS spk_file_id %s): %s",
                    len(spk_bytes), data.get("spk_file_id", "?"), output_path)
        return output_path

    def get_spk_id(self, body_id: str) -> Optional[str]:
        """SPK ID of a body from its Horizons object-data header.

        The first ``SPK-ID: <n>`` or ``SPK-ID = <n>`` in the reply is returned,
        else the first integer in braces. Small-body SPK IDs are 20000000 + N
        for asteroid N (2000000 + N in the older convention).

        Parameters
        ----------
        body_id : str
            Horizons COMMAND value.

        Returns
        -------
        str or None
            The ID, or None if the reply contains neither form.

        Raises
        ------
        HorizonsError
            If the request fails (see :meth:`_fetch_json`).
        """
        params = {
            "format": "json",
            "COMMAND": f"'{body_id}'",
            "OBJ_DATA": "YES",
            "MAKE_EPHEM": "NO",
        }

        data = self._fetch_json(HORIZONS_API_URL, params)
        result_text = data.get("result", "")

        # Look for SPK ID in the response
        m = re.search(r"SPK-ID\s*[:=]\s*(\d+)", result_text, re.IGNORECASE)
        if m:
            return m.group(1)

        # Try NAIF ID pattern
        m = re.search(r"\{(\d+)\}", result_text)
        if m:
            return m.group(1)

        return None

    # ------------------------------------------------------------------
    # Combined lookup
    # ------------------------------------------------------------------

    def get_body(
        self, query: str, epoch: str = "2451545.0"
    ) -> HorizonsBody:
        """Search, orbital elements and physical parameters of one body.

        The first search result gives the identifier for the element request
        (with a semicolon appended for an asteroid or comet), and the query
        without trailing semicolons and spaces goes to SBDB. A failed element
        or SBDB request (a HorizonsError) is logged and leaves defaults in
        place.

        Parameters
        ----------
        query : str
            Body name, number or designation. A trailing semicolon restricts
            the Horizons search to small bodies.
        epoch : str, optional
            Julian date (TDB) of the elements, default ``"2451545.0"``.

        Returns
        -------
        HorizonsBody
            The combined record. ``name`` is the SBDB full name when SBDB
            returns one that differs from the query.

        Raises
        ------
        HorizonsError
            If the search request fails.
        ValueError
            If ``epoch`` is not a number.
        """
        body = HorizonsBody()

        # Clean query: strip trailing semicolons for display/SBDB,
        # but keep for HORIZONS command (semicolon = small body hint)
        clean_query = query.rstrip("; ")
        horizons_cmd = query  # Keep as-is for HORIZONS

        body.name = clean_query

        # Search first to get NAIF ID (use HORIZONS command form)
        results = self.search_body(horizons_cmd)
        if results:
            body.naif_id = results[0].naif_id
            body.name = results[0].name
            body.body_type = results[0].body_type

        # Small-body record numbers overlap major-body NAIF IDs (record 4 is
        # Vesta, NAIF 4 the Mars barycenter). The semicolon selects the
        # small-body record.
        cmd = body.naif_id if body.naif_id else horizons_cmd
        if cmd and body.body_type in ("asteroid", "comet"):
            cmd = cmd.rstrip(";") + ";"
        try:
            body.elements = self.get_orbital_elements(cmd, epoch)
        except RuntimeError as e:
            logger.warning("Failed to get orbital elements: %s", e)

        # Get physical parameters from SBDB (use clean name, no semicolons)
        sbdb_query = clean_query
        try:
            body.physical = self.get_physical_params(sbdb_query)
            # Prefer the SBDB full name when SBDB returned one
            if body.physical.name and body.physical.name != sbdb_query:
                body.name = body.physical.name
        except RuntimeError as e:
            logger.warning("Failed to get physical params: %s", e)

        return body
