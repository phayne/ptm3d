"""Client for the DAMIT database of asteroid shape models.

DAMIT (Durech et al., 2010) has no query API, so this client reads its
browse pages to find a model, then fetches the model's ``shape.txt`` from the
link on its page and ``spin.txt`` from the generated-files URL. The shape is
a closed triangle mesh in the model's own frame, and the spin state gives the
pole, the sidereal period and the rotational phase that orient it.

References
----------
Durech, J., Sidorin, V., and Kaasalainen, M. (2010). DAMIT: a database of
asteroid models. Astronomy and Astrophysics, 513, A46.
"""
from __future__ import annotations

"""
DAMIT (Database of Asteroid Models from Inversion Techniques) client.

Downloads asteroid shape models and spin parameters from the DAMIT database.
DAMIT does not have a formal REST API; this client works by constructing
download URLs from the web interface.

Main site: https://damit.cuni.cz/
Documentation: https://damit.cuni.cz/pages/documentation
"""

import json
import logging
import math
import os
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# DAMIT main site and mirror
DAMIT_BASE_URL = "https://damit.cuni.cz"
DAMIT_MIRROR_URL = "https://astro.troja.mff.cuni.cz/projects/damit"


@dataclass
class DAMITSpinParams:
    """Spin state of a DAMIT model, from the first two lines of spin.txt.

    See :mod:`damit.rotation` for the convention.

    Attributes
    ----------
    lambda_ecl_deg, beta_ecl_deg : float
        Ecliptic longitude and latitude of the pole [deg].
    period_hours : float
        Sidereal rotation period [h].
    epoch_jd : float
        Epoch t0, Julian date. Stays at the default 2451545.0 (J2000) when
        the model gives no phase.
    phi0_deg : float or None
        Rotation angle at t0 [deg], None when the model gives no phase.
    """
    lambda_ecl_deg: float = 0.0
    beta_ecl_deg: float = 0.0
    period_hours: float = 0.0
    epoch_jd: float = 2451545.0
    phi0_deg: Optional[float] = None

    @property
    def has_phase(self) -> bool:
        """True when the model gives t0 and phi0."""
        return self.phi0_deg is not None

    @property
    def pole_ra_deg(self) -> float:
        """Right ascension of the pole, equatorial J2000 [deg]."""
        from .rotation import generic_body_spin
        return generic_body_spin(self.lambda_ecl_deg, self.beta_ecl_deg, 0.0)["pole_ra_deg"]

    @property
    def pole_dec_deg(self) -> float:
        """Declination of the pole, equatorial J2000 [deg]."""
        from .rotation import generic_body_spin
        return generic_body_spin(self.lambda_ecl_deg, self.beta_ecl_deg, 0.0)["pole_dec_deg"]

    def generic_body_spin(self) -> dict:
        """``generic_body.spin`` keys for this model.

        See :func:`damit.rotation.generic_body_spin`. ``prime_meridian_deg``
        and ``epoch`` are included only when the model has a phase.

        Returns
        -------
        dict
            The spin keys.
        """
        from .rotation import generic_body_spin
        if not self.has_phase:
            return generic_body_spin(self.lambda_ecl_deg, self.beta_ecl_deg,
                                     self.period_hours)
        return generic_body_spin(self.lambda_ecl_deg, self.beta_ecl_deg,
                                 self.period_hours, self.epoch_jd, self.phi0_deg)


@dataclass
class DAMITShapeModel:
    """Shape model and spin state of one DAMIT asteroid.

    Attributes
    ----------
    damit_id : int
        DAMIT asteroid ID.
    asteroid_number : int
        IAU asteroid number, set by :meth:`DAMITClient.get_model_by_number`.
    asteroid_name : str
        Asteroid name, set by :meth:`DAMITClient.get_model_by_number`.
    vertices : list of list of float
        Vertex coordinates [x, y, z] in the model frame, as in shape.txt.
    faces : list of list of int
        Triangles as 0-based vertex indices, in the order of shape.txt.
    spin : DAMITSpinParams
        Spin state.
    is_scaled : bool
        Intended to mark coordinates in km. Not set by this client.
    quality_flag : int
        Not set by this client.
    """
    damit_id: int = 0
    asteroid_number: int = 0
    asteroid_name: str = ""
    vertices: list[list[float]] = field(default_factory=list)  # [[x,y,z], ...]
    faces: list[list[int]] = field(default_factory=list)       # [[v1,v2,v3], ...] 0-indexed
    spin: DAMITSpinParams = field(default_factory=DAMITSpinParams)
    is_scaled: bool = False
    quality_flag: int = 0

    @property
    def num_vertices(self) -> int:
        """Number of vertices."""
        return len(self.vertices)

    @property
    def num_faces(self) -> int:
        """Number of triangles."""
        return len(self.faces)


class DAMITClient:
    """Client for downloading DAMIT asteroid shape models.

    Parameters
    ----------
    timeout : int, optional
        Time limit of each HTTP request [s], default 30.
    verify_ssl : bool, optional
        Verify the server's TLS certificate, default True. False disables
        both the certificate and the host-name checks.
    """

    def __init__(self, timeout: int = 30, verify_ssl: bool = True):
        self.timeout = timeout
        self._ssl_context: Optional[ssl.SSLContext] = None
        if not verify_ssl:
            self._ssl_context = ssl.create_default_context()
            self._ssl_context.check_hostname = False
            self._ssl_context.verify_mode = ssl.CERT_NONE

    def _fetch(self, url: str) -> str:
        """GET a URL and return the body as UTF-8 text.

        Raises RuntimeError on any URLError (including HTTPError), with the
        original exception as ``__cause__``.
        """
        logger.debug("Fetching: %s", url)
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "PTM3D-DAMITClient/1.0")

        try:
            if self._ssl_context:
                with urllib.request.urlopen(
                    req, timeout=self.timeout, context=self._ssl_context
                ) as resp:
                    return resp.read().decode("utf-8", errors="replace")
            else:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.read().decode("utf-8", errors="replace")
        except urllib.error.URLError as e:
            raise RuntimeError(f"Failed to fetch {url}: {e}") from e

    def _parse_browse_page(self, html: str) -> list[dict]:
        """Asteroid entries of a browse page as dicts.

        Each link ``/asteroids/view/<id>`` followed by ``(<number>) <name>``
        gives one entry with keys ``damit_id``, ``number`` and ``name``. A
        repeated ID is kept once.
        """
        pattern = re.compile(
            r'/asteroids/view/(\d+).*?'
            r'\((\d+)\)\s*(\w[^<]*)',
            re.DOTALL,
        )
        results = []
        seen = set()
        for m in pattern.finditer(html):
            damit_id = int(m.group(1))
            if damit_id in seen:
                continue
            seen.add(damit_id)
            results.append({
                "damit_id": damit_id,
                "number": int(m.group(2)),
                "name": m.group(3).strip(),
            })
        return results

    def _browse_page(self, page: int) -> list[dict]:
        """Entries of one browse page, from the main site or the mirror.

        Returns an empty list on HTTP 404 (past the last page). Raises
        RuntimeError when neither site returns the page, so that a server
        failure is not read as an absent model.
        """
        errors = []
        for url in (f"{DAMIT_BASE_URL}/projects/damit/asteroids/browse/page:{page}",
                    f"{DAMIT_MIRROR_URL}/asteroids/browse/page:{page}"):
            try:
                return self._parse_browse_page(self._fetch(url))
            except RuntimeError as exc:
                if getattr(exc.__cause__, "code", None) == 404:
                    return []
                errors.append(str(exc))
        raise RuntimeError(
            f"DAMIT did not answer for browse page {page}, so the search could "
            f"not be completed: {'; '.join(errors)}")

    def search_asteroid(self, query: str) -> list[dict]:
        """Search DAMIT for an asteroid by number or name.

        The browse pages list asteroids in order of number, about 15 per page.
        Page 1 is searched by number and by name. A number not found there is
        located by bisection over the pages (:meth:`_search_by_page`). A name
        alone is matched against page 1 only.

        Parameters
        ----------
        query : str
            Asteroid number or name, e.g. ``"4"``, ``"4 Vesta"`` or
            ``"Vesta"``. Trailing semicolons are ignored.

        Returns
        -------
        list of dict
            Matches with keys ``damit_id``, ``number`` and ``name``. An empty
            list means DAMIT answered and has no matching model.

        Raises
        ------
        RuntimeError
            If a browse page could not be fetched (network or server error).
        """
        # Trailing semicolons come from Horizons small-body commands
        clean = query.strip().rstrip(";").strip()

        # Extract asteroid number from the query.  Handles formats:
        #   "4"  /  "4;"  /  "4 Vesta"  /  "4 Vesta (A807 FA)"
        query_number = None
        try:
            query_number = int(clean)
        except ValueError:
            m_num = re.match(r'^(\d+)\s', clean)
            if m_num:
                query_number = int(m_num.group(1))

        # Extract name words for fallback matching
        q_lower = clean.lower()
        name_words = re.findall(r'[a-zA-Z]{3,}', q_lower)

        # --- Page 1: always fetch first (covers low-numbered asteroids) ---
        page1 = self._browse_page(1)

        # Check page 1 for matches
        filtered = self._filter_entries(page1, query_number, q_lower, name_words)
        if filtered:
            return filtered

        # Higher numbers: not every asteroid has a model, so the page of a
        # number is not known in advance and is found by bisection
        if query_number is not None and query_number > 15:
            result = self._search_by_page(query_number, name_words, q_lower)
            if result:
                return result

        logger.info(
            "No DAMIT model matches query '%s'", query,
        )
        return []

    def _filter_entries(
        self,
        entries: list[dict],
        query_number: "int | None",
        q_lower: str,
        name_words: list[str],
    ) -> list[dict]:
        """Entries matching the query number, else the query name.

        With a number, entries with that number are returned if any exist.
        Otherwise an entry matches when its name contains the query or is
        contained in it, or contains any word of three or more letters from
        the query.
        """
        if query_number is not None:
            exact = [r for r in entries if r["number"] == query_number]
            if exact:
                return exact

        # Word-level name match
        matched = []
        for r in entries:
            name_lower = r["name"].lower()
            if q_lower in name_lower or name_lower in q_lower:
                matched.append(r)
            elif any(w in name_lower for w in name_words):
                matched.append(r)
        return matched

    def _search_by_page(
        self,
        target_number: int,
        name_words: list[str],
        q_lower: str,
    ) -> list[dict]:
        """Find an asteroid number by bisection over the browse pages.

        Returns the entries with ``target_number``, or an empty list when the
        number falls between two listed numbers on a page (no model) or is
        not found. ``name_words`` and ``q_lower`` are not used.
        """
        per_page = 15
        # Every earlier page holds 15 smaller numbers, so the page of a number is
        # at most 1 + (target_number - 1) / 15. target_number // 12 is at or above
        # that page except for a few numbers below 50, which the doubling covers
        lo, hi = 1, max(2, target_number // (per_page - 3))

        # Raise the upper bound, doubling up to three times, until its page
        # reaches the target number
        for _ in range(3):
            entries = self._browse_page(hi)
            if not entries:
                # Past the last page
                hi = hi - 1
                break
            max_num = max(r["number"] for r in entries)
            if max_num >= target_number:
                break
            # Not far enough: double
            lo = hi
            hi = hi * 2

        # Binary search
        best_entries: list[dict] = []
        for _ in range(12):  # 2^12 = 4096 pages
            if lo > hi:
                break
            mid = (lo + hi) // 2
            entries = self._browse_page(mid)
            if not entries:
                hi = mid - 1
                continue

            numbers = [r["number"] for r in entries]
            min_num, max_num = min(numbers), max(numbers)

            # Check if target is on this page
            exact = [r for r in entries if r["number"] == target_number]
            if exact:
                return exact

            if target_number < min_num:
                hi = mid - 1
            elif target_number > max_num:
                lo = mid + 1
            else:
                # Within this page's range but not listed: no model
                logger.info(
                    "Asteroid %d not in DAMIT (page %d has %d..%d)",
                    target_number, mid, min_num, max_num,
                )
                return []

        return best_entries

    def _get_model_links(self, damit_id: int) -> dict:
        """Download links of the first model listed for an asteroid.

        Reads the related-models fragment, or the asteroid page if that
        fails. ``model_id`` is the first ``asteroid_models/view/<id>`` link,
        ``shape_txt_url`` the stored ``shape.txt`` link, and ``spin_txt_url``
        and ``shape_obj_url`` are the generated-files URLs of that model.

        Returns
        -------
        dict
            Any of the keys ``model_id``, ``shape_txt_url``,
            ``spin_txt_url`` and ``shape_obj_url``. Empty if neither page
            could be fetched.
        """
        links: dict = {}

        # The related-models fragment first, as it is smaller than the page
        ajax_url = (
            f"{DAMIT_BASE_URL}/projects/damit/asteroid_models/related"
            f"?showAsteroidColumn=0&showStoredFileColumn=1"
            f"&asteroidId={damit_id}"
        )
        html = None
        for url in [
            ajax_url,
            f"{DAMIT_BASE_URL}/projects/damit/asteroids/view/{damit_id}",
        ]:
            try:
                html = self._fetch(url)
                break
            except RuntimeError:
                continue

        if not html:
            return links

        # Extract model_id from "asteroid_models/view/{model_id}"
        model_match = re.search(r'/asteroid_models/view/(\d+)', html)
        if model_match:
            links["model_id"] = int(model_match.group(1))

        # Extract shape.txt stored-file link
        shape_match = re.search(
            r'href="(/projects/damit/stored_files/open/\d+/shape\.txt)"',
            html,
        )
        if shape_match:
            links["shape_txt_url"] = DAMIT_BASE_URL + shape_match.group(1)

        # Generated files use a predictable URL based on model_id
        if "model_id" in links:
            mid = links["model_id"]
            base = f"{DAMIT_BASE_URL}/projects/damit/generated_files/open/AsteroidModel/{mid}"
            links["spin_txt_url"] = f"{base}/spin.txt"
            links["shape_obj_url"] = f"{base}/shape.obj"

        return links

    def get_model(self, damit_id: int) -> DAMITShapeModel:
        """Download the shape and spin state of a DAMIT asteroid's first model.

        A shape or spin file that cannot be fetched is logged as a warning
        and leaves the corresponding fields at their defaults.

        Parameters
        ----------
        damit_id : int
            DAMIT asteroid ID, from :meth:`search_asteroid`.

        Returns
        -------
        DAMITShapeModel
            Vertices, faces and spin state.
        """
        model = DAMITShapeModel(damit_id=damit_id)

        # Download URLs from the asteroid's pages
        links = self._get_model_links(damit_id)

        # --- Download shape ---
        shape_text = None

        # shape.txt from the stored-file link
        if "shape_txt_url" in links:
            try:
                shape_text = self._fetch(links["shape_txt_url"])
            except RuntimeError:
                pass

        # The generated shape.obj link (shape_obj_url) is not used

        if shape_text:
            self._parse_shape(shape_text, model)
        else:
            logger.warning("Could not download shape for DAMIT ID %d", damit_id)

        # --- Download spin parameters ---
        spin_loaded = False

        # spin.txt from the generated-files URL
        if "spin_txt_url" in links:
            try:
                spin_text = self._fetch(links["spin_txt_url"])
                self._parse_spin(spin_text, model)
                spin_loaded = True
            except RuntimeError:
                pass

        if not spin_loaded:
            logger.warning("Could not download spin for DAMIT ID %d", damit_id)

        return model

    def get_model_by_number(self, asteroid_number: int) -> Optional[DAMITShapeModel]:
        """Download the model of an asteroid given its IAU number.

        Parameters
        ----------
        asteroid_number : int
            IAU asteroid number, e.g. 4 for Vesta.

        Returns
        -------
        DAMITShapeModel or None
            The model of the entry with this number. If no entry has it, the
            model of the first search result. None if the search returns
            nothing.

        Raises
        ------
        RuntimeError
            If a browse page could not be fetched.
        """
        results = self.search_asteroid(str(asteroid_number))

        # Find the match with the right number
        for r in results:
            if r.get("number") == asteroid_number:
                model = self.get_model(r["damit_id"])
                model.asteroid_number = asteroid_number
                model.asteroid_name = r.get("name", "")
                return model

        # If no exact match, try the first result
        if results:
            model = self.get_model(results[0]["damit_id"])
            model.asteroid_number = results[0].get("number", 0)
            model.asteroid_name = results[0].get("name", "")
            return model

        return None

    def _parse_shape(self, text: str, model: DAMITShapeModel) -> None:
        """Read DAMIT shape.txt into ``model.vertices`` and ``model.faces``.

        The first line holds the numbers of vertices and triangles, nv and nf.
        The next nv lines hold x y z, and the next nf lines three 1-based
        vertex indices, stored 0-based in the order given. Blank lines are
        skipped, and lines with fewer than three values are dropped.
        """
        lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
        if not lines:
            return

        # Header: nv nf
        parts = lines[0].split()
        if len(parts) < 2:
            logger.warning("Invalid shape header: %s", lines[0])
            return

        nv = int(parts[0])
        nf = int(parts[1])

        # Read vertices
        vertices = []
        for i in range(1, min(nv + 1, len(lines))):
            coords = lines[i].split()
            if len(coords) >= 3:
                vertices.append([float(coords[0]), float(coords[1]), float(coords[2])])

        # Triangles, 1-based in the file, 0-based here
        faces = []
        for i in range(nv + 1, min(nv + nf + 1, len(lines))):
            indices = lines[i].split()
            if len(indices) >= 3:
                faces.append([int(indices[0]) - 1, int(indices[1]) - 1, int(indices[2]) - 1])

        model.vertices = vertices
        model.faces = faces

        logger.info(
            "Parsed shape: %d vertices, %d faces (expected %d, %d)",
            len(vertices), len(faces), nv, nf
        )

    def _parse_spin(self, text: str, model: DAMITShapeModel) -> None:
        """Read DAMIT spin.txt into ``model.spin``.

        The first line is lambda and beta [deg] and the sidereal period P [h],
        the second the epoch t0 (Julian date) and the rotation angle phi0
        [deg] at t0. A third line, if present, holds light-scattering
        parameters and is not read. Lines starting with ``#`` are skipped.
        The pole line is the first with lambda in [0, 360], beta in
        [-90, 90] and P > 0. The phase is kept only if t0 is between 2.0e6
        and 3.0e6 and phi0 is finite. Values after phi0 are ignored with a
        warning, and a missing phase is logged as a warning.
        """
        lines = [l.strip() for l in text.strip().split("\n")
                 if l.strip() and not l.strip().startswith("#")]

        pole_line = None
        for i, line in enumerate(lines):
            parts = line.split()
            if len(parts) >= 3:
                try:
                    lam = float(parts[0])
                    bet = float(parts[1])
                    period = float(parts[2])

                    # A valid pole and period
                    if 0 <= lam <= 360 and -90 <= bet <= 90 and period > 0:
                        model.spin.lambda_ecl_deg = lam
                        model.spin.beta_ecl_deg = bet
                        model.spin.period_hours = period
                        pole_line = i
                        break
                except ValueError:
                    continue

        if pole_line is None:
            return
        phase = None
        if pole_line + 1 < len(lines):
            parts = lines[pole_line + 1].split()
            if len(parts) >= 2:
                try:
                    jd0, phi0 = float(parts[0]), float(parts[1])
                    # A Julian date of an observing epoch, and a finite angle.
                    if 2.0e6 < jd0 < 3.0e6 and math.isfinite(phi0):
                        phase = (jd0, phi0)
                except ValueError:
                    pass
            if phase is not None and len(parts) > 2:
                logger.warning(
                    "Line 2 of the spin.txt of DAMIT model %s has values after "
                    "t0 and phi0 (%s). They are not used: the rotation is "
                    "taken as uniform, with no change of rate.",
                    model.damit_id or "", " ".join(parts[2:]))
        if phase is None:
            logger.warning(
                "DAMIT model %s gives no epoch and initial rotation angle "
                "(line 2 of spin.txt), so its rotational phase is unknown. "
                "The prime meridian is left at 0 deg at J2000, which does not "
                "orient this shape correctly at any particular date.",
                model.damit_id or "")
            return
        model.spin.epoch_jd, model.spin.phi0_deg = phase
