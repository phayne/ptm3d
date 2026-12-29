"""What the New-model page shows and does: a standard model set up, reviewed and launched.

The page builds a config from a few choices with :func:`ptm.presets.build`,
shows everything about it before anything runs, and launches it as a
detached job with :func:`ptm.jobs.submit`. This module only calls ``ptm``
and turns the answers into JSON: no config key, default, preset value or
reason is written here or in the page. The model types, bodies, windows,
choices and their defaults come from :mod:`ptm.presets`, the keys with
their types, defaults and docs from :func:`ptm.config.schema`, the issues
from :func:`ptm.config.validate` (through the preset), the command,
environment, engine and inputs from :func:`ptm.jobs.plan`, and the size
from :func:`ptm.estimate`.

A job set up here lives in a folder of its own under the server's root,
``<name>/config.yaml`` (the config, exactly as reviewed) and ``<name>/run``
(the job's output folder), like a campaign cell. The monitor lists it, and
the Runs page opens its run when it is DONE.

The engine binary and its working folder are fixed when the server starts
(given, or found by :func:`ptm.run.resolve_engine` for a config under the
root), so the review and the launch use the same ones. The review is planned
against a copy of the config in a temporary folder, since nothing is written
under the root before the user asks to run; the config path in the plan is
then the one the config will have. An input file named relative to the
config's folder cannot be checked from that copy: the review says so, and
the launch checks it (a global body names none).

The review and the job record carry absolute paths (the command, the
working folder, the environment): they are what the user is about to run,
as is the command the monitor shows on request. Other text sent to the page
carries none.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import ptm
from ptm import config as ptm_config
from ptm import jobs, presets
from ptm import run as engine_run

from .library import _run_id

__all__ = ["CONFIG_NAME", "JOB_CHOICES", "NewModel", "RUN_FOLDER", "SetupError", "WALL_TEXT",
           "choice_keys", "choice_units"]

#: File name of the config in a job's folder.
CONFIG_NAME = "config.yaml"

#: Output folder of the job inside its folder.
RUN_FOLDER = "run"

#: Preset choices the job sets itself: the output folder is the job's, given to the
#: engine by ptm.jobs.submit with --output, so the page asks for the job's name instead.
JOB_CHOICES = ("output_directory",)

#: What the page says about the wall time before a run: it is timed from the run, never predicted.
WALL_TEXT = "not predicted; the monitor shows time left in each phase once the run starts"

#: Seconds a submit waits for the job's supervisor to start the engine.
START_TIMEOUT_S = 30.0

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}")
_SHA256 = re.compile("[0-9a-f]{%d}" % (2 * hashlib.sha256().digest_size))
_REQUEST_KEYS = ("model_type", "body", "where", "window", "choices", "edits", "name", "sha256")


class SetupError(Exception):
    """A setup request refused, with the HTTP status that says why."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _plain(value: Any) -> Any:
    """A value as JSON types; a non-finite float becomes its text."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def choice_keys(choices) -> Dict[str, Optional[str]]:
    """The engine key each choice sets, found by name in :func:`ptm.config.schema`.

    A choice sets the one schema key whose last name part is the choice's
    name (``duration_days`` sets the key ending in ``.duration_days``). A
    choice with no such key, or with more than one, gets None. Keys the
    engine reads only under a condition the schema states (``read_when``,
    the ``generic_body`` keys, read only for a generic body) are not
    candidates: a preset sets up a built-in body.

    Parameters
    ----------
    choices : iterable of str
        Choice names of a model type.

    Returns
    -------
    dict
        Choice name to dotted key, or None.
    """
    specs = ptm_config.schema()
    out = {}
    for name in choices:
        keys = [k for k, spec in specs.items()
                if k.rsplit(".", 1)[-1] == name and not spec.read_when]
        out[name] = keys[0] if len(keys) == 1 else None
    return out


def choice_units(choices) -> Dict[str, str]:
    """The schema's unit of the key each choice sets (:func:`choice_keys`), or "".

    A choice that sets no key gets "": the page then shows only a unit the
    name itself carries (``spinup_accuracy_K``).
    """
    specs = ptm_config.schema()
    return {name: specs[key].units if key else ""
            for name, key in choice_keys(choices).items()}


class NewModel:
    """Setups and launches for one server root.

    Parameters
    ----------
    root : str or pathlib.Path
        Folder the jobs are made in, the server's root.
    exe : str or pathlib.Path, optional
        Engine binary. None: the one :func:`ptm.run.resolve_engine` finds for
        a config under the root, found once, here.
    cwd : str or pathlib.Path, optional
        Working folder of the engine. None: as for ``exe``.
    env : mapping, optional
        Variables added to the engine's environment (:func:`ptm.jobs.submit`).
    allow_run : bool, optional
        Launch jobs on request. Default False: the page reviews setups only.
    """

    def __init__(self, root, exe=None, cwd=None, env: Optional[Mapping[str, str]] = None,
                 allow_run: bool = False):
        self.root = Path(root).expanduser().resolve()
        # Found once, so that every review and launch names the same engine and folder; a
        # binary that is not found is the plan's refusal, shown on every review
        try:
            self.exe, self.cwd = engine_run.resolve_engine(exe=exe, cwd=cwd,
                                                           config=self.root / CONFIG_NAME)
        except FileNotFoundError:
            self.exe = None if exe is None else Path(exe).expanduser().resolve()
            self.cwd = None if cwd is None else Path(cwd).expanduser().resolve()
        self.env = dict(env or {})
        self.allow_run = bool(allow_run)
        self._lock = threading.Lock()

    # --- what the page offers ----------------------------------------------------------

    def schema(self) -> Dict[str, Any]:
        """Every engine key with its type, default, doc, units and read condition.

        Returns
        -------
        dict
            ``keys``: one entry per key of :func:`ptm.config.schema`, in
            engine order, with ``has_default`` False and ``default`` None where
            the engine has no default. ``not_offered``: the view-factor method
            keys, which setup never writes.
        """
        keys = []
        for spec in ptm_config.schema().values():
            keys.append({"key": spec.key, "section": spec.section, "type": spec.type,
                         "has_default": spec.has_default,
                         "default": _plain(spec.default) if spec.has_default else None,
                         "doc": spec.doc, "units": spec.units, "read_when": spec.read_when})
        return {"keys": keys, "not_offered": list(ptm_config.VF_METHOD_KEYS)}

    def presets(self) -> Dict[str, Any]:
        """Model types, their bodies, windows offered or refused with the reason, and defaults.

        Returns
        -------
        dict
            ``model_types``: each with ``id``, ``title``, ``summary``,
            ``choices`` (those the page asks for), ``window_choices`` (those
            a window sets, asked for only when the window leaves them open),
            ``choice_units`` (see :func:`choice_units`), ``where`` (how a setup
            is put at a place on the body, :meth:`ptm.presets.ModelType.place`;
            None for a whole body) and ``bodies`` (each with its ``defaults``
            and ``windows``).
            ``run``: whether this server launches jobs, and why not.
            ``wall``: what the page says about the wall time.
        """
        window_fields = {f.name for f in dataclasses.fields(presets.WindowOption)}
        types = []
        for mt in presets.model_types():
            bodies = []
            for body in mt.bodies:
                bodies.append({
                    "name": body,
                    "defaults": _plain(mt.defaults(body)),
                    "windows": [_plain(dataclasses.asdict(w)) for w in mt.windows(body)],
                })
            asked = [c for c in mt.choices if c not in JOB_CHOICES]
            types.append({"id": mt.id, "title": mt.title, "summary": mt.summary,
                          "choices": asked,
                          "window_choices": [c for c in asked if c in window_fields],
                          "choice_units": choice_units(asked),
                          "where": mt.place(),
                          "bodies": bodies})
        return {"model_types": types, "run": self.run_state(), "wall": WALL_TEXT}

    def run_state(self) -> Dict[str, Any]:
        """Whether this server launches jobs, with the reason when it does not."""
        if self.allow_run:
            return {"allowed": True, "note": "Run launches a detached job (ptm.jobs.submit)."}
        return {"allowed": False,
                "note": "This server reviews setups only: it was started without --allow-run. "
                        "Copy the script, or restart the monitor with --allow-run."}

    # --- review --------------------------------------------------------------------------

    def _parse(self, body: Any, submit: bool) -> Tuple[str, str, Optional[str], str,
                                                       Dict[str, Any], Dict[str, str],
                                                       Optional[str]]:
        if not isinstance(body, dict):
            raise SetupError(400, "a setup request is a JSON object")
        unknown = sorted(set(body) - set(_REQUEST_KEYS))
        if unknown:
            raise SetupError(400, f"unknown field(s) in the setup request: {', '.join(unknown)}")
        for field in ("model_type", "body", "window"):
            if not isinstance(body.get(field), str) or not body[field]:
                raise SetupError(400, f"the setup request needs {field} (text)")
        where = body.get("where")
        if where is not None and not isinstance(where, str):
            raise SetupError(400, "where must be text, as the model type describes it")
        choices = body.get("choices", {})
        if not isinstance(choices, dict):
            raise SetupError(400, "choices must be a JSON object")
        for key, value in choices.items():
            if key in JOB_CHOICES:
                raise SetupError(400, f"{key} is set by the job (its folder under the root), "
                                      f"not by the page")
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise SetupError(400, f"choice {key} must be a number or text, not "
                                      f"{type(value).__name__}")
        edits = body.get("edits", {})
        if not isinstance(edits, dict):
            raise SetupError(400, "edits must be a JSON object of key to text")
        for key, text in edits.items():
            if not isinstance(text, str):
                raise SetupError(400, f"the edit of {key} must be the text typed for it, not "
                                      f"{type(text).__name__}")
        name = body.get("name")
        if name is not None and (not isinstance(name, str) or not _NAME.fullmatch(name)):
            raise SetupError(400, "the job name is 1 to 100 letters, digits, '_', '-' or '.', "
                                  "starting with a letter or digit")
        if submit and name is None:
            raise SetupError(400, "a run needs the job name shown in the review")
        return (body["model_type"], body["body"], where, body["window"], dict(choices),
                dict(edits), name)

    def _free_name(self, setup: presets.Setup) -> str:
        """First job name not taken under the root, from the body and window."""
        stem = f"{setup.body}_{setup.window}".lower()
        name, k = stem, 1
        while (self.root / name).exists():
            k += 1
            name = f"{stem}_{k}"
        return name

    def _setup(self, model_type: str, body: str, where: Optional[str], window: str,
               choices: Dict[str, Any], edits: Dict[str, str]) -> presets.Setup:
        """The preset's setup, with the Advanced edits (text as typed) applied by ``ptm``."""
        try:
            setup = presets.build(model_type, body=body, where=where, window=window,
                                  choices=choices)
            return setup.with_edits(edits, text=True) if edits else setup
        except presets.PresetError as exc:
            raise SetupError(422, str(exc)) from None

    def _plan(self, text: str, config_path: Path, run_dir: Path) -> jobs.Plan:
        """:func:`ptm.jobs.plan` of the config text as if it were at ``config_path``."""
        with tempfile.TemporaryDirectory(prefix="ptm_setup_") as tmp:
            copy = Path(tmp) / config_path.parent.name / config_path.name
            copy.parent.mkdir()
            copy.write_bytes(text.encode("utf-8"))
            planned = jobs.plan(copy, run_dir, exe=self.exe, cwd=self.cwd, env=self.env)
            where = copy.resolve()
        record = planned.record
        if "argv" in record:
            record["argv"] = [str(config_path) if a == str(where) else a for a in record["argv"]]
        if "config" in record:
            record["config"]["path"] = str(config_path)
        for entry in record.get("inputs", []):
            path = Path(entry.get("path", ""))
            if path == where.parent or where.parent in path.parents:
                # Resolved against the copy's folder: say so rather than show the copy's answer
                entry["path"] = str(config_path.parent / path.relative_to(where.parent))
                entry["status"] = ("not checked: relative to the config's folder, which is "
                                   "made at Run")
                planned.warnings.append(f"{entry['key']} names a file relative to the config's "
                                        f"folder; the review cannot check it, the launch does")
        planned.config = config_path
        return planned

    @staticmethod
    def _missing_inputs(planned: jobs.Plan) -> list:
        """Input files of a plan that do not exist, each as a sentence; none for a view-factor
        file, which the first run writes."""
        return [f"input file missing: {e['key']} = {e['value']!r} resolves to {e['path']}, "
                f"which does not exist" for e in planned.record.get("inputs", [])
                if e.get("status") == "absent" and not e.get("role", "").startswith("view factors")]

    def review(self, body: Any) -> Dict[str, Any]:
        """Everything about a setup before it runs.

        Parameters
        ----------
        body : dict
            ``model_type``, ``body``, ``window``, ``choices`` (as
            :func:`ptm.presets.build` takes them), ``where`` (text, for a model
            type put at a place: ``ModelType.place``), optionally ``edits``
            (``{key: text}``, the Advanced editor's edits, each the YAML
            text typed for the key, applied by
            :meth:`ptm.presets.Setup.with_edits`) and ``name`` (the job's
            folder under the root; default the first free
            ``<body>_<window>``).

        Returns
        -------
        dict
            ``yaml`` (the config text, as it will be written) and its
            ``sha256``; ``changed`` (every key the preset wrote or an edit
            set, with value, source, reason and the schema's default, doc
            and units); ``issues``; ``keys`` (every engine key, see
            :meth:`key_states`); ``plan`` (:meth:`ptm.jobs.Plan.as_dict`); ``estimate``
            (:meth:`ptm.sizing.Estimate.as_dict`, wall time unknown);
            ``script`` (Python that writes the same config bytes and prints
            the same plan); ``run`` (whether Run is possible, and what blocks
            it: an error issue, a plan refusal, an input file that does not
            exist, a folder in use, or a server that does not launch).

        Raises
        ------
        SetupError
            For a malformed request (400), or choices or edits ``ptm``
            refuses (422).
        """
        model_type, body_name, where, window, choices, edits, name = self._parse(body,
                                                                                 submit=False)
        setup = self._setup(model_type, body_name, where, window, choices, edits)
        name = name or self._free_name(setup)
        folder = self.root / name
        config_path, run_dir = folder / CONFIG_NAME, folder / RUN_FOLDER
        text = setup.dumps()
        planned = self._plan(text, config_path, run_dir)
        specs = ptm_config.schema()
        changed = []
        for key, value, source, reason in setup.changed:
            spec = specs.get(key)
            changed.append({
                "key": key, "value": _plain(value), "source": source, "reason": reason,
                "has_default": bool(spec and spec.has_default),
                "default": _plain(spec.default) if spec and spec.has_default else None,
                "doc": spec.doc if spec else "", "units": spec.units if spec else ""})
        issues = [dataclasses.asdict(i) for i in setup.issues]
        estimate = ptm.estimate(setup.config, cwd=self.cwd).as_dict()
        blocked = [f"{i['severity']} on {i['key']}: {i['message']}" for i in issues
                   if i["severity"] == "error"]
        blocked += [f"{r.check}: {r.message}" for r in planned.refusals]
        blocked += self._missing_inputs(planned)
        exists = folder.exists() and not self._only_same_config(folder, text)
        if exists:
            blocked.append(f"the folder {name} already holds files; choose another job name")
        if not self.allow_run:
            blocked.append(self.run_state()["note"])
        return _plain({
            "setup": {"model_type": setup.model_type, "body": setup.body, "where": setup.where,
                      "window": setup.window, "choices": setup.choices,
                      "edits": [{"key": k, "value": v} for k, v in setup.edits.items()]},
            "name": name, "config_file": f"{name}/{CONFIG_NAME}",
            "run_folder": f"{name}/{RUN_FOLDER}",
            "yaml": text, "sha256": _sha256(text), "header": setup.header,
            "changed": changed, "issues": issues, "keys": self.key_states(setup),
            "plan": planned.as_dict(), "estimate": estimate, "wall": WALL_TEXT,
            "script": self.script(setup, config_path, run_dir),
            "run": {"possible": not blocked, "blocked_by": blocked},
        })

    @staticmethod
    def key_states(setup: presets.Setup) -> list:
        """Every engine key for the Advanced editor: schema entry and :meth:`ptm.presets.Setup.key_states`.

        Each entry has the schema's ``key``, ``section``, ``type``,
        ``has_default``, ``default``, ``doc``, ``units`` and ``read_when``;
        the setup's ``value`` (``has_value`` False where the key has no
        value), ``written`` (the config writes it), ``source``, ``reason``,
        ``edited`` (by an Advanced edit), ``preset_value``, ``meaning`` (what a
        placeholder value stands for, or ""); and whether an edit may set it:
        ``editable``, ``locked`` (why not) and ``minimum``.
        """
        specs = ptm_config.schema()
        written = {key for key, *_ in setup.changed}
        out = []
        for state in setup.key_states():
            spec = specs[state.key]
            has_value = state.value is not ptm_config.NO_DEFAULT
            out.append({
                "key": spec.key, "section": spec.section, "type": spec.type,
                "has_default": spec.has_default,
                "default": spec.default if spec.has_default else None,
                "doc": spec.doc, "units": spec.units, "read_when": spec.read_when,
                "has_value": has_value, "value": state.value if has_value else None,
                "written": state.key in written, "source": state.source, "reason": state.reason,
                "edited": state.source == presets.ADVANCED_SOURCE,
                "preset_value": (None if state.preset_value is ptm_config.NO_DEFAULT
                                 else state.preset_value),
                "meaning": state.meaning,
                "editable": state.editable, "locked": state.locked, "minimum": state.minimum})
        return out

    def script(self, setup: presets.Setup, config_path: Path, run_dir: Path) -> str:
        """Python that writes the config bytes of a setup and prints its plan.

        :meth:`ptm.presets.Setup.script` writes the config; the lines added
        make the job's folder first, then plan the job as the page does,
        print its command, and say how to launch it.
        """
        exe = None if self.exe is None else str(self.exe)
        cwd = None if self.cwd is None else str(self.cwd)
        env = dict(sorted(self.env.items()))
        return (f"# Make the job's folder, then write the config into it as the page would.\n"
                + "import pathlib\n"
                + f"pathlib.Path({str(config_path.parent)!r})"
                + ".mkdir(parents=True, exist_ok=True)\n\n"
                + setup.script(str(config_path))
                + "\nimport ptm.jobs\n\n"
                + f"plan = ptm.jobs.plan({str(config_path)!r}, {str(run_dir)!r},\n"
                + f"                     exe={exe!r}, cwd={cwd!r}, env={env!r})\n"
                + "for refusal in plan.refusals:\n"
                + "    print('refused:', refusal.check, refusal.message)\n"
                + "print(plan.command() if 'argv' in plan.record else 'no command')\n"
                + "# To launch it as a detached job:\n"
                + f"# ptm.jobs.submit({str(config_path)!r}, {str(run_dir)!r},\n"
                + f"#                 exe={exe!r}, cwd={cwd!r}, env={env!r})\n")

    @staticmethod
    def _only_same_config(folder: Path, text: str) -> bool:
        """True if a folder is empty, or holds only this config with these bytes."""
        try:
            entries = list(folder.iterdir())
        except OSError:
            return False
        if not entries:
            return True
        if [e.name for e in entries] != [CONFIG_NAME]:
            return False
        return (folder / CONFIG_NAME).read_bytes() == text.encode("utf-8")

    # --- run -------------------------------------------------------------------------------

    def submit(self, body: Any) -> Dict[str, Any]:
        """Write the reviewed config and launch it as a detached job.

        The config is built again from the same choices and edits; it is written and
        launched only if its SHA-256 equals the one the page reviewed and no
        issue is an error. The call returns once the job's supervisor has
        started (:func:`ptm.jobs.submit`); it does not wait for the run.

        Parameters
        ----------
        body : dict
            As for :meth:`review`, with ``name`` and ``sha256`` (of the
            ``yaml`` the review returned) required.

        Returns
        -------
        dict
            ``name`` and ``id`` of the job as the monitor lists it (its
            output folder), ``job_id``, ``config_file`` and ``sha256`` of the
            config written, and the job's first ``state``.

        Raises
        ------
        SetupError
            403 without ``allow_run``; 400 for a malformed request; 422 for
            choices or edits ``ptm`` refuses; 409 when the config differs from the
            one reviewed, an issue is an error, an input file does not exist,
            the folder holds other files, or :func:`ptm.jobs.submit` refuses
            the job.
        """
        if not self.allow_run:
            raise SetupError(403, self.run_state()["note"])
        model_type, body_name, where, window, choices, edits, name = self._parse(body,
                                                                                 submit=True)
        seen = body.get("sha256")
        if not isinstance(seen, str) or not _SHA256.fullmatch(seen):
            raise SetupError(400, "a run needs sha256, the SHA-256 of the config the page "
                                  "showed")
        setup = self._setup(model_type, body_name, where, window, choices, edits)
        text = setup.dumps()
        if _sha256(text) != seen:
            raise SetupError(409, "The config built now differs from the one shown (SHA-256 "
                                  "mismatch), so nothing was written or launched. Review it "
                                  "again.")
        errors = [i for i in setup.issues if i.severity == "error"]
        if errors:
            raise SetupError(409, "Not launched: " + "; ".join(
                f"{i.key}: {i.message} {i.action}" for i in errors))
        folder = self.root / name
        config_path, run_dir = folder / CONFIG_NAME, folder / RUN_FOLDER
        missing = self._missing_inputs(self._plan(text, config_path, run_dir))
        if missing:
            raise SetupError(409, "Not launched: " + "; ".join(missing))
        with self._lock:
            if folder.exists() and not self._only_same_config(folder, text):
                raise SetupError(409, f"The folder {name} already holds files; a job is made "
                                      f"in a folder of its own. Choose another job name.")
            folder.mkdir(parents=False, exist_ok=True)
            if not config_path.exists():
                with open(config_path, "x", encoding="utf-8", newline="") as handle:
                    handle.write(text)
            written = _sha256(config_path.read_bytes().decode("utf-8"))
            if written != seen:
                raise SetupError(409, f"{name}/{CONFIG_NAME} does not hold the config shown "
                                      f"(SHA-256 {written}); nothing was launched.")
            try:
                job = jobs.submit(config_path, run_dir, exe=self.exe, cwd=self.cwd,
                                  env=self.env, start_timeout_s=START_TIMEOUT_S)
            except (jobs.JobRefused, FileNotFoundError) as exc:
                raise SetupError(409, f"ptm.jobs.submit refused the job: {exc} The config "
                                      f"stays in {name}/{CONFIG_NAME}.") from None
            except RuntimeError as exc:
                # The supervisor did not start in time; ptm.jobs keeps the folder as it is
                raise SetupError(500, f"The job was written but did not start: {exc}") from None
        record = job.record or {}
        relative = f"{name}/{RUN_FOLDER}"
        return {"name": relative, "id": _run_id(relative), "job_id": record.get("job_id"),
                "config_file": f"{name}/{CONFIG_NAME}", "sha256": written,
                "state": job.status().state}
