"""Host side of :mod:`ptm.remote`, and the comparison of a job with a host.

:mod:`ptm.remote` sends the source of this file over ssh to the host's
Python, which runs it with the host's own copy of ``ptm`` (named by the
host's ``repo_or_install``). Nothing has to be installed on the host for it
beyond that copy of ``ptm``. The protocol is plain bytes on stdin: a line
with the length of this source, the source, a line with the length of the
request, the request as JSON, and for ``receive`` the file data. The answer
is one line on stdout that starts with :data:`MARKER`, so that whatever the
host's shell start-up files print does not disturb it.

Locally, :mod:`ptm.remote` imports :func:`resolve` and :func:`compare` from
here, so the job and the host are resolved and compared by the same code.
Only the standard library and ``ptm`` are imported, and the code runs on
Python 3.8.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import traceback
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional

#: Start of the answer line on stdout.
MARKER = "PTM_REMOTE_RESULT"

#: Version of the request and answer format.
PROTOCOL = 1

#: Environment variables that name places on one machine. They are reported
#: with both values and are not compared.
MACHINE_LOCAL_NAMES = ("HOME", "PATH", "TMPDIR")

#: File written beside ``job.json`` on the host for a remote submit.
REMOTE_RECORD = "remote.json"

_BLOCK = 1 << 22


class Refusal(Exception):
    """A request the host side declines. The message says why."""


def _sha256(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


# --- resolving a job on one machine --------------------------------------------

def resolve(config: str, exe: Optional[str], cwd: Optional[str],
            env: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    """What a job would be on this machine: environment, engine, configuration and inputs.

    The same functions as :func:`ptm.jobs.submit` are used, so the result
    is what ``submit`` would record here. Nothing is written.

    Parameters
    ----------
    config : str
        YAML configuration on this machine.
    exe, cwd : str, optional
        Engine binary and working folder, as for :func:`ptm.jobs.submit`.
    env : mapping, optional
        Variables added to the engine's environment.

    Returns
    -------
    dict
        ``host``, ``python``, ``ptm``, ``config`` (path, size, SHA-256, or
        ``status: absent``), and, when the configuration exists, ``cwd``,
        ``environment`` (what the engine sees, ``engine_env:`` applied),
        ``engine`` (:func:`ptm.jobs.engine_identity`) and ``inputs``.
    """
    import yaml
    from ptm import jobs, run

    out: Dict[str, Any] = {"host": socket.gethostname(),
                           "python": sys.version.split()[0],
                           "ptm": str(Path(jobs.__file__).resolve().parent)}
    path = Path(config).expanduser()
    if not path.is_file():
        out["config"] = {"path": str(path), "status": "absent"}
        return out
    path = path.resolve()
    text = path.read_text()
    out["config"] = {"path": str(path), "status": "present",
                     "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
    cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict):
        raise Refusal(f"{path} does not hold a YAML mapping")
    engine, workdir = run.resolve_engine(exe=exe, cwd=cwd, config=path)
    passed, _ = jobs.engine_environment(extra=env)
    effective, entries, _ = jobs._resolve_engine_env(text, passed)
    out.update(cwd=str(workdir), environment=effective, engine_env_entries=entries,
               engine=jobs.engine_identity(engine, passed),
               inputs=jobs._input_files(cfg, path, workdir, effective))
    return out


def reference_from_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    """A job record (``job.json``) in the form :func:`resolve` returns."""
    return {"host": record.get("host"), "source": "job record " + str(record.get("job_id")),
            "config": dict(record["config"], status="present"),
            "environment": dict(record["engine_env"]["effective"]),
            "engine": record["engine"], "inputs": list(record.get("inputs", []))}


# --- comparing a job with a host ---------------------------------------------

def _diff(kind: str, name: str, job: Any, host: Any, acceptable: bool, text: str
          ) -> Dict[str, Any]:
    return {"kind": kind, "name": name, "job": job, "host": host,
            "acceptable": acceptable, "text": text}


def _shown(value: Any) -> str:
    return "(not set)" if value is None else repr(value)


def compare(job: Mapping[str, Any], host: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every difference between a job and its resolution on a host.

    Compared: the configuration (size and SHA-256), the engine's whole
    environment with ``engine_env:`` applied (every name except
    :data:`MACHINE_LOCAL_NAMES`), the engine identity (md5, git commit,
    uncommitted changes, and the md5 of each shared library by file name),
    and each input file the configuration names (size and SHA-256).

    A difference in the configuration or in an input the job has is not
    acceptable: the host would run another job. The others can be accepted
    with a reason.

    Parameters
    ----------
    job, host : mapping
        :func:`resolve` results, or :func:`reference_from_record` for the job.

    Returns
    -------
    list of dict
        ``{kind, name, job, host, acceptable, text}``, empty if they agree.
    """
    out: List[Dict[str, Any]] = []
    jc, hc = job.get("config", {}), host.get("config", {})
    if hc.get("status") != "present":
        out.append(_diff("config", "configuration", jc.get("sha256"), None, False,
                         f"configuration: {hc.get('path')} does not exist on the host. "
                         f"Push it (ptm.remote.push) or name the host's copy."))
        return out
    if (jc.get("sha256"), jc.get("size_bytes")) != (hc.get("sha256"), hc.get("size_bytes")):
        out.append(_diff("config", "configuration", jc.get("sha256"), hc.get("sha256"), False,
                         f"configuration: the host's {hc.get('path')} ({hc.get('size_bytes')} "
                         f"bytes, sha256 {hc.get('sha256')}) is not the job's "
                         f"({jc.get('size_bytes')} bytes, sha256 {jc.get('sha256')})"))

    je, he = job.get("environment", {}), host.get("environment", {})
    for name in sorted(set(je) | set(he)):
        if name in MACHINE_LOCAL_NAMES or je.get(name) == he.get(name):
            continue
        out.append(_diff("environment", name, je.get(name), he.get(name), True,
                         f"environment {name}: job {_shown(je.get(name))}, "
                         f"host {_shown(he.get(name))}"))

    jx, hx = job.get("engine", {}), host.get("engine", {})
    for key, label in (("md5", "engine md5"), ("git_sha", "engine git commit"),
                       ("git_dirty", "engine uncommitted changes")):
        if jx.get(key) != hx.get(key):
            out.append(_diff("engine", key, jx.get(key), hx.get(key), True,
                             f"{label}: job {_shown(jx.get(key))}, host {_shown(hx.get(key))}"))
    jl = {os.path.basename(lib["name"]): lib.get("md5") for lib in jx.get("libraries", [])}
    hl = {os.path.basename(lib["name"]): lib.get("md5") for lib in hx.get("libraries", [])}
    for name in sorted(set(jl) | set(hl)):
        if jl.get(name) != hl.get(name):
            out.append(_diff("engine", "library " + name, jl.get(name), hl.get(name), True,
                             f"engine library {name}: job md5 {_shown(jl.get(name))}, "
                             f"host md5 {_shown(hl.get(name))}"))

    ji = {e["key"]: e for e in job.get("inputs", [])}
    hi = {e["key"]: e for e in host.get("inputs", [])}
    for key in sorted(set(ji) | set(hi)):
        a, b = ji.get(key), hi.get(key)
        a_state = None if a is None else a.get("status")
        b_state = None if b is None else b.get("status")
        if a_state == "present":
            same = (b_state == "present" and a.get("sha256") == b.get("sha256")
                    and a.get("size_bytes") == b.get("size_bytes"))
            if not same:
                where = "not named on the host" if b is None else b.get("path")
                got = (f"{b.get('size_bytes')} bytes, sha256 {b.get('sha256')}"
                       if b_state == "present" else b_state or "not named")
                out.append(_diff("input", key, a.get("sha256"),
                                 None if b is None else b.get("sha256"), False,
                                 f"input {key}: the job's file ({a.get('size_bytes')} bytes, "
                                 f"sha256 {a.get('sha256')}) is not on the host at {where} "
                                 f"({got}). Push it (ptm.remote.push), with its checksum "
                                 f"verified, before submitting."))
        elif b_state == "present" or a_state != b_state:
            out.append(_diff("input", key, a_state, b_state, True,
                             f"input {key}: the job has it {a_state or 'not named'}, the host "
                             f"has it {b_state or 'not named'}"
                             + (f" ({b.get('size_bytes')} bytes at {b.get('path')}), so the "
                                f"engine reads a file the job did not have"
                                if b_state == "present" else "")))
    return out


# --- operations on the host ----------------------------------------------------

def _import_ptm(location: str) -> str:
    """Put the host's copy of ptm first on the path and check that it is the one imported."""
    root = Path(location).expanduser()
    for candidate in (root / "src" / "python", root):
        if (candidate / "ptm" / "__init__.py").is_file():
            break
    else:
        raise Refusal(f"{root} holds no ptm package (looked for src/python/ptm and ptm). "
                      f"Set the host's repo_or_install to its checkout or install folder.")
    sys.path.insert(0, str(candidate))
    import ptm
    got = Path(ptm.__file__).resolve().parent
    if got != (candidate / "ptm").resolve():
        raise Refusal(f"the host imported ptm from {got}, not from {candidate / 'ptm'}")
    try:
        from ptm import jobs  # noqa: F401
    except ImportError as exc:
        raise Refusal(f"the ptm at {got} has no ptm.jobs ({exc}). Update the host's "
                      f"checkout.") from exc
    return str(got)


def _status(outdir: str, tail: int) -> Dict[str, Any]:
    import dataclasses
    from ptm import jobs
    path = Path(outdir).expanduser()
    if not path.is_dir():
        return {"outdir": str(path), "exists": False}
    job = jobs.attach(path)
    status = dataclasses.asdict(job.status())
    rec = job.record or {}
    remote = jobs._read_json(job.job_dir / REMOTE_RECORD)
    return {"outdir": str(job.outdir), "exists": True, "status": status,
            "job_id": rec.get("job_id"), "host": rec.get("host"),
            "submitted_utc": rec.get("submitted_utc"),
            "accepted": None if remote is None else remote.get("accepted"),
            "log_tail": job.log_tail(tail) if tail else []}


def _hash_once(jobs: Any) -> None:
    """Have ptm.jobs hash each file once in this process, keyed by path, size and mtime.

    resolve() and jobs.submit() hash the same inputs; large view-factor
    files would otherwise be read twice per submit. A file changed in
    between has another key and is hashed again.
    """
    plain = jobs._sha256
    memo: Dict[Any, str] = {}

    def cached(path: Path) -> str:
        st = os.stat(path)
        key = (str(Path(path).resolve()), st.st_size, st.st_mtime_ns)
        if key not in memo:
            memo[key] = plain(path)
        return memo[key]
    jobs._sha256 = cached


def _submit(req: Mapping[str, Any]) -> Dict[str, Any]:
    from ptm import jobs
    _hash_once(jobs)
    host = resolve(req["config"], req.get("exe"), req.get("cwd"), req.get("env"))
    differences = compare(req["reference"], host)
    blocking = [d for d in differences if not d["acceptable"]]
    accept = req.get("accept")
    answer = {"resolved": host, "differences": differences, "launched": False}
    if req.get("dry_run"):
        return answer
    if blocking or (differences and not accept):
        answer["refused"] = True
        return answer
    job = jobs.submit(host["config"]["path"], req["outdir"], exe=req.get("exe"),
                      cwd=req.get("cwd"), extra_args=req.get("extra_args", ()),
                      env=req.get("env"), heartbeat_s=req["heartbeat_s"],
                      stall_minutes=req["stall_minutes"],
                      start_timeout_s=req["start_timeout_s"])
    remote = {"schema": "ptm3d-remote-submit-1", "host_name": req.get("host_name"),
              "submitted_from": req.get("submitted_from"),
              "reference": req["reference"].get("source"),
              "reference_host": req["reference"].get("host"),
              "differences": differences, "accepted": accept if differences else None,
              "accept_given": accept,
              "not_compared": {n: host.get("environment", {}).get(n)
                               for n in MACHINE_LOCAL_NAMES},
              "rule": "configuration and inputs the job has must match by size and "
                      "SHA-256; environment (except " + ", ".join(MACHINE_LOCAL_NAMES)
                      + ") and engine identity must match unless accepted with a reason"}
    jobs._write_json(job.job_dir / REMOTE_RECORD, remote)
    answer.update(launched=True, outdir=str(job.outdir), job_id=job.record["job_id"])
    return answer


def _receive(req: Mapping[str, Any], data: BinaryIO) -> Dict[str, Any]:
    """Append the data to the partial file, then verify and place it when complete."""
    partial, final = Path(req["partial"]), Path(req["path"])
    final.parent.mkdir(parents=True, exist_ok=True)
    if req.get("restart") and partial.exists():
        partial.unlink()
    have = partial.stat().st_size if partial.exists() else 0
    if have != req["offset"]:
        raise Refusal(f"{partial} holds {have} bytes, and the sender resumes at "
                      f"{req['offset']}")
    with open(partial, "ab") as handle:
        while True:
            block = data.read(_BLOCK)
            if not block:
                break
            handle.write(block)
    size = partial.stat().st_size
    if size < req["size_bytes"]:
        return {"placed": False, "partial_bytes": size}
    digest = _sha256(partial)
    if size != req["size_bytes"] or digest != req["sha256"]:
        partial.unlink()
        raise Refusal(f"the received file is {size} bytes with sha256 {digest}, and the "
                      f"sent one is {req['size_bytes']} bytes with sha256 {req['sha256']}. "
                      f"The partial file is deleted, so push again.")
    if final.exists() and (not final.is_file() or not req.get("overwrite")):
        partial.unlink()
        raise Refusal(f"{final} appeared during the transfer and is kept. Nothing was "
                      f"replaced.")
    os.chmod(partial, int(req.get("mode", 0o644)) & 0o777)
    os.replace(partial, final)
    return {"placed": True, "path": str(final), "size_bytes": size, "sha256": digest}


def _file_state(req: Mapping[str, Any]) -> Dict[str, Any]:
    path, partial = Path(req["path"]).expanduser(), Path(req["partial"]).expanduser()
    if path.exists() and not path.is_file():
        raise Refusal(f"{path} exists and is not a file. Give the path of the file to write.")
    out: Dict[str, Any] = {"path": str(path), "exists": path.is_file(),
                           "partial_bytes": partial.stat().st_size if partial.is_file() else 0}
    if out["partial_bytes"]:
        out["partial_sha256"] = _sha256(partial)
    if path.is_file():
        out["size_bytes"] = path.stat().st_size
        if out["size_bytes"] == req.get("size_bytes"):
            out["sha256"] = _sha256(path)
    return out


def handle(req: Mapping[str, Any], data: BinaryIO) -> Dict[str, Any]:
    """Carry out one request on the host."""
    if req.get("protocol") != PROTOCOL:
        raise Refusal(f"request protocol {req.get('protocol')}, this agent speaks {PROTOCOL}")
    op = req["op"]
    if op == "file_state":
        return _file_state(req)
    if op == "receive":
        return _receive(req, data)
    ptm_path = _import_ptm(req["ptm_location"])
    if op == "probe":
        if req.get("config"):
            return resolve(req["config"], req.get("exe"), req.get("cwd"), req.get("env"))
        return {"host": socket.gethostname(), "python": sys.version.split()[0],
                "ptm": ptm_path}
    if op == "submit":
        return _submit(req)
    if op == "status":
        return _status(req["outdir"], int(req.get("tail", 0)))
    if op == "record":
        from ptm import jobs
        job_dir = Path(req["outdir"]).expanduser() / jobs.JOB_DIR
        return {"job": jobs._read_json(job_dir / "job.json"),
                "remote": jobs._read_json(job_dir / REMOTE_RECORD)}
    if op == "list":
        from ptm import jobs
        root = Path(req["root"]).expanduser()
        if not root.is_dir():
            raise Refusal(f"{root} is not a folder on the host")
        return {"jobs": [_status(str(j.outdir), 0) for j in jobs.list_jobs(root)]}
    if op == "stop":
        from ptm import jobs
        jobs.attach(req["outdir"]).stop(at_boundary=True, force=bool(req.get("force")),
                                        timeout_s=float(req.get("stop_timeout_s", 60.0)))
        return {"stop": "force" if req.get("force") else "boundary"}
    raise Refusal(f"unknown operation {op!r}")


def _main() -> None:
    stdin = sys.stdin.buffer
    try:
        length = int(stdin.readline())
        req = json.loads(stdin.read(length).decode("utf-8"))
        answer: Dict[str, Any] = {"ok": True, "result": handle(req, stdin)}
    except Refusal as exc:
        answer = {"ok": False, "refused": True, "message": str(exc)}
    except Exception as exc:                                    # noqa: BLE001
        loaded = sys.modules.get("ptm.jobs")
        refused = loaded is not None and isinstance(exc, loaded.JobRefused)
        answer = {"ok": False, "refused": refused, "message": f"{type(exc).__name__}: {exc}",
                  "traceback": None if refused else traceback.format_exc(limit=5)}
    sys.stdout.write("\n" + MARKER + " " + json.dumps(answer, default=str) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    _main()
