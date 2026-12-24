"""Jobs on another machine, through the user's own ssh.

A :class:`Host` names a machine reached with ``ssh`` (keys or an agent: no
password prompt is ever answered, ``BatchMode=yes``), the copy of ``ptm`` on
it, its Python and its engine binary. :func:`submit` runs the
:mod:`ptm.jobs` supervisor on that machine, so the job record, heartbeat
and outputs live there and the job outlives the ssh session. :class:`RemoteJob`
reads its state over ssh from those small files.

Before anything is launched, the job is resolved twice: here (or from a job
record given as the reference) and on the host, by the same code. The
configuration and every input file it names must be on the host already,
with the same size and SHA-256. The engine's environment and the engine
identity (binary md5, git commit, uncommitted changes, library md5) must
agree too, or the submit is refused with each difference. Those two kinds
of difference can be accepted with ``accept='<reason>'``, which is recorded
on the host in ``job/remote.json``. Large files are never copied
implicitly: :func:`push` copies a file on request and verifies its SHA-256
on arrival. Run output is never moved.

Only ``ssh`` is needed here and only ``ptm`` (with :mod:`ptm.jobs`) on the
host; nothing is installed there.

The hosts a user watches are listed in the user settings file
(``~/.ptm3d/settings.yaml``) and read with :func:`load_hosts`::

    remote_hosts:
      - name: lab                    # label shown on pages and in messages
        ssh_target: me@lab.example.org
        repo_or_install: ~/src/ptm3d
        roots: [~/runs]              # folders whose subfolders hold jobs
        python: python3              # optional
        connect_timeout_s: 10        # optional [s]
        ssh_options: []              # optional, e.g. [-p, "2222"]
"""

from __future__ import annotations

import dataclasses
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import _remote_agent as agent
from . import jobs

__all__ = ["Host", "HostEntry", "RemoteError", "RemoteJob", "RemoteRefused", "load_hosts",
           "push", "submit"]

#: Seconds allowed for ssh to connect (``ConnectTimeout``).
CONNECT_TIMEOUT_S = 10

#: Seconds allowed for a status, record, list or stop request.
SMALL_REQUEST_S = 60.0

# The command run on the host. It is one word of Python in single quotes with
# no $, ! or newline, so sh, bash, zsh, csh and tcsh pass it alike. It reads
# the agent's source from stdin, then the agent reads its request after it.
_BOOTSTRAP = ("import sys;r=sys.stdin.buffer;n=int(r.readline());"
              'exec(compile(r.read(n),"ptm_remote_agent","exec"))')
_AGENT_SOURCE = Path(agent.__file__).read_bytes()
_PUSH_BLOCK = 1 << 20


class RemoteError(RuntimeError):
    """ssh or the host failed to carry out a request. The message holds the host's words."""


class RemoteRefused(jobs.JobRefused):
    """A remote submit or push that was not carried out.

    Attributes
    ----------
    differences : list of dict
        For a submit, each difference between the job and the host
        (``kind``, ``name``, ``job``, ``host``, ``acceptable``, ``text``).
    """

    def __init__(self, message: str, differences: Sequence[Mapping[str, Any]] = ()):
        super().__init__(message)
        self.differences = [dict(d) for d in differences]


def _quote_word(text: str) -> str:
    """A path as one single-quoted shell word, the same in sh and csh."""
    if any(c in text for c in "'!\n"):
        raise ValueError(f"{text!r} holds a quote, '!' or a newline, which cannot be "
                         f"passed to every login shell unchanged")
    return f"'{text}'"


@dataclasses.dataclass(frozen=True)
class Host:
    """A machine that runs jobs, reached with ssh.

    Attributes
    ----------
    name : str
        Label for messages and records. ssh does not connect with it.
    ssh_target : str
        What ``ssh`` connects to, e.g. ``user@address`` or a ``Host`` entry
        of ``~/.ssh/config``.
    repo_or_install : str
        On the host: a checkout (holding ``src/python/ptm``) or a folder
        holding the ``ptm`` package.
    python : str, optional
        Python on the host, default ``python3``. It needs PyYAML and NumPy,
        as :mod:`ptm.jobs` does.
    engine : str, optional
        Engine binary on the host. None lets the host's ``ptm`` find it.
    ssh : sequence of str, optional
        The ssh command, default ``('ssh',)``.
    ssh_options : sequence of str, optional
        More ssh arguments, placed before the target.
    connect_timeout_s : int, optional
        ssh ``ConnectTimeout`` [s].
    """

    name: str
    ssh_target: str
    repo_or_install: str
    python: str = "python3"
    engine: Optional[str] = None
    ssh: Sequence[str] = ("ssh",)
    ssh_options: Sequence[str] = ()
    connect_timeout_s: int = CONNECT_TIMEOUT_S

    # --- the one way requests reach the host ---------------------------------

    def _argv(self) -> List[str]:
        return (list(self.ssh) + ["-o", "BatchMode=yes",
                                  "-o", f"ConnectTimeout={int(self.connect_timeout_s)}"]
                + list(self.ssh_options) + [self.ssh_target,
                                            f"{_quote_word(self.python)} -c "
                                            f"{_quote_word(_BOOTSTRAP)}"])

    def _request(self, op: str, timeout_s: Optional[float] = None, data: Any = None,
                 **fields: Any) -> Dict[str, Any]:
        """Send one request and return the host's result. ``data`` is an iterable of bytes."""
        body = json.dumps(dict(fields, op=op, protocol=agent.PROTOCOL,
                               ptm_location=self.repo_or_install)).encode("utf-8")
        head = (b"%d\n" % len(_AGENT_SOURCE) + _AGENT_SOURCE + b"%d\n" % len(body) + body)
        try:
            proc = subprocess.Popen(self._argv(), stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            raise RemoteError(f"{self.name}: ssh could not start ({exc})") from exc
        # Both outputs are drained while the input is written, so neither side
        # waits on a full pipe
        chunks: Dict[str, List[bytes]] = {"out": [], "err": []}
        readers = [threading.Thread(target=lambda s=s, k=k: chunks[k].extend(iter(
            lambda: s.read(65536), b"")), daemon=True)
                   for s, k in ((proc.stdout, "out"), (proc.stderr, "err"))]
        for reader in readers:
            reader.start()
        # The limit covers sending as well as the answer: a write blocked on a
        # stalled link ends when ssh is killed
        expired = threading.Event()

        def expire() -> None:
            expired.set()
            proc.kill()
        timer = None if timeout_s is None else threading.Timer(timeout_s, expire)
        if timer is not None:
            timer.daemon = True
            timer.start()
        try:
            try:
                proc.stdin.write(head)
                for block in data or ():
                    if expired.is_set():
                        break
                    proc.stdin.write(block)
            except (BrokenPipeError, ValueError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except (BrokenPipeError, ValueError):
                    pass
            proc.wait()
        except BaseException:
            # A local read error or an interrupt leaves no ssh behind
            proc.kill()
            proc.wait()
            raise
        finally:
            if timer is not None:
                timer.cancel()
        for reader in readers:
            reader.join()
        out, err = b"".join(chunks["out"]), b"".join(chunks["err"])
        text = out.decode("utf-8", errors="replace")
        line = next((s for s in reversed(text.splitlines())
                     if s.startswith(agent.MARKER + " ")), None)
        # A complete answer counts even when the time limit ran out after it
        if line is None and expired.is_set():
            raise RemoteError(f"{self.name}: {op!r} did not finish within {timeout_s:g} s, "
                              f"and ssh was stopped. The request may have been carried "
                              f"out in part on the host.")
        if line is None:
            what = ("ssh could not connect" if proc.returncode == 255
                    else f"the host gave no answer (exit status {proc.returncode})")
            tail = (err.decode("utf-8", errors="replace").strip()
                    or text.strip())[-1500:]
            raise RemoteError(f"{self.name}: {what} for {op!r}: {tail}")
        try:
            answer = json.loads(line[len(agent.MARKER) + 1:])
        except ValueError as exc:
            raise RemoteError(f"{self.name}: the answer to {op!r} is not complete JSON "
                              f"({exc}): {line[:300]}") from None
        if answer.get("ok"):
            return answer["result"]
        if answer.get("refused"):
            raise RemoteRefused(f"{self.name}: {answer['message']}")
        raise RemoteError(f"{self.name}: {answer['message']}\n{answer.get('traceback') or ''}")

    # --- what the host would run -----------------------------------------------

    def probe(self, config: Optional[str] = None, env: Optional[Mapping[str, str]] = None,
              cwd: Optional[str] = None, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        """The host's ``ptm`` and Python, and with ``config`` the job it would run.

        Parameters
        ----------
        config : str, optional
            Configuration path on the host.
        env : mapping, optional
            Variables added to the engine's environment.
        cwd : str, optional
            Engine working folder on the host.
        timeout_s : float, optional
            Time allowed [s]. Input files are hashed, which takes a while
            for large ones.

        Returns
        -------
        dict
            As :func:`ptm._remote_agent.resolve`.
        """
        return self._request("probe", timeout_s, config=config, exe=self.engine, cwd=cwd,
                             env=dict(env or {}))

    def check(self, config: Union[str, Path], host_config: Optional[str] = None, *,
              reference: Any = None, env: Optional[Mapping[str, str]] = None,
              host_cwd: Optional[str] = None, local_exe: Optional[Union[str, Path]] = None,
              local_cwd: Optional[Union[str, Path]] = None,
              timeout_s: Optional[float] = None) -> List[Dict[str, Any]]:
        """Differences :func:`submit` would refuse on, with nothing launched.

        Parameters are those of :func:`submit`.

        Returns
        -------
        list of dict
            Each difference, empty if the job and the host agree.
        """
        ref = _reference(config, reference, env, local_exe, local_cwd)
        return self._request("submit", timeout_s, dry_run=True, reference=ref,
                             **_host_side(self, config, host_config, env, host_cwd)
                             )["differences"]

    # --- jobs on the host --------------------------------------------------------

    def attach(self, outdir: str) -> "RemoteJob":
        """The job in an output folder on the host."""
        return RemoteJob(self, outdir)

    def list_jobs(self, root: str, timeout_s: float = SMALL_REQUEST_S
                  ) -> List[Dict[str, Any]]:
        """State of each job in the folders directly under ``root`` on the host.

        Returns
        -------
        list of dict
            ``outdir``, ``job_id``, ``host``, ``submitted_utc``, ``accepted``
            and ``status`` (a :class:`ptm.jobs.JobStatus`) per job.
        """
        found = self._request("list", timeout_s, root=root)["jobs"]
        for entry in found:
            entry["status"] = _job_status(entry["status"])
        return found

    def push(self, local: Union[str, Path], remote: str, overwrite: bool = False,
             timeout_s: Optional[float] = None) -> Dict[str, Any]:
        """Copy one file to the host. See :func:`push`."""
        return push(self, local, remote, overwrite=overwrite, timeout_s=timeout_s)


class RemoteJob:
    """A job on a host, read over ssh.

    Attributes
    ----------
    host : Host
    outdir : str
        Output folder on the host.
    """

    def __init__(self, host: Host, outdir: str):
        self.host = host
        self.outdir = outdir

    def __repr__(self) -> str:
        return f"<RemoteJob {self.host.name}:{self.outdir}>"

    def status(self, timeout_s: float = SMALL_REQUEST_S) -> jobs.JobStatus:
        """State of the job, judged on the host from its files and processes.

        When the host cannot be reached or does not answer, the state is
        ``UNKNOWN`` and the reason says why. Nothing is inferred.
        """
        try:
            found = self.host._request("status", timeout_s, outdir=self.outdir)
        except (RemoteError, jobs.JobRefused) as exc:
            return jobs.JobStatus("UNKNOWN", f"could not read the job on {self.host.name}: "
                                             f"{exc}")
        if not found["exists"]:
            return jobs.JobStatus("UNKNOWN", f"{self.outdir} does not exist on "
                                             f"{self.host.name}")
        return _job_status(found["status"])

    def record(self, timeout_s: float = SMALL_REQUEST_S) -> Dict[str, Any]:
        """``job.json`` and ``remote.json`` of the job, as ``{'job': ..., 'remote': ...}``."""
        return self.host._request("record", timeout_s, outdir=self.outdir)

    def log_tail(self, n: int = 20, timeout_s: float = SMALL_REQUEST_S) -> List[str]:
        """Last lines of the engine log on the host."""
        return self.host._request("status", timeout_s, outdir=self.outdir,
                                  tail=n).get("log_tail", [])

    def stop(self, force: bool = False, timeout_s: float = SMALL_REQUEST_S) -> None:
        """Ask the job to stop, as :meth:`ptm.jobs.Job.stop` does on the host."""
        self.host._request("stop", timeout_s + 30.0, outdir=self.outdir, force=force,
                           stop_timeout_s=timeout_s)


def _job_status(found: Mapping[str, Any]) -> jobs.JobStatus:
    fields = dict(found)
    if fields.get("progress"):
        fields["progress"] = jobs.Progress(**fields["progress"])
    return jobs.JobStatus(**fields)


def _reference(config: Union[str, Path], reference: Any, env: Optional[Mapping[str, str]],
               local_exe: Any, local_cwd: Any) -> Dict[str, Any]:
    """The job as it should run: a job record, or the configuration resolved on this machine."""
    if reference is not None:
        if isinstance(reference, (str, Path)):
            reference = json.loads(Path(reference).expanduser().read_text())
        return agent.reference_from_record(reference)
    try:
        ref = agent.resolve(str(Path(config).expanduser()),
                            None if local_exe is None else str(local_exe),
                            None if local_cwd is None else str(local_cwd), env)
    except agent.Refusal as exc:
        raise RemoteRefused(f"{config}: {exc}") from exc
    except FileNotFoundError as exc:
        raise RemoteRefused(
            f"the job cannot be resolved on this machine, so there is nothing to compare "
            f"the host with ({exc}). Pass reference=<job.json> of a run made with the "
            f"engine and environment you mean, or local_exe=.") from exc
    if ref["config"]["status"] != "present":
        raise RemoteRefused(f"{config} does not exist on this machine")
    ref["source"] = f"resolved on {socket.gethostname()}"
    return ref


def _host_side(host: Host, config: Union[str, Path], host_config: Optional[str],
               env: Optional[Mapping[str, str]], host_cwd: Optional[str]) -> Dict[str, Any]:
    if host_config is None:
        # The same path as given here. A leading ~ is expanded on the host, and
        # symbolic links are not resolved on this machine.
        given = str(config)
        host_config = given if given.startswith("~") else os.path.abspath(given)
    return {"config": host_config,
            "exe": host.engine, "cwd": host_cwd, "env": dict(env or {})}


def _refusal_text(host: Host, differences: Sequence[Mapping[str, Any]],
                  accept: Optional[str]) -> str:
    blocking = [d for d in differences if not d["acceptable"]]
    lines = [f"{host.name}: not submitted. {len(differences)} difference(s) between the job "
             f"and what the host would run:"]
    lines += ["  " + d["text"] + ("" if d["acceptable"] else "  [cannot be accepted]")
              for d in differences]
    if blocking:
        lines.append("The configuration and the inputs must match before submitting; "
                     "accept= does not cover them.")
    elif not accept:
        lines.append("Make them agree (env=, the host's environment, its engine build), or "
                     "pass accept='<reason>' to run anyway. The reason and the differences "
                     "are recorded in job/remote.json on the host.")
    return "\n".join(lines)


def submit(config: Union[str, Path], outdir: str, host: Host, *,
           host_config: Optional[str] = None, host_cwd: Optional[str] = None,
           env: Optional[Mapping[str, str]] = None, accept: Optional[str] = None,
           reference: Any = None, local_exe: Optional[Union[str, Path]] = None,
           local_cwd: Optional[Union[str, Path]] = None, extra_args: Sequence[str] = (),
           heartbeat_s: float = jobs.HEARTBEAT_S, stall_minutes: float = jobs.STALL_MINUTES,
           start_timeout_s: float = 60.0, timeout_s: Optional[float] = None) -> RemoteJob:
    """Run a job on a host with the :mod:`ptm.jobs` supervisor there.

    The job is resolved here (``reference`` None) or taken from a job
    record, and resolved on the host by the same code. The host's
    configuration and every input file the job has must match by size and
    SHA-256. Any difference in the engine's environment (every variable but
    ``HOME``, ``PATH`` and ``TMPDIR``, with ``engine_env:`` applied) or the
    engine identity refuses the submit unless ``accept`` gives a reason.
    The host runs :func:`ptm.jobs.submit` and writes ``job/remote.json``
    beside the job record with the reference, the differences and the
    reason. Nothing is copied to the host.

    Parameters
    ----------
    config : str or pathlib.Path
        The job's configuration on this machine.
    outdir : str
        Output folder on the host. It must be absent or empty.
    host : Host
    host_config : str, optional
        Path of the configuration on the host. Default: ``config`` as given,
        made absolute without resolving links; a leading ``~`` is the
        host's home.
    host_cwd : str, optional
        Engine working folder on the host. None lets the host's ``ptm`` choose.
    env : mapping, optional
        Variables added to the engine's environment, here and on the host.
    accept : str, optional
        Reason for running despite environment or engine differences.
    reference : str, pathlib.Path or dict, optional
        A job record (``job.json`` path or contents) to run again: its
        environment, engine, configuration and inputs are the reference
        instead of this machine's. Use it to move a job to another machine.
    local_exe, local_cwd : optional
        Engine binary and working folder for resolving the job here.
    extra_args : sequence of str, optional
        Engine arguments, as for :func:`ptm.jobs.submit`.
    heartbeat_s, stall_minutes, start_timeout_s : float, optional
        As for :func:`ptm.jobs.submit`.
    timeout_s : float, optional
        Time allowed for the submit request [s]. Default no limit: large
        inputs are hashed on both machines.

    Returns
    -------
    RemoteJob

    Raises
    ------
    RemoteRefused
        With every difference, when the job and the host do not agree, or
        when the host's :func:`ptm.jobs.submit` refuses the job.
    RemoteError
        If ssh or the host fails.
    ValueError
        If ``accept`` is given empty.
    """
    if accept is not None and not str(accept).strip():
        raise ValueError("accept needs a reason, which is recorded with the job")
    ref = _reference(config, reference, env, local_exe, local_cwd)
    answer = host._request(
        "submit", timeout_s, reference=ref, accept=accept, outdir=outdir,
        extra_args=[str(a) for a in extra_args], heartbeat_s=float(heartbeat_s),
        stall_minutes=float(stall_minutes), start_timeout_s=float(start_timeout_s),
        host_name=host.name, submitted_from=socket.gethostname(),
        **_host_side(host, config, host_config, env, host_cwd))
    if not answer["launched"]:
        raise RemoteRefused(_refusal_text(host, answer["differences"], accept),
                            answer["differences"])
    return RemoteJob(host, answer["outdir"])


def _prefix_sha256(path: Path, n: int) -> str:
    """SHA-256 of the first ``n`` bytes of a file."""
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while n > 0:
            block = handle.read(min(n, _PUSH_BLOCK))
            if not block:
                break
            digest.update(block)
            n -= len(block)
    return digest.hexdigest()


def push(host: Host, local: Union[str, Path], remote: str, overwrite: bool = False,
         timeout_s: Optional[float] = None) -> Dict[str, Any]:
    """Copy one file to the host and verify its SHA-256 there.

    The file goes to ``remote + '.ptm-partial'`` and is renamed to
    ``remote`` only when its size and SHA-256 equal this file's. An
    interrupted push resumes from the partial file the next time, when the
    partial file's SHA-256 equals that of the same first bytes here (else
    it starts over), and the whole file is still verified. A file already at ``remote`` with the same
    SHA-256 is not sent again; one with other contents is kept unless
    ``overwrite``. The permission bits are kept, so an engine build stays
    executable.

    Parameters
    ----------
    host : Host
    local : str or pathlib.Path
        File on this machine.
    remote : str
        Absolute path on the host. Its folder is created if needed.
    overwrite : bool, optional
        Replace a different file at ``remote``. Default False.
    timeout_s : float, optional
        Time allowed for the transfer [s]. Default no limit.

    Returns
    -------
    dict
        ``status`` (``'already present'`` or ``'copied'``), ``path``,
        ``size_bytes``, ``sha256``, ``sent_bytes``, ``seconds``.

    Raises
    ------
    RemoteRefused
        If ``remote`` holds another file and ``overwrite`` is False, or the
        file arrived different (the partial file is then removed).
    RemoteError
        If ssh fails, or the transfer stops before the end (push again to
        resume).
    """
    local = Path(local).expanduser().resolve()
    if not remote.startswith("/"):
        raise ValueError(f"{remote!r}: give the absolute path on the host")
    size, digest = local.stat().st_size, agent._sha256(local)
    partial = remote + ".ptm-partial"
    state = host._request("file_state", SMALL_REQUEST_S if size < (1 << 30) else None,
                          path=remote, partial=partial, size_bytes=size)
    if state["exists"]:
        if state.get("sha256") == digest:
            return {"status": "already present", "path": remote, "size_bytes": size,
                    "sha256": digest, "sent_bytes": 0, "seconds": 0.0}
        if not overwrite:
            raise RemoteRefused(f"{host.name}: {remote} exists with other contents "
                                f"({state.get('size_bytes')} bytes). It is kept. Pass "
                                f"overwrite=True to replace it.")
    offset = state["partial_bytes"]
    if offset > size or (offset and state.get("partial_sha256") != _prefix_sha256(local, offset)):
        # A partial file of another version of this file is started over
        offset = 0
    def blocks():
        with open(local, "rb") as handle:
            handle.seek(offset)
            for block in iter(lambda: handle.read(_PUSH_BLOCK), b""):
                yield block

    started = time.time()
    done = host._request("receive", timeout_s, data=blocks(), path=remote, partial=partial,
                         offset=offset, restart=offset == 0, size_bytes=size, sha256=digest,
                         overwrite=overwrite,
                         mode=local.stat().st_mode & 0o777)
    seconds = time.time() - started
    if not done["placed"]:
        raise RemoteError(f"{host.name}: the transfer of {local} stopped at "
                          f"{done['partial_bytes']} of {size} bytes. Push again to resume.")
    return {"status": "copied", "path": remote, "size_bytes": size, "sha256": digest,
            "sent_bytes": size - offset, "seconds": seconds}


# --- hosts from the user settings --------------------------------------------------

#: Key of the host list in the user settings file.
SETTINGS_KEY = "remote_hosts"

_HOST_KEYS = {"name", "ssh_target", "repo_or_install", "roots", "python", "engine",
              "connect_timeout_s", "ssh_options"}


@dataclasses.dataclass(frozen=True)
class HostEntry:
    """A host from the user settings with the folders whose jobs are listed.

    Attributes
    ----------
    host : Host
    roots : tuple of str
        Folders on the host; :meth:`Host.list_jobs` lists the jobs directly
        under each.
    """

    host: Host
    roots: Tuple[str, ...]


def _host_entry(raw: Any, where: str) -> HostEntry:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping of host settings, and it is {raw!r}")
    unknown = sorted(str(k) for k in set(raw) - _HOST_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {', '.join(unknown)}. The keys are "
                         f"{', '.join(sorted(_HOST_KEYS))}.")
    for key in ("name", "ssh_target", "repo_or_install"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise ValueError(f"{where}: {key} must be a nonempty string, and it is "
                             f"{raw.get(key)!r}")
    roots = raw.get("roots")
    if isinstance(roots, str):
        roots = [roots]
    if not isinstance(roots, list) or not roots \
            or not all(isinstance(r, str) and r.strip() for r in roots):
        raise ValueError(f"{where}: roots must be a folder or a list of folders on the host, "
                         f"and it is {raw.get('roots')!r}")
    fields: Dict[str, Any] = {k: raw[k] for k in ("name", "ssh_target", "repo_or_install")}
    for key in ("python", "engine"):
        if key in raw:
            if not isinstance(raw[key], str) or not raw[key].strip():
                raise ValueError(f"{where}: {key} must be a nonempty string, and it is "
                                 f"{raw[key]!r}")
            fields[key] = raw[key]
    if "connect_timeout_s" in raw:
        value = raw["connect_timeout_s"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{where}: connect_timeout_s must be a whole number of seconds "
                             f">= 1, and it is {value!r}")
        fields["connect_timeout_s"] = value
    if "ssh_options" in raw:
        value = raw["ssh_options"]
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{where}: ssh_options must be a list of strings, and it is "
                             f"{value!r}")
        fields["ssh_options"] = tuple(value)
    return HostEntry(Host(**fields), tuple(roots))


def load_hosts(settings_path: Optional[Union[str, Path]] = None
               ) -> Tuple[List[HostEntry], List[str]]:
    """The hosts listed under ``remote_hosts`` in the user settings file.

    Nothing is connected to. An entry that cannot be used is left out and
    named in the problems, so one mistake does not hide the other hosts.

    Parameters
    ----------
    settings_path : str or pathlib.Path, optional
        Settings file. Default ``~/.ptm3d/settings.yaml``. No file, or no
        ``remote_hosts`` key, means no host.

    Returns
    -------
    list of HostEntry
    list of str
        Problems found, one line each.
    """
    from .gpu_admission import DEFAULT_SETTINGS
    path = Path(settings_path or DEFAULT_SETTINGS).expanduser()
    if not path.exists():
        return [], []
    try:
        import yaml
        raw = yaml.safe_load(path.read_text())
    except Exception as exc:                                           # noqa: BLE001
        return [], [f"the settings file {path} was not read ({type(exc).__name__}: {exc}), "
                    f"so no remote host is listed"]
    if raw is not None and not isinstance(raw, dict):
        return [], [f"the settings file {path} holds no mapping, so no remote host is listed"]
    listed = (raw or {}).get(SETTINGS_KEY)
    if listed is None:
        return [], []
    if not isinstance(listed, list):
        return [], [f"{path}: {SETTINGS_KEY} must be a list of hosts, and it is {listed!r}"]
    entries: List[HostEntry] = []
    problems: List[str] = []
    names: set = set()
    for i, item in enumerate(listed):
        where = f"{path}: {SETTINGS_KEY}[{i}]"
        try:
            entry = _host_entry(item, where)
        except ValueError as exc:
            problems.append(f"{str(exc).rstrip('.')}. This host is not listed.")
            continue
        if entry.host.name in names:
            problems.append(f"{where}: the name {entry.host.name!r} is used twice. This host "
                            f"is not listed.")
            continue
        names.add(entry.host.name)
        entries.append(entry)
    return entries, problems
