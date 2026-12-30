"""A minimal Chrome DevTools Protocol client, standard library only.

:class:`Chrome` starts a headless Chrome or Chromium with remote debugging on
a port it picks itself, attaches to its one page, and offers ``navigate``,
``evaluate`` (awaits promises, returns by value), ``wait_for``,
``screenshot`` and ``close``. Every console message, uncaught exception and
browser log entry the page produces is kept, with its level, for
:meth:`Chrome.console`.

No Selenium, no driver binary and no pip install: the browser is found by
:func:`find_chrome` and spoken to over one WebSocket.
"""

from __future__ import annotations

import base64
import json
import os
import platform
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

#: Where a browser is looked for when neither --chrome nor $CHROME names one.
CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome",
)

#: Console API calls and log levels counted as errors by :meth:`Chrome.errors`.
ERROR_TYPES = ("error", "assert")


def find_chrome(explicit: Optional[str] = None) -> str:
    """Path of the browser: ``explicit``, else ``$CHROME``, else the first of :data:`CANDIDATES`.

    Raises
    ------
    FileNotFoundError
        If none is found, naming every place looked at.
    """
    asked = explicit or os.environ.get("CHROME")
    for name in ([asked] if asked else CANDIDATES):
        path = name if os.path.isabs(name) else shutil.which(name)
        if path and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError("no Chrome or Chromium found (looked for: "
                            + ", ".join([asked] if asked else CANDIDATES)
                            + "); install one or pass --chrome PATH")


class _WebSocket:
    """A client WebSocket (RFC 6455) for text frames, enough for the DevTools protocol."""

    def __init__(self, url: str, timeout_s: float):
        assert url.startswith("ws://"), url
        hostport, _, path = url[5:].partition("/")
        host, port = hostport.rsplit(":", 1)
        self.sock = socket.create_connection((host, int(port)), timeout=timeout_s)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                           "Sec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("DevTools closed the connection during the handshake")
            buf += chunk
        head, _, self.rest = buf.partition(b"\r\n\r\n")
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise ConnectionError(f"DevTools refused the WebSocket: {head[:200]!r}")

    def _exact(self, n: int) -> bytes:
        out, self.rest = self.rest[:n], self.rest[n:]
        while len(out) < n:
            chunk = self.sock.recv(max(65536, n - len(out)))
            if not chunk:
                raise ConnectionError("DevTools closed the connection")
            out += chunk
        self.rest = out[n:] + self.rest
        return out[:n]

    def send(self, text: str) -> None:
        data = text.encode()
        n = len(data)
        head = bytearray([0x81])
        if n < 126:
            head.append(0x80 | n)
        elif n < 65536:
            head += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack(">Q", n)
        mask = os.urandom(4)
        self.sock.sendall(bytes(head) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def recv(self) -> str:
        message = b""
        while True:
            b0, b1 = self._exact(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._exact(8))[0]
            payload = self._exact(n)
            opcode = b0 & 0x0F
            if opcode == 8:
                raise ConnectionError("DevTools sent a close frame")
            if opcode in (9, 10):           # ping, pong
                continue
            message += payload
            if b0 & 0x80:
                return message.decode()


class Chrome:
    """One headless browser with one page.

    Parameters
    ----------
    chrome : str, optional
        Browser binary (:func:`find_chrome` decides when None).
    width, height : int
        Window size in CSS pixels.
    no_sandbox : bool
        Pass ``--no-sandbox``: for a CI runner whose kernel refuses the
        browser's sandbox. The page loaded is the workbench on 127.0.0.1.
    timeout_s : float
        Longest wait for one DevTools answer, unless a call gives its own;
        a call not answered by then raises TimeoutError.
    """

    def __init__(self, chrome: Optional[str] = None, width: int = 1400, height: int = 1000,
                 no_sandbox: bool = False, timeout_s: float = 120.0):
        self.binary = find_chrome(chrome)
        self.profile = tempfile.mkdtemp(prefix="ptm_cdp_")
        args = [self.binary, "--headless=new", "--remote-debugging-port=0",
                f"--user-data-dir={self.profile}", "--no-first-run", "--no-default-browser-check",
                f"--window-size={width},{height}", "--hide-scrollbars",
                "--force-device-scale-factor=1",
                # No GPU: WebGL (the Run page draws the mesh with it) in software, SwiftShader
                "--disable-gpu", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                # Nothing outside the page: no keychain (macOS asks for one the profile lacks,
                # and the page never loads when no one can answer), no updates, no sync
                "--use-mock-keychain", "--password-store=basic", "--disable-background-networking",
                "--disable-component-update", "--disable-sync"]
        if no_sandbox:
            args.append("--no-sandbox")
        args.append("about:blank")
        if platform.system() == "Darwin" and shutil.which("taskpolicy"):
            args = ["taskpolicy", "-b"] + args        # background priority on a shared Mac
        # The browser's own messages go to a file: a pipe nobody reads could fill and stop it
        self.log = Path(self.profile) / "chrome_stderr.txt"
        with open(self.log, "wb") as err:
            self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=err)
        self.events: List[dict] = []
        self.next_id = 0
        self.timeout_s = timeout_s
        try:
            self.ws = _WebSocket(self._page_url(), timeout_s)
            for domain in ("Runtime", "Page", "Log"):
                self.call(f"{domain}.enable")
        except BaseException:
            self.close()
            raise

    def _page_url(self, wait_s: float = 30.0) -> str:
        """The page target's WebSocket URL, once the browser has written its port."""
        port_file = Path(self.profile) / "DevToolsActivePort"
        deadline = time.time() + wait_s
        last = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                err = self.log.read_text(errors="replace")[-2000:]
                raise RuntimeError(f"{self.binary} exited ({self.proc.returncode}) before "
                                   f"DevTools started:\n{err}")
            try:
                port = int(port_file.read_text().split()[0])
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=5) as r:
                    targets = json.load(r)
                return next(t for t in targets if t["type"] == "page")["webSocketDebuggerUrl"]
            except (OSError, ValueError, IndexError, StopIteration) as exc:
                last = exc
                time.sleep(0.2)
        raise TimeoutError(f"DevTools of {self.binary} not reachable after {wait_s:g} s: {last!r}")

    def version(self) -> str:
        """The browser's product string (``Browser.getVersion``)."""
        return self.call("Browser.getVersion")["product"]

    def call(self, method: str, timeout_s: Optional[float] = None, **params):
        """Send one command and return its result; events received meanwhile are kept.

        Raises TimeoutError when no answer comes within ``timeout_s`` (default:
        the browser's), events or not.
        """
        self.next_id += 1
        mid = self.next_id
        deadline = time.time() + (self.timeout_s if timeout_s is None else timeout_s)
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            left = deadline - time.time()
            try:
                if left <= 0:
                    raise socket.timeout()
                self.ws.sock.settimeout(left)
                msg = json.loads(self.ws.recv())
            except socket.timeout:
                raise TimeoutError(f"{method}: no answer from the browser in "
                                   f"{self.timeout_s if timeout_s is None else timeout_s:g} s") from None
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
            if "method" in msg:
                self.events.append(msg)

    def navigate(self, url: str) -> None:
        self.call("Page.navigate", url=url)

    def evaluate(self, js: str, timeout_s: float = 60.0):
        """Value of a JavaScript expression (a promise is awaited). A thrown error raises."""
        r = self.call("Runtime.evaluate", timeout_s=timeout_s + 30, expression=js,
                      awaitPromise=True, returnByValue=True, timeout=int(timeout_s * 1000))
        if "exceptionDetails" in r:
            raise RuntimeError(json.dumps(r["exceptionDetails"])[:2000])
        return r["result"].get("value")

    def wait_for(self, js: str, timeout_s: float, poll_s: float = 0.25, fail_js: str = "") -> None:
        """Poll until ``js`` is truthy. Raises TimeoutError, or AssertionError once ``fail_js`` is."""
        deadline = time.time() + timeout_s
        while True:
            try:
                if self.evaluate(js):
                    return
                if fail_js and self.evaluate(fail_js):
                    raise AssertionError(f"gave up waiting for {js}: {fail_js} holds")
            except RuntimeError:
                pass                                  # the page is loading: ask again
            if time.time() > deadline:
                raise TimeoutError(f"not true after {timeout_s:g} s: {js}")
            time.sleep(poll_s)

    def screenshot(self, path) -> None:
        r = self.call("Page.captureScreenshot", format="png")
        Path(path).write_bytes(base64.b64decode(r["data"]))

    def console(self) -> List[dict]:
        """``[{"level", "text"}]`` of every console call, uncaught exception and log entry so far.

        One short call first collects the events sent since the last call; a
        browser that does not answer it leaves the list as received so far.
        """
        try:
            self.evaluate("0", timeout_s=5)
        except (RuntimeError, OSError):              # TimeoutError and ConnectionError included
            pass
        out = []
        for e in self.events:
            method, p = e.get("method"), e.get("params", {})
            if method == "Runtime.consoleAPICalled":
                text = " ".join(str(a.get("value", a.get("description", ""))) for a in p["args"])
                out.append({"level": p["type"], "text": text})
            elif method == "Runtime.exceptionThrown":
                d = p["exceptionDetails"]
                text = (d.get("exception") or {}).get("description") or d.get("text", "")
                out.append({"level": "exception", "text": f"{text} ({d.get('url', '')}:"
                                                          f"{d.get('lineNumber', '?')})"})
            elif method == "Log.entryAdded":
                entry = p["entry"]
                out.append({"level": entry["level"],
                            "text": f"{entry['text']} {entry.get('url', '')}".strip()})
        return out

    def errors(self, messages: Optional[List[dict]] = None) -> List[dict]:
        """The entries of ``messages`` (default :meth:`console`) that are errors or uncaught exceptions."""
        return [m for m in (self.console() if messages is None else messages)
                if m["level"] in ERROR_TYPES + ("exception",)]

    def close(self) -> None:
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except Exception:                             # noqa: BLE001 (best effort, then kill)
            self.proc.kill()
        shutil.rmtree(self.profile, ignore_errors=True)


if __name__ == "__main__":                            # print the browser found and its version
    c = Chrome(no_sandbox="--no-sandbox" in sys.argv)
    try:
        print(c.binary, c.version())
    finally:
        c.close()
