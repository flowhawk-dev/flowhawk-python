# Remote-control client: polls the control plane's OpAMP endpoint (JSON over HTTP) and
# applies the returned config. Never raises into the host app; until a config arrives the
# SDK keeps everything and tags nothing, but still applies the default redaction.
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Optional

from .config import parse_remote_config
from .state import Applied, get_applied, set_applied, stats

SDK_ID = "flowhawk-python/0.2.1"


def auth_headers(api_key: Optional[str]) -> dict:
    """The ingest key as the bearer token, for /v1/opamp and the OTLP exports; nothing without a key (local dev mode)."""
    return {"authorization": f"Bearer {api_key}"} if api_key else {}


def insecure_control_url(url: str, api_key: Optional[str], allow: Optional[bool] = None) -> Optional[str]:
    """Why the ingest key must not go to this control URL, or None when it may: plain http sends it in the
    clear, so it is allowed only to this machine (localhost, 127.x, ::1) or with
    FLOWHAWK_ALLOW_INSECURE_CONTROL_URL=true (a private network). Without a key nothing secret is sent."""
    if allow is None:
        allow = os.environ.get("FLOWHAWK_ALLOW_INSECURE_CONTROL_URL") == "true"
    if not api_key or allow:
        return None
    u = urllib.parse.urlsplit(url)
    if u.scheme == "https":
        return None
    host = (u.hostname or "").strip("[]")
    if u.scheme == "http" and (host == "localhost" or host.endswith(".localhost") or host == "::1" or host.startswith("127.")):
        return None
    origin = f"{u.scheme}://{u.netloc}" if u.scheme else url
    return (
        f"refusing to send the ingest key to {origin} over plain http: use https, "
        "or set FLOWHAWK_ALLOW_INSECURE_CONTROL_URL=true on a private network"
    )


def plain_http_key_warning(endpoint: str, api_key: Optional[str], allow: Optional[bool] = None) -> Optional[str]:
    """A warning when telemetry carries the ingest key over plain http to another machine, or None. Unlike the
    control URL this is not refused: a collector on the team's own network often listens on plain http. The same
    check as insecure_control_url, and FLOWHAWK_ALLOW_INSECURE_CONTROL_URL=true silences it."""
    u = urllib.parse.urlsplit(endpoint)
    if u.scheme != "http" or not insecure_control_url(endpoint, api_key, allow):
        return None
    return (
        f"sending the ingest key to http://{u.netloc} over plain http, where anyone on the network can read it: "
        "use https, or set FLOWHAWK_ALLOW_INSECURE_CONTROL_URL=true if this is a collector on your private network"
    )


def _suppressed() -> Any:
    # The SDK's own traffic must not be traced (urllib is not instrumented, but be safe).
    try:
        from opentelemetry.instrumentation.utils import suppress_instrumentation

        return suppress_instrumentation()
    except Exception:
        import contextlib

        return contextlib.nullcontext()


class ControlClient:
    def __init__(self, url: str, service: str, version: Optional[str] = None, api_key: Optional[str] = None) -> None:
        self._url = url.rstrip("/")
        self._api_key = api_key
        self._service = service
        self._version = version
        self._uid = str(uuid.uuid4())
        self._seq = 0
        self._stop = threading.Event()
        self._last_warn = 0.0
        self._failures = 0
        self._status: Optional[dict] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        insecure = insecure_control_url(self._url, self._api_key)
        if insecure:
            self._warn(f"{insecure}; remote config is off")
            return
        self._thread = threading.Thread(target=self._run, name="flowhawk-control", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            nxt: float = 5
            try:
                nxt = self.poll() or nxt
                self._failures = 0
            except Exception as e:  # noqa: BLE001 - nothing may escape into the host app
                # Server gone: the last config stays applied (its redaction with it) until it returns. Dropping it would
                # export what the workspace's own redact and drop rules remove; only the defaults apply without a config.
                self._failures += 1
                self._warn(f"control plane unreachable at {self._url}: {e}")
            self._stop.wait(max(1, nxt))

    def poll(self) -> Optional[float]:
        self._seq += 1
        description: dict[str, Any] = {"service": self._service, "sdk": SDK_ID}
        if self._version is not None:
            description["version"] = self._version
        body: dict[str, Any] = {
            "instance_uid": self._uid,
            "sequence_num": self._seq,
            "agent_description": description,
            "health": {"healthy": True, "spans_exported": stats.kept, "spans_dropped": stats.dropped},
        }
        if self._status is not None:
            body["remote_config_status"] = self._status
        headers = {"content-type": "application/json", **auth_headers(self._api_key)}
        req = urllib.request.Request(f"{self._url}/v1/opamp", data=json.dumps(body).encode(), headers=headers, method="POST")
        # urlopen raises HTTPError on a non-2xx answer.
        try:
            with _suppressed(), urllib.request.urlopen(req, timeout=3) as res:
                msg = json.loads(res.read() or b"{}")
        except urllib.error.HTTPError as e:
            if e.code == 401:
                hint = "the ingest key was rejected" if self._api_key else "set FLOWHAWK_API_KEY to a workspace ingest key"
                raise RuntimeError(f"HTTP 401: {hint}") from None
            raise
        rc = msg.get("remote_config")
        cur = get_applied()
        if rc and rc.get("config_hash") != (cur.hash if cur else None):
            h = rc["config_hash"]
            try:
                set_applied(Applied(h, parse_remote_config(rc.get("config"))))
                self._status = {"last_remote_config_hash": h, "status": "APPLIED"}
            except Exception as e:  # noqa: BLE001
                # Keep the previous config; report the failure on the next poll.
                self._status = {"last_remote_config_hash": h, "status": "FAILED", "error_message": str(e)[:500]}
                self._warn(f"rejected remote config {h}: {e}")
        interval = msg.get("poll_interval_s")
        return interval if isinstance(interval, (int, float)) and not isinstance(interval, bool) else None

    def _warn(self, text: str) -> None:
        """At most one warning per minute."""
        now = time.monotonic()
        if self._last_warn and now - self._last_warn < 60:
            return
        self._last_warn = now
        try:
            print(f"[flowhawk-sdk] {text}", file=sys.stderr)
        except Exception:
            pass
