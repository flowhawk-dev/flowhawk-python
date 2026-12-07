# Loads every OpenTelemetry instrumentation whose library the app has, as `opentelemetry-instrument` does:
# web frameworks (FastAPI, Django, Flask, Starlette, aiohttp), HTTP clients (requests, httpx, urllib3), databases
# (psycopg, psycopg2, SQLAlchemy, asyncpg, PyMySQL, mysqlclient, sqlite3, MongoDB, Redis), queues (Celery, Kafka,
# RabbitMQ, SQS) and gRPC. The SDK depends on the common instrumentation packages, so `pip install flowhawk-sdk` is
# enough; one for a library the app doesn't have is skipped silently.
from __future__ import annotations

import logging
import os
from typing import Any, Iterable, Optional

_log = logging.getLogger("flowhawk")

# Instrumentations the SDK does itself or that would change the app's behaviour: the logging one rewrites the log
# format and the SDK already exports logging records.
_SKIP = frozenset({"logging", "system_metrics"})

_loaded: dict[str, Any] = {}


def _name(n: str) -> str:
    return n.strip().lower().replace("-", "_")


def _disabled() -> set[str]:
    return {_name(n) for n in os.environ.get("OTEL_PYTHON_DISABLED_INSTRUMENTATIONS", "").split(",") if n.strip()}


def _entry_points() -> Iterable[Any]:
    from importlib.metadata import entry_points

    return entry_points(group="opentelemetry_instrumentor")


def instrument_installed(only: Optional[list[str]] = None, eps: Optional[Iterable[Any]] = None) -> list[str]:
    """Instruments every installed library (or only the named ones). Returns the names loaded. Never raises."""
    try:
        from opentelemetry.instrumentation.dependencies import get_dist_dependency_conflicts
    except Exception:  # opentelemetry-instrumentation missing: nothing to load
        return []
    wanted = {_name(n) for n in only} if only is not None else None
    disabled = _disabled()
    loaded: list[str] = []
    for ep in eps if eps is not None else _entry_points():
        name = _name(ep.name)
        if name in _loaded or name in disabled:
            continue
        if wanted is not None:
            if name not in wanted:
                continue
        elif name in _SKIP:
            continue
        try:
            dist = getattr(ep, "dist", None)
            # The library isn't installed (or is a version the instrumentation doesn't support): skip quietly.
            if dist is not None and get_dist_dependency_conflicts(dist) is not None:
                continue
            instrumentor = ep.load()()
            instrumentor.instrument(skip_dep_check=True)
            _loaded[name] = instrumentor
            loaded.append(name)
        except Exception as e:  # one broken instrumentation must not stop the others or the app
            _log.debug("[flowhawk] instrumentation %s: %s", ep.name, e)
    return loaded


def uninstrument_all() -> None:
    for name, instrumentor in list(_loaded.items()):
        try:
            instrumentor.uninstrument()
        except Exception:
            pass
        _loaded.pop(name, None)
