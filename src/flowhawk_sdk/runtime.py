# Process metrics, the Python twin of runtime.ts in @flowhawk/sdk-node: the "standard" set is CPU and memory;
# "full" adds garbage collections and threads. The level comes from workspace.yaml (metrics.runtime, with
# per-service overrides) through the remote config and is read on every export.
from __future__ import annotations

import gc
import os
import threading
import time
from typing import Any, Iterable

from opentelemetry import metrics

from .state import _UNSET, _cfg


def runtime_level(service: str, cfg: Any = _UNSET) -> str:
    """The runtime level for a service. Standard until a config arrives."""
    m = (_cfg(cfg) or {}).get("metrics") or {}
    return (m.get("services", {}).get(service) or {}).get("runtime") or m.get("runtime") or "standard"


def _rss_bytes() -> float:
    try:
        with open("/proc/self/statm") as f:
            return float(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        import resource
        import sys

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(peak if sys.platform == "darwin" else peak * 1024)


def start_runtime_metrics(service: str) -> None:
    from opentelemetry.metrics import CallbackOptions, Observation

    meter = metrics.get_meter("flowhawk-runtime")
    cores = os.cpu_count() or 1
    last = {"cpu": time.process_time(), "at": time.monotonic()}

    def level_is(*levels: str) -> bool:
        return runtime_level(service) in levels

    def cpu(_: CallbackOptions) -> Iterable[Observation]:
        now_cpu, now = time.process_time(), time.monotonic()
        used, wall = now_cpu - last["cpu"], now - last["at"]
        last.update(cpu=now_cpu, at=now)
        return [Observation(used / wall / cores)] if wall > 0 and level_is("standard", "full") else []

    def rss(_: CallbackOptions) -> Iterable[Observation]:
        return [Observation(_rss_bytes())] if level_is("standard", "full") else []

    def collections(_: CallbackOptions) -> Iterable[Observation]:
        if not level_is("full"):
            return []
        return [Observation(s.get("collections", 0), {"generation": str(i)}) for i, s in enumerate(gc.get_stats())]

    def threads(_: CallbackOptions) -> Iterable[Observation]:
        return [Observation(threading.active_count())] if level_is("full") else []

    def unless_dropped(name: str, cb: Any) -> Any:
        """Skips a metric turned off in the catalog (metrics.drop in the remote config)."""

        def wrapped(o: CallbackOptions) -> Iterable[Observation]:
            obs = cb(o)
            cfg = _cfg(_UNSET) or {}
            return [] if name in ((cfg.get("metrics") or {}).get("drop") or []) else obs

        return wrapped

    meter.create_observable_gauge("process.cpu.utilization", callbacks=[unless_dropped("process.cpu.utilization", cpu)], unit="1", description="CPU time used by the process per second of wall time, divided by the available cores")
    meter.create_observable_gauge("process.memory.usage", callbacks=[unless_dropped("process.memory.usage", rss)], unit="By", description="Resident set size")
    meter.create_observable_counter("python.gc.collections", callbacks=[unless_dropped("python.gc.collections", collections)], description="Garbage collections per generation")
    meter.create_observable_gauge("python.threads", callbacks=[unless_dropped("python.threads", threads)], description="Live threads")
