# App metrics (named app_metrics so it does not shadow opentelemetry.metrics in the package) with flow context: count(), histogram(), up_down() and gauge() over the OpenTelemetry Meter API;
# the Python twin of metrics.ts in @flowhawk/sdk-node. Recorded inside a request, a point gets business.flow and
# business.step from the active span. The catalog's label allowlist (metrics/*.yaml) is applied before recording,
# so labels nobody declared never create series.
from __future__ import annotations

import threading
from typing import Any, Callable, Iterable, Optional, Union

from opentelemetry import metrics

from .state import _UNSET, _cfg, policy_for
from .match import FlowStep
from .tagging import FLOW, STEP, flow_of_context

Labels = dict[str, Union[str, int, float, bool]]

_lock = threading.Lock()
_instruments: dict[tuple[str, str], Any] = {}


def point_labels(name: str, labels: Optional[Labels], flow: Optional[FlowStep], cfg: Any = _UNSET) -> Optional[dict]:
    """The labels a point is recorded with, or None when the metric is turned off in the catalog or the flow's
    policy has custom metrics off."""
    c = _cfg(cfg)
    if name in (((c or {}).get("metrics") or {}).get("drop") or []):
        return None
    labels = labels or {}
    fs = FlowStep(str(labels[FLOW]), str(labels.get(STEP, ""))) if labels.get(FLOW) is not None else flow
    if fs:
        p = policy_for(fs.flow, c)
        if p and p.get("metrics", {}).get("custom") is False:
            return None
    keep = ((c or {}).get("metrics") or {}).get("keep", {}).get(name)
    out = {k: v for k, v in labels.items() if k not in (FLOW, STEP) and (keep is None or k in keep)}
    if fs:
        out[FLOW] = fs.flow
        if fs.step:
            out[STEP] = fs.step
    return out


def _instrument(kind: str, name: str, unit: str, description: str) -> Any:
    key = (kind, name)
    with _lock:
        inst = _instruments.get(key)
        if inst is None:
            meter = metrics.get_meter("flowhawk-app")
            make = {"counter": meter.create_counter, "histogram": meter.create_histogram, "updown": meter.create_up_down_counter}[kind]
            inst = _instruments[key] = make(name, unit=unit, description=description)
        return inst


def count(name: str, value: float = 1, labels: Optional[Labels] = None, unit: str = "", description: str = "") -> None:
    """Adds to a counter (orders placed, emails sent). Inside a request it carries the request's flow and step."""
    attrs = point_labels(name, labels, flow_of_context())
    if attrs is not None:
        _instrument("counter", name, unit, description).add(value, attrs)


def histogram(name: str, value: float, labels: Optional[Labels] = None, unit: str = "", description: str = "") -> None:
    """Records a distribution (render time, basket size)."""
    attrs = point_labels(name, labels, flow_of_context())
    if attrs is not None:
        _instrument("histogram", name, unit, description).record(value, attrs)


def up_down(name: str, delta: float, labels: Optional[Labels] = None, unit: str = "", description: str = "") -> None:
    """Moves a value up or down (items in a queue, open connections)."""
    attrs = point_labels(name, labels, flow_of_context())
    if attrs is not None:
        _instrument("updown", name, unit, description).add(delta, attrs)


Reading = Union[float, Iterable[tuple[float, Labels]]]


def gauge(name: str, read: Callable[[], Reading], labels: Optional[Labels] = None, unit: str = "", description: str = "") -> Any:
    """
    Reports a value read on each export (queue depth, pool usage): a number, or (value, labels) pairs. Read outside
    any request, so it reaches flows through the service unless the labels name a flow. Returns the instrument.
    """
    from opentelemetry.metrics import CallbackOptions, Observation

    def cb(_: CallbackOptions) -> Iterable[Observation]:
        try:
            r = read()
        except Exception:
            return []
        points = [(r, labels or {})] if isinstance(r, (int, float)) else [(v, {**(labels or {}), **pl}) for v, pl in r]
        out = []
        for v, pl in points:
            attrs = point_labels(name, pl, None)
            if attrs is not None:
                out.append(Observation(v, attrs))
        return out

    return metrics.get_meter("flowhawk-app").create_observable_gauge(name, callbacks=[cb], unit=unit, description=description)
