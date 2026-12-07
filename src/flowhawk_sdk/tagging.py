# Business-flow tagging: which flow and step every span belongs to.
# A span inherits business.flow/business.step from its parent span (same process) or from
# baggage (another process). A span that inherits nothing and matches a step itself is an entry
# (business.entry="true"), and so is a server request or queue consumer that inherits a flow and matches a later step
# of it (handoff_step: the flow moved on to another service). Entries get the step metrics; an entry that continued a
# flow also records the time since the flow started (business.flow.elapsed), the flow's end-to-end time so far.
from __future__ import annotations

import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional

from opentelemetry import baggage, trace
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.context import Context, get_current
from opentelemetry.propagators.textmap import CarrierT, Getter, Setter, TextMapPropagator, default_getter, default_setter
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import SpanKind, StatusCode

from .match import FLOW_START, FlowStep, SpanFacts, entry_match, flow_elapsed_ms, handoff_step, match_step, parse_flow_start, step_failed
from .state import get_applied, policy_for

# Every span records, whatever the caller decided: with OpenTelemetry's default (parent-based) sampler a request whose
# caller sent `traceparent ...-00` records nothing, so a caller sampling 10% would hide 90% of this service's requests
# from the flow numbers. The tail sampler decides what is kept; step metrics count every request. Same in every SDK.
SAMPLER = ALWAYS_ON

FLOW = "business.flow"
STEP = "business.step"
ENTRY = "business.entry"

@dataclass(frozen=True)
class SpanFlow:
    """A span's flow and step, when the flow started (epoch ms, if known) and whether this span continued it into a new step."""

    flow: str
    step: str
    start: Optional[float] = None
    handoff: bool = False


# span id -> flow/step for spans still open in this process.
_open: dict[int, SpanFlow] = {}
# Recently ended spans: code keeps running in a span's context after the span ends, and logs and metrics
# written there still belong to the flow (same as the Node SDK).
_ended: "OrderedDict[int, SpanFlow]" = OrderedDict()
_ENDED_MAX = 10_000
_lock = threading.Lock()


# trace id -> the span that stands for the request in this process: its entry span when it has one, else the first
# span this process started for the trace (a server request, a consumer, a job). set_customer() and record_error()
# write there, because that is the span the customer page and the flow's failure count read. Same in every SDK.
_requests: dict[int, Span] = {}


def request_span(ctx: Optional[Context] = None) -> Optional[Span]:
    """The span that stands for the request running now, or the active span when this process started none."""
    span = trace.get_current_span(ctx if ctx is not None else get_current())
    sc = span.get_span_context()
    if not sc.is_valid:
        return None
    with _lock:
        found = _requests.get(sc.trace_id)
    return found if found is not None and found.is_recording() else span  # type: ignore[return-value]


def _remember_request(span: Span, entry: bool) -> None:
    local_root = span.parent is None or span.parent.is_remote
    if entry or local_root:
        with _lock:
            _requests[span.get_span_context().trace_id] = span


# Entry spans that ended without an error status but that their step's failWhen rules count as failed (a 402, an outcome
# the app set). The tail decision keeps them as errors and they are exported with an error status. Bounded like _ended.
_failed_by_rule: "OrderedDict[int, bool]" = OrderedDict()


def span_failed(span: ReadableSpan) -> bool:
    """A span is failed when marked as an error, or when its step's rules failed it."""
    if span.status.status_code == StatusCode.ERROR:
        return True
    with _lock:
        return span.context.span_id in _failed_by_rule


def flow_of_span(span_id: Optional[int]) -> Optional[SpanFlow]:
    if not span_id:
        return None
    with _lock:
        return _open.get(span_id) or _ended.get(span_id)


def flow_of_context(ctx: Optional[Context] = None) -> Optional[SpanFlow]:
    """Flow/step of the active span in a context (used by the logger and the propagator)."""
    sc = trace.get_current_span(ctx if ctx is not None else get_current()).get_span_context()
    return flow_of_span(sc.span_id if sc.is_valid else None)


def _from_baggage(ctx: Optional[Context]) -> Optional[SpanFlow]:
    flow = baggage.get_baggage(FLOW, ctx)
    step = baggage.get_baggage(STEP, ctx)
    if not flow or not step:
        return None
    start = baggage.get_baggage(FLOW_START, ctx)
    return SpanFlow(str(flow), str(step), parse_flow_start(str(start) if start else None, int(time.time() * 1000)))


def _str(v: Any) -> Optional[str]:
    return v if isinstance(v, str) and v else None


def span_facts(name: str, attributes: Any, service: str) -> SpanFacts:
    """Facts for match_step from a span's start-time attributes."""
    a = attributes or {}
    method = _str(a.get("http.request.method")) or _str(a.get("http.method"))
    path = _str(a.get("url.path")) or _str(a.get("http.target"))
    queue = _str(a.get("messaging.destination.name")) or _str(a.get("messaging.destination"))
    return SpanFacts(service=service, method=method, path=path.split("?")[0] if path is not None else None, span_name=name, queue=queue, attributes=string_attributes(a))


def string_attributes(a: Any) -> dict[str, str]:
    """Start-time attributes as strings for `where` matches: strings as they are, numbers and booleans printed like
    JavaScript (true, 3, 1.5), sequences left out."""
    out: dict[str, str] = {}
    for k, v in (a or {}).items():
        if isinstance(v, str):
            out[k] = v
        elif isinstance(v, bool):
            out[k] = "true" if v else "false"
        elif isinstance(v, int):
            out[k] = str(v)
        elif isinstance(v, float):
            out[k] = str(int(v)) if v.is_integer() else repr(v)
    return out


_KIND_NAME = {SpanKind.SERVER: "server", SpanKind.CLIENT: "client", SpanKind.PRODUCER: "producer", SpanKind.CONSUMER: "consumer", SpanKind.INTERNAL: "internal"}


def entry_kind(kind: SpanKind, has_parent: bool) -> bool:
    """Spans that may take every kind of match when they inherit no flow: a server request, a queue consumer, or a root
    internal span (a job, a CLI command, a pipeline run). Every SDK and the collector use the same rule (entry_match)."""
    return entry_match(_KIND_NAME.get(kind, "internal"), has_parent) == "all"


_code_skip: list[str] = []
_SDK_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/"


def set_code_skip(paths: list[str]) -> None:
    """Path fragments of the app's own query helpers, skipped when picking a query's code location (FLOWHAWK_CODE_SKIP)."""
    global _code_skip
    _code_skip = [p.strip() for p in paths if p.strip()]


def app_frames(frame: Any = None, cwd: Optional[str] = None, max_frames: int = 3) -> list[tuple[str, int]]:
    """Up to max_frames stack frames in the app's own code (not the stdlib, dependencies or this SDK), innermost first, relative to the app root."""
    root = (cwd or os.getcwd()).replace("\\", "/").rstrip("/") + "/"
    out: list[tuple[str, int]] = []
    f = frame or sys._getframe(1)
    while f is not None and len(out) < max_frames:
        file = f.f_code.co_filename.replace("\\", "/")
        skip = (
            file.startswith("<")
            or "/site-packages/" in file
            or "/dist-packages/" in file
            or file.startswith(_SDK_DIR)
            or file.startswith(sys.prefix.replace("\\", "/") + "/lib/")
            or file.startswith(sys.base_prefix.replace("\\", "/") + "/lib/")
        )
        if not skip:
            out.append((file[len(root):] if file.startswith(root) else file, f.f_lineno))
        f = f.f_back
    return out


def pick_frame(frames: list[tuple[str, int]]) -> Optional[tuple[str, int]]:
    """The innermost frame outside the skipped helpers, or the innermost frame when all are skipped."""
    for fr in frames:
        if not any(p in fr[0] for p in _code_skip):
            return fr
    return frames[0] if frames else None


class FlowTagger(SpanProcessor):
    def __init__(self, service: str, instruments: Callable[[], Any]) -> None:
        self._service = service
        self._instruments = instruments

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        span_id = span.get_span_context().span_id
        attrs = span.attributes or {}
        if span.kind == SpanKind.CLIENT and (attrs.get("db.system") or attrs.get("db.system.name")) and not attrs.get("code.file.path"):
            frames = app_frames()
            at = pick_frame(frames)
            if at:
                span.set_attribute("code.file.path", at[0])
                span.set_attribute("code.line.number", at[1])
                span.set_attribute("code.stacktrace", "\n".join(f"{f}:{n}" for f, n in frames))
        start_ms = (span.start_time or time.time_ns()) / 1e6
        inherited = flow_of_span(span.parent.span_id if span.parent else None) or _from_baggage(parent_context)
        if _str(attrs.get(FLOW)) and _str(attrs.get(STEP)):
            # Set explicitly (with_step): already an entry. It continues the flow it runs in when that is the same flow.
            cont = inherited is not None and inherited.flow == attrs[FLOW] and inherited.step != attrs[STEP] and inherited.start is not None
            with _lock:
                _open[span_id] = SpanFlow(attrs[FLOW], attrs[STEP], inherited.start if cont and inherited else start_ms, cont)
            _remember_request(span, True)
            return
        # Matching needs the business map; until a config arrives nothing is matched.
        applied = get_applied()
        bmap = applied.config["map"] if applied else None
        kind = _KIND_NAME.get(span.kind, "internal")
        fs: Optional[SpanFlow] = None
        entry = False
        if inherited:
            nxt = handoff_step(bmap, FlowStep(inherited.flow, inherited.step), kind, span_facts(span.name, attrs, self._service)) if bmap else None
            if nxt:
                fs = SpanFlow(nxt.flow, nxt.step, inherited.start, inherited.start is not None)
                entry = True
            else:
                fs = SpanFlow(inherited.flow, inherited.step, inherited.start)
        else:
            may = entry_match(kind, span.parent is not None) if bmap else "none"
            m = match_step(bmap, span_facts(span.name, attrs, self._service), may == "inner") if bmap and may != "none" else None
            if m:
                fs = SpanFlow(m.flow, m.step, start_ms)
                entry = True
        _remember_request(span, entry)
        if not fs:
            return
        span.set_attribute(FLOW, fs.flow)
        span.set_attribute(STEP, fs.step)
        if entry:
            span.set_attribute(ENTRY, "true")
        with _lock:
            _open[span_id] = fs

    def on_end(self, span: ReadableSpan) -> None:
        with _lock:
            held = _requests.get(span.context.trace_id)
            if held is not None and held.get_span_context().span_id == span.context.span_id:
                del _requests[span.context.trace_id]
            fs = _open.pop(span.context.span_id, None)
            if fs:
                _ended[span.context.span_id] = fs
                if len(_ended) > _ENDED_MAX:
                    _ended.popitem(last=False)
        attrs = span.attributes or {}
        if attrs.get(ENTRY) != "true":
            return
        flow = str(attrs.get(FLOW))
        step = str(attrs.get(STEP))
        error = span.status.status_code == StatusCode.ERROR
        applied = get_applied()
        failed = step_failed(applied.config["map"], FlowStep(flow, step), string_attributes(attrs), error) if applied else error
        if failed and not error:
            with _lock:
                _failed_by_rule[span.context.span_id] = True
                if len(_failed_by_rule) > _ENDED_MAX:
                    _failed_by_rule.popitem(last=False)
        p = policy_for(flow)
        if p and p["metrics"]["enabled"] is False:
            return
        ins = self._instruments()
        if not ins:
            return
        labels = {
            FLOW: flow,
            STEP: step,
            "status": "error" if failed else "ok",
        }
        ins.duration.record(((span.end_time or 0) - (span.start_time or 0)) / 1e6, labels)
        ins.requests.add(1, labels)
        elapsed = getattr(ins, "elapsed", None)
        if fs and fs.handoff and fs.start is not None and elapsed is not None:
            elapsed.record(flow_elapsed_ms(fs.start, (span.end_time or 0) / 1e6), labels)

    def shutdown(self) -> None:
        with _lock:
            _open.clear()
            _requests.clear()
            _ended.clear()
            _failed_by_rule.clear()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class BusinessBaggagePropagator(TextMapPropagator):
    """
    W3C baggage propagator that also writes business.flow/business.step for the current span,
    so the next service inherits the flow. Use it instead of (not next to) W3CBaggagePropagator.
    """

    def __init__(self) -> None:
        self._inner = W3CBaggagePropagator()

    def inject(self, carrier: CarrierT, context: Optional[Context] = None, setter: Setter[CarrierT] = default_setter) -> None:
        ctx = context if context is not None else get_current()
        fs = flow_of_context(ctx)
        if fs:
            ctx = baggage.set_baggage(FLOW, fs.flow, ctx)
            ctx = baggage.set_baggage(STEP, fs.step, ctx)
            ctx = baggage.set_baggage(FLOW_START, str(round(fs.start)), ctx) if fs.start is not None else baggage.remove_baggage(FLOW_START, ctx)
        self._inner.inject(carrier, ctx, setter)

    def extract(self, carrier: CarrierT, context: Optional[Context] = None, getter: Getter[CarrierT] = default_getter) -> Context:
        return self._inner.extract(carrier, context, getter)

    @property
    def fields(self) -> set[str]:
        return self._inner.fields
