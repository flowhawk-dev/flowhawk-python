# Per-process tail decision. Spans are buffered per trace until the trace's local root
# (no parent, or a remote parent) ends; then the whole trace is kept or dropped by the
# flow's collection policy and forwarded to the export processor. Same rules as the Node SDK.
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.trace import Status, StatusCode, format_trace_id

from .state import attribute_rules, get_applied, policy_for, rate_for, stats
from .tagging import FLOW, span_failed


def _parse_hex_prefix(s: str) -> float:
    # parseInt(s, 16): the longest hex prefix, NaN if there is none.
    n = 0
    seen = False
    for ch in s:
        d = "0123456789abcdef".find(ch.lower())
        if d < 0:
            break
        n = n * 16 + d
        seen = True
    return float(n) if seen else math.nan


def trace_hash(trace_id: Union[str, int]) -> float:
    """Deterministic position of a trace id in [0, 1): every service decides the same for a trace."""
    tid = format_trace_id(trace_id) if isinstance(trace_id, int) else trace_id
    # The low 52 bits of the (random) trace id; exact in a double.
    return _parse_hex_prefix(tid[-13:]) / 2**52


def js_round(x: float) -> int:
    """Math.round: halves round up (Python's round() rounds them to even)."""
    return math.floor(x + 0.5)


@dataclass(frozen=True)
class Decision:
    keep: bool
    reason: Optional[str] = None  # "error" | "slow" | "sampled" | "ai"
    sample_rate: int = 1


DROP = Decision(False)


def _duration_ms(s: ReadableSpan) -> float:
    return ((s.end_time or 0) - (s.start_time or 0)) / 1e6


def decide(trace_id: Union[str, int], spans: Sequence[ReadableSpan], root: Optional[ReadableSpan], policy: Optional[dict], rate: float) -> Decision:
    """The keep/drop decision for one trace. `policy` None means no config yet: keep everything."""
    if not policy:
        return Decision(True, "sampled", 1)
    t = policy["traces"]
    errored = any(span_failed(s) for s in spans)
    if not t["enabled"]:
        return Decision(True, "error", 1) if errored else DROP
    if errored and t["keepErrors"]:
        return Decision(True, "error", 1)
    slow = t.get("keepSlowerThanMs")
    if root is not None and slow is not None and _duration_ms(root) > slow:
        return Decision(True, "slow", 1)
    if rate > 0 and trace_hash(trace_id) < rate:
        return Decision(True, "sampled", max(1, js_round(1 / rate)))
    return DROP


_AI_OPS = {"execute_tool", "invoke_agent", "create_agent", "invoke_workflow"}
_AI_KINDS = {"tool", "agent", "workflow"}


def is_ai_span(s: ReadableSpan) -> bool:
    """Spans of an AI run: model calls, and an agent's tool calls and agent spans. They are small and carry the AI cost
    and the steps of an agent run, so each one is kept, at weight 1, whatever the trace's decision (same rule in every SDK)."""
    a = s.attributes or {}

    def get(k: str) -> str:
        v = a.get(k)
        return v if isinstance(v, str) else ""

    return bool(
        get("gen_ai.system") or get("gen_ai.provider.name") or get("gen_ai.tool.name") or get("ai.toolCall.name")
        or get("gen_ai.operation.name") in _AI_OPS or get("traceloop.span.kind") in _AI_KINDS
    )


def span_decision(span: ReadableSpan, d: Decision) -> Decision:
    """The decision for one span of a trace: the trace's, except that model calls are always kept at weight 1."""
    if not is_ai_span(span):
        return d
    return Decision(True, d.reason if d.keep else "ai", 1)


def finalize(span: ReadableSpan, policy: Optional[dict], d: Decision) -> ReadableSpan:
    """Applies a policy's attribute drop/redact (the default redaction without one) and the decision's tags to a copy of an ended span."""
    attributes = dict(span.attributes or {})
    attributes["SampleRate"] = str(d.sample_rate)
    attributes.pop("flowhawk.keep_reason", None)
    # With no config yet nothing was decided: no keep reason, so a collector with the config applies its rules.
    if policy is not None:
        attributes["flowhawk.keep_reason"] = d.reason or "sampled"
    drop, redact = attribute_rules(policy)  # the default redaction when there is no policy
    for k in drop:
        attributes.pop(k, None)
    for k in redact:
        if k in attributes:
            attributes[k] = "[redacted]"
    # Ended spans are immutable, so export a plain copy with the new attributes.
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=span.events,
        links=span.links,
        kind=span.kind,
        # A run its step's rules failed (failWhen) is exported as an error, so traces agree with the step metrics.
        status=Status(StatusCode.ERROR, "failed by the step's failWhen rule") if span.status.status_code != StatusCode.ERROR and span_failed(span) else span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def _is_local_root(s: ReadableSpan) -> bool:
    return s.parent is None or bool(s.parent.is_remote)


@dataclass
class _Pending:
    first_at: float
    spans: list = field(default_factory=list)


class TailSampler(SpanProcessor):
    def __init__(
        self,
        nxt: SpanProcessor,
        *,
        max_traces: int = 5000,
        max_spans_per_trace: int = 500,
        max_age_ms: float = 30_000,
        config: Optional[Callable[[], Optional[dict]]] = None,
        sweep: bool = True,
    ) -> None:
        self._next = nxt
        self._max_traces = max_traces
        self._max_spans = max_spans_per_trace
        self._max_age_s = max_age_ms / 1000
        self._config = config or (lambda: (a.config if (a := get_applied()) else None))
        self._pending: dict[int, _Pending] = {}  # dicts keep insertion order
        # Decisions already taken, for spans that end after their root (kept briefly).
        self._decided: dict[int, tuple[Decision, Optional[str], float]] = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        if sweep:
            threading.Thread(target=self._sweeper, name="flowhawk-tail-sweep", daemon=True).start()

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        self._next.on_start(span, parent_context=parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        out: list[tuple[list, Decision, Optional[str]]] = []
        with self._lock:
            tid = span.context.trace_id
            late = self._decided.get(tid)
            if late:
                out.append(([span], late[0], late[1]))
            else:
                p = self._pending.get(tid)
                if p is None:
                    if len(self._pending) >= self._max_traces:
                        oldest = next(iter(self._pending))
                        out.append(self._settle(oldest, None))
                    p = _Pending(time.monotonic())
                    self._pending[tid] = p
                p.spans.append(span)
                root = _is_local_root(span)
                if root or len(p.spans) >= self._max_spans:
                    out.append(self._settle(tid, span if root else None))
        for spans, d, flow in out:
            self._emit(spans, d, flow)

    def _settle(self, tid: int, root: Optional[ReadableSpan]) -> tuple[list, Decision, Optional[str]]:
        p = self._pending.pop(tid)
        cfg = self._config()
        src = root if root is not None else next((s for s in p.spans if (s.attributes or {}).get(FLOW)), None)
        flow_attr = (src.attributes or {}).get(FLOW) if src is not None else None
        flow = flow_attr if isinstance(flow_attr, str) else None
        d = decide(tid, p.spans, root, policy_for(flow, cfg), rate_for(flow, cfg))
        self._decided[tid] = (d, flow, time.monotonic())
        if len(self._decided) > self._max_traces * 4:
            self._decided.pop(next(iter(self._decided)))
        return p.spans, d, flow

    def _emit(self, spans: list, d: Decision, flow: Optional[str]) -> None:
        policy = policy_for(flow, self._config())
        for s in spans:
            sd = span_decision(s, d)
            if not sd.keep:
                stats.dropped += 1
                continue
            stats.kept += 1
            self._next.on_end(finalize(s, policy, sd))

    def _sweep(self) -> None:
        now = time.monotonic()
        out = []
        with self._lock:
            for tid in [t for t, p in self._pending.items() if now - p.first_at > self._max_age_s]:
                out.append(self._settle(tid, None))
            for tid in [t for t, x in self._decided.items() if now - x[2] > self._max_age_s]:
                del self._decided[tid]
        for spans, d, flow in out:
            self._emit(spans, d, flow)

    def _sweeper(self) -> None:
        while not self._stop.wait(1.0):
            try:
                self._sweep()
            except Exception:  # never take the host app down
                pass

    @property
    def buffered(self) -> int:
        """Number of traces currently buffered (tests)."""
        return len(self._pending)

    def _settle_all(self) -> None:
        with self._lock:
            out = [self._settle(t, None) for t in list(self._pending)]
        for spans, d, flow in out:
            self._emit(spans, d, flow)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        self._settle_all()
        return self._next.force_flush(timeout_millis)

    def shutdown(self) -> None:
        self._stop.set()
        self._settle_all()
        self._next.shutdown()
