"""Continues traces started by Sentry's SDKs (the mobile SDKs, or a web app on @sentry/browser).

They send ``sentry-trace: <trace id>-<span id>[-<sampled>]`` instead of W3C traceparent. The trace ids are the
same 32-hex ids the server stores for Sentry events, so the phone's transaction and this service's spans join.
"""

from __future__ import annotations

import re
from typing import Optional

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.propagators.textmap import CarrierT, Getter, Setter, TextMapPropagator, default_getter
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

_SENTRY_TRACE = re.compile(r"^([0-9a-f]{32})-([0-9a-f]{16})(?:-([01]))?$")


def parse_sentry_trace(header: Optional[str]) -> Optional[tuple[str, str]]:
    """The (trace id, span id) of a sentry-trace header, or None (pinned by packages/schema/sentry-trace-vectors.json)."""
    m = _SENTRY_TRACE.match((header or "").strip().lower())
    if not m or set(m.group(1)) == {"0"} or set(m.group(2)) == {"0"}:
        return None
    return m.group(1), m.group(2)


class SentryTracePropagator(TextMapPropagator):
    """Extracts sentry-trace as the remote parent; list it before the W3C propagator so a traceparent sent too wins.

    The parent always counts as sampled: Flowhawk's sampling decides what is kept, not the app's tracesSampleRate.
    Injects nothing (outgoing calls carry traceparent).
    """

    def extract(self, carrier: CarrierT, context: Optional[Context] = None, getter: Getter = default_getter) -> Context:
        ctx = context if context is not None else Context()
        values = getter.get(carrier, "sentry-trace")
        ids = parse_sentry_trace(values[0] if values else None)
        if ids is None:
            return ctx
        sc = SpanContext(trace_id=int(ids[0], 16), span_id=int(ids[1], 16), is_remote=True, trace_flags=TraceFlags(TraceFlags.SAMPLED))
        return trace.set_span_in_context(NonRecordingSpan(sc), ctx)

    def inject(self, carrier: CarrierT, context: Optional[Context] = None, setter: Setter = None) -> None:  # type: ignore[assignment]
        return None

    @property
    def fields(self) -> set[str]:
        return set()
