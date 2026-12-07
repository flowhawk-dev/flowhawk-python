# flowhawk-sdk: the OpenTelemetry Python SDK plus business-flow tagging and remote-controlled
# collection; the Python twin of @flowhawk/sdk-node. Usage, before the web framework is imported:
#   import flowhawk_sdk; flowhawk_sdk.init(service="recommendations")
from __future__ import annotations

import atexit
import logging
import os
import socket
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

from opentelemetry import _logs, metrics, trace
from opentelemetry.context import Context
from opentelemetry.propagate import set_global_textmap
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from .control import SDK_ID, ControlClient, auth_headers, plain_http_key_warning
from .llm import LlmCall, LlmResult, trace_llm
from .errors import install_uncaught_hooks, uninstall_uncaught_hooks
from .instrument import instrument_installed
from .logger import _set_logger, logger, logging_handler
from .app_metrics import count, gauge, histogram, up_down
from .runtime import start_runtime_metrics
from .state import get_applied
from .tagging import ENTRY, FLOW, STEP, BusinessBaggagePropagator, FlowTagger, SAMPLER, request_span, set_code_skip
from .tail import TailSampler
from .sentry import SentryTracePropagator
from .sqlcomment import instrument_psycopg, instrument_sqlalchemy, set_sql_comments, sql_comment, tag_sql

__all__ = ["init", "shutdown", "current_config", "with_step", "logger", "trace_llm", "LlmCall", "LlmResult", "SDK_ID", "count", "histogram", "up_down", "gauge", "tag_sql", "sql_comment", "set_customer", "record_error"]

# Fine buckets so the platform's p95 from this histogram is close to the true one (same as the Node SDK).
STEP_BUCKETS = [2, 5, 10, 15, 25, 40, 60, 80, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 7500, 10000, 20000, 30000, 60000, 120000, 300000, 600000, 1800000, 3600000, 7200000, 14400000, 43200000, 86400000]


@dataclass
class _Instruments:
    duration: Any
    requests: Any
    elapsed: Any = None


_lock = threading.Lock()
_started = False
_parts: dict[str, Any] = {}
_instruments: Optional[_Instruments] = None


def _delta_temporality() -> dict:
    # Delta temporality: each export carries only its interval, so the platform's rollups can sum
    # rows (what OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE=delta selects).
    from opentelemetry.sdk.metrics import Counter, Histogram, ObservableCounter, ObservableGauge, ObservableUpDownCounter, UpDownCounter
    from opentelemetry.sdk.metrics.export import AggregationTemporality as T

    return {
        Counter: T.DELTA,
        Histogram: T.DELTA,
        ObservableCounter: T.DELTA,
        UpDownCounter: T.CUMULATIVE,
        ObservableUpDownCounter: T.CUMULATIVE,
        ObservableGauge: T.CUMULATIVE,
    }


def _make_instruments(meter: Any) -> _Instruments:
    return _Instruments(
        duration=meter.create_histogram(
            "business.step.duration",
            unit="ms",
            description="Duration of business step entries",
            explicit_bucket_boundaries_advisory=STEP_BUCKETS,
        ),
        requests=meter.create_counter("business.step.requests", description="Business step entries"),
        # A step entry that continued a flow from another service or a queue: the time since the flow's first step started.
        elapsed=meter.create_histogram(
            "business.flow.elapsed",
            unit="ms",
            description="Time from a flow's start to the end of a later step",
            explicit_bucket_boundaries_advisory=STEP_BUCKETS,
        ),
    )


def init(
    service: str,
    version: Optional[str] = None,
    environment: Optional[str] = None,
    endpoint: Optional[str] = None,
    control_url: Optional[str] = None,
    instrument: bool = True,
    api_key: Optional[str] = None,
    code_skip: Optional[list[str]] = None,
    sql_comments: Optional[bool] = None,
    instrumentations: Optional[list[str]] = None,
    console_logs: Optional[bool] = None,
) -> None:
    """Starts tracing, metrics, logs and remote control. Call once, before importing Flask.

    code_skip: path fragments of your own query helpers, skipped when recording where a query is
    called; default FLOWHAWK_CODE_SKIP (comma separated).
    sql_comments: SQL comment tags (flow, step, service, and traceparent on sampled traces) on queries
    sent through psycopg 3 or SQLAlchemy, and from tag_sql(); default on, FLOWHAWK_SQL_COMMENTS=off
    turns them off.
    instrumentations: names of the OpenTelemetry instrumentations to load (fastapi, django, psycopg, celery, ...);
    default every one whose library the app has. OTEL_PYTHON_DISABLED_INSTRUMENTATIONS still turns one off.
    console_logs: export records from the standard logging module; default on, FLOWHAWK_CONSOLE_LOGS=off turns it off.
    """
    global _started, _instruments
    with _lock:
        if _started:
            return
        _started = True
    set_code_skip(code_skip if code_skip is not None else os.environ.get("FLOWHAWK_CODE_SKIP", "").split(","))

    from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    try:  # opentelemetry-sdk 1.46 renamed sdk._logs to sdk.logs
        from opentelemetry.sdk.logs import LoggerProvider
        from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
    except ImportError:
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

    version = version or os.environ.get("FLOWHAWK_SERVICE_VERSION") or "0.0.0"
    environment = environment or os.environ.get("FLOWHAWK_ENVIRONMENT") or os.environ.get("NODE_ENV") or "development"
    endpoint = (endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "http://localhost:4318").rstrip("/")
    # host.name as the Node SDK's host detector sets it (OTEL_RESOURCE_ATTRIBUTES still wins): host metrics reach
    # the services on a host by it.
    resource = Resource({"host.name": socket.gethostname()}).merge(
        Resource.create({"service.name": service, "service.version": version, "deployment.environment": environment})
    )

    api_key = api_key or os.environ.get("FLOWHAWK_API_KEY") or None
    headers = auth_headers(api_key)
    plain = plain_http_key_warning(endpoint, api_key)
    if plain:
        logging.getLogger("flowhawk").warning("[flowhawk] %s", plain)

    # Record every request, even when the caller didn't sample it; the tail sampler decides what is kept.
    tp = TracerProvider(resource=resource, sampler=SAMPLER)
    # Tagging runs first so the tail decision sees business.flow.
    tp.add_span_processor(FlowTagger(service, lambda: _instruments))
    tp.add_span_processor(TailSampler(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces", headers=headers))))
    trace.set_tracer_provider(tp)

    reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(endpoint=f"{endpoint}/v1/metrics", headers=headers, preferred_temporality=_delta_temporality()),
        export_interval_millis=15_000,
    )
    mp = MeterProvider(resource=resource, metric_readers=[reader])
    metrics.set_meter_provider(mp)

    lp = LoggerProvider(resource=resource)
    lp.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter(endpoint=f"{endpoint}/v1/logs", headers=headers)))
    _logs.set_logger_provider(lp)
    _set_logger(service, lp)
    if console_logs is None:
        console_logs = os.environ.get("FLOWHAWK_CONSOLE_LOGS") != "off"
    handler = logging_handler(lp) if console_logs else None
    if handler is not None:
        logging.getLogger().addHandler(handler)
    install_uncaught_hooks(lp)

    # Sentry first, so a traceparent sent too wins (mobile apps send sentry-trace).
    set_global_textmap(CompositePropagator([SentryTracePropagator(), TraceContextTextMapPropagator(), BusinessBaggagePropagator()]))

    _instruments = _make_instruments(mp.get_meter("flowhawk-sdk"))
    start_runtime_metrics(service)

    if instrument:
        instrument_installed(instrumentations)
    if sql_comments is None:
        sql_comments = os.environ.get("FLOWHAWK_SQL_COMMENTS") != "off"
    set_sql_comments(sql_comments, service)
    if sql_comments:
        instrument_psycopg()
        instrument_sqlalchemy()

    control = ControlClient(
        control_url or os.environ.get("FLOWHAWK_CONTROL_URL") or "http://localhost:4000",
        service,
        version,
        api_key,
    )
    control.start()
    _parts.update(tp=tp, mp=mp, lp=lp, handler=handler, control=control)
    atexit.register(shutdown)


def shutdown() -> None:
    """Flushes and stops telemetry. Safe to call more than once."""
    global _instruments
    parts = dict(_parts)
    _parts.clear()
    _instruments = None
    if not parts:
        return
    parts["control"].stop()
    uninstall_uncaught_hooks()
    if parts["handler"] is not None:
        logging.getLogger().removeHandler(parts["handler"])
    for k in ("tp", "mp", "lp"):
        try:
            parts[k].shutdown()
        except Exception:
            pass


def current_config() -> Optional[dict]:
    """The remote config currently applied as {"hash", "config"}, or None before the first one arrives."""
    a = get_applied()
    return {"hash": a.hash, "config": a.config} if a else None


CUSTOMER = "user.id"


def set_customer(customer_id: Any) -> bool:
    """
    Names the customer the running request is for (a user, an account, a tenant: whatever your app calls one), as
    user.id on the request's span. Their page then lists this request, and an issue counts them among the people it
    hit. Send an id, not an email address or a name. Returns False when no request is running or the id is empty.
    """
    span = request_span()
    cid = "" if customer_id is None else str(customer_id).strip()
    if span is None or not cid or not span.is_recording():
        return False
    span.set_attribute(CUSTOMER, cid)
    active = trace.get_current_span()
    if active is not span and active.is_recording():
        active.set_attribute(CUSTOMER, cid)
    return True


def record_error(error: BaseException) -> bool:
    """
    Records an exception your code caught and handled (so nothing re-raised it) on the running request: it becomes an
    issue with its stack trace, and the request counts as failed. Returns False when no request is running.
    """
    span = request_span()
    if span is None or not span.is_recording() or not isinstance(error, BaseException):
        return False
    span.record_exception(error)
    span.set_status(trace.Status(trace.StatusCode.ERROR, str(error)))
    return True


@contextmanager
def with_step(flow: str, step: str, span_name: Optional[str] = None) -> Iterator[Any]:
    """
    Runs a background job as a business step entry: a new root span with business.* set.
    An exception marks the span as an error and propagates.
    """
    tracer = trace.get_tracer("flowhawk-sdk")
    with tracer.start_as_current_span(span_name or step, context=Context(), attributes={FLOW: flow, STEP: step, ENTRY: "true"}) as span:
        yield span
