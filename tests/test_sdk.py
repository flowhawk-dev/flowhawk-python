# Parity tests with packages/sdk-node/src/sdk.test.ts. Expected hash, SampleRate and route values
# were computed by running the Node functions (traceHash, Math.round, matches) with tsx.
import importlib
import re
import time
import logging

import pytest
from opentelemetry import baggage, trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags

import flowhawk_sdk.llm as llm_mod
from flowhawk_sdk.config import ConfigError, parse_remote_config
from flowhawk_sdk.llm import LlmResult, trace_llm
from flowhawk_sdk.logger import PolicyFilter
from flowhawk_sdk.match import SpanFacts, match_step, matches
from flowhawk_sdk.state import DEFAULT_REDACT_ATTRIBUTES, Applied, rate_for, set_applied
from flowhawk_sdk.tagging import SAMPLER, BusinessBaggagePropagator, FlowTagger
from flowhawk_sdk.tail import DROP, Decision, TailSampler, decide, finalize, span_decision, trace_hash

logger_mod = importlib.import_module("flowhawk_sdk.logger")  # the package re-exports `logger`, shadowing the module


def default_policy(flow, criticality):
    """defaultPolicy() from packages/schema/src/index.ts."""
    rate = 0.25 if criticality == "critical" else 0.1 if criticality == "important" else 0
    t = {"enabled": True, "sampleRate": rate, "keepErrors": True}
    if criticality != "background":
        t["keepSlowerThanMs"] = 1000 if criticality == "critical" else 2000
    return {
        "flow": flow,
        "traces": t,
        "logs": {"enabled": True, "level": "warn" if criticality == "background" else "info"},
        "metrics": {"enabled": True},
        "attributes": {"drop": [], "redact": ["user.email", "card.number", "http.request.header.authorization"]},
        "llm": {"capturePrompts": False},
        "replay": {"enabled": True, "maskInputs": True, "maskText": True, "sampleRate": 0.5},
    }


MAP = {
    "flows": [
        {
            "id": "checkout",
            "name": "Checkout",
            "criticality": "critical",
            "steps": [
                {"id": "place-order", "name": "Place order", "match": [{"route": "POST /checkout"}]},
                {"id": "create-order", "name": "Create order", "match": [{"service": "orders", "route": "POST /orders"}]},
            ],
        }
    ]
}
POLICY = {**default_policy("checkout", "critical"), "traces": {"enabled": True, "sampleRate": 0.25, "keepErrors": True, "keepSlowerThanMs": 1000}}
CFG = {"map": MAP, "policies": {"checkout": POLICY}, "defaultPolicy": default_policy("default", "background"), "boosts": {}}

LOW = "0af7651916cd43dd8000000000000001"
HIGH = "0af7651916cd43ddffffffffffffffff"
_n = [0]


def fake(trace_id=LOW, ms=10, error=False, attrs=None, parent=None):
    """A minimal ended span for the decision functions."""
    _n[0] += 1
    tid = int(trace_id, 16)
    ctx = SpanContext(tid, _n[0], False, TraceFlags(1))
    par = SpanContext(tid, int(parent, 16), False, TraceFlags(1)) if parent else None
    return ReadableSpan(
        name="x",
        context=ctx,
        parent=par,
        kind=SpanKind.SERVER,
        attributes={"business.flow": "checkout", **(attrs or {})},
        status=Status(StatusCode.ERROR if error else StatusCode.UNSET),
        start_time=0,
        end_time=int(ms * 1e6),
    )


@pytest.fixture(autouse=True)
def no_config():
    set_applied(None)
    yield
    set_applied(None)


# ---------- hash and tail decision ----------

NODE_HASHES = {  # traceHash() from packages/sdk-node/src/tail.ts
    "0af7651916cd43dd8448eb211c80319c": 0.5574046243010349,
    "4bf92f3577b34da6a3ce929d0e0e4736": 0.9107943104795146,
    "00000000000000000000000000000001": 2.220446049250313e-16,
    "ffffffffffffffffffffffffffffffff": 0.9999999999999998,
    "5b8efff798038103d269b633813fc60c": 0.6069827126306135,
    "a3ce929d0e0e47364bf92f3577b34da6": 0.5740256000325217,
}


@pytest.mark.parametrize("tid,expected", NODE_HASHES.items())
def test_trace_hash_matches_node(tid, expected):
    assert trace_hash(tid) == expected  # exact, not approximate
    assert trace_hash(int(tid, 16)) == expected


def test_errors_kept_with_sample_rate_1():
    s = fake(HIGH, error=True)
    assert decide(HIGH, [s], s, POLICY, 0.25) == Decision(True, "error", 1)


def test_model_calls_kept_at_weight_1():
    ai = fake(HIGH, attrs={"gen_ai.system": "anthropic"})
    plain = fake(HIGH)
    dropped = decide(HIGH, [ai, plain], None, POLICY, 0.25)
    assert dropped.keep is False
    assert span_decision(ai, dropped) == Decision(True, "ai", 1)
    assert span_decision(plain, dropped) == DROP
    sampled = decide(LOW, [fake(LOW)], None, POLICY, 0.25)
    assert span_decision(fake(LOW, attrs={"gen_ai.provider.name": "openai"}), sampled) == Decision(True, "sampled", 1)


def test_agent_tool_and_agent_spans_kept_like_model_calls():
    dropped = decide(HIGH, [fake(HIGH)], None, POLICY, 0.25)
    for attrs in [{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup_order"}, {"gen_ai.operation.name": "invoke_agent"}, {"traceloop.span.kind": "tool"}, {"ai.toolCall.name": "search"}]:
        assert span_decision(fake(HIGH, attrs=attrs), dropped) == Decision(True, "ai", 1), attrs
    assert span_decision(fake(HIGH, attrs={"traceloop.span.kind": "task"}), dropped) == DROP


def test_slow_traces_kept():
    s = fake(HIGH, ms=1500)
    assert decide(HIGH, [s], s, POLICY, 0.25) == Decision(True, "slow", 1)


def test_sampled_by_hash():
    assert trace_hash(LOW) < 0.01 and trace_hash(HIGH) > 0.99
    a, b = fake(LOW), fake(HIGH)
    assert decide(LOW, [a], a, POLICY, 0.25) == Decision(True, "sampled", 4)
    assert decide(HIGH, [b], b, POLICY, 0.25).keep is False


# Math.max(1, Math.round(1 / rate)) from Node; 0.4 -> 2.5 rounds up (Python's round() gives 2).
@pytest.mark.parametrize("rate,expected", [(0.3, 3), (0.25, 4), (0.1, 10), (0.15, 7), (0.4, 3), (0.6, 2), (0.07, 14), (1 / 3, 3), (0.0001, 10000), (1, 1)])
def test_sample_rate_is_js_round_of_inverse(rate, expected):
    a = fake(LOW)
    assert decide(LOW, [a], a, POLICY, rate).sample_rate == expected


def test_no_config_keeps_everything_and_traces_disabled_keeps_errors():
    a = fake(HIGH)
    assert decide(HIGH, [a], a, None, 1).keep
    off = {**POLICY, "traces": {**POLICY["traces"], "enabled": False}}
    assert not decide(LOW, [a], a, off, 1).keep
    e = fake(HIGH, error=True)
    assert decide(HIGH, [e], e, off, 1).keep
    no_keep = {**POLICY, "traces": {**POLICY["traces"], "keepErrors": False}}
    assert not decide(HIGH, [e], None, no_keep, 0.25).keep


def test_boost_raises_rate_until_expiry():
    cfg = {**CFG, "boosts": {"checkout": {"rate": 1, "until": "2099-01-01T00:00:00.000Z"}, "x": {"rate": 1, "until": "2000-01-01T00:00:00Z"}}}
    assert rate_for("checkout", cfg) == 1
    assert rate_for("x", cfg) == 0  # expired boost; the default (background) policy's rate
    assert rate_for("checkout", CFG) == 0.25
    assert rate_for("checkout", None) == 1


def test_finalize_drops_redacts_and_tags():
    p = {**POLICY, "attributes": {"drop": ["secret"], "redact": ["user.email"]}}
    s = finalize(fake(attrs={"user.email": "a@b.c", "secret": "x", "keep": "y"}), p, Decision(True, "sampled", 4))
    assert s.attributes["user.email"] == "[redacted]"
    assert "secret" not in s.attributes
    assert s.attributes["keep"] == "y"
    assert s.attributes["SampleRate"] == "4"
    assert s.attributes["flowhawk.keep_reason"] == "sampled"
    # no config yet: nothing was decided, so no keep reason and a collector applies its rules
    early = finalize(fake(attrs={"keep": "y"}), None, Decision(True, "sampled", 1))
    assert early.attributes["SampleRate"] == "1"
    assert "flowhawk.keep_reason" not in early.attributes


SECRETS = {"user.email": "a@b.c", "card.number": "4242424242424242", "http.request.header.authorization": "Bearer s3cret", "http.request.header.cookie": "sid=s3cret", "http.response.header.set-cookie": "sid=s3cret", "http.request.header.x-api-key": "s3cret", "keep": "y"}


def test_no_policy_loaded_still_redacts_spans_and_logs():
    """Redaction fails closed: no config yet, or dropped as stale, still applies the default redaction."""
    set_applied(None)
    assert set(DEFAULT_REDACT_ATTRIBUTES) == {"user.email", "card.number", "http.request.header.authorization", "http.request.header.cookie", "http.response.header.set-cookie", "http.request.header.x-api-key"}
    # finalize without a policy
    s = finalize(fake(attrs=SECRETS), None, Decision(True, "sampled", 1))
    assert all(s.attributes[k] == "[redacted]" for k in DEFAULT_REDACT_ATTRIBUTES)
    assert s.attributes["keep"] == "y"
    # the tail sampler with no config
    nxt = Collect()
    ts = TailSampler(nxt, config=lambda: None, sweep=False)
    ts.on_end(fake(HIGH, attrs=SECRETS))
    assert len(nxt.out) == 1
    assert all(nxt.out[0].attributes[k] == "[redacted]" for k in DEFAULT_REDACT_ATTRIBUTES)
    assert nxt.out[0].attributes["keep"] == "y"
    ts.shutdown()
    # the stdlib logging bridge with no config
    r = _record(logging.INFO, **SECRETS)
    assert PolicyFilter().filter(r)
    assert all(r.__dict__[k] == "[redacted]" for k in DEFAULT_REDACT_ATTRIBUTES)
    assert r.__dict__["keep"] == "y"
    # flowhawk_sdk.logger with no config
    emitted = []

    class _L:
        def emit(self, **kw):
            emitted.append(kw)

    class _P:
        def get_logger(self, name):
            return _L()

    logger_mod._set_logger("t", _P())
    try:
        logger_mod.logger.info("checkout started", SECRETS)
    finally:
        logger_mod._set_logger("unknown", None)
    assert len(emitted) == 1
    attrs = emitted[0]["attributes"]
    assert all(attrs[k] == "[redacted]" for k in DEFAULT_REDACT_ATTRIBUTES)
    assert attrs["keep"] == "y"


class Collect:
    def __init__(self):
        self.out = []

    def on_start(self, span, parent_context=None):
        pass

    def on_end(self, span):
        self.out.append(span)

    def force_flush(self, timeout_millis=0):
        return True

    def shutdown(self):
        pass


def test_tail_sampler_buffers_until_local_root():
    nxt = Collect()
    ts = TailSampler(nxt, config=lambda: CFG, sweep=False)
    ts.on_end(fake(HIGH, parent="aaaaaaaaaaaaaaaa", error=True))  # local child, errored
    assert nxt.out == [] and ts.buffered == 1
    ts.on_end(fake(HIGH))  # root
    assert len(nxt.out) == 2
    assert all(s.attributes["flowhawk.keep_reason"] == "error" for s in nxt.out)
    ts.on_end(fake(HIGH, parent="bbbbbbbbbbbbbbbb"))  # late span follows the decision
    assert len(nxt.out) == 3
    ts.shutdown()


# ---------- route matching ----------

NODE_ROUTES = [  # matches({route}, {service: "web", method, path}) from packages/schema/src/match.ts
    ["POST /checkout", "POST", "/checkout", True],
    ["POST /checkout", "post", "/checkout/", True],
    ["POST /checkout", "GET", "/checkout", False],
    ["GET /products/:id", "GET", "/products/p1", True],
    ["GET /products/:id", "GET", "/products/p1/x", False],
    ["GET /products/:id", "GET", "/products/", False],
    ["/files/*", "PUT", "/files/a/b/c", True],
    ["/files/*", "PUT", "/files/", True],
    ["GET /a.b", "GET", "/aXb", False],
    ["GET /a.b", "GET", "/a.b", True],
    ["  get   /x  ", "GET", "/x", True],
    ["/x", None, "/x", True],
    ["GET /x", None, "/x", False],
    ["GET /x", "GET", None, False],
    ["GET /x", "GET", "", False],
    ["GET /(a)", "GET", "/(a)", True],
    ["GET /orders/:id/items", "GET", "/orders/42/items", True],
    ["GET /", "GET", "/", True],
    ["GET /", "GET", "", False],
]


@pytest.mark.parametrize("route,method,path,expected", NODE_ROUTES)
def test_route_matching_parity(route, method, path, expected):
    assert matches({"route": route}, SpanFacts(service="web", method=method, path=path)) is expected


def test_match_step_service_and_span_name():
    assert match_step(MAP, SpanFacts("web", "POST", "/orders")) is None
    fs = match_step(MAP, SpanFacts("orders", "POST", "/orders"))
    assert (fs.flow, fs.step) == ("checkout", "create-order")
    m = {"flows": [{"id": "p", "steps": [{"id": "b", "match": [{"service": "payments", "spanName": "payout.batch"}]}]}]}
    assert match_step(m, SpanFacts("payments", span_name="payout.batch")).step == "b"


# ---------- remote config ----------


def test_parse_remote_config_fills_defaults_and_rejects_invalid():
    raw = {
        "map": MAP,
        "policies": {"checkout": {"flow": "checkout", "traces": {"sampleRate": 0.5}, "logs": {}}},
        "defaultPolicy": {"flow": "default", "traces": {"sampleRate": 0}, "logs": {"level": "warn"}},
    }
    c = parse_remote_config(raw)
    p = c["policies"]["checkout"]
    assert p["traces"] == {"enabled": True, "sampleRate": 0.5, "keepErrors": True}
    assert p["logs"] == {"enabled": True, "level": "info"}
    assert p["attributes"] == {"drop": [], "redact": []} and p["llm"] == {"capturePrompts": False}
    assert c["boosts"] == {}
    for bad in [
        {**raw, "defaultPolicy": {**raw["defaultPolicy"], "traces": {"sampleRate": 2}}},
        {**raw, "map": {"flows": [MAP["flows"][0], MAP["flows"][0]]}},
        {**raw, "map": {"flows": [{**MAP["flows"][0], "steps": [{"id": "s", "name": "S", "match": [{"service": "web"}]}]}]}},
        {**raw, "policies": {"x": {"flow": "Bad_Id", "traces": {"sampleRate": 0}, "logs": {}}}},
    ]:
        with pytest.raises(ConfigError):
            parse_remote_config(bad)


# ---------- tagging, propagation, logs, llm ----------


def _provider():
    exp = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(FlowTagger("web", lambda: None))
    tp.add_span_processor(SimpleSpanProcessor(exp))
    return tp, exp


def _flow(s):
    return (s.attributes.get("business.flow"), s.attributes.get("business.step"), s.attributes.get("business.entry"))


def test_flow_tagging_entry_parent_and_baggage():
    set_applied(Applied("h1", CFG))
    tp, exp = _provider()
    tracer = tp.get_tracer("t")
    root = tracer.start_span("POST", kind=SpanKind.SERVER, attributes={"http.method": "POST", "http.target": "/checkout?x=1"}, context=Context())
    child = tracer.start_span("db", kind=SpanKind.CLIENT, context=trace.set_span_in_context(root, Context()))
    # Propagation: the child's context injects business baggage.
    carrier = {}
    BusinessBaggagePropagator().inject(carrier, trace.set_span_in_context(child, Context()))
    assert "business.flow=checkout" in carrier.get("baggage", "")
    child.end()
    root.end()
    assert re.search(r"business\.flow\.start=\d+", carrier.get("baggage", ""))
    # Downstream service: a SERVER span inherits checkout via baggage and matches the flow's next step, so it enters
    # create-order and keeps the flow's start time; a gateway that matches the step it inherited stays in it.
    start = int(time.time() * 1000) - 1500
    bag = baggage.set_baggage("business.flow.start", str(start), baggage.set_baggage("business.step", "place-order", baggage.set_baggage("business.flow", "checkout", Context())))
    orders = TracerProvider()
    orders.add_span_processor(FlowTagger("orders", lambda: None))
    orders.add_span_processor(SimpleSpanProcessor(exp))
    remote = orders.get_tracer("t").start_span("POST", kind=SpanKind.SERVER, attributes={"http.request.method": "POST", "url.path": "/orders"}, context=bag)
    out = {}
    BusinessBaggagePropagator().inject(out, trace.set_span_in_context(remote, Context()))
    assert "business.step=create-order" in out["baggage"] and f"business.flow.start={start}" in out["baggage"]
    remote.end()
    tracer.start_span("POST", kind=SpanKind.SERVER, attributes={"http.request.method": "POST", "url.path": "/checkout"}, context=bag).end()
    c, r, d, g = exp.get_finished_spans()
    assert _flow(r) == ("checkout", "place-order", "true")
    assert _flow(c) == ("checkout", "place-order", None)
    assert _flow(d) == ("checkout", "create-order", "true")
    assert _flow(g) == ("checkout", "place-order", None)
    orders.shutdown()
    tp.shutdown()


def test_end_to_end_time_of_a_step_that_continued_a_flow():
    set_applied(Applied("h1", CFG))
    recorded = []

    class Hist:
        def __init__(self, name):
            self.name = name

        def record(self, value, labels):
            recorded.append((self.name, value, labels))

    class Count:
        def add(self, *_):
            pass

    class Ins:
        duration = Hist("duration")
        requests = Count()
        elapsed = Hist("elapsed")

    tp = TracerProvider()
    tp.add_span_processor(FlowTagger("orders", lambda: Ins()))
    tracer = tp.get_tracer("t")
    # The first step: an entry, but nothing to continue, so no end-to-end time.
    tracer.start_span("POST", kind=SpanKind.SERVER, attributes={"http.request.method": "POST", "url.path": "/checkout"}, context=Context()).end()
    assert [r[0] for r in recorded] == ["duration"]
    # The next step in this service, 2 s after the flow started upstream.
    start = int(time.time() * 1000) - 2000
    bag = baggage.set_baggage("business.flow.start", str(start), baggage.set_baggage("business.step", "place-order", baggage.set_baggage("business.flow", "checkout", Context())))
    tracer.start_span("POST", kind=SpanKind.SERVER, attributes={"http.request.method": "POST", "url.path": "/orders"}, context=bag).end()
    e = [r for r in recorded if r[0] == "elapsed"]
    assert len(e) == 1 and 2000 <= e[0][1] < 10_000
    assert e[0][2] == {"business.flow": "checkout", "business.step": "create-order", "status": "ok"}
    # Baggage from an older SDK without a start: the step still moves on, without an end-to-end time.
    recorded.clear()
    old = baggage.set_baggage("business.step", "place-order", baggage.set_baggage("business.flow", "checkout", Context()))
    tracer.start_span("POST", kind=SpanKind.SERVER, attributes={"http.request.method": "POST", "url.path": "/orders"}, context=old).end()
    assert [r[0] for r in recorded] == ["duration"]
    tp.shutdown()


# Same cases in every SDK and the collector: a consumer and a root internal span enter steps; a nested internal or a client span doesn't.
JOBS_MAP = {
    "flows": [
        {
            "id": "fulfilment",
            "name": "Fulfilment",
            "criticality": "important",
            "steps": [
                {"id": "ship", "name": "Ship", "match": [{"queue": "orders.paid"}]},
                {"id": "export", "name": "Export", "match": [{"spanName": "export-orders"}]},
            ],
        }
    ]
}


def test_flow_tagging_consumers_and_root_internal_spans_are_entries():
    set_applied(Applied("h2", {**CFG, "map": JOBS_MAP}))
    tp, exp = _provider()
    tracer = tp.get_tracer("t")
    tracer.start_span("orders.paid process", kind=SpanKind.CONSUMER, attributes={"messaging.destination.name": "orders.paid"}, context=Context()).end()
    tracer.start_span("export-orders", kind=SpanKind.INTERNAL, context=Context()).end()
    main = tracer.start_span("main", kind=SpanKind.INTERNAL, context=Context())
    tracer.start_span("export-orders", kind=SpanKind.INTERNAL, context=trace.set_span_in_context(main, Context())).end()
    main.end()
    tracer.start_span("export-orders", kind=SpanKind.CLIENT, context=Context()).end()
    tags = [(s.name, s.attributes.get("business.step"), s.attributes.get("business.entry")) for s in exp.get_finished_spans()]
    assert tags == [
        ("orders.paid process", "ship", "true"),
        ("export-orders", "export", "true"),
        ("export-orders", "export", "true"),
        ("main", None, None),
        ("export-orders", None, None),
    ]
    set_applied(None)
    tp.shutdown()


def test_nothing_matched_before_config():
    tp, exp = _provider()
    s = tp.get_tracer("t").start_span("POST", kind=SpanKind.SERVER, attributes={"http.method": "POST", "http.target": "/checkout"}, context=Context())
    s.end()
    assert "business.flow" not in exp.get_finished_spans()[0].attributes
    tp.shutdown()


def _record(level, name="app", **extra):
    return logging.makeLogRecord({"name": name, "levelno": level, "msg": "m", **extra})


def test_log_filter_level_and_redaction():
    set_applied(Applied("h", CFG))
    tp, _ = _provider()
    f = PolicyFilter()
    root = tp.get_tracer("t").start_span("POST", kind=SpanKind.SERVER, attributes={"http.method": "POST", "http.target": "/checkout"}, context=Context())
    with trace.use_span(root):
        assert not f.filter(_record(logging.DEBUG))  # checkout logs at info
        r = _record(logging.INFO, **{"user.email": "a@b.c"})
        assert f.filter(r)
        assert r.__dict__["business.flow"] == "checkout" and r.__dict__["user.email"] == "[redacted]"
    assert not f.filter(_record(logging.INFO))  # unmatched: the default policy logs at warn
    assert f.filter(_record(logging.WARNING))
    assert not f.filter(_record(logging.ERROR, name="opentelemetry.exporter"))
    root.end()
    tp.shutdown()


def test_trace_llm_capture_only_with_policy(monkeypatch):
    tp, exp = _provider()
    monkeypatch.setattr(llm_mod.trace, "get_tracer", lambda *a, **k: tp.get_tracer("flowhawk-sdk"))

    @trace_llm(system="anthropic", model="claude-haiku-5-5", input="hi")
    def run():
        return LlmResult(value=1, output="hello", input_tokens=3, output_tokens=5)

    base = default_policy("default", "background")
    set_applied(Applied("a", {**CFG, "defaultPolicy": {**base, "llm": {"capturePrompts": False}}}))
    assert run() == 1
    set_applied(Applied("b", {**CFG, "defaultPolicy": {**base, "llm": {"capturePrompts": True}}}))
    with trace_llm(system="anthropic", model="claude-haiku-5-5", input="hi") as call:
        call.record(output="hello", output_tokens=5, finish_reason="end_turn")
    with pytest.raises(TypeError):
        with trace_llm(system="anthropic", model="m"):
            raise TypeError("boom")
    off, on, failed = exp.get_finished_spans()
    assert off.kind == SpanKind.CLIENT and off.name == "chat claude-haiku-5-5"
    assert off.attributes["gen_ai.usage.output_tokens"] == 5 and "gen_ai.prompt" not in off.attributes
    assert on.attributes["gen_ai.prompt"] == "hi" and on.attributes["gen_ai.completion"] == "hello"
    assert on.attributes["gen_ai.response.model"] == "claude-haiku-5-5"
    assert failed.attributes["error.type"] == "TypeError" and failed.status.status_code == StatusCode.ERROR
    tp.shutdown()


def test_entry_spans_record_delta_step_histogram():
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import AggregationTemporality, InMemoryMetricReader

    from flowhawk_sdk import STEP_BUCKETS, _delta_temporality, _make_instruments

    set_applied(Applied("h", CFG))
    reader = InMemoryMetricReader(preferred_temporality=_delta_temporality())
    mp = MeterProvider(metric_readers=[reader])
    ins = _make_instruments(mp.get_meter("flowhawk-sdk"))
    exp = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(FlowTagger("web", lambda: ins))
    tp.add_span_processor(SimpleSpanProcessor(exp))
    s = tp.get_tracer("t").start_span("POST", kind=SpanKind.SERVER, attributes={"http.method": "POST", "http.target": "/checkout"}, context=Context())
    s.set_status(Status(StatusCode.ERROR))
    s.end()
    found = {m.name: m for rm in reader.get_metrics_data().resource_metrics for sm in rm.scope_metrics for m in sm.metrics}
    h = found["business.step.duration"]
    assert h.unit == "ms" and h.data.aggregation_temporality == AggregationTemporality.DELTA
    point = h.data.data_points[0]
    assert list(point.explicit_bounds) == STEP_BUCKETS and point.count == 1
    assert dict(point.attributes) == {"business.flow": "checkout", "business.step": "place-order", "status": "error"}
    assert found["business.step.requests"].data.aggregation_temporality == AggregationTemporality.DELTA
    tp.shutdown()
    mp.shutdown()


def test_control_client_sends_the_ingest_key_as_bearer_token():
    """Parity with the Node test: the key as the bearer token, no header without one, a clear 401."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from flowhawk_sdk.control import ControlClient

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("content-length") or 0))
            auth = self.headers.get("authorization")
            seen.append(auth)
            code = 401 if auth == "Bearer wrong" else 200
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"instance_uid": "x", "poll_interval_s": 60}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert ControlClient(url, "shop", api_key="flowhawk_ingest_abc").poll() == 60
        assert ControlClient(url, "shop").poll() == 60
        with pytest.raises(RuntimeError, match="ingest key was rejected"):
            ControlClient(url, "shop", api_key="wrong").poll()
    finally:
        server.shutdown()
    assert seen == ["Bearer flowhawk_ingest_abc", None, "Bearer wrong"]



def test_otlp_exporters_send_the_ingest_key_as_bearer_token():
    """Parity with the Node test: the OTLP exports carry the key as the bearer token, no header without one."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from flowhawk_sdk.control import auth_headers

    assert auth_headers(None) == {} and auth_headers("") == {}
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("content-length") or 0))
            seen.append(self.headers.get("authorization"))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/traces"
    try:
        for key in ("flowhawk_ingest_abc", None):
            tp = TracerProvider()
            tp.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=url, headers=auth_headers(key))))
            tp.get_tracer("t").start_span("s").end()
            tp.shutdown()
    finally:
        server.shutdown()
    assert seen == ["Bearer flowhawk_ingest_abc", None]

def _metrics_cfg(custom: bool = True) -> dict:
    policy = {"flow": "checkout", "traces": {"sampleRate": 0.25}, "logs": {}, "metrics": {"enabled": True, "custom": custom}}
    return parse_remote_config(
        {
            "map": {"flows": []},
            "policies": {"checkout": policy},
            "defaultPolicy": {**policy, "flow": "default"},
            "metrics": {"runtime": "off", "services": {"orders": {"runtime": "full"}}, "keep": {"orders.placed": ["plan"]}},
        }
    )


def test_app_metrics_carry_flow_and_keep_only_declared_labels():
    from flowhawk_sdk.match import FlowStep
    from flowhawk_sdk.app_metrics import point_labels

    cfg = _metrics_cfg()
    fs = FlowStep("checkout", "place-order")
    assert point_labels("orders.placed", {"plan": "team", "user_id": "u1"}, fs, cfg) == {"plan": "team", "business.flow": "checkout", "business.step": "place-order"}
    assert point_labels("queue.depth", {"queue": "emails"}, None, cfg) == {"queue": "emails"}
    assert point_labels("x", {"business.flow": "payouts"}, fs, cfg) == {"business.flow": "payouts"}
    assert point_labels("orders.placed", {"plan": "team"}, fs, _metrics_cfg(custom=False)) is None
    dropped = _metrics_cfg()
    dropped["metrics"]["drop"] = ["queue.depth"]
    assert point_labels("queue.depth", {"queue": "emails"}, None, dropped) is None


def test_runtime_level_and_metrics_config_defaults():
    from flowhawk_sdk.runtime import runtime_level

    cfg = _metrics_cfg()
    assert runtime_level("orders", cfg) == "full"
    assert runtime_level("web", cfg) == "off"
    assert runtime_level("web", None) == "standard"
    old = parse_remote_config({"map": {"flows": []}, "policies": {}, "defaultPolicy": {"flow": "default", "traces": {"sampleRate": 1}, "logs": {}}})
    assert old["metrics"] == {"runtime": "standard", "services": {}, "keep": {}, "drop": []}
    assert old["defaultPolicy"]["metrics"] == {"enabled": True, "custom": True}
    with pytest.raises(ConfigError):
        parse_remote_config({**{"map": {"flows": []}, "policies": {}, "defaultPolicy": {"flow": "d", "traces": {"sampleRate": 1}, "logs": {}}}, "metrics": {"runtime": "loud"}})


def test_database_spans_get_code_location_and_app_frames():
    from flowhawk_sdk.tagging import pick_frame, set_code_skip

    exp = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(FlowTagger("svc", lambda: None))
    provider.add_span_processor(SimpleSpanProcessor(exp))
    provider.get_tracer("t").start_span("SELECT", kind=SpanKind.CLIENT, attributes={"db.system": "postgresql"}).end()
    attrs = exp.get_finished_spans()[0].attributes
    assert str(attrs["code.file.path"]).endswith("test_sdk.py")
    assert "test_sdk.py:" in str(attrs["code.stacktrace"])

    frames = [("lib/db.py", 42), ("services/orders/repo.py", 12)]
    set_code_skip(["lib/db.py"])
    assert pick_frame(frames) == frames[1]
    set_code_skip(["lib/", "services/"])
    assert pick_frame(frames) == frames[0]
    set_code_skip([])


def test_sql_comment_tags_flow_step_service_and_sampled_traceparent():
    from opentelemetry.trace import NonRecordingSpan

    from flowhawk_sdk.sqlcomment import instrument_psycopg, set_sql_comments, sql_comment, tag_sql

    set_sql_comments(True, "orders")
    set_applied(None)
    tp, _ = _provider()
    span = tp.get_tracer("t").start_span("handler", attributes={"business.flow": "checkout", "business.step": "pay it"}, context=Context())
    sid = span.get_span_context().span_id

    def at(tid: str) -> Context:
        return trace.set_span_in_context(NonRecordingSpan(SpanContext(int(tid, 16), sid, False, TraceFlags(1))), Context())

    # No config yet: every trace is kept, so every query carries its traceparent.
    assert sql_comment(at(HIGH)) == f"/*flow='checkout',service='orders',step='pay%20it',traceparent='00-{HIGH}-{sid:016x}-01'*/"
    set_applied(Applied("h1", CFG))  # checkout keeps 25% of traces
    assert sql_comment(at(HIGH)) == "/*flow='checkout',service='orders',step='pay%20it'*/"
    assert "traceparent='00-0af7651916cd43dd8000000000000001-" in sql_comment(at(LOW))
    assert tag_sql("SELECT 1;", at(HIGH)) == "SELECT 1 /*flow='checkout',service='orders',step='pay%20it'*/;"
    assert tag_sql("SELECT 1 /*flow='x'*/", at(HIGH)) == "SELECT 1 /*flow='x'*/"
    assert tag_sql("SELECT 1", Context()) == "SELECT 1"

    # psycopg 3: plain string queries are tagged; Composed and other objects keep their text.
    sent = []

    class Cursor:
        def execute(self, query, params=None):
            sent.append(query)

    mod = type("psycopg", (), {"Cursor": Cursor})
    assert instrument_psycopg(mod)
    from opentelemetry import context as otel_context

    token = otel_context.attach(at(HIGH))
    try:
        Cursor().execute("SELECT 2")
        composed = object()
        Cursor().execute(composed)
    finally:
        otel_context.detach(token)
    assert sent == ["SELECT 2 /*flow='checkout',service='orders',step='pay%20it'*/", composed]
    set_sql_comments(False, "orders")
    assert tag_sql("SELECT 1", at(HIGH)) == "SELECT 1"
    set_applied(None)
    span.end()


def test_ingest_key_goes_only_to_https_or_this_machine():
    """Parity with the Node test: the same rule in every SDK."""
    from flowhawk_sdk.control import insecure_control_url

    key = "flowhawk_ingest_abc"
    for ok in ("https://api.flowhawk.dev", "http://localhost:4000", "http://127.0.0.1:4000", "http://[::1]:4000", "http://api.localhost"):
        assert insecure_control_url(ok, key, False) is None, ok
    assert "refusing to send the ingest key to http://api.flowhawk.dev" in insecure_control_url("http://api.flowhawk.dev", key, False)
    assert insecure_control_url("http://api:4000", key, True) is None
    assert insecure_control_url("http://api:4000", None, False) is None


def test_sentry_trace_continues_the_trace_and_traceparent_wins():
    import json
    import pathlib

    from opentelemetry.propagators.composite import CompositePropagator
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    from flowhawk_sdk.sentry import SentryTracePropagator, parse_sentry_trace

    vectors = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schema" / "sentry-trace-vectors.json").read_text())["vectors"]
    for v in vectors:
        want = (v["traceId"], v["spanId"]) if v["traceId"] else None
        assert parse_sentry_trace(v["header"]) == want, v["header"]

    p = CompositePropagator([SentryTracePropagator(), TraceContextTextMapPropagator(), BusinessBaggagePropagator()])
    sc = trace.get_current_span(p.extract({"sentry-trace": vectors[1]["header"], "baggage": "sentry-trace_id=x"})).get_span_context()
    assert format(sc.trace_id, "032x") == vectors[1]["traceId"]
    assert format(sc.span_id, "016x") == vectors[1]["spanId"]
    assert sc.trace_flags.sampled  # the app sent -0: our sampling decides
    assert sc.is_remote
    both = trace.get_current_span(
        p.extract({"sentry-trace": vectors[0]["header"], "traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"})
    ).get_span_context()
    assert format(both.trace_id, "032x") == "0af7651916cd43dd8448eb211c80319c"
    assert not trace.get_current_span(p.extract({"sentry-trace": "nope"})).get_span_context().is_valid


def _match_vectors():
    import json, pathlib
    return json.loads((pathlib.Path(__file__).resolve().parents[2] / "schema" / "match-vectors.json").read_text())


def test_match_vectors_shared_with_every_sdk():
    from flowhawk_sdk.match import entry_match, glob_match
    v = _match_vectors()
    for c in v["match"]:
        f = c["facts"]
        facts = SpanFacts(service=f["service"], method=f.get("method"), path=f.get("path"), span_name=f.get("spanName"), queue=f.get("queue"), attributes=f.get("attributes"))
        got = match_step(v["map"], facts, c["inner"])
        assert (None if got is None else {"flow": got.flow, "step": got.step}) == c["expect"], c["name"]
    for c in v["entry"]:
        assert entry_match(c["kind"], c["hasParent"]) == c["expect"], c
    for c in v["glob"]:
        assert glob_match(c["pattern"], c["value"]) == c["expect"], c
    from flowhawk_sdk.match import FlowStep, handoff_step, parse_flow_start
    for c in v["handoff"]:
        f = c["facts"]
        facts = SpanFacts(service=f["service"], method=f.get("method"), path=f.get("path"), span_name=f.get("spanName"), queue=f.get("queue"), attributes=f.get("attributes"))
        got = handoff_step(v["map"], FlowStep(c["inherited"]["flow"], c["inherited"]["step"]), c["kind"], facts)
        assert (None if got is None else {"flow": got.flow, "step": got.step}) == c["expect"], c["name"]
    for c in v["flowStart"]:
        assert parse_flow_start(c["value"], c["now"]) == c["expect"], c


def test_step_failed_vectors_shared_with_every_sdk():
    from flowhawk_sdk.match import FlowStep, step_failed
    v = _match_vectors()
    # Through the config parser, as the map arrives from the control plane: it keeps where matches and failWhen rules.
    m = parse_remote_config({**CFG, "map": v["map"]})["map"]
    for c in v["failed"]:
        assert step_failed(m, FlowStep(c["flow"], c["step"]), c["attributes"], c["error"]) == c["expect"], c["name"]
    assert match_step(m, SpanFacts(service="api", attributes={"graphql.operation.name": "createOrder"})) is not None


def test_fail_when_fails_a_run_without_an_error_status():
    from opentelemetry.trace import StatusCode as SC
    fail_map = {"flows": [{"id": "shop", "name": "Shop", "criticality": "critical", "steps": [
        {"id": "pay", "name": "Pay", "match": [{"route": "POST /pay"}], "failWhen": [{"http.response.status_code": "4*"}]}]}]}
    cfg = {**CFG, "map": fail_map, "policies": {}, "defaultPolicy": {**default_policy("default", "background"), "traces": {"enabled": True, "sampleRate": 0, "keepErrors": True}}}
    set_applied(Applied("fail", cfg))
    recorded = []

    class Hist:
        def record(self, _v, labels):
            recorded.append(labels["status"])

    class Count:
        def add(self, _n, _labels):
            pass

    class Ins:
        duration = Hist()
        requests = Count()

    nxt = Collect()
    tp = TracerProvider()
    tp.add_span_processor(FlowTagger("api", lambda: Ins()))
    tp.add_span_processor(TailSampler(nxt, config=lambda: cfg, sweep=False))
    tracer = tp.get_tracer("t")
    for code in (402, 200):
        s = tracer.start_span("POST", kind=SpanKind.SERVER, attributes={"http.request.method": "POST", "url.path": "/pay"})
        s.set_attribute("http.response.status_code", code)
        s.end()
    assert recorded == ["error", "ok"]
    assert len(nxt.out) == 1
    assert nxt.out[0].status.status_code == SC.ERROR
    assert nxt.out[0].attributes["flowhawk.keep_reason"] == "error"
    set_applied(None)


def test_a_request_whose_caller_did_not_sample_it_still_counts():
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    cfg = {**CFG, "policies": {}, "defaultPolicy": {**default_policy("default", "background"), "traces": {"enabled": True, "sampleRate": 1, "keepErrors": True}}}
    set_applied(Applied("h1", cfg))
    recorded = []

    class Hist:
        def record(self, _v, labels):
            recorded.append(f"{labels['business.flow']}/{labels['business.step']}")

    class Count:
        def add(self, _n, _labels):
            pass

    class Ins:
        duration = Hist()
        requests = Count()

    nxt = Collect()
    tp = TracerProvider(sampler=SAMPLER)
    tp.add_span_processor(FlowTagger("web", lambda: Ins()))
    tp.add_span_processor(TailSampler(nxt, config=lambda: cfg, sweep=False))
    unsampled = TraceContextTextMapPropagator().extract({"traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-00"})
    s = tp.get_tracer("t").start_span("POST /checkout", context=unsampled, kind=SpanKind.SERVER,
                                      attributes={"http.method": "POST", "http.target": "/checkout"})
    assert s.is_recording()
    s.end()
    assert recorded == ["checkout/place-order"]
    assert len(nxt.out) == 1
    assert nxt.out[0].context.trace_id == 0x0AF7651916CD43DD8448EB211C80319C
    set_applied(None)


def test_plain_http_key_warning():
    from flowhawk_sdk.control import plain_http_key_warning
    key = "flowhawk_ingest_x"
    for ok in ["https://ingest.flowhawk.dev", "http://localhost:4318", "http://127.0.0.1:4318", "http://[::1]:4318"]:
        assert plain_http_key_warning(ok, key, False) is None, ok
    assert plain_http_key_warning("http://otel-collector:4318", None, False) is None
    assert plain_http_key_warning("http://otel-collector:4318", key, True) is None
    assert plain_http_key_warning("http://otel-collector:4318/", key, False).startswith("sending the ingest key to http://otel-collector:4318 over plain http")


class _FakeProvider:
    def __init__(self):
        self.emitted = []
        self.flushed = 0

    def get_logger(self, name):
        p = self

        class _L:
            def emit(self, **kw):
                p.emitted.append(kw)

        return _L()

    def force_flush(self, timeout_millis=0):
        self.flushed += 1
        return True


def test_installed_instrumentations_load_and_missing_libraries_are_skipped(monkeypatch):
    import flowhawk_sdk.instrument as ins

    loaded = []

    class Instr:
        def __init__(self, name):
            self.name = name

        def instrument(self, **kw):
            loaded.append(self.name)

        def uninstrument(self):
            pass

    class Dist:
        def __init__(self, ok):
            self.ok = ok

    class EP:
        def __init__(self, name, ok=True, broken=False):
            self.name, self.dist, self.broken = name, Dist(ok), broken

        def load(self):
            if self.broken:
                raise ImportError("broken")
            return lambda: Instr(self.name)

    monkeypatch.setattr(
        "opentelemetry.instrumentation.dependencies.get_dist_dependency_conflicts",
        lambda d: None if d.ok else "library not installed",
    )
    eps = [EP("fastapi"), EP("django", ok=False), EP("psycopg"), EP("celery", broken=True), EP("logging"), EP("redis")]
    monkeypatch.setenv("OTEL_PYTHON_DISABLED_INSTRUMENTATIONS", "redis")
    try:
        # every installed one, except the disabled one, the logging one (the SDK exports logs itself) and a broken one
        assert ins.instrument_installed(eps=eps) == ["fastapi", "psycopg"]
        assert loaded == ["fastapi", "psycopg"]
        # loading again doesn't instrument twice; a named list picks only those
        assert ins.instrument_installed(eps=eps) == []
        ins.uninstrument_all()
        loaded.clear()
        assert ins.instrument_installed(["psycopg", "logging"], eps=eps) == ["psycopg", "logging"]
    finally:
        ins.uninstrument_all()


def test_package_depends_on_framework_database_and_queue_instrumentations():
    from importlib.metadata import requires

    reqs = " ".join(requires("flowhawk-sdk") or [])
    for lib in ("fastapi", "django", "flask", "psycopg", "sqlalchemy", "asyncpg", "redis", "celery", "kafka-python", "pika", "httpx"):
        assert f"opentelemetry-instrumentation-{lib}" in reqs, lib


def test_uncaught_exception_is_a_fatal_log_and_the_previous_hook_still_runs(monkeypatch):
    import sys
    import threading

    import flowhawk_sdk.errors as errors

    set_applied(None)
    seen = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: seen.append("sys"))
    monkeypatch.setattr(threading, "excepthook", lambda a: seen.append("thread"))
    p = _FakeProvider()
    errors.install_uncaught_hooks(p)
    try:
        try:
            raise ValueError("card declined")
        except ValueError as e:
            sys.excepthook(type(e), e, e.__traceback__)
        t = threading.Thread(target=lambda: (_ for _ in ()).throw(KeyError("sku")))
        t.start()
        t.join()
        sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)  # Ctrl-C is not an error
    finally:
        errors.uninstall_uncaught_hooks()
    assert seen == ["sys", "thread", "sys"]
    assert len(p.emitted) == 2 and p.flushed == 2
    a, b = p.emitted
    assert a["severity_text"] == "FATAL" and a["severity_number"].name == "FATAL"
    assert a["attributes"]["exception.type"] == "ValueError"
    assert a["attributes"]["exception.message"] == "card declined"
    assert "raise ValueError" in a["attributes"]["exception.stacktrace"]
    assert a["attributes"]["error.mechanism"] == "uncaught exception"
    assert b["attributes"]["exception.type"] == "KeyError" and b["attributes"]["error.mechanism"] == "uncaught exception"
    # hooks are put back
    assert sys.excepthook.__name__ == "<lambda>"


def test_warn_or_error_log_with_an_exception_carries_its_stack():
    set_applied(None)
    p = _FakeProvider()
    logger_mod._set_logger("t", p)
    try:
        try:
            raise RuntimeError("timeout talking to stripe")
        except RuntimeError as e:
            logger_mod.logger.error("charge failed", err=e, order="o-1")
            logger_mod.logger.info("retrying", err=e)
    finally:
        logger_mod._set_logger("unknown", None)
    err, info = p.emitted
    assert err["attributes"]["exception.type"] == "RuntimeError"
    assert err["attributes"]["exception.message"] == "timeout talking to stripe"
    assert "raise RuntimeError" in err["attributes"]["exception.stacktrace"]
    assert err["attributes"]["order"] == "o-1" and "err" not in err["attributes"]
    # info logs don't become issues, and the exception object is never sent as an attribute
    assert "exception.type" not in info["attributes"] and "err" not in info["attributes"]


def test_flask_server_span_is_named_by_route_and_records_the_exception():
    import flask
    from opentelemetry.instrumentation.flask import FlaskInstrumentor

    exp = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exp))
    app = flask.Flask("t")

    @app.get("/users/<uid>")
    def user(uid):
        raise ValueError("boom")

    FlaskInstrumentor().instrument_app(app, tracer_provider=tp)
    try:
        app.test_client().get("/users/7")
    finally:
        FlaskInstrumentor().uninstrument_app(app)
    (s,) = [s for s in exp.get_finished_spans() if s.kind == SpanKind.SERVER]
    assert s.name == "GET /users/<uid>" and s.attributes["http.route"] == "/users/<uid>"
    assert s.status.status_code == StatusCode.ERROR
    assert [e.name for e in s.events] == ["exception"]


def test_set_customer_and_record_error_reach_the_request_span_from_a_child():
    import flowhawk_sdk
    from flowhawk_sdk.tagging import request_span

    set_applied(Applied("h1", CFG))
    tp, exp = _provider()
    tracer = tp.get_tracer("t")
    # Outside a request there is nothing to name.
    assert flowhawk_sdk.set_customer("u1") is False
    assert flowhawk_sdk.record_error(ValueError("x")) is False
    root = tracer.start_span("POST", kind=SpanKind.SERVER, attributes={"http.method": "POST", "http.target": "/checkout"}, context=Context())
    with trace.use_span(root, end_on_exit=False):
        with tracer.start_as_current_span("handler") as child:
            assert request_span() is root
            assert flowhawk_sdk.set_customer("  ") is False
            assert flowhawk_sdk.set_customer(42) is True
            assert flowhawk_sdk.record_error(ValueError("card declined")) is True
            assert child.attributes.get("user.id") == "42"
    root.end()
    done = {s.name: s for s in exp.get_finished_spans()}
    assert done["POST"].attributes.get("user.id") == "42"
    assert done["POST"].attributes.get("business.entry") == "true"
    assert done["POST"].status.status_code == StatusCode.ERROR
    assert [e.attributes.get("exception.message") for e in done["POST"].events] == ["card declined"]
    # The request ended: its span is no longer held.
    from flowhawk_sdk import tagging
    assert tagging._requests == {}


def test_logging_handler_exports_records_on_every_supported_opentelemetry():
    # opentelemetry-sdk 1.46 moved LoggingHandler out of sdk._logs; init() crashed on a fresh install (0.2.0).
    try:
        from opentelemetry.sdk.logs import LoggerProvider
        from opentelemetry.sdk.logs.export import SimpleLogRecordProcessor
        from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter
    except ImportError:
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
        from opentelemetry.sdk._logs.export import InMemoryLogExporter as InMemoryLogRecordExporter

    set_applied(Applied("h", CFG))
    exporter = InMemoryLogRecordExporter()
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
    handler = logger_mod.logging_handler(provider)
    log = logging.getLogger("flowhawk-handler-test")
    log.addHandler(handler)
    try:
        log.warning("payment failed")
    finally:
        log.removeHandler(handler)
    bodies = [getattr(r, "log_record", r).body for r in exporter.get_finished_logs()]
    assert "payment failed" in bodies
