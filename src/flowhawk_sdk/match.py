# Matching spans to business steps: a line-for-line port of packages/schema/src/match.ts,
# so a Python service tags the same spans as a Node one.
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class SpanFacts:
    service: str
    method: Optional[str] = None
    # Request path without query string.
    path: Optional[str] = None
    span_name: Optional[str] = None
    queue: Optional[str] = None
    # The span's start-time attributes as strings, for `where` matches.
    attributes: Optional[Mapping[str, str]] = None


@dataclass(frozen=True)
class FlowStep:
    flow: str
    step: str


_route_cache: dict[str, tuple[Optional[str], re.Pattern[str]]] = {}

# The characters JavaScript's /[.*+?^${}()|[\]\\]/g escapes.
_JS_SPECIAL = re.compile(r"[.*+?^${}()|\[\]\\]")


def _escape(seg: str) -> str:
    return _JS_SPECIAL.sub(lambda m: "\\" + m.group(0), seg)


def _compile_route(route: str) -> tuple[Optional[str], re.Pattern[str]]:
    c = _route_cache.get(route)
    if c is not None:
        return c
    parts = route.strip().split() or [""]
    method = parts[0].upper() if len(parts) > 1 else None
    path = parts[1] if len(parts) > 1 else parts[0]
    pattern = "/".join(
        "[^/]+" if seg.startswith(":") else ".*" if seg == "*" else _escape(seg) for seg in path.split("/")
    )
    # JS `^...$` without flags; fullmatch avoids Python's `$` matching before a trailing newline.
    c = (method, re.compile(f"{pattern}/?"))
    _route_cache[route] = c
    return c


def matches(m: Mapping[str, Any], f: SpanFacts) -> bool:
    if m.get("service") and m["service"] != f.service:
        return False
    if m.get("route"):
        if not f.path:
            return False
        method, rx = _compile_route(m["route"])
        if method and (f.method.upper() if f.method is not None else None) != method:
            return False
        if not rx.fullmatch(f.path):
            return False
    if m.get("spanName") and m["spanName"] != f.span_name:
        return False
    if m.get("queue") and m["queue"] != f.queue:
        return False
    for k, v in (m.get("where") or {}).items():
        if not glob_match(v, (f.attributes or {}).get(k)):
            return False
    return True


_glob_cache: dict[str, re.Pattern[str]] = {}


def glob_match(pattern: str, value: Optional[str]) -> bool:
    """`*` is any characters (`"*"` alone: the attribute is set); everything else matches itself."""
    if not value:
        return False
    if "*" not in pattern:
        return pattern == value
    rx = _glob_cache.get(pattern)
    if rx is None:
        rx = re.compile(".*".join(re.escape(p) for p in pattern.split("*")), re.DOTALL)
        _glob_cache[pattern] = rx
    return rx.fullmatch(value) is not None


def step_failed(business_map: Mapping[str, Any], fs: FlowStep, attributes: Mapping[str, str], error: bool) -> bool:
    """Whether a run of a step failed: an error status, or one of its step's failWhen rules matches the attributes the
    entry span ended with (all of a rule's attributes, as `where` matches them). stepFailed in match.ts."""
    if error:
        return True
    for flow in business_map.get("flows", []):
        if flow["id"] != fs.flow:
            continue
        for step in flow["steps"]:
            if step["id"] != fs.step:
                continue
            for rule in step.get("failWhen") or []:
                if rule and all(glob_match(v, attributes.get(k)) for k, v in rule.items()):
                    return True
    return False


def inner_match(m: Mapping[str, Any]) -> bool:
    """A match with no route and no queue: it can start a step on a span inside a request."""
    return not m.get("route") and not m.get("queue")


def match_step(business_map: Mapping[str, Any], f: SpanFacts, inner: bool = False) -> Optional[FlowStep]:
    for flow in business_map.get("flows", []):
        for step in flow["steps"]:
            if any((not inner or inner_match(m)) and matches(m, f) for m in step["match"]):
                return FlowStep(flow["id"], step["id"])
    return None


def entry_match(kind: str, has_parent: bool) -> str:
    """Which matches a span that inherits no flow may take: "all" (server, consumer, root internal), "inner" (an
    internal span inside a request: span name and where only) or "none" (client, producer). Same rule in every SDK."""
    if kind in ("server", "consumer"):
        return "all"
    if kind == "internal":
        return "inner" if has_parent else "all"
    return "none"


def handoff_step(business_map: Mapping[str, Any], inherited: FlowStep, kind: str, f: SpanFacts) -> Optional[FlowStep]:
    """The step a span that inherits a flow moves on to: a server request or queue consumer whose own match is another
    step of the same flow. The caller's flow wins over a match in another flow; the inherited step stays where it is.
    Same rule in every SDK and the collector (handoffStep)."""
    if kind not in ("server", "consumer"):
        return None
    for flow in business_map.get("flows", []):
        if flow["id"] != inherited.flow:
            continue
        for step in flow["steps"]:
            if any(matches(m, f) for m in step["match"]):
                return FlowStep(inherited.flow, step["id"]) if step["id"] != inherited.step else None
        return None
    return None


# Baggage key for the time a flow started (epoch milliseconds), set at its first entry and carried with the flow.
FLOW_START = "business.flow.start"
_START_RE = re.compile(r"^\d{1,15}$")


def parse_flow_start(v: Optional[str], now_ms: int) -> Optional[int]:
    """The flow start a span carries on: whole epoch milliseconds, else None (missing, garbled or more than a minute ahead)."""
    if not v or not _START_RE.match(v):
        return None
    n = int(v)
    return n if 0 < n <= now_ms + 60_000 else None


def flow_elapsed_ms(start_ms: float, end_ms: float) -> float:
    """End-to-end time of a step entry that continued a flow, never negative (clock skew)."""
    return max(0.0, end_ms - start_ms)
