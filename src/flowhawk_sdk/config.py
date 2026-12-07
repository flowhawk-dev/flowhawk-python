# Validation of the remote config (SdkRemoteConfig in packages/schema/src/api.ts) with the same
# rules and defaults as the zod schemas BusinessMap and CollectionPolicy in config.ts.
# Configs stay plain dicts with the JSON (camelCase) keys.
from __future__ import annotations

import math
import re
from typing import Any, Optional

_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_CRITICALITY = ("critical", "important", "background")
_LEVELS = ("debug", "info", "warn", "error")


class ConfigError(ValueError):
    pass


def _obj(v: Any, where: str) -> dict:
    if not isinstance(v, dict):
        raise ConfigError(f"{where}: expected object")
    return v


def _str(v: Any, where: str) -> str:
    if not isinstance(v, str):
        raise ConfigError(f"{where}: expected string")
    return v


def _opt_str(o: dict, k: str, where: str) -> str | None:
    v = o.get(k)
    return None if v is None else _str(v, f"{where}.{k}")


def _bool(o: dict, k: str, where: str, default: bool) -> bool:
    v = o.get(k)
    if v is None:
        return default
    if not isinstance(v, bool):
        raise ConfigError(f"{where}.{k}: expected boolean")
    return v


def _num(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ConfigError(f"{where}: expected number")
    return v


def _id(v: Any, where: str) -> str:
    s = _str(v, where)
    if not _ID.match(s):
        raise ConfigError(f"{where}: ids are lowercase letters, digits and dashes")
    return s


def _str_list(o: dict, k: str, where: str) -> list[str]:
    v = o.get(k)
    if v is None:
        return []
    if not isinstance(v, list):
        raise ConfigError(f"{where}.{k}: expected array")
    return [_str(x, f"{where}.{k}[{i}]") for i, x in enumerate(v)]


def parse_policy(raw: Any, where: str = "policy") -> dict:
    p = _obj(raw, where)
    t = _obj(p.get("traces"), f"{where}.traces")
    rate = _num(t.get("sampleRate"), f"{where}.traces.sampleRate")
    if not 0 <= rate <= 1:
        raise ConfigError(f"{where}.traces.sampleRate: must be in 0..1")
    traces: dict[str, Any] = {
        "enabled": _bool(t, "enabled", f"{where}.traces", True),
        "sampleRate": rate,
        "keepErrors": _bool(t, "keepErrors", f"{where}.traces", True),
    }
    if t.get("keepSlowerThanMs") is not None:
        slow = _num(t["keepSlowerThanMs"], f"{where}.traces.keepSlowerThanMs")
        if slow <= 0:
            raise ConfigError(f"{where}.traces.keepSlowerThanMs: must be positive")
        traces["keepSlowerThanMs"] = slow
    lg = _obj(p.get("logs"), f"{where}.logs")
    level = lg.get("level", "info")
    if level not in _LEVELS:
        raise ConfigError(f"{where}.logs.level: expected one of {', '.join(_LEVELS)}")
    m = _obj(p.get("metrics", {"enabled": True}), f"{where}.metrics")
    a = _obj(p.get("attributes", {}), f"{where}.attributes")
    llm = _obj(p.get("llm", {}), f"{where}.llm")
    r = _obj(p.get("replay", {}), f"{where}.replay")
    replay_rate = _num(r.get("sampleRate", 0.25), f"{where}.replay.sampleRate")
    if not 0 <= replay_rate <= 1:
        raise ConfigError(f"{where}.replay.sampleRate: must be in 0..1")
    return {
        "flow": _id(p.get("flow"), f"{where}.flow"),
        "traces": traces,
        "logs": {"enabled": _bool(lg, "enabled", f"{where}.logs", True), "level": level},
        "metrics": {"enabled": _bool(m, "enabled", f"{where}.metrics", True), "custom": _bool(m, "custom", f"{where}.metrics", True)},
        "attributes": {"drop": _str_list(a, "drop", f"{where}.attributes"), "redact": _str_list(a, "redact", f"{where}.attributes")},
        "llm": {"capturePrompts": _bool(llm, "capturePrompts", f"{where}.llm", False)},
        "replay": {
            "enabled": _bool(r, "enabled", f"{where}.replay", True),
            "maskInputs": _bool(r, "maskInputs", f"{where}.replay", True),
            "maskText": _bool(r, "maskText", f"{where}.replay", True),
            "sampleRate": replay_rate,
        },
    }


def _str_map(raw: Any, where: str) -> dict[str, str]:
    o = _obj(raw, where)
    return {k: _str(v, f"{where}.{k}") for k, v in o.items()}


def _parse_match(raw: Any, where: str) -> dict:
    o = _obj(raw, where)
    m: dict[str, Any] = {k: v for k in ("service", "route", "spanName", "queue") if (v := _opt_str(o, k, where)) is not None}
    if o.get("where") is not None:
        m["where"] = _str_map(o["where"], f"{where}.where")
    if not (m.get("route") or m.get("spanName") or m.get("queue") or m.get("where")):
        raise ConfigError(f"{where}: a match needs a route, spanName, queue or where")
    return m


def _parse_step(raw: Any, where: str) -> dict:
    o = _obj(raw, where)
    match = o.get("match")
    if not isinstance(match, list) or not match:
        raise ConfigError(f"{where}.match: expected a non-empty array")
    step: dict[str, Any] = {
        "id": _id(o.get("id"), f"{where}.id"),
        "name": _str(o.get("name"), f"{where}.name"),
        "match": [_parse_match(x, f"{where}.match[{i}]") for i, x in enumerate(match)],
    }
    fail = o.get("failWhen")
    if fail is not None:
        if not isinstance(fail, list):
            raise ConfigError(f"{where}.failWhen: expected array")
        step["failWhen"] = [_str_map(r, f"{where}.failWhen[{i}]") for i, r in enumerate(fail)]
    return step


def _parse_flow(raw: Any, where: str) -> dict:
    o = _obj(raw, where)
    crit = o.get("criticality")
    if crit not in _CRITICALITY:
        raise ConfigError(f"{where}.criticality: expected one of {', '.join(_CRITICALITY)}")
    steps = o.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ConfigError(f"{where}.steps: expected a non-empty array")
    flow: dict[str, Any] = {"id": _id(o.get("id"), f"{where}.id"), "name": _str(o.get("name"), f"{where}.name")}
    if (d := _opt_str(o, "description", where)) is not None:
        flow["description"] = d
    flow["criticality"] = crit
    if o.get("slo") is not None:
        s = _obj(o["slo"], f"{where}.slo")
        slo: dict[str, float] = {}
        if s.get("availability") is not None:
            av = _num(s["availability"], f"{where}.slo.availability")
            if not 50 <= av <= 100:
                raise ConfigError(f"{where}.slo.availability: must be in 50..100")
            slo["availability"] = av
        if s.get("latencyP95Ms") is not None:
            lat = _num(s["latencyP95Ms"], f"{where}.slo.latencyP95Ms")
            if lat <= 0:
                raise ConfigError(f"{where}.slo.latencyP95Ms: must be positive")
            slo["latencyP95Ms"] = lat
        flow["slo"] = slo
    flow["steps"] = [_parse_step(x, f"{where}.steps[{i}]") for i, x in enumerate(steps)]
    return flow


def parse_map(raw: Any) -> dict:
    o = _obj(raw, "map")
    flows = o.get("flows")
    if not isinstance(flows, list):
        raise ConfigError("map.flows: expected array")
    parsed = [_parse_flow(f, f"map.flows[{i}]") for i, f in enumerate(flows)]
    seen: set[str] = set()
    for f in parsed:
        if f["id"] in seen:
            raise ConfigError(f"duplicate flow id {f['id']}")
        seen.add(f["id"])
        steps: set[str] = set()
        for s in f["steps"]:
            if s["id"] in steps:
                raise ConfigError(f"duplicate step {f['id']}.{s['id']}")
            steps.add(s["id"])
    return {"flows": parsed}


def parse_remote_config(raw: Any) -> dict:
    """Validates a received config and fills schema defaults; raises ConfigError on an invalid one."""
    o = _obj(raw, "config")
    policies = {flow: parse_policy(p, f"policies.{flow}") for flow, p in _obj(o.get("policies") or {}, "policies").items()}
    return {
        "map": parse_map(o.get("map")),
        "policies": policies,
        "defaultPolicy": parse_policy(o.get("defaultPolicy"), "defaultPolicy"),
        "boosts": o.get("boosts") or {},
        "metrics": parse_metrics(o.get("metrics")),
    }


_METRIC_LEVELS = ("off", "standard", "full")


def _level(o: dict, k: str, where: str) -> Optional[str]:
    v = o.get(k)
    if v is None:
        return None
    if v not in _METRIC_LEVELS:
        raise ConfigError(f"{where}.{k}: expected one of {', '.join(_METRIC_LEVELS)}")
    return v


def parse_metrics(raw: Any) -> dict:
    """The metrics block (optional: older servers send none): runtime level, per-service overrides, label allowlists."""
    if raw is None:
        return {"runtime": "standard", "services": {}, "keep": {}, "drop": []}
    o = _obj(raw, "metrics")
    services = {}
    for name, s in _obj(o.get("services") or {}, "metrics.services").items():
        so = _obj(s, f"metrics.services.{name}")
        level = _level(so, "runtime", f"metrics.services.{name}")
        services[name] = {"runtime": level} if level else {}
    keep = {name: _str_list({"k": v}, "k", f"metrics.keep.{name}") for name, v in _obj(o.get("keep") or {}, "metrics.keep").items()}
    drop = _str_list(o, "drop", "metrics")
    return {"runtime": _level(o, "runtime", "metrics") or "standard", "services": services, "keep": keep, "drop": drop}
