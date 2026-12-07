# The remote config currently applied in this process. Replaced atomically (one reference swap)
# by the control client; everything else reads it through these helpers.
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional


@dataclass(frozen=True)
class Applied:
    hash: str
    config: dict


_applied: Optional[Applied] = None


def set_applied(nxt: Optional[Applied]) -> None:
    global _applied
    _applied = nxt


def get_applied() -> Optional[Applied]:
    return _applied


# Attributes redacted by default (DEFAULT_REDACT_ATTRIBUTES in packages/schema/src/index.ts). Applied
# when no policy is loaded (before the first config, or after the control plane has been unreachable),
# so redaction fails closed.
DEFAULT_REDACT_ATTRIBUTES: tuple = ("user.email", "card.number", "http.request.header.authorization", "http.request.header.cookie", "http.response.header.set-cookie", "http.request.header.x-api-key")


def attribute_rules(policy: Optional[dict]) -> tuple:
    """(drop, redact) for a policy; with no policy, nothing dropped and the default redaction."""
    if not policy:
        return (), DEFAULT_REDACT_ATTRIBUTES
    return policy["attributes"]["drop"], policy["attributes"]["redact"]


_UNSET: Any = object()


def _cfg(cfg: Any) -> Optional[dict]:
    if cfg is _UNSET:
        a = _applied
        return a.config if a else None
    return cfg


def policy_for(flow: Optional[str], cfg: Any = _UNSET) -> Optional[dict]:
    """Policy for a flow, or the default policy for unmatched spans. None until a config arrives."""
    c = _cfg(cfg)
    if not c:
        return None
    return (flow and c["policies"].get(flow)) or c["defaultPolicy"]


def _parse_ms(iso: Any) -> float:
    # Date.parse: NaN for anything unparseable, which never compares greater.
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp() * 1000
    except (TypeError, ValueError):
        return float("nan")


def rate_for(flow: Optional[str], cfg: Any = _UNSET, now_ms: Optional[float] = None) -> float:
    """Effective trace sample rate: the policy's rate or an active boost, whichever is higher."""
    c = _cfg(cfg)
    p = policy_for(flow, c)
    if not p or not c:
        return 1  # no config yet: keep everything
    now = time.time() * 1000 if now_ms is None else now_ms
    boost = c["boosts"].get(flow) if flow else None
    boosted = boost.get("rate", 0) if isinstance(boost, dict) and _parse_ms(boost.get("until")) > now else 0
    return min(1, max(p["traces"]["sampleRate"], boosted))


class _Stats:
    """Counters reported in the control-plane health message."""

    kept = 0
    dropped = 0


stats = _Stats()
