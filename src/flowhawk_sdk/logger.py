# Logger that emits OTel log records correlated with the active span and its business flow,
# filtered by the flow's collection policy. The stdlib `logging` bridge applies the same filter.
from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Any, Mapping, Optional

from opentelemetry._logs import SeverityNumber
from opentelemetry.context import get_current

from .errors import exception_attributes, find_exception
from .state import attribute_rules, policy_for
from .tagging import FLOW, STEP, flow_of_context

_RANK = {"debug": 0, "info": 1, "warn": 2, "error": 3}
_SEVERITY = {
    "debug": SeverityNumber.DEBUG,
    "info": SeverityNumber.INFO,
    "warn": SeverityNumber.WARN,
    "error": SeverityNumber.ERROR,
}

_to_console = os.environ.get("FLOWHAWK_LOG_CONSOLE") == "1"
_service = "unknown"
_provider: Any = None


def _set_logger(service: str, provider: Any) -> None:
    global _service, _provider
    _service = service
    _provider = provider


def _allowed(level: str, policy: Optional[dict]) -> bool:
    # No config yet: everything goes out (still with the default redaction).
    return not policy or (policy["logs"]["enabled"] and _RANK[level] >= _RANK[policy["logs"]["level"]])


def _scrub(attributes: dict, policy: Optional[dict]) -> None:
    # No policy: the default redaction still applies (fails closed).
    drop, redact = attribute_rules(policy)
    for k in drop:
        attributes.pop(k, None)
    for k in redact:
        if k in attributes:
            attributes[k] = "[redacted]"


def _emit(level: str, message: str, attrs: Optional[Mapping[str, Any]], kw: Mapping[str, Any]) -> None:
    try:
        ctx = get_current()
        fs = flow_of_context(ctx)
        policy = policy_for(fs.flow if fs else None)
        if not _allowed(level, policy):
            return
        attributes = {k: v for k, v in {**(attrs or {}), **kw}.items() if not isinstance(v, BaseException)}
        # A warn or error that carries an exception (logger.error("failed", err=e)) reaches Issues with its stack.
        exc = find_exception(attrs, kw) if level in ("warn", "error") else None
        if exc is not None:
            attributes.update(exception_attributes(exc))
        if fs:
            attributes[FLOW] = fs.flow
            attributes[STEP] = fs.step
        _scrub(attributes, policy)
        if _provider is not None:
            # The SDK takes trace_id/span_id from `context`.
            _provider.get_logger("flowhawk-sdk").emit(
                context=ctx,
                severity_number=_SEVERITY[level],
                severity_text=level.upper(),
                body=message,
                attributes=attributes,
            )
        if _to_console:
            print(f"[{_service}] {level} {message} {attributes}", file=sys.stderr if level in ("warn", "error") else sys.stdout)
    except Exception:  # logging must never break the host app
        pass


class _Logger:
    """flowhawk_sdk.logger.info("message", {"attr": 1}) or .info("message", attr=1). An exception among the
    attributes of a warn or error (logger.error("charge failed", err=e)) is sent as exception.type,
    exception.message and exception.stacktrace."""

    def debug(self, message: str, attrs: Optional[Mapping[str, Any]] = None, **kw: Any) -> None:
        _emit("debug", message, attrs, kw)

    def info(self, message: str, attrs: Optional[Mapping[str, Any]] = None, **kw: Any) -> None:
        _emit("info", message, attrs, kw)

    def warn(self, message: str, attrs: Optional[Mapping[str, Any]] = None, **kw: Any) -> None:
        _emit("warn", message, attrs, kw)

    def error(self, message: str, attrs: Optional[Mapping[str, Any]] = None, **kw: Any) -> None:
        _emit("error", message, attrs, kw)


logger = _Logger()


def _level_of(levelno: int) -> str:
    if levelno >= logging.ERROR:
        return "error"
    if levelno >= logging.WARNING:
        return "warn"
    if levelno >= logging.INFO:
        return "info"
    return "debug"


class PolicyFilter(logging.Filter):
    """Drops stdlib records the flow's policy filters out and adds business.flow/step (and drop/redact)."""

    def filter(self, record: logging.LogRecord) -> bool:
        # The SDK's own loggers (exporters) would feed back into the pipeline.
        if record.name.startswith("opentelemetry") or record.name.startswith("urllib3"):
            return False
        try:
            fs = flow_of_context(get_current())
            policy = policy_for(fs.flow if fs else None)
            if not _allowed(_level_of(record.levelno), policy):
                return False
            d = record.__dict__
            if fs:
                d[FLOW] = fs.flow
                d[STEP] = fs.step
            drop, redact = attribute_rules(policy)  # the default redaction when there is no policy
            for k in drop:
                if k not in _STD_ATTRS:
                    d.pop(k, None)
            for k in redact:
                if k in d and k not in _STD_ATTRS:
                    d[k] = "[redacted]"
        except Exception:
            return True
        return True


_STD_ATTRS = frozenset(vars(logging.LogRecord("", 0, "", 0, "", None, None)))


def logging_handler(provider: Any) -> logging.Handler:
    """The OTel LoggingHandler with the policy filter, for the root logger."""
    with warnings.catch_warnings():
        # opentelemetry-sdk 1.46 moved the bridge to opentelemetry-instrumentation-logging;
        # older SDKs still have it (deprecated) in sdk._logs.
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            from opentelemetry.instrumentation.logging.handler import LoggingHandler
        except ImportError:
            from opentelemetry.sdk._logs import LoggingHandler
        h = LoggingHandler(level=logging.NOTSET, logger_provider=provider)
    h.addFilter(PolicyFilter())
    return h
