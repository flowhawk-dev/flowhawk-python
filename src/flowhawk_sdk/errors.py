# Uncaught exceptions: sent as a FATAL log with exception.type, exception.message, exception.stacktrace and
# error.mechanism, so they reach Issues even when no request span was open (a crash at start-up, a worker thread).
# The previous hook still runs, so whether and how the process exits doesn't change. Same as the Node SDK.
from __future__ import annotations

import sys
import threading
import traceback
from typing import Any, Optional

from opentelemetry._logs import SeverityNumber
from opentelemetry.context import get_current

from .state import attribute_rules, policy_for
from .tagging import FLOW, STEP, flow_of_context

_provider: Any = None
_prev_sys: Any = None
_prev_thread: Any = None


def exception_attributes(e: BaseException) -> dict[str, str]:
    """exception.type, exception.message and exception.stacktrace for an exception (OpenTelemetry names)."""
    t = type(e)
    name = t.__qualname__ if t.__module__ in ("builtins", "__main__") else f"{t.__module__}.{t.__qualname__}"
    return {
        "exception.type": name,
        "exception.message": str(e),
        "exception.stacktrace": "".join(traceback.format_exception(t, e, e.__traceback__)),
    }


def report_uncaught(e: BaseException, mechanism: str) -> None:
    """Sends one FATAL log for an exception nothing caught, and flushes it. Never raises."""
    p = _provider
    if p is None or isinstance(e, (KeyboardInterrupt, SystemExit)):
        return
    try:
        ctx = get_current()
        fs = flow_of_context(ctx)
        attributes: dict[str, Any] = {**exception_attributes(e), "error.mechanism": mechanism}
        if fs:
            attributes[FLOW] = fs.flow
            attributes[STEP] = fs.step
        drop, redact = attribute_rules(policy_for(fs.flow if fs else None))
        for k in drop:
            attributes.pop(k, None)
        for k in redact:
            if k in attributes:
                attributes[k] = "[redacted]"
        p.get_logger("flowhawk-sdk").emit(
            context=ctx,
            severity_number=SeverityNumber.FATAL,
            severity_text="FATAL",
            body=f"Uncaught {attributes['exception.type']}: {e}",
            attributes=attributes,
        )
        # The process is likely about to exit: send it now.
        p.force_flush(5000)
    except Exception:
        pass


def _sys_hook(t: Any, e: BaseException, tb: Any) -> None:
    if e is not None and e.__traceback__ is None:
        e = e.with_traceback(tb)
    report_uncaught(e, "uncaught exception")
    (_prev_sys or sys.__excepthook__)(t, e, tb)


def _thread_hook(args: Any) -> None:
    if args.exc_value is not None:
        report_uncaught(args.exc_value, "uncaught exception")
    (_prev_thread or threading.__excepthook__)(args)


def install_uncaught_hooks(provider: Any) -> None:
    global _provider, _prev_sys, _prev_thread
    _provider = provider
    if sys.excepthook is not _sys_hook:
        _prev_sys = sys.excepthook
        sys.excepthook = _sys_hook
    if threading.excepthook is not _thread_hook:
        _prev_thread = threading.excepthook
        threading.excepthook = _thread_hook


def uninstall_uncaught_hooks() -> None:
    global _provider, _prev_sys, _prev_thread
    _provider = None
    if sys.excepthook is _sys_hook:
        sys.excepthook = _prev_sys or sys.__excepthook__
    if threading.excepthook is _thread_hook:
        threading.excepthook = _prev_thread or threading.__excepthook__
    _prev_sys = _prev_thread = None


def find_exception(*maps: Optional[dict]) -> Optional[BaseException]:
    """The first exception among log attribute values (logger.error("failed", err=e))."""
    for m in maps:
        for v in (m or {}).values():
            if isinstance(v, BaseException):
                return v
    return None
