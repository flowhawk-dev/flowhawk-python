# SQL comment tags (sqlcommenter format) for query insights: the flow, step and service that sent a query,
# and the traceparent on sampled traces only, appended as a trailing comment. Same as the Node SDK's
# sqlcomment.ts. The Flowhawk collector reads them from pg_stat_activity, so database load and lock waits
# split by flow (docs/spec/product/query-insights.md).
from __future__ import annotations

import re
from typing import Any, Optional
from urllib.parse import quote

from opentelemetry import trace
from opentelemetry.trace import format_trace_id
from opentelemetry.context import Context, get_current

from .state import rate_for
from .tagging import flow_of_context
from .tail import trace_hash

_service = ""
_enabled = True
_TAGGED = re.compile(r"/\*[^*]*='[^*]*\*/\s*;?\s*$")
_SEMI = re.compile(r"\s*;\s*$")


def set_sql_comments(on: bool, service: str) -> None:
    global _service, _enabled
    _enabled, _service = on, service


def _enc(v: str) -> str:
    # encodeURIComponent, then escape single quotes (sqlcommenter).
    return quote(v, safe="!~*'()").replace("'", "\\'")


def sql_comment(ctx: Optional[Context] = None) -> str:
    """The comment for the current context, e.g. /*flow='checkout',service='api',step='pay'*/, or "" outside a flow and trace."""
    ctx = ctx if ctx is not None else get_current()
    fs = flow_of_context(ctx)
    tags: list[tuple[str, str]] = []
    if fs:
        tags.append(("flow", fs.flow))
    if _service:
        tags.append(("service", _service))
    if fs:
        tags.append(("step", fs.step))
    sc = trace.get_current_span(ctx).get_span_context()
    if sc.is_valid and trace_hash(sc.trace_id) < rate_for(fs.flow if fs else None):
        tags.append(("traceparent", f"00-{format_trace_id(sc.trace_id)}-{sc.span_id:016x}-0{int(sc.trace_flags) & 1}"))
    if not fs and len(tags) < 2:
        return ""  # only the service name: not worth changing the query text
    return "/*" + ",".join(f"{k}='{_enc(v)}'" for k, v in tags) + "*/"


def tag_sql(sql: str, ctx: Optional[Context] = None) -> str:
    """Appends the comment tags to a query, before a trailing semicolon. Leaves a query that already has tags alone."""
    if not _enabled or not isinstance(sql, str) or _TAGGED.search(sql):
        return sql
    c = sql_comment(ctx)
    if not c:
        return sql
    m = _SEMI.search(sql)
    return f"{sql[: m.start()]} {c};" if m else f"{sql} {c}"


def instrument_psycopg(module: Any = None) -> bool:
    """Tags every query sent through psycopg 3 cursors, when the app uses it. Returns whether it was found."""
    if module is None:
        try:
            import psycopg as module  # type: ignore[no-redef]
        except Exception:
            return False
    for name in ("Cursor", "AsyncCursor", "ClientCursor", "AsyncClientCursor", "ServerCursor", "AsyncServerCursor"):
        cls = getattr(module, name, None)
        execute = getattr(cls, "execute", None)
        if cls is None or execute is None or getattr(execute, "_flowhawk", False):
            continue
        cls.execute = _wrap(execute)
    return True


def _wrap(execute: Any) -> Any:
    # Plain strings only: psycopg.sql.Composed and prepared statements keep their text.
    def wrapped(self: Any, query: Any, *args: Any, **kwargs: Any) -> Any:
        return execute(self, tag_sql(query) if isinstance(query, str) else query, *args, **kwargs)

    wrapped._flowhawk = True  # type: ignore[attr-defined]
    return wrapped


def instrument_sqlalchemy() -> bool:
    """Tags every statement SQLAlchemy sends (any driver, including psycopg2 and mysqlclient). Returns whether it was found."""
    try:
        from sqlalchemy import event
        from sqlalchemy.engine import Engine
    except Exception:
        return False

    if not event.contains(Engine, "before_cursor_execute", _before_cursor_execute):
        event.listen(Engine, "before_cursor_execute", _before_cursor_execute, retval=True)
    return True


def _before_cursor_execute(conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool) -> tuple:
    return tag_sql(statement), parameters
