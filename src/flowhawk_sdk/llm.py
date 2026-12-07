# LLM calls as OpenTelemetry gen_ai CLIENT spans. Prompts and completions are recorded only
# when the flow's policy turns on llm.capturePrompts (off by default and before any config).
#
#   with flowhawk_sdk.trace_llm(system="anthropic", model="claude-haiku-5-5", input=prompt) as call:
#       reply = client.messages.create(...)
#       call.record(output=text, input_tokens=..., output_tokens=..., finish_reason="end_turn")
#
#   @flowhawk_sdk.trace_llm(system="anthropic", model="claude-haiku-5-5")
#   def ask(q): return flowhawk_sdk.LlmResult(value=answer, output=answer, output_tokens=12)
from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Generic, Optional, TypeVar

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from .state import policy_for
from .tagging import flow_of_context

T = TypeVar("T")


@dataclass
class LlmResult(Generic[T]):
    """What a decorated function may return: `value` is returned to the caller, the rest is recorded."""

    value: T
    output: Optional[str] = None
    response_model: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    finish_reason: Optional[str] = None


class LlmCall:
    """A gen_ai span named "<operation> <model>", as a context manager or a decorator."""

    def __init__(
        self,
        system: str,
        model: str,
        operation: str = "chat",
        input: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> None:
        self._req = dict(system=system, model=model, operation=operation, input=input, max_tokens=max_tokens, temperature=temperature)
        self.span: Any = None
        self._capture = False
        self._token: Any = None
        self._response_model: Optional[str] = None

    def __enter__(self) -> "LlmCall":
        r = self._req
        fs = flow_of_context()
        p = policy_for(fs.flow if fs else None)
        self._capture = bool(p and p["llm"]["capturePrompts"] is True)
        attrs: dict[str, Any] = {
            "gen_ai.system": r["system"],
            "gen_ai.request.model": r["model"],
            "gen_ai.operation.name": r["operation"],
        }
        if r["max_tokens"] is not None:
            attrs["gen_ai.request.max_tokens"] = r["max_tokens"]
        if r["temperature"] is not None:
            attrs["gen_ai.request.temperature"] = r["temperature"]
        if self._capture and r["input"] is not None:
            attrs["gen_ai.prompt"] = r["input"]
        self.span = trace.get_tracer("flowhawk-sdk").start_span(f"{r['operation']} {r['model']}", kind=SpanKind.CLIENT, attributes=attrs)
        self._token = otel_context.attach(trace.set_span_in_context(self.span))
        return self

    def record(
        self,
        output: Optional[str] = None,
        response_model: Optional[str] = None,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        finish_reason: Optional[str] = None,
    ) -> None:
        """Records the response on the span (the completion only with capturePrompts)."""
        s = self.span
        if response_model:
            self._response_model = response_model
        if input_tokens is not None:
            s.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        if output_tokens is not None:
            s.set_attribute("gen_ai.usage.output_tokens", output_tokens)
        if finish_reason:
            s.set_attribute("gen_ai.response.finish_reasons", [finish_reason])
        if self._capture and output is not None:
            s.set_attribute("gen_ai.completion", output)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        s = self.span
        try:
            if exc is None:
                s.set_attribute("gen_ai.response.model", self._response_model or self._req["model"])
            else:
                s.set_attribute("error.type", exc_type.__name__)
                s.record_exception(exc)
                s.set_status(Status(StatusCode.ERROR, str(exc)))
        finally:
            otel_context.detach(self._token)
            s.end()
        return False

    def _done(self, r: Any) -> Any:
        if isinstance(r, LlmResult):
            self.record(r.output, r.response_model, r.input_tokens, r.output_tokens, r.finish_reason)
            return r.value
        return r

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        req = self._req
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def run_async(*a: Any, **kw: Any) -> Any:
                with LlmCall(**req) as call:
                    return call._done(await fn(*a, **kw))

            return run_async

        @functools.wraps(fn)
        def run(*a: Any, **kw: Any) -> Any:
            with LlmCall(**req) as call:
                return call._done(fn(*a, **kw))

        return run


def trace_llm(
    system: str,
    model: str,
    operation: str = "chat",
    input: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
) -> LlmCall:
    return LlmCall(system, model, operation, input, max_tokens, temperature)
