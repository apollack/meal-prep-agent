# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Observability, structured JSON logging, PII redaction, and distributed tracing.

Provides:
- ``sanitize_pii`` & ``PIIRedactionFilter``: Regex-based scrubbing of emails,
  phone numbers, physical street addresses, and credit card numbers.
- ``StructuredJsonFormatter`` & ``configure_structured_logging``: Valid JSON log
  formatting with ``timestamp``, ``level``, ``trace_id``, ``span_id``,
  ``event_type``, and ``payload``.
- ``TraceContext``: Sync/async context manager generating ``trace_id`` and
  ``span_id``, propagating parent span contexts via ``contextvars``, and
  measuring execution latency in milliseconds.
- ``log_intent_outcome``: Structured comparison of requested meal-planning goals
  against generated recipes and ``AllergenGuardrail`` results.
- ``traced_tool``: Signature-preserving decorator wrapping ADK tools in spans.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import json
import logging
import re
import sys
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

TELEMETRY_LOGGER_NAME = "meal_prep_agent.telemetry"
REDACTED_TOKEN = "[REDACTED]"

_ACTIVE_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "meal_prep_active_trace_id", default=None
)
_ACTIVE_SPAN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "meal_prep_active_span_id", default=None
)

# Order matters: match 13-19 digit credit cards before 10-11 digit phone numbers.
_CREDIT_CARD_PATTERN = re.compile(
    r"\b(?:\d{4}[ -]){3}\d{1,4}\b|\b\d{4}[ -]\d{6}[ -]\d{5}\b|\b\d{13,19}\b"
)
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-])?(?:\(\d{3}\)|\b\d{3})[\s.-]\d{3}[\s.-]\d{4}\b"
)
_ADDRESS_PATTERN = re.compile(
    r"\b\d{1,6}[ ]+[A-Za-z0-9. ]{1,40}\b"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|"
    r"Court|Ct|Way|Place|Pl|Terrace|Ter|Parkway|Pkwy|Circle|Cir)\.?"
    r"(?:,?[ ]*(?:Apt|Suite|Ste|Unit|#)[ ]*[A-Za-z0-9-]+)?"
    r"(?:,[ ]*[A-Za-z ]+,[ ]*[A-Z]{2}[ ]+\d{5}(?:-\d{4})?)?",
    re.IGNORECASE,
)


def get_current_trace_id() -> str | None:
    """Return the active ``trace_id`` in the current execution context, if any."""
    return _ACTIVE_TRACE_ID.get()


def get_current_span_id() -> str | None:
    """Return the active ``span_id`` in the current execution context, if any."""
    return _ACTIVE_SPAN_ID.get()


def sanitize_pii(value: Any) -> Any:
    """Recursively redact emails, phone numbers, addresses, and credit cards.

    Args:
        value: Arbitrary string, mapping, sequence, or primitive value.

    Returns:
        Sanitized structure with PII substrings replaced by ``'[REDACTED]'``.
    """
    if isinstance(value, str):
        scrubbed = _CREDIT_CARD_PATTERN.sub(REDACTED_TOKEN, value)
        scrubbed = _EMAIL_PATTERN.sub(REDACTED_TOKEN, scrubbed)
        scrubbed = _PHONE_PATTERN.sub(REDACTED_TOKEN, scrubbed)
        scrubbed = _ADDRESS_PATTERN.sub(REDACTED_TOKEN, scrubbed)
        return scrubbed
    if isinstance(value, dict):
        return {str(k): sanitize_pii(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_pii(item) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize_pii(item) for item in value)
    if isinstance(value, set):
        return [sanitize_pii(item) for item in sorted(value, key=str)]
    return value


class PIIRedactionFilter(logging.Filter):
    """Logging filter that scrubs PII from log messages, args, and payloads."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize ``record`` in-place and allow it through to handlers."""
        try:
            rendered = record.getMessage()
            record.msg = sanitize_pii(rendered)
            record.args = ()
        except Exception:
            if isinstance(record.msg, str):
                record.msg = sanitize_pii(record.msg)

        raw_payload = getattr(record, "payload", None)
        if raw_payload is not None:
            record.payload = sanitize_pii(raw_payload)
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Format Python ``LogRecord`` instances as single-line structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize ``record`` into a JSON string with trace and payload fields."""
        message = sanitize_pii(record.getMessage())
        trace_id = (
            getattr(record, "trace_id", None)
            or get_current_trace_id()
            or "no-active-trace"
        )
        span_id = (
            getattr(record, "span_id", None)
            or get_current_span_id()
            or "no-active-span"
        )
        parent_span_id = getattr(record, "parent_span_id", None)
        event_type = str(getattr(record, "event_type", None) or "log")

        raw_payload = getattr(record, "payload", None)
        if isinstance(raw_payload, dict):
            payload: dict[str, Any] = sanitize_pii(raw_payload)
        elif raw_payload is not None:
            payload = {"value": sanitize_pii(raw_payload)}
        else:
            payload = {"message": message}

        log_object: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc,  # noqa: UP017
            ).isoformat(),
            "level": record.levelname,
            "trace_id": str(trace_id),
            "span_id": str(span_id),
            "parent_span_id": str(parent_span_id) if parent_span_id else None,
            "event_type": event_type,
            "logger": record.name,
            "message": message,
            "payload": payload,
        }
        if record.exc_info:
            log_object["exception"] = sanitize_pii(
                self.formatException(record.exc_info)
            )
        return json.dumps(log_object, default=str)


def _ensure_pii_filter(target: logging.Logger | logging.Handler) -> None:
    """Attach ``PIIRedactionFilter`` to ``target`` if not already present."""
    if not any(isinstance(f, PIIRedactionFilter) for f in target.filters):
        target.addFilter(PIIRedactionFilter())


def configure_structured_logging(
    level: int = logging.INFO,
    stream: Any = None,
) -> logging.Logger:
    """Configure structured JSON logging and attach ``PIIRedactionFilter`` globally.

    Attaches ``PIIRedactionFilter`` to the root logger, every existing root
    handler, and the dedicated structured JSON handler on the telemetry logger.

    Args:
        level: Minimum logging level for the telemetry logger.
        stream: Optional output stream override (defaults to ``sys.stdout``).

    Returns:
        Configured ``logging.Logger`` for ``meal_prep_agent.telemetry``.
    """
    root_logger = logging.getLogger()
    _ensure_pii_filter(root_logger)
    for handler in root_logger.handlers:
        _ensure_pii_filter(handler)

    telemetry_logger = logging.getLogger(TELEMETRY_LOGGER_NAME)
    telemetry_logger.setLevel(level)
    _ensure_pii_filter(telemetry_logger)

    if stream is not None:
        # Replace stream handler when an explicit capture stream is supplied (e.g. tests).
        telemetry_logger.handlers = [
            h
            for h in telemetry_logger.handlers
            if not getattr(h, "_is_meal_prep_json_handler", False)
        ]

    has_json_handler = any(
        getattr(h, "_is_meal_prep_json_handler", False)
        for h in telemetry_logger.handlers
    )
    if not has_json_handler:
        json_handler = logging.StreamHandler(
            stream if stream is not None else sys.stdout
        )
        json_handler.setLevel(level)
        json_handler.setFormatter(StructuredJsonFormatter())
        _ensure_pii_filter(json_handler)
        json_handler._is_meal_prep_json_handler = True  # type: ignore[attr-defined]
        telemetry_logger.addHandler(json_handler)

    return telemetry_logger


# Initialize default structured JSON logger and root PII filters on import.
telemetry_logger = configure_structured_logging()


def emit_structured_log(
    event_type: str,
    payload: dict[str, Any],
    *,
    message: str = "",
    level: int = logging.INFO,
    trace_id: str | None = None,
    span_id: str | None = None,
    parent_span_id: str | None = None,
) -> dict[str, Any]:
    """Emit a sanitized structured JSON log record and return its dictionary form.

    Args:
        event_type: Semantic telemetry category (e.g. ``'tool_execution'``).
        payload: Event metadata dictionary (automatically PII-sanitized).
        message: Human-readable summary string (automatically PII-sanitized).
        level: Python logging level constant.
        trace_id: Optional explicit ``trace_id`` (falls back to active ``TraceContext``).
        span_id: Optional explicit ``span_id`` (falls back to active ``TraceContext``).
        parent_span_id: Optional parent span identifier.

    Returns:
        The sanitized structured record dictionary that was logged.
    """
    resolved_trace = trace_id or get_current_trace_id() or uuid.uuid4().hex
    resolved_span = span_id or get_current_span_id() or uuid.uuid4().hex[:16]
    sanitized_payload = sanitize_pii(payload)
    sanitized_message = sanitize_pii(message or event_type)

    telemetry_logger.log(
        level,
        sanitized_message,
        extra={
            "trace_id": resolved_trace,
            "span_id": resolved_span,
            "parent_span_id": parent_span_id,
            "event_type": event_type,
            "payload": sanitized_payload,
        },
    )
    return {
        "trace_id": resolved_trace,
        "span_id": resolved_span,
        "parent_span_id": parent_span_id,
        "event_type": event_type,
        "message": sanitized_message,
        "payload": sanitized_payload,
    }


class TraceContext:
    """Lightweight distributed tracing context manager (sync and async).

    Generates unique ``trace_id`` and ``span_id`` identifiers, automatically
    inherits ``trace_id`` and ``parent_span_id`` from enclosing ``TraceContext``
    scopes across agent and tool calls, and measures execution latency in
    milliseconds.
    """

    def __init__(
        self,
        operation_name: str,
        *,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        event_type: str = "trace_span",
        metadata: dict[str, Any] | None = None,
        auto_log: bool = True,
    ) -> None:
        """Initialize a new ``TraceContext`` span.

        Args:
            operation_name: Descriptive span name (e.g. ``'tool.search_recipes'``).
            trace_id: Optional explicit trace ID; inherits active trace when omitted.
            parent_span_id: Optional explicit parent span ID; inherits active span when omitted.
            event_type: Event label used when logging span completion.
            metadata: Optional span attributes (automatically PII-sanitized).
            auto_log: Emit a structured JSON span record on exit when ``True``.
        """
        active_trace = get_current_trace_id()
        active_span = get_current_span_id()

        self.operation_name = operation_name
        self._prior_trace_id: str | None = active_trace
        self.trace_id: str = trace_id or active_trace or uuid.uuid4().hex
        self.parent_span_id: str | None = (
            parent_span_id if parent_span_id is not None else active_span
        )
        self.span_id: str = uuid.uuid4().hex[:16]
        self.event_type = event_type
        self.metadata: dict[str, Any] = sanitize_pii(metadata or {})
        self.auto_log = auto_log

        self.start_perf: float = 0.0
        self.latency_ms: float = 0.0
        self.status: str = "ok"
        self._trace_token: contextvars.Token[str | None] | None = None
        self._span_token: contextvars.Token[str | None] | None = None

    def start(self) -> TraceContext:
        """Activate this span in ``contextvars`` and start the high-res timer."""
        self._trace_token = _ACTIVE_TRACE_ID.set(self.trace_id)
        self._span_token = _ACTIVE_SPAN_ID.set(self.span_id)
        self.start_perf = time.perf_counter()
        return self

    def finish(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
    ) -> None:
        """Stop the timer, log span metrics, and restore parent ``contextvars``."""
        elapsed_ms = (time.perf_counter() - self.start_perf) * 1000.0
        self.latency_ms = round(max(0.0, elapsed_ms), 3)
        if exc_type is not None:
            self.status = "error"

        if self.auto_log:
            span_payload: dict[str, Any] = {
                "operation": self.operation_name,
                "parent_span_id": self.parent_span_id,
                "latency_ms": self.latency_ms,
                "status": self.status,
                "metadata": sanitize_pii(self.metadata),
            }
            if exc_val is not None:
                span_payload["error"] = sanitize_pii(str(exc_val))

            emit_structured_log(
                self.event_type,
                span_payload,
                message=f"Span {self.operation_name} completed in {self.latency_ms:.3f}ms",
                level=logging.ERROR if exc_type is not None else logging.INFO,
                trace_id=self.trace_id,
                span_id=self.span_id,
                parent_span_id=self.parent_span_id,
            )

        if self._span_token is not None:
            try:
                _ACTIVE_SPAN_ID.reset(self._span_token)
            except ValueError:
                _ACTIVE_SPAN_ID.set(self.parent_span_id)
            self._span_token = None
        if self._trace_token is not None:
            try:
                _ACTIVE_TRACE_ID.reset(self._trace_token)
            except ValueError:
                _ACTIVE_TRACE_ID.set(self._prior_trace_id)
            self._trace_token = None

    def __enter__(self) -> TraceContext:
        """Enter synchronous span scope."""
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Exit synchronous span scope."""
        self.finish(exc_type, exc_val)

    async def __aenter__(self) -> TraceContext:
        """Enter asynchronous span scope."""
        return self.start()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Exit asynchronous span scope."""
        self.finish(exc_type, exc_val)


def log_intent_outcome(
    trace_id: str | None,
    user_intent_dict: dict[str, Any],
    executed_outcome_dict: dict[str, Any],
) -> dict[str, Any]:
    """Emit a structured ``intent_vs_outcome`` telemetry record.

    Compares the user's requested meal-plan goals (dietary focus, allergen
    exclusions, household size, meal count) against the actual recipes generated,
    HITL plan status, and ``AllergenGuardrail`` checks passed.

    Args:
        trace_id: Trace identifier tying intent and outcome to the chat turn.
        user_intent_dict: Requested meal-planning goals and constraints.
        executed_outcome_dict: Actual recipes produced, plan state, and guardrail checks.

    Returns:
        Structured dictionary emitted to the JSON telemetry log.
    """
    clean_intent = sanitize_pii(user_intent_dict)
    clean_outcome = sanitize_pii(executed_outcome_dict)

    guardrail_passed = bool(clean_outcome.get("guardrail_passed", True))
    generated_recipes = clean_outcome.get("recipes_generated") or []
    requested_meals = clean_intent.get("requested_meal_count")

    meal_count_matched = (
        len(generated_recipes) >= int(requested_meals)
        if isinstance(requested_meals, int) and requested_meals > 0
        else True
    )
    comparison = {
        "guardrail_passed": guardrail_passed,
        "allergen_self_corrected": bool(
            clean_outcome.get("allergen_self_corrected", False)
        ),
        "generated_recipe_count": len(generated_recipes)
        if isinstance(generated_recipes, list)
        else 0,
        "meal_count_matched": meal_count_matched,
        "goal_satisfied": guardrail_passed and meal_count_matched,
    }

    payload = {
        "user_intent": clean_intent,
        "executed_outcome": clean_outcome,
        "comparison": comparison,
    }
    return emit_structured_log(
        "intent_vs_outcome",
        payload,
        message="Logged meal-plan intent vs. executed outcome comparison.",
        trace_id=trace_id,
    )


def _summarize_tool_args(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Extract serializable, PII-sanitized tool arguments (omitting ADK ToolContext)."""
    try:
        bound = inspect.signature(func).bind_partial(*args, **kwargs)
        raw_map = dict(bound.arguments)
    except TypeError:
        raw_map = {**{f"arg_{i}": v for i, v in enumerate(args)}, **kwargs}

    filtered: dict[str, Any] = {}
    for key, val in raw_map.items():
        if key == "tool_context":
            continue
        if hasattr(val, "model_dump"):
            filtered[key] = sanitize_pii(val.model_dump())
        elif isinstance(val, (str, int, float, bool, list, dict, tuple)) or val is None:
            filtered[key] = sanitize_pii(val)
        else:
            filtered[key] = sanitize_pii(str(val))
    return filtered


def traced_tool(func: F) -> F:
    """Wrap a sync or async ADK tool in a ``TraceContext`` span and JSON log.

    Preserves ``__name__``, ``__doc__``, ``__annotations__``, and ``__wrapped__``
    so ADK's automatic ``FunctionDeclaration`` schema introspection is unchanged.
    """
    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
            safe_args = _summarize_tool_args(func, args, kwargs)
            async with TraceContext(
                f"tool.{func.__name__}",
                event_type="tool_span",
                metadata={"tool_name": func.__name__, "args": safe_args},
                auto_log=False,
            ) as span:
                result = await func(*args, **kwargs)

            status = (
                result.get("status", "unknown")
                if isinstance(result, dict)
                else "completed"
            )
            emit_structured_log(
                "tool_execution",
                {
                    "tool_name": func.__name__,
                    "args": safe_args,
                    "result_status": status,
                    "latency_ms": span.latency_ms,
                },
                message=f"Tool {func.__name__} finished with status={status}",
                trace_id=span.trace_id,
                span_id=span.span_id,
                parent_span_id=span.parent_span_id,
            )
            return result

        return _async_wrapper  # type: ignore[return-value]

    @functools.wraps(func)
    def _sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        safe_args = _summarize_tool_args(func, args, kwargs)
        with TraceContext(
            f"tool.{func.__name__}",
            event_type="tool_span",
            metadata={"tool_name": func.__name__, "args": safe_args},
            auto_log=False,
        ) as span:
            result = func(*args, **kwargs)

        status = (
            result.get("status", "unknown") if isinstance(result, dict) else "completed"
        )
        emit_structured_log(
            "tool_execution",
            {
                "tool_name": func.__name__,
                "args": safe_args,
                "result_status": status,
                "latency_ms": span.latency_ms,
            },
            message=f"Tool {func.__name__} finished with status={status}",
            trace_id=span.trace_id,
            span_id=span.span_id,
            parent_span_id=span.parent_span_id,
        )
        return result

    return _sync_wrapper  # type: ignore[return-value]
