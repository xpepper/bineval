"""Provider protocol plus structured-output helpers.

A provider is anything with a ``complete()`` method matching ``LLMProvider``.
Concrete implementations (OpenAI-compatible, Anthropic) live alongside this module.
``json_complete`` wraps a provider call and tolerantly extracts JSON from the reply,
retrying a configurable number of times when the model returns unparseable text.
"""

from __future__ import annotations

import json
from typing import Any, Protocol, TypedDict, runtime_checkable


class Message(TypedDict):
    """A chat message in the OpenAI/Anthropic-style ``{role, content}`` shape."""

    role: str
    content: str


class ProviderError(Exception):
    """Raised when a provider call fails."""


class JSONExtractionError(ProviderError):
    """Raised when no parseable JSON can be recovered from a model reply."""


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal interface every provider implements."""

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        """Return the model's text reply for ``messages`` (optionally with a system prompt)."""
        ...


def _strip_code_fences(text: str) -> str:
    """Remove a single surrounding ``` / ```json fence if present."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    # drop opening fence (``` or ```json) and a trailing fence if present
    lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _find_balanced_span(text: str) -> str | None:
    """Return the first balanced {...} or [...] block, respecting JSON strings."""
    start = None
    opener = closer = ""
    for i, ch in enumerate(text):
        if ch in "{[":
            start = i
            opener, closer = ch, "}" if ch == "{" else "]"
            break
    if start is None:
        return None

    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_json(text: str) -> Any:
    """Tolerantly extract a JSON value from a model reply.

    Handles plain JSON, ```/```json code fences, and JSON embedded in prose.
    Raises ``JSONExtractionError`` if nothing parseable is found.
    """
    candidates = []
    unfenced = _strip_code_fences(text)
    candidates.append(unfenced)
    span = _find_balanced_span(unfenced)
    if span is not None:
        candidates.append(span)

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
    raise JSONExtractionError(f"could not extract JSON from reply: {text!r}")


def json_complete(
    provider: LLMProvider,
    messages: list[Message],
    *,
    system: str | None = None,
    temperature: float = 0.0,
    retries: int = 0,
    **kwargs: Any,
) -> Any:
    """Call ``provider.complete`` and extract JSON, retrying on parse failure.

    ``retries`` is the number of *additional* attempts after the first.
    """
    last_error: JSONExtractionError | None = None
    for _ in range(retries + 1):
        reply = provider.complete(
            messages, system=system, temperature=temperature, **kwargs
        )
        try:
            return extract_json(reply)
        except JSONExtractionError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error
