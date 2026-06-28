"""Deterministic test doubles for the LLM provider."""

from __future__ import annotations

from bineval.providers.base import Message


class FakeProvider:
    """An ``LLMProvider`` that returns scripted responses in order.

    ``responses`` may be a list of strings (returned sequentially) or a callable
    taking (messages, system) and returning a string. Every call is recorded on
    ``self.calls`` for assertions.
    """

    def __init__(self, responses):
        self._responses = list(responses) if isinstance(responses, (list, tuple)) else responses
        self._index = 0
        self.calls: list[dict] = []

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        temperature: float = 0.0,
        **kwargs,
    ) -> str:
        self.calls.append({"messages": messages, "system": system, "temperature": temperature})
        if callable(self._responses):
            return self._responses(messages, system)
        if self._index >= len(self._responses):
            raise AssertionError("FakeProvider ran out of scripted responses")
        out = self._responses[self._index]
        self._index += 1
        return out
