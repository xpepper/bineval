"""Optional Anthropic provider.

Only needed if you have an Anthropic API key. The ``anthropic`` package is an
optional dependency, imported lazily. A ``client`` can be injected for testing.
"""

from __future__ import annotations

from typing import Any

from .base import Message, ProviderError


class AnthropicProvider:
    def __init__(
        self,
        model: str | None,
        *,
        api_key: str | None = None,
        client: Any | None = None,
        max_tokens: int = 4096,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from anthropic import Anthropic
            except ImportError as exc:
                raise ProviderError(
                    "the 'anthropic' package is required; install bineval[anthropic]"
                ) from exc
            self._client = Anthropic(api_key=self.api_key)
        return self._client

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        if not self.model:
            raise ProviderError("no model configured for AnthropicProvider")
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": temperature,
            "messages": [dict(m) for m in messages],
            **kwargs,
        }
        if system:
            params["system"] = system
        response = self.client.messages.create(**params)
        return response.content[0].text
