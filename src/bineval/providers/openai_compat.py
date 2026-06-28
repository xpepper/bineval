"""OpenAI-compatible provider — the default path.

Works against any OpenAI-compatible endpoint: a local LiteLLM gateway, DeepSeek,
Z.ai, vLLM/Ollama servers, OpenAI itself, etc. A ``client`` can be injected for
testing; otherwise an ``openai.OpenAI`` client is created lazily.
"""

from __future__ import annotations

from typing import Any

from .base import Message, ProviderError


class OpenAICompatProvider:
    def __init__(
        self,
        model: str | None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
        default_kwargs: dict | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.default_kwargs = default_kwargs or {}
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - dependency always present
                raise ProviderError("the 'openai' package is required") from exc
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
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
            raise ProviderError("no model configured for OpenAICompatProvider")
        payload: list[dict] = []
        if system:
            payload.append({"role": "system", "content": system})
        payload.extend(dict(m) for m in messages)

        call_kwargs = {**self.default_kwargs, **kwargs}
        response = self.client.chat.completions.create(
            model=self.model,
            messages=payload,
            temperature=temperature,
            **call_kwargs,
        )
        return response.choices[0].message.content or ""
