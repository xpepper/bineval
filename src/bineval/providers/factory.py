"""Build a provider from a preset name, explicit args, or environment variables."""

from __future__ import annotations

import os
from typing import Any, Mapping

from ..presets import PRESETS
from .anthropic import AnthropicProvider
from .base import LLMProvider
from .openai_compat import OpenAICompatProvider


def build_provider(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    env: Mapping[str, str] | None = None,
    client: Any | None = None,
) -> LLMProvider:
    """Construct a provider.

    ``provider`` may be a preset name ("litellm-gateway", "deepseek", "zai"),
    "anthropic", or None/"openai" for a generic OpenAI-compatible endpoint
    configured via BINEVAL_BASE_URL / BINEVAL_API_KEY / BINEVAL_MODEL.
    """
    env = os.environ if env is None else env

    if provider in PRESETS:
        preset = PRESETS[provider]
        base_url = base_url or preset.base_url
        api_key = api_key or env.get(preset.env_key) or env.get("BINEVAL_API_KEY")
        model = model or preset.default_model or env.get("BINEVAL_MODEL")
        return OpenAICompatProvider(
            model=model, base_url=base_url, api_key=api_key, client=client
        )

    if provider == "anthropic":
        api_key = api_key or env.get("ANTHROPIC_API_KEY")
        return AnthropicProvider(model=model, api_key=api_key, client=client)

    # default: generic OpenAI-compatible endpoint from env
    base_url = base_url or env.get("BINEVAL_BASE_URL")
    api_key = api_key or env.get("BINEVAL_API_KEY") or env.get("OPENAI_API_KEY")
    model = model or env.get("BINEVAL_MODEL")
    return OpenAICompatProvider(
        model=model, base_url=base_url, api_key=api_key, client=client
    )
