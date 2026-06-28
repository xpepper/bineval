"""Ready-made provider presets for the user's available OpenAI-compatible endpoints."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    """A named OpenAI-compatible endpoint and the env var holding its API key."""

    name: str
    base_url: str
    env_key: str
    default_model: str | None = None


PRESETS: dict[str, Preset] = {
    "litellm-gateway": Preset(
        name="litellm-gateway",
        base_url="http://localhost:4000/v1",
        env_key="BINEVAL_API_KEY",
    ),
    "deepseek": Preset(
        name="deepseek",
        base_url="https://api.deepseek.com",
        env_key="DEEPSEEK_API_KEY",
        default_model="deepseek-chat",
    ),
    "zai": Preset(
        name="zai",
        base_url="https://api.z.ai/api/paas/v4",
        env_key="ZAI_API_KEY",
        default_model="glm-4.6",
    ),
}
