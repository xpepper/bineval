import pytest

from bineval.providers.anthropic import AnthropicProvider
from bineval.providers.factory import build_provider
from bineval.providers.openai_compat import OpenAICompatProvider
from bineval.presets import PRESETS


class FakeOpenAIClient:
    """Records the kwargs passed to chat.completions.create and returns canned text."""

    def __init__(self, content="REPLY"):
        self.captured = None
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.captured = kwargs
                msg = type("M", (), {"content": content})()
                choice = type("C", (), {"message": msg})()
                return type("R", (), {"choices": [choice]})()

        self.chat = type("Chat", (), {"completions": _Completions()})()


def test_openai_compat_prepends_system_and_returns_content():
    client = FakeOpenAIClient(content="hello world")
    provider = OpenAICompatProvider(model="m1", client=client)

    out = provider.complete(
        [{"role": "user", "content": "hi"}], system="be terse", temperature=0.0
    )

    assert out == "hello world"
    assert client.captured["model"] == "m1"
    assert client.captured["temperature"] == 0.0
    roles = [m["role"] for m in client.captured["messages"]]
    assert roles == ["system", "user"]
    assert client.captured["messages"][0]["content"] == "be terse"


def test_openai_compat_no_system_message_when_absent():
    client = FakeOpenAIClient()
    provider = OpenAICompatProvider(model="m1", client=client)

    provider.complete([{"role": "user", "content": "hi"}])

    roles = [m["role"] for m in client.captured["messages"]]
    assert roles == ["user"]


class FakeAnthropicClient:
    def __init__(self, text="A-REPLY"):
        self.captured = None
        outer = self

        class _Messages:
            def create(self, **kwargs):
                outer.captured = kwargs
                block = type("B", (), {"text": text})()
                return type("R", (), {"content": [block]})()

        self.messages = _Messages()


def test_anthropic_passes_system_top_level():
    client = FakeAnthropicClient(text="claude says hi")
    provider = AnthropicProvider(model="claude-x", client=client)

    out = provider.complete([{"role": "user", "content": "hi"}], system="be terse")

    assert out == "claude says hi"
    assert client.captured["system"] == "be terse"
    assert client.captured["model"] == "claude-x"
    assert "max_tokens" in client.captured


def test_presets_have_expected_base_urls():
    assert PRESETS["deepseek"].base_url == "https://api.deepseek.com"
    assert PRESETS["zai"].base_url == "https://api.z.ai/api/paas/v4"
    assert PRESETS["litellm-gateway"].base_url == "http://localhost:4000/v1"


def test_build_provider_from_preset_uses_env_key():
    env = {"DEEPSEEK_API_KEY": "sk-deep"}
    provider = build_provider(
        provider="deepseek", model="deepseek-chat", env=env, client=FakeOpenAIClient()
    )
    assert isinstance(provider, OpenAICompatProvider)
    assert provider.base_url == "https://api.deepseek.com"
    assert provider.api_key == "sk-deep"
    assert provider.model == "deepseek-chat"


def test_build_provider_defaults_to_openai_compat_from_env():
    env = {
        "BINEVAL_BASE_URL": "http://localhost:4000/v1",
        "BINEVAL_API_KEY": "sk-local",
        "BINEVAL_MODEL": "my-alias",
    }
    provider = build_provider(env=env, client=FakeOpenAIClient())
    assert isinstance(provider, OpenAICompatProvider)
    assert provider.base_url == "http://localhost:4000/v1"
    assert provider.model == "my-alias"


def test_build_provider_anthropic():
    env = {"ANTHROPIC_API_KEY": "sk-ant"}
    provider = build_provider(
        provider="anthropic", model="claude-x", env=env, client=FakeAnthropicClient()
    )
    assert isinstance(provider, AnthropicProvider)
    assert provider.model == "claude-x"
