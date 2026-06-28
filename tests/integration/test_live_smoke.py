"""Opt-in smoke test against a real OpenAI-compatible endpoint.

Skipped unless BINEVAL_INTEGRATION is set and a provider is configured, e.g.:

    export BINEVAL_INTEGRATION=1
    export BINEVAL_BASE_URL=http://localhost:4000/v1
    export BINEVAL_API_KEY=...   BINEVAL_MODEL=<alias>
    uv run pytest -m integration

or use a preset:  BINEVAL_PROVIDER=deepseek DEEPSEEK_API_KEY=... BINEVAL_MODEL=deepseek-chat
"""

import os

import pytest

from bineval.evaluator import BinaryEvaluator
from bineval.providers.factory import build_provider
from bineval.questions import QuestionGenerator

pytestmark = pytest.mark.integration


@pytest.fixture
def provider():
    if not os.environ.get("BINEVAL_INTEGRATION"):
        pytest.skip("set BINEVAL_INTEGRATION=1 to run live integration tests")
    return build_provider(provider=os.environ.get("BINEVAL_PROVIDER"))


def test_generate_and_evaluate_end_to_end(provider):
    gen = QuestionGenerator(provider)
    questions = gen.generate(
        "Summarize the source article faithfully and concisely.",
        dimensions=["consistency", "fluency"],
    )
    assert questions, "expected at least one generated question"

    evaluator = BinaryEvaluator(provider)
    result = evaluator.evaluate(
        input_x="The cat sat on the mat. It was a sunny day.",
        output_y="A cat rested on a mat on a sunny day.",
        questions=questions,
        scale=(1, 5),
    )
    assert 0.0 <= result.overall_score <= 1.0
    assert result.rescaled_overall is not None
