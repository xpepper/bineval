import pytest

from bineval.evaluator import BinaryEvaluator
from bineval.models import Question

from .fakes import FakeProvider

QUESTIONS = [
    Question(id="q1", text="Are all facts supported by the source?", dimension="consistency"),
    Question(id="q2", text="Is the summary fluent?", dimension="fluency"),
    Question(id="q3", text="Are named entities accurate?", dimension="consistency"),
]


def test_evaluate_builds_verdicts_and_scores():
    responses = [
        '{"satisfied": false, "explanation": "fabricated date"}',
        '{"satisfied": true, "explanation": "reads well"}',
        '{"satisfied": true, "explanation": "entities correct"}',
    ]
    ev = BinaryEvaluator(FakeProvider(responses))

    result = ev.evaluate("SOURCE", "SUMMARY", QUESTIONS)

    assert [v.satisfied for v in result.verdicts] == [False, True, True]
    assert result.verdicts[0].explanation == "fabricated date"
    assert result.overall_score == pytest.approx(2 / 3)
    by_dim = {d.dimension: d.score for d in result.dimension_scores}
    assert by_dim["consistency"] == pytest.approx(0.5)
    assert by_dim["fluency"] == pytest.approx(1.0)


def test_evaluate_one_call_per_question_with_context():
    provider = FakeProvider(
        ['{"satisfied": true, "explanation": "ok"}'] * len(QUESTIONS)
    )
    ev = BinaryEvaluator(provider)

    ev.evaluate("THE-SOURCE-DOC", "THE-OUTPUT", QUESTIONS)

    assert len(provider.calls) == len(QUESTIONS)
    first_user = provider.calls[0]["messages"][-1]["content"]
    assert "THE-SOURCE-DOC" in first_user
    assert "THE-OUTPUT" in first_user
    assert "Are all facts supported" in first_user


def test_evaluate_tolerates_yes_no_answer_field():
    responses = [
        '{"answer": "no", "explanation": "bad"}',
        '{"answer": "yes", "explanation": "good"}',
        '{"answer": "YES", "explanation": "good"}',
    ]
    ev = BinaryEvaluator(FakeProvider(responses))

    result = ev.evaluate("x", "y", QUESTIONS)

    assert [v.satisfied for v in result.verdicts] == [False, True, True]


def test_evaluate_with_scale_rescales():
    responses = ['{"satisfied": true, "explanation": "ok"}'] * len(QUESTIONS)
    ev = BinaryEvaluator(FakeProvider(responses))

    result = ev.evaluate("x", "y", QUESTIONS, scale=(1, 5))

    assert result.overall_score == pytest.approx(1.0)
    assert result.rescaled_overall == pytest.approx(5.0)


def test_failing_verdicts_exposed():
    responses = [
        '{"satisfied": false, "explanation": "fabricated date"}',
        '{"satisfied": true, "explanation": "reads well"}',
        '{"satisfied": false, "explanation": "wrong attribution"}',
    ]
    ev = BinaryEvaluator(FakeProvider(responses))

    result = ev.evaluate("x", "y", QUESTIONS)

    failing = result.failing_verdicts()
    assert {v.question.id for v in failing} == {"q1", "q3"}
