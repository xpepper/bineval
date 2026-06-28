import pytest

from bineval.models import Question, Verdict
from bineval.scoring import (
    affine_rescale,
    build_eval_result,
    overall_score,
    per_dimension_scores,
)


def q(qid: str, dimension: str) -> Question:
    return Question(id=qid, text=f"question {qid}?", dimension=dimension)


def verdict(qid: str, dimension: str, satisfied: bool) -> Verdict:
    return Verdict(question=q(qid, dimension), satisfied=satisfied, explanation="because")


def test_overall_score_is_fraction_satisfied():
    verdicts = [
        verdict("1", "consistency", True),
        verdict("2", "consistency", False),
        verdict("3", "fluency", True),
        verdict("4", "fluency", True),
    ]
    assert overall_score(verdicts) == pytest.approx(3 / 4)


def test_overall_score_empty_is_zero():
    assert overall_score([]) == 0.0


def test_per_dimension_scores_group_and_average():
    verdicts = [
        verdict("1", "consistency", True),
        verdict("2", "consistency", False),
        verdict("3", "fluency", True),
    ]
    by_dim = {d.dimension: d for d in per_dimension_scores(verdicts)}

    assert by_dim["consistency"].score == pytest.approx(0.5)
    assert by_dim["consistency"].num_questions == 2
    assert by_dim["fluency"].score == pytest.approx(1.0)
    assert by_dim["fluency"].num_questions == 1


def test_per_dimension_scores_empty():
    assert per_dimension_scores([]) == []


def test_affine_rescale_maps_unit_interval():
    assert affine_rescale(0.0, 1, 5) == pytest.approx(1.0)
    assert affine_rescale(1.0, 1, 5) == pytest.approx(5.0)
    assert affine_rescale(0.5, 1, 5) == pytest.approx(3.0)


def test_affine_rescale_requires_a_less_than_b():
    with pytest.raises(ValueError):
        affine_rescale(0.5, 5, 1)


def test_build_eval_result_aggregates_everything():
    verdicts = [
        verdict("1", "consistency", True),
        verdict("2", "consistency", False),
        verdict("3", "fluency", True),
        verdict("4", "fluency", True),
    ]
    result = build_eval_result(verdicts)

    assert result.overall_score == pytest.approx(0.75)
    assert result.rescaled_overall is None
    by_dim = {d.dimension: d.score for d in result.dimension_scores}
    assert by_dim == {"consistency": pytest.approx(0.5), "fluency": pytest.approx(1.0)}


def test_build_eval_result_with_scale_populates_rescaled():
    verdicts = [verdict("1", "consistency", True), verdict("2", "consistency", False)]
    result = build_eval_result(verdicts, scale=(1, 5))

    assert result.overall_score == pytest.approx(0.5)
    assert result.rescaled_overall == pytest.approx(3.0)
    assert result.scale == (1, 5)
    cons = next(d for d in result.dimension_scores if d.dimension == "consistency")
    assert cons.rescaled_score == pytest.approx(3.0)


def test_dimension_order_is_deterministic_first_seen():
    verdicts = [
        verdict("1", "fluency", True),
        verdict("2", "consistency", True),
        verdict("3", "fluency", True),
    ]
    dims = [d.dimension for d in per_dimension_scores(verdicts)]
    assert dims == ["fluency", "consistency"]
