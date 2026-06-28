"""Pure scoring functions for BINEVAL (§3.2). No LLM calls here.

Per-dimension score:   S_d(x, y) = (1 / |Q_d|) * sum_{q in Q_d} f_E(x, y, q)
Overall score:         S(x, y)   = (1 / N)     * sum_{i=1..N} f_E(x, y, q_i)
Affine rescaling:      S'(x, y)  = S(x, y) * (b - a) + a
"""

from __future__ import annotations

from collections import OrderedDict

from .models import DimensionScore, EvalResult, Verdict


def overall_score(verdicts: list[Verdict]) -> float:
    """Fraction of questions answered 'yes'. Empty -> 0.0."""
    if not verdicts:
        return 0.0
    return sum(v.value for v in verdicts) / len(verdicts)


def affine_rescale(score: float, a: float, b: float) -> float:
    """Map a score in [0, 1] to the interval [a, b]."""
    if not a < b:
        raise ValueError(f"target interval requires a < b, got a={a}, b={b}")
    return score * (b - a) + a


def per_dimension_scores(
    verdicts: list[Verdict], scale: tuple[float, float] | None = None
) -> list[DimensionScore]:
    """Group verdicts by dimension and average. Dimension order is first-seen."""
    grouped: "OrderedDict[str, list[Verdict]]" = OrderedDict()
    for v in verdicts:
        grouped.setdefault(v.question.dimension, []).append(v)

    scores: list[DimensionScore] = []
    for dimension, group in grouped.items():
        s = overall_score(group)
        scores.append(
            DimensionScore(
                dimension=dimension,
                score=s,
                num_questions=len(group),
                rescaled_score=affine_rescale(s, *scale) if scale else None,
            )
        )
    return scores


def build_eval_result(
    verdicts: list[Verdict], scale: tuple[float, float] | None = None
) -> EvalResult:
    """Aggregate verdicts into an ``EvalResult`` with per-dimension and overall scores."""
    s = overall_score(verdicts)
    return EvalResult(
        verdicts=verdicts,
        dimension_scores=per_dimension_scores(verdicts, scale=scale),
        overall_score=s,
        scale=scale,
        rescaled_overall=affine_rescale(s, *scale) if scale else None,
    )
