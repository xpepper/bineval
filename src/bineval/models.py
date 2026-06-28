"""Core data types for BINEVAL.

These mirror the formalism of the paper (arXiv:2606.27226):

- ``Requirement`` is an item of ``R = {r_1 ... r_K}`` from Step 1 (Summarize, §3.1).
- ``Question`` is an item of ``Q = {q_1 ... q_N}`` from Step 2 (Decompose, §3.1),
  tagged with the evaluation dimension ``d`` it belongs to.
- ``Verdict`` is one ``f_E(x, y, q_i) in {0, 1}`` with its natural-language explanation ``e_i``.
- ``DimensionScore`` / ``EvalResult`` hold ``S_d`` and ``S`` (§3.2).
- ``OptimizationStep`` / ``OptimizationResult`` record the self prompt update loop (§3.4).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Requirement(BaseModel):
    """A distinct evaluation criterion extracted from the task prompt (Step 1)."""

    text: str
    dimension: str | None = None


class Question(BaseModel):
    """An atomic binary question. Answering 'yes' means the requirement is satisfied."""

    id: str
    text: str
    dimension: str
    violation_example: str | None = None


class Verdict(BaseModel):
    """An evaluator's answer to one question, with its explanation.

    ``satisfied`` is the boolean form of ``f_E``: True == 'yes' == 1.
    """

    question: Question
    satisfied: bool
    explanation: str

    @property
    def value(self) -> int:
        """``f_E(x, y, q_i) in {0, 1}``."""
        return 1 if self.satisfied else 0


class DimensionScore(BaseModel):
    """Per-dimension score ``S_d`` over the questions in dimension ``d``."""

    dimension: str
    score: float
    num_questions: int
    rescaled_score: float | None = None


class EvalResult(BaseModel):
    """Aggregated evaluation of one (input, output) pair."""

    verdicts: list[Verdict] = Field(default_factory=list)
    dimension_scores: list[DimensionScore] = Field(default_factory=list)
    overall_score: float = 0.0
    scale: tuple[float, float] | None = None
    rescaled_overall: float | None = None

    def failing_verdicts(self) -> list[Verdict]:
        """Verdicts where ``f_E == 0`` — the actionable feedback for §3.4."""
        return [v for v in self.verdicts if not v.satisfied]


class OptimizationStep(BaseModel):
    """One iteration of the self prompt update loop (§3.4)."""

    iteration: int
    prompt: str
    num_failures: int
    lessons: list[str] = Field(default_factory=list)


class OptimizationResult(BaseModel):
    """Outcome of the self prompt update loop (§3.4)."""

    initial_prompt: str
    final_prompt: str
    steps: list[OptimizationStep] = Field(default_factory=list)
    stopped_reason: str = ""
