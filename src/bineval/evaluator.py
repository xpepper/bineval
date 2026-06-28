"""Binary evaluation and scoring (§3.2).

Answers each question independently with the evaluator LLM, producing a verdict
``f_E(x, y, q_i) in {0, 1}`` plus an explanation, then aggregates via ``scoring``.
"""

from __future__ import annotations

from .models import EvalResult, Question, Verdict
from .prompts import evaluate as evaluate_prompt
from .providers.base import LLMProvider, Message, json_complete
from .scoring import build_eval_result

_TRUTHY = {"yes", "true", "1", "y"}


class BinaryEvaluator:
    """Evaluates an output against a set of binary questions."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        temperature: float = 0.0,
        retries: int = 1,
    ) -> None:
        self.provider = provider
        self.temperature = temperature
        self.retries = retries

    def evaluate(
        self,
        input_x: str,
        output_y: str,
        questions: list[Question],
        scale: tuple[float, float] | None = None,
    ) -> EvalResult:
        verdicts = [self._answer(input_x, output_y, q) for q in questions]
        return build_eval_result(verdicts, scale=scale)

    def _answer(self, input_x: str, output_y: str, question: Question) -> Verdict:
        messages: list[Message] = [
            {
                "role": "user",
                "content": evaluate_prompt.evaluate_user(input_x, output_y, question),
            }
        ]
        item = json_complete(
            self.provider,
            messages,
            system=evaluate_prompt.EVALUATE_SYSTEM,
            temperature=self.temperature,
            retries=self.retries,
        )
        return Verdict(
            question=question,
            satisfied=_parse_satisfied(item),
            explanation=str(item.get("explanation", "")),
        )


def _parse_satisfied(item: dict) -> bool:
    if "satisfied" in item:
        return bool(item["satisfied"])
    return str(item.get("answer", "")).strip().lower() in _TRUTHY
