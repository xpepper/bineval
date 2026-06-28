"""Self prompt update (§3.4).

Iteratively improves a *generation* prompt using the evaluator's failed questions
as feedback:

    generate -> evaluate -> extract lessons -> dedup -> rewrite prompt

The loop stops when an iteration produces no failing questions, or when the
maximum number of iterations is reached.
"""

from __future__ import annotations

import re

from .evaluator import BinaryEvaluator
from .models import OptimizationResult, OptimizationStep, Question, Verdict
from .prompts import note_taker as note_taker_prompt
from .prompts import updater as updater_prompt
from .providers.base import LLMProvider, Message, json_complete


class Generator:
    """Produces an output from a generation prompt and an input (the prompt is the system)."""

    def __init__(self, provider: LLMProvider, *, temperature: float = 0.0) -> None:
        self.provider = provider
        self.temperature = temperature

    def generate(self, prompt: str, input_x: str) -> str:
        messages: list[Message] = [{"role": "user", "content": input_x}]
        return self.provider.complete(
            messages, system=prompt, temperature=self.temperature
        )


class LessonExtractor:
    """Note-taker: turns failing verdicts into generalized lessons (§3.4 step 3)."""

    def __init__(
        self, provider: LLMProvider, *, temperature: float = 0.0, retries: int = 1
    ) -> None:
        self.provider = provider
        self.temperature = temperature
        self.retries = retries

    def extract(
        self, input_x: str, output_y: str, failing: list[Verdict]
    ) -> list[str]:
        if not failing:
            return []
        messages: list[Message] = [
            {
                "role": "user",
                "content": note_taker_prompt.note_taker_user(input_x, output_y, failing),
            }
        ]
        result = json_complete(
            self.provider,
            messages,
            system=note_taker_prompt.NOTE_TAKER_SYSTEM,
            temperature=self.temperature,
            retries=self.retries,
        )
        return [str(x) for x in result]


class PromptUpdater:
    """Rewrites a generation prompt to incorporate lessons (§3.4 step 4)."""

    def __init__(
        self, provider: LLMProvider, *, temperature: float = 0.0, retries: int = 1
    ) -> None:
        self.provider = provider
        self.temperature = temperature
        self.retries = retries

    def update(self, prompt: str, lessons: list[str]) -> str:
        messages: list[Message] = [
            {"role": "user", "content": updater_prompt.updater_user(prompt, lessons)}
        ]
        result = json_complete(
            self.provider,
            messages,
            system=updater_prompt.UPDATER_SYSTEM,
            temperature=self.temperature,
            retries=self.retries,
        )
        return str(result["prompt"])


def _normalize(lesson: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", lesson.lower()).strip()


def dedup_lessons(lessons: list[str]) -> list[str]:
    """Drop near-duplicate lessons (case/punctuation-insensitive), keeping first form."""
    seen: set[str] = set()
    unique: list[str] = []
    for lesson in lessons:
        key = _normalize(lesson)
        if key and key not in seen:
            seen.add(key)
            unique.append(lesson)
    return unique


class SelfPromptOptimizer:
    def __init__(
        self,
        *,
        generator: Generator,
        evaluator: BinaryEvaluator,
        note_taker: LessonExtractor,
        updater: PromptUpdater,
        questions: list[Question],
        max_iters: int = 3,
    ) -> None:
        self.generator = generator
        self.evaluator = evaluator
        self.note_taker = note_taker
        self.updater = updater
        self.questions = questions
        self.max_iters = max_iters

    def optimize(self, initial_prompt: str, inputs: list[str]) -> OptimizationResult:
        prompt = initial_prompt
        steps: list[OptimizationStep] = []
        reason = "max_iters_reached"

        for t in range(self.max_iters):
            failures: list[tuple[str, str, list[Verdict]]] = []
            for x in inputs:
                y = self.generator.generate(prompt, x)
                result = self.evaluator.evaluate(x, y, self.questions)
                failing = result.failing_verdicts()
                if failing:
                    failures.append((x, y, failing))

            num_failures = sum(len(f) for _, _, f in failures)

            if num_failures == 0:
                steps.append(
                    OptimizationStep(iteration=t, prompt=prompt, num_failures=0, lessons=[])
                )
                reason = "no_failures"
                break

            lessons: list[str] = []
            for x, y, failing in failures:
                lessons.extend(self.note_taker.extract(x, y, failing))
            lessons = dedup_lessons(lessons)

            steps.append(
                OptimizationStep(
                    iteration=t, prompt=prompt, num_failures=num_failures, lessons=lessons
                )
            )
            prompt = self.updater.update(prompt, lessons)

        return OptimizationResult(
            initial_prompt=initial_prompt,
            final_prompt=prompt,
            steps=steps,
            stopped_reason=reason,
        )
