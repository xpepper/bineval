"""Binary question generation (§3.1): the decomposition function Q = F_LLM(T; M)."""

from __future__ import annotations

import json

from .models import Question
from .prompts import meta_prompt
from .providers.base import LLMProvider, Message, json_complete


class QuestionGenerator:
    """Generates atomic binary questions from a task prompt via two-step decomposition."""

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

    def generate(
        self, task: str, dimensions: list[str] | None = None
    ) -> list[Question]:
        requirements = self._summarize(task, dimensions)
        return self._decompose(task, requirements, dimensions)

    def _summarize(self, task: str, dimensions: list[str] | None) -> list[dict]:
        messages: list[Message] = [
            {"role": "user", "content": meta_prompt.summarize_user(task, dimensions)}
        ]
        result = json_complete(
            self.provider,
            messages,
            system=meta_prompt.SUMMARIZE_SYSTEM,
            temperature=self.temperature,
            retries=self.retries,
        )
        return list(result)

    def _decompose(
        self, task: str, requirements: list[dict], dimensions: list[str] | None
    ) -> list[Question]:
        requirements_json = json.dumps(requirements, ensure_ascii=False, indent=2)
        messages: list[Message] = [
            {
                "role": "user",
                "content": meta_prompt.decompose_user(task, requirements_json, dimensions),
            }
        ]
        result = json_complete(
            self.provider,
            messages,
            system=meta_prompt.DECOMPOSE_SYSTEM,
            temperature=self.temperature,
            retries=self.retries,
        )
        return [self._to_question(i, item) for i, item in enumerate(result)]

    @staticmethod
    def _to_question(index: int, item: dict) -> Question:
        return Question(
            id=str(item.get("id") or f"q{index + 1}"),
            text=item["text"],
            dimension=item.get("dimension") or "general",
            violation_example=item.get("violation_example"),
        )
