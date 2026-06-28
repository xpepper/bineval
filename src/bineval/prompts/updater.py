"""Updater prompt: rewrite a generation prompt to incorporate lessons (§3.4 step 4)."""

from __future__ import annotations

UPDATER_SYSTEM = (
    "You improve a generation prompt by incorporating a set of lessons learned from evaluation "
    "failures. Preserve the prompt's original intent and structure; weave in the lessons as "
    "clear, concise guidance. Do not pad it with redundant or contradictory instructions. "
    'Respond ONLY with a JSON object like {"prompt": "<the full rewritten prompt>"}. '
    "No prose, no code fence."
)


def updater_user(prompt: str, lessons: list[str]) -> str:
    lessons_block = "\n".join(f"- {lesson}" for lesson in lessons)
    return (
        f"CURRENT GENERATION PROMPT:\n{prompt}\n\n"
        f"LESSONS TO INCORPORATE:\n{lessons_block}\n\n"
        'Return {"prompt": "<rewritten prompt>"}.'
    )
