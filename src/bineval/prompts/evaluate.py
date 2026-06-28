"""Prompt for answering a single binary evaluation question (§3.2)."""

from __future__ import annotations

from ..models import Question

EVALUATE_SYSTEM = (
    "You are a careful evaluator. You are given a source/input, a candidate output, and one "
    "yes/no question about the output. Answer the question based strictly on the given "
    "material. Answer 'yes' only if the output satisfies the question; otherwise 'no'. "
    "Respond ONLY with a JSON object like "
    '{"satisfied": true, "explanation": "<one concise sentence>"}. No prose, no code fence.'
)


def evaluate_user(input_x: str, output_y: str, question: Question) -> str:
    parts = [
        f"INPUT / SOURCE:\n{input_x}",
        f"\nCANDIDATE OUTPUT:\n{output_y}",
        f"\nQUESTION ({question.dimension}): {question.text}",
    ]
    if question.violation_example:
        parts.append(f"Example of a violation (answer 'no'): {question.violation_example}")
    parts.append('\nReturn {"satisfied": <true|false>, "explanation": "..."}.')
    return "\n".join(parts)
