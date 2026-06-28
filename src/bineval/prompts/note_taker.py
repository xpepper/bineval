"""Note-taker prompt: turn evaluation failures into generalized lessons (§3.4 step 3)."""

from __future__ import annotations

from ..models import Verdict

NOTE_TAKER_SYSTEM = (
    "You are a note-taker that turns specific evaluation failures into a few generalized, "
    "reusable lessons for improving a generation prompt. Each lesson should be a short, "
    "actionable instruction that would prevent this class of failure in future outputs. "
    "Do not restate the individual examples; generalize them. "
    "Respond ONLY with a JSON array of strings. No prose, no code fence."
)


def note_taker_user(input_x: str, output_y: str, failing: list[Verdict]) -> str:
    lines = [
        f"INPUT / SOURCE:\n{input_x}",
        f"\nOUTPUT THAT FAILED CHECKS:\n{output_y}",
        "\nFAILED CHECKS (question -> why it failed):",
    ]
    for v in failing:
        lines.append(f"- ({v.question.dimension}) {v.question.text} -> {v.explanation}")
    lines.append("\nReturn a JSON array of generalized lessons.")
    return "\n".join(lines)
