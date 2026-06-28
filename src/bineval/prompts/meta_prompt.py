"""The meta-prompt ``M`` for two-step binary-question decomposition (§3.1).

Step 1 (Summarize): task prompt T -> requirements R = {r_1 ... r_K}.
Step 2 (Decompose): each requirement -> one or more binary questions tagged by dimension,
each paired with a concise violation example.
"""

from __future__ import annotations

DEFAULT_DIMENSIONS = ["coherence", "consistency", "fluency", "relevance"]


SUMMARIZE_SYSTEM = (
    "You decompose an evaluation task into explicit, distinct requirements. "
    "Each requirement is a single criterion an output must satisfy (e.g. a key piece of "
    "information, a factual-consistency property, or a formatting constraint). "
    "Respond ONLY with a JSON array of objects, each like "
    '{"text": "<requirement>", "dimension": "<dimension>"}. No prose, no code fence.'
)

DECOMPOSE_SYSTEM = (
    "You turn evaluation requirements into atomic yes/no questions for grading an output. "
    "For each requirement, write one or more binary questions where answering 'yes' means the "
    "requirement is satisfied and 'no' indicates a violation. Keep each question about a single "
    "checkable property. Pair each question with a concise example of what a violation looks "
    "like. Tag each question with its evaluation dimension. "
    "Respond ONLY with a JSON array of objects, each like "
    '{"text": "<question>", "dimension": "<dimension>", "violation_example": "<example>"}. '
    "No prose, no code fence."
)


def _dimensions_clause(dimensions: list[str] | None) -> str:
    dims = dimensions or DEFAULT_DIMENSIONS
    return ", ".join(dims)


def summarize_user(task: str, dimensions: list[str] | None = None) -> str:
    return (
        f"Task prompt to evaluate outputs of:\n\n{task}\n\n"
        f"Organize the requirements across these evaluation dimensions: "
        f"{_dimensions_clause(dimensions)}.\n"
        "List the distinct requirements as a JSON array."
    )


def decompose_user(
    task: str, requirements_json: str, dimensions: list[str] | None = None
) -> str:
    return (
        f"Original task prompt:\n\n{task}\n\n"
        f"Requirements extracted from it (JSON):\n\n{requirements_json}\n\n"
        f"Use these evaluation dimensions: {_dimensions_clause(dimensions)}.\n"
        "Produce the binary questions as a JSON array."
    )
