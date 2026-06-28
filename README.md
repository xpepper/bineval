# bineval

Interpretable LLM evaluation via **atomic binary questions**, with self-improvement of
generation prompts.

Implements the approach from *"Ask, Don't Judge: Binary Questions for Interpretable LLM
Evaluation and Self-Improvement"* (Cho et al., arXiv:2606.27226).

> Status: under construction. See the build plan for scope.

## Idea

Instead of asking a model for one opaque score ("rate this 1–5"), BINEVAL:

1. **Decomposes** a task into a set of atomic yes/no questions, organized by dimension
   (e.g. coherence, consistency, fluency, relevance).
2. **Answers** each question independently with an explanation, then aggregates into
   transparent per-dimension and overall scores.
3. **Self-improves** a generation prompt by turning failed questions into actionable
   lessons and rewriting the prompt until outputs stop failing.

## Install (dev)

```bash
uv sync --extra dev
uv run pytest
```

More usage docs land as the CLI and library API are implemented.
