# bineval

Interpretable LLM evaluation via **atomic binary questions**, with self-improvement of
generation prompts.

Implements the approach from *"Ask, Don't Judge: Binary Questions for Interpretable LLM
Evaluation and Self-Improvement"* (Cho et al., arXiv:2606.27226).

## Why

Instead of asking a model for one opaque score ("rate this 1–5"), BINEVAL:

1. **Decomposes** a task into atomic yes/no questions, organized by dimension
   (e.g. coherence, consistency, fluency, relevance) — §3.1.
2. **Answers** each question independently with an explanation, then aggregates into
   transparent per-dimension and overall scores — §3.2.
3. **Self-improves** a generation prompt by turning failed questions into actionable
   lessons and rewriting the prompt until outputs stop failing — §3.4.

This makes a mediocre score *debuggable*: you see exactly which checks failed and why.

## Install

```bash
uv sync --extra dev      # add --extra anthropic for the optional Anthropic provider
uv run pytest            # fast suite (LLM calls are faked; deterministic)
```

## Configure a provider

`bineval` talks to any **OpenAI-compatible** endpoint by default. Configure via env:

```bash
export BINEVAL_BASE_URL=http://localhost:4000/v1   # e.g. a local LiteLLM gateway
export BINEVAL_API_KEY=...                          # your key / master key
export BINEVAL_MODEL=<model-or-alias>
```

Or use a built-in preset with `--provider`:

| `--provider`      | base URL                          | API key env         |
| ----------------- | --------------------------------- | ------------------- |
| `litellm-gateway` | `http://localhost:4000/v1`        | `BINEVAL_API_KEY`   |
| `deepseek`        | `https://api.deepseek.com`        | `DEEPSEEK_API_KEY`  |
| `zai`             | `https://api.z.ai/api/paas/v4`    | `ZAI_API_KEY`       |
| `anthropic`       | (Anthropic API)                   | `ANTHROPIC_API_KEY` |

## CLI

```bash
# 1. Generate the binary questions for a task
bineval gen-questions --task examples/summarize_task.txt -o q.json \
        --provider deepseek --model deepseek-chat

# 2. Score a candidate output (rescaled to 1–5), with per-question diagnostics
bineval eval --input examples/article.txt --output examples/summary.txt \
        --questions q.json --scale 1 5 --provider deepseek --model deepseek-chat

# 3. Self-improve a generation prompt until checks stop failing
bineval optimize --task examples/summarize_task.txt --gen-prompt examples/p0.txt \
        --inputs examples/inputs.jsonl --max-iters 3 --out improved_prompt.txt \
        --provider deepseek --model deepseek-chat
```

## Library

```python
from bineval.providers.factory import build_provider
from bineval.questions import QuestionGenerator
from bineval.evaluator import BinaryEvaluator

provider = build_provider(provider="deepseek", model="deepseek-chat")

questions = QuestionGenerator(provider).generate(
    "Summarize the article faithfully.", dimensions=["consistency", "fluency"]
)
result = BinaryEvaluator(provider).evaluate(source_text, candidate_summary, questions, scale=(1, 5))

print(result.overall_score, result.rescaled_overall)
for v in result.failing_verdicts():
    print(v.question.text, "->", v.explanation)
```

Self-improvement loop (§3.4):

```python
from bineval.optimize import (
    Generator, LessonExtractor, PromptUpdater, SelfPromptOptimizer,
)

optimizer = SelfPromptOptimizer(
    generator=Generator(provider),
    evaluator=BinaryEvaluator(provider),
    note_taker=LessonExtractor(provider),
    updater=PromptUpdater(provider),
    questions=questions,
    max_iters=3,
)
out = optimizer.optimize(initial_prompt="Summarize the text.", inputs=[doc1, doc2])
print(out.final_prompt)
```

## Scope

Implemented: §3.1 question generation, §3.2 evaluation & scoring, §3.4 self prompt update.
Out of scope (by design): §3.3 cross-model prompt update. Possible future work: a benchmark
harness (SummEval/QAGS/…) with Spearman/Kendall/Pearson correlations, and LLM-call caching.

## Live smoke test

```bash
export BINEVAL_INTEGRATION=1
export BINEVAL_BASE_URL=http://localhost:4000/v1 BINEVAL_API_KEY=... BINEVAL_MODEL=<alias>
uv run pytest -m integration
```
