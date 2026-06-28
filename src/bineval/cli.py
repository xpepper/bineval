"""Command-line interface for bineval.

Commands:
  gen-questions  decompose a task prompt into binary questions (3.1)
  eval           score an output against questions (3.2)
  optimize       self-improve a generation prompt using evaluator feedback (3.4)
  skill-improve  self-improve a SKILL.md body against a small eval set (3.4)

Provider configuration (shared options, or via env):
  --provider one of: litellm-gateway | deepseek | zai | anthropic | (omit for generic)
  --model / --base-url / --api-key, else BINEVAL_MODEL / BINEVAL_BASE_URL / BINEVAL_API_KEY
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .evaluator import BinaryEvaluator
from .models import Question
from .optimize import (
    Generator,
    LessonExtractor,
    PromptUpdater,
    SelfPromptOptimizer,
)
from .providers.factory import build_provider
from .questions import QuestionGenerator
from .skills import assemble_skill_md, parse_skill_md, skill_metadata

app = typer.Typer(add_completion=False, help="Interpretable LLM evaluation via binary questions.")


def _provider(provider: Optional[str], model: Optional[str], base_url: Optional[str], api_key: Optional[str]):
    return build_provider(provider=provider, model=model, base_url=base_url, api_key=api_key)


def _parse_dimensions(dimensions: Optional[str]) -> Optional[list[str]]:
    if not dimensions:
        return None
    return [d.strip() for d in dimensions.split(",") if d.strip()]


def _load_inputs(path: Path) -> list[str]:
    """Load inputs from a .jsonl/.txt file: one input per non-empty line.

    Each line may be a JSON string, a JSON object with an "input"/"text" key, or raw text.
    """
    inputs: list[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            inputs.append(line)
            continue
        if isinstance(value, str):
            inputs.append(value)
        elif isinstance(value, dict):
            inputs.append(str(value.get("input") or value.get("text") or ""))
        else:
            inputs.append(line)
    return inputs


def _build_optimizer(prov, questions: list[Question], max_iters: int) -> SelfPromptOptimizer:
    return SelfPromptOptimizer(
        generator=Generator(prov),
        evaluator=BinaryEvaluator(prov),
        note_taker=LessonExtractor(prov),
        updater=PromptUpdater(prov),
        questions=questions,
        max_iters=max_iters,
    )


def _skill_purpose(meta: dict, body: str) -> str:
    name = meta.get("name", "this skill")
    desc = meta.get("description", "")
    return (
        f"Evaluate whether an output correctly follows the instructions of the skill '{name}'.\n"
        f"Skill purpose: {desc}\n\n"
        f"Skill instructions:\n{body}"
    )


@app.command("gen-questions")
def gen_questions(
    task: Path = typer.Option(..., "--task", exists=True, help="File with the task prompt"),
    output: Path = typer.Option(..., "-o", "--output", help="Where to write questions JSON"),
    dimensions: Optional[str] = typer.Option(None, "--dimensions", help="Comma-separated dimensions"),
    provider: Optional[str] = typer.Option(None, "--provider"),
    model: Optional[str] = typer.Option(None, "--model"),
    base_url: Optional[str] = typer.Option(None, "--base-url"),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    prov = _provider(provider, model, base_url, api_key)
    questions = QuestionGenerator(prov).generate(task.read_text(), _parse_dimensions(dimensions))
    output.write_text(json.dumps([q.model_dump() for q in questions], indent=2, ensure_ascii=False))
    typer.echo(f"Wrote {len(questions)} questions to {output}")


@app.command("eval")
def eval_cmd(
    input: Path = typer.Option(..., "--input", exists=True, help="Source/input file"),
    output: Path = typer.Option(..., "--output", exists=True, help="Candidate output file to score"),
    questions: Optional[Path] = typer.Option(None, "--questions", help="Questions JSON (from gen-questions)"),
    task: Optional[Path] = typer.Option(None, "--task", help="Task prompt file (generates questions on the fly)"),
    dimensions: Optional[str] = typer.Option(None, "--dimensions"),
    scale: Optional[tuple[float, float]] = typer.Option(None, "--scale", help="Rescale to [a, b], e.g. --scale 1 5"),
    result_out: Optional[Path] = typer.Option(None, "--result-out", help="Write full result JSON here"),
    provider: Optional[str] = typer.Option(None, "--provider"),
    model: Optional[str] = typer.Option(None, "--model"),
    base_url: Optional[str] = typer.Option(None, "--base-url"),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    prov = _provider(provider, model, base_url, api_key)
    if questions:
        qs = [Question(**d) for d in json.loads(questions.read_text())]
    elif task:
        qs = QuestionGenerator(prov).generate(task.read_text(), _parse_dimensions(dimensions))
    else:
        raise typer.BadParameter("provide either --questions or --task")

    scale_tuple = (scale[0], scale[1]) if scale else None
    result = BinaryEvaluator(prov).evaluate(input.read_text(), output.read_text(), qs, scale=scale_tuple)

    payload = result.model_dump()
    if result_out:
        result_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    typer.echo(f"Overall score: {result.overall_score:.3f}" + (
        f"  (rescaled: {result.rescaled_overall:.2f})" if result.rescaled_overall is not None else ""
    ))
    for d in result.dimension_scores:
        typer.echo(f"  {d.dimension}: {d.score:.3f} ({d.num_questions} q)")
    failing = result.failing_verdicts()
    if failing:
        typer.echo(f"Failing checks ({len(failing)}):")
        for v in failing:
            typer.echo(f"  - ({v.question.dimension}) {v.question.text} -> {v.explanation}")


@app.command("optimize")
def optimize_cmd(
    task: Path = typer.Option(..., "--task", exists=True, help="Task prompt file (defines the checks)"),
    gen_prompt: Path = typer.Option(..., "--gen-prompt", exists=True, help="Initial generation prompt file"),
    inputs: Path = typer.Option(..., "--inputs", exists=True, help="Inputs file (one per line / .jsonl)"),
    max_iters: int = typer.Option(3, "--max-iters"),
    dimensions: Optional[str] = typer.Option(None, "--dimensions"),
    out: Optional[Path] = typer.Option(None, "--out", help="Write the improved prompt here"),
    provider: Optional[str] = typer.Option(None, "--provider"),
    model: Optional[str] = typer.Option(None, "--model"),
    base_url: Optional[str] = typer.Option(None, "--base-url"),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    prov = _provider(provider, model, base_url, api_key)
    questions = QuestionGenerator(prov).generate(task.read_text(), _parse_dimensions(dimensions))
    optimizer = _build_optimizer(prov, questions, max_iters)
    result = optimizer.optimize(gen_prompt.read_text(), _load_inputs(inputs))

    typer.echo(f"Stopped: {result.stopped_reason}")
    for step in result.steps:
        typer.echo(f"  iter {step.iteration}: {step.num_failures} failing checks")
    if out:
        out.write_text(result.final_prompt)
        typer.echo(f"Wrote improved prompt to {out}")
    else:
        typer.echo("\n--- Improved prompt ---\n" + result.final_prompt)


@app.command("skill-improve")
def skill_improve(
    skill: Path = typer.Option(..., "--skill", exists=True, help="Path to a SKILL.md file"),
    inputs: Path = typer.Option(..., "--inputs", exists=True, help="Eval scenarios (one per line / .jsonl)"),
    checks: Optional[Path] = typer.Option(None, "--checks", help="Binary checks JSON; else auto-generated"),
    purpose: Optional[str] = typer.Option(None, "--purpose", help="Override the skill purpose used to generate checks"),
    dimensions: Optional[str] = typer.Option(None, "--dimensions"),
    max_iters: int = typer.Option(2, "--max-iters", help="Keep low: gains concentrate in iters 1-2"),
    out: Optional[Path] = typer.Option(None, "--out", help="Where to write the improved skill (never overwrites the original)"),
    provider: Optional[str] = typer.Option(None, "--provider"),
    model: Optional[str] = typer.Option(None, "--model"),
    base_url: Optional[str] = typer.Option(None, "--base-url"),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    prov = _provider(provider, model, base_url, api_key)
    frontmatter, body = parse_skill_md(skill.read_text())

    # Checks are generated ONCE and frozen across iterations (avoids optimizing a moving target).
    if checks:
        questions = [Question(**d) for d in json.loads(checks.read_text())]
    else:
        task = purpose or _skill_purpose(skill_metadata(frontmatter), body)
        questions = QuestionGenerator(prov).generate(task, _parse_dimensions(dimensions))

    optimizer = _build_optimizer(prov, questions, max_iters)
    result = optimizer.optimize(body, _load_inputs(inputs))

    improved = assemble_skill_md(frontmatter, result.final_prompt)
    out = out or skill.with_name(f"{skill.stem}.improved{skill.suffix}")
    out.write_text(improved)

    typer.echo(f"Stopped: {result.stopped_reason}  ({len(questions)} checks)")
    for step in result.steps:
        typer.echo(f"  iter {step.iteration}: {step.num_failures} failing checks, body {len(step.prompt)} chars")
    typer.echo(f"Wrote improved skill to {out} (original left untouched)")


if __name__ == "__main__":  # pragma: no cover
    app()
