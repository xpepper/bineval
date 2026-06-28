import json

from typer.testing import CliRunner

from bineval import cli

from .fakes import FakeProvider

runner = CliRunner()

STEP1 = '[{"text": "Be factually consistent", "dimension": "consistency"}]'
STEP2 = (
    '[{"text": "Are all facts supported?", "dimension": "consistency",'
    ' "violation_example": "fabricated date"}]'
)


def make_router(eval_response='{"satisfied": true, "explanation": "ok"}'):
    def router(messages, system):
        s = system.lower()
        if "yes/no questions" in s and "violation" in s:
            return STEP2
        if "requirements" in s:
            return STEP1
        if "careful evaluator" in s:
            return eval_response
        raise AssertionError(f"unexpected system prompt: {system!r}")

    return router


def patch_provider(monkeypatch, router):
    monkeypatch.setattr(cli, "build_provider", lambda **kwargs: FakeProvider(router))


def test_gen_questions_writes_json(tmp_path, monkeypatch):
    patch_provider(monkeypatch, make_router())
    task = tmp_path / "task.txt"
    task.write_text("Summarize faithfully.")
    out = tmp_path / "q.json"

    result = runner.invoke(
        cli.app, ["gen-questions", "--task", str(task), "-o", str(out)]
    )

    assert result.exit_code == 0, result.output
    questions = json.loads(out.read_text())
    assert len(questions) == 1
    assert questions[0]["dimension"] == "consistency"
    assert questions[0]["id"] == "q1"


def test_eval_with_questions_reports_score(tmp_path, monkeypatch):
    patch_provider(monkeypatch, make_router())
    questions = tmp_path / "q.json"
    questions.write_text(
        json.dumps([{"id": "q1", "text": "Are facts supported?", "dimension": "consistency"}])
    )
    src = tmp_path / "in.txt"
    src.write_text("source")
    cand = tmp_path / "out.txt"
    cand.write_text("candidate")

    result = runner.invoke(
        cli.app,
        [
            "eval",
            "--input", str(src),
            "--output", str(cand),
            "--questions", str(questions),
            "--scale", "1", "5",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Overall score: 1.000" in result.output
    assert "rescaled: 5.00" in result.output


def test_eval_requires_questions_or_task(tmp_path, monkeypatch):
    patch_provider(monkeypatch, make_router())
    src = tmp_path / "in.txt"
    src.write_text("source")
    cand = tmp_path / "out.txt"
    cand.write_text("candidate")

    result = runner.invoke(
        cli.app, ["eval", "--input", str(src), "--output", str(cand)]
    )

    assert result.exit_code != 0


def test_skill_improve_preserves_frontmatter_and_never_overwrites_original(tmp_path, monkeypatch):
    # Evaluator always passes -> loop stops immediately, body unchanged.
    def router(messages, system):
        if "careful evaluator" in system.lower():
            return '{"satisfied": true, "explanation": "ok"}'
        return "GENERATED OUTPUT"  # generation call: system is the skill body

    patch_provider(monkeypatch, router)

    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: demo\ndescription: Demo skill.\n---\n\nDo the thing.\n")
    checks = tmp_path / "checks.json"
    checks.write_text(json.dumps([{"id": "c1", "text": "Did it do the thing?", "dimension": "quality"}]))
    inputs = tmp_path / "in.jsonl"
    inputs.write_text('"please do the thing"\n')
    out = tmp_path / "SKILL.improved.md"

    result = runner.invoke(
        cli.app,
        [
            "skill-improve",
            "--skill", str(skill),
            "--inputs", str(inputs),
            "--checks", str(checks),
            "--out", str(out),
            "--max-iters", "2",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "no_failures" in result.output
    improved = out.read_text()
    assert "name: demo" in improved  # frontmatter preserved verbatim
    assert "Do the thing." in improved  # body preserved (nothing failed)
    assert skill.read_text().count("Do the thing.") == 1  # original untouched
