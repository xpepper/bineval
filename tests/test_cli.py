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
