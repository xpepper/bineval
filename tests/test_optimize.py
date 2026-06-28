from bineval.evaluator import BinaryEvaluator
from bineval.models import Question
from bineval.optimize import (
    Generator,
    LessonExtractor,
    PromptUpdater,
    SelfPromptOptimizer,
    dedup_lessons,
)

from .fakes import FakeProvider

QUESTIONS = [
    Question(id="q1", text="Are all facts supported?", dimension="consistency"),
    Question(id="q2", text="Is it fluent?", dimension="fluency"),
]

PASS2 = ['{"satisfied": true, "explanation": "ok"}'] * 2
FAIL2 = [
    '{"satisfied": false, "explanation": "fabricated"}',
    '{"satisfied": false, "explanation": "clumsy"}',
]


def make_optimizer(*, gen, ev, note, upd, max_iters=3):
    return SelfPromptOptimizer(
        generator=Generator(FakeProvider(gen)),
        evaluator=BinaryEvaluator(FakeProvider(ev)),
        note_taker=LessonExtractor(FakeProvider(note)),
        updater=PromptUpdater(FakeProvider(upd)),
        questions=QUESTIONS,
        max_iters=max_iters,
    )


def test_dedup_merges_near_duplicates_keeping_first_form():
    out = dedup_lessons(["Cite the source.", "cite the source", "Avoid fabrication"])
    assert out == ["Cite the source.", "Avoid fabrication"]


def test_stops_immediately_when_no_failures():
    opt = make_optimizer(gen=["great output"], ev=PASS2, note=[], upd=[])

    result = opt.optimize("WRITE A SUMMARY", ["input one"])

    assert result.stopped_reason == "no_failures"
    assert result.final_prompt == "WRITE A SUMMARY"
    assert len(result.steps) == 1
    assert result.steps[0].num_failures == 0


def test_improves_prompt_until_failures_clear():
    opt = make_optimizer(
        gen=["bad output", "good output"],
        ev=FAIL2 + PASS2,
        note=['["Always ground claims in the source", "Do not invent facts"]'],
        upd=['{"prompt": "WRITE A FAITHFUL SUMMARY (v2)"}'],
        max_iters=3,
    )

    result = opt.optimize("WRITE A SUMMARY", ["input one"])

    assert result.stopped_reason == "no_failures"
    assert result.final_prompt == "WRITE A FAITHFUL SUMMARY (v2)"
    assert len(result.steps) == 2
    assert result.steps[0].num_failures == 2
    assert result.steps[0].lessons == [
        "Always ground claims in the source",
        "Do not invent facts",
    ]
    assert result.steps[1].num_failures == 0


def test_stops_at_max_iters_when_failures_persist():
    opt = make_optimizer(
        gen=["bad output"],
        ev=FAIL2,
        note=['["Ground claims in the source"]'],
        upd=['{"prompt": "WRITE A SUMMARY (v2)"}'],
        max_iters=1,
    )

    result = opt.optimize("WRITE A SUMMARY", ["input one"])

    assert result.stopped_reason == "max_iters_reached"
    assert result.final_prompt == "WRITE A SUMMARY (v2)"
    assert len(result.steps) == 1
    assert result.steps[0].num_failures == 2


def test_note_taker_receives_failure_explanations():
    note_provider = FakeProvider(['["lesson"]'])
    extractor = LessonExtractor(note_provider)
    evaluator = BinaryEvaluator(FakeProvider(FAIL2))
    result = evaluator.evaluate("SRC", "OUT", QUESTIONS)

    extractor.extract("SRC", "OUT", result.failing_verdicts())

    sent = note_provider.calls[0]["messages"][-1]["content"]
    assert "fabricated" in sent and "clumsy" in sent


def test_updater_receives_lessons():
    upd_provider = FakeProvider(['{"prompt": "new"}'])
    updater = PromptUpdater(upd_provider)

    updater.update("OLD PROMPT", ["Ground claims", "Be concise"])

    sent = upd_provider.calls[0]["messages"][-1]["content"]
    assert "OLD PROMPT" in sent
    assert "Ground claims" in sent and "Be concise" in sent
