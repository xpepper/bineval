from bineval.questions import QuestionGenerator

from .fakes import FakeProvider

STEP1 = """[
  {"text": "The summary must be factually consistent with the source", "dimension": "consistency"},
  {"text": "The summary must be fluent and grammatical", "dimension": "fluency"}
]"""

STEP2 = """[
  {"text": "Are all facts in the summary supported by the source?", "dimension": "consistency",
   "violation_example": "Summary states a date absent from the source"},
  {"text": "Is the summary free of grammatical errors?", "dimension": "fluency",
   "violation_example": "Subject-verb disagreement"},
  {"text": "Are named entities accurate?", "dimension": "consistency",
   "violation_example": "Misattributes a quote to the wrong person"}
]"""


def test_generate_returns_typed_questions():
    provider = FakeProvider([STEP1, STEP2])
    gen = QuestionGenerator(provider)

    questions = gen.generate("Summarize the article faithfully.")

    assert len(questions) == 3
    assert questions[0].text.startswith("Are all facts")
    assert questions[0].dimension == "consistency"
    assert questions[0].violation_example == "Summary states a date absent from the source"


def test_generate_makes_two_calls_and_feeds_step1_into_step2():
    provider = FakeProvider([STEP1, STEP2])
    gen = QuestionGenerator(provider)

    gen.generate("Summarize the article faithfully.")

    assert len(provider.calls) == 2
    step2_user = provider.calls[1]["messages"][-1]["content"]
    assert "factually consistent" in step2_user


def test_generate_auto_assigns_unique_ids():
    provider = FakeProvider([STEP1, STEP2])
    gen = QuestionGenerator(provider)

    questions = gen.generate("Summarize the article faithfully.")

    ids = [q.id for q in questions]
    assert len(set(ids)) == len(ids)
    assert all(q.id for q in questions)


def test_generate_passes_requested_dimensions_to_decompose_prompt():
    provider = FakeProvider([STEP1, STEP2])
    gen = QuestionGenerator(provider)

    gen.generate("Summarize the article.", dimensions=["consistency", "relevance"])

    step1_user = provider.calls[0]["messages"][-1]["content"]
    step2_user = provider.calls[1]["messages"][-1]["content"]
    assert "consistency" in step1_user and "relevance" in step1_user
    assert "consistency" in step2_user and "relevance" in step2_user


def test_question_missing_dimension_defaults_to_general():
    step2 = '[{"text": "Is it clear?", "violation_example": "vague"}]'
    provider = FakeProvider([STEP1, step2])
    gen = QuestionGenerator(provider)

    questions = gen.generate("Some task.")

    assert questions[0].dimension == "general"
