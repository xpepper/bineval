import pytest

from bineval.providers.base import JSONExtractionError, extract_json, json_complete

from .fakes import FakeProvider


def test_extract_plain_object():
    assert extract_json('{"a": 1, "b": [2, 3]}') == {"a": 1, "b": [2, 3]}


def test_extract_plain_array():
    assert extract_json("[1, 2, 3]") == [1, 2, 3]


def test_extract_from_json_code_fence():
    text = 'Sure!\n```json\n{"answer": "yes"}\n```\nHope that helps.'
    assert extract_json(text) == {"answer": "yes"}


def test_extract_from_bare_code_fence():
    text = "```\n[true, false]\n```"
    assert extract_json(text) == [True, False]


def test_extract_object_embedded_in_prose():
    text = 'The verdict is: {"satisfied": true, "explanation": "ok"} — done.'
    assert extract_json(text) == {"satisfied": True, "explanation": "ok"}


def test_extract_handles_braces_inside_strings():
    text = 'prefix {"note": "a } brace in a string"} suffix'
    assert extract_json(text) == {"note": "a } brace in a string"}


def test_extract_malformed_raises():
    with pytest.raises(JSONExtractionError):
        extract_json("no json here at all")


def test_json_complete_parses_provider_output():
    provider = FakeProvider(['```json\n{"ok": true}\n```'])
    result = json_complete(provider, [{"role": "user", "content": "hi"}], system="sys")
    assert result == {"ok": True}
    assert provider.calls[0]["system"] == "sys"


def test_json_complete_retries_once_on_bad_json():
    provider = FakeProvider(["not json", '{"ok": true}'])
    result = json_complete(provider, [{"role": "user", "content": "hi"}], retries=1)
    assert result == {"ok": True}
    assert len(provider.calls) == 2


def test_json_complete_raises_after_retries_exhausted():
    provider = FakeProvider(["nope", "still nope"])
    with pytest.raises(JSONExtractionError):
        json_complete(provider, [{"role": "user", "content": "hi"}], retries=1)
