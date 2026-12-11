"""invoke_with_retries against a fake structured-output client (no network)."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from app.llm.invoke import invoke_with_retries

pytestmark = pytest.mark.characterization


class Out(BaseModel):
    value: int


class FakeClient:
    """Returns the include_raw-shaped dicts that with_structured_output(..., include_raw=True) produces."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def invoke(self, messages, config=None):
        self.calls += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def ok(value):
    return {"raw": AIMessage(content=f'{{"value": {value}}}'), "parsed": Out(value=value), "parsing_error": None}


def needs_manual_parse(text):
    return {"raw": AIMessage(content=text), "parsed": None, "parsing_error": ValueError("auto parse failed")}


def empty():
    return {"raw": AIMessage(content=""), "parsed": None, "parsing_error": None}


MESSAGES = [HumanMessage(content="hi")]


def test_first_attempt_success():
    client = FakeClient([ok(1)])
    result, attempts = invoke_with_retries(client, MESSAGES, parse_fn=Out.model_validate_json, max_retries=3)
    assert result == Out(value=1)
    assert attempts == 1


def test_falls_back_to_manual_parse():
    client = FakeClient([needs_manual_parse('{"value": 7}')])
    result, attempts = invoke_with_retries(client, MESSAGES, parse_fn=Out.model_validate_json, max_retries=3)
    assert result == Out(value=7)
    assert attempts == 1


def test_retries_after_errors_and_empty_output():
    client = FakeClient([RuntimeError("boom"), empty(), needs_manual_parse("not json"), ok(3)])
    result, attempts = invoke_with_retries(client, MESSAGES, parse_fn=Out.model_validate_json, max_retries=5)
    assert result == Out(value=3)
    assert attempts == 4


def test_raises_after_max_retries():
    client = FakeClient([RuntimeError("boom")] * 3)
    with pytest.raises(Exception, match="after 3 attempts"):
        invoke_with_retries(client, MESSAGES, parse_fn=Out.model_validate_json, max_retries=3)
    assert client.calls == 3
