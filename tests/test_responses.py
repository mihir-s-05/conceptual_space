"""Use the real OpenAI SDK against an offline HTTP transport."""

import json

import openai
import pytest

from cspace import cli
from cspace.agents.llm import LLMError, OpenAIChat

# The SDK requires a client of the same type as its own transport.
if int(openai.__version__.split(".")[0]) >= 3:
    import httpx2 as httpx
else:
    import httpx


@pytest.fixture
def requests(monkeypatch):
    sent = []

    def respond(request):
        sent.append((request.url.path, json.loads(request.content)))
        turn = len(sent)
        return httpx.Response(200, json={
            "id": f"resp_{turn}", "object": "response", "status": "completed", "created_at": 1800000000,
            "model": "gpt-6.1-terra",
            "output": [
                {"type": "reasoning", "id": f"rs_{turn}", "summary": [], "encrypted_content": "opaque"},
                {"type": "function_call", "status": "completed", "id": f"fc_{turn}",
                 "call_id": f"call_{turn}", "name": "answer", "arguments": '{"text":"ok"}'},
            ],
            "usage": {"input_tokens": 42, "output_tokens": 30, "total_tokens": 72,
                      "input_tokens_details": {"cached_tokens": 12},
                      "output_tokens_details": {"reasoning_tokens": 20}},
        })

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        sdk = openai.OpenAI(base_url="https://example.invalid/v1", http_client=client)
        monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: sdk)
        yield sent


def test_terra_ping(requests):
    cli.main(["llm-ping"])
    [(path, body)] = requests
    assert path == "/v1/responses"
    assert body["model"] == "gpt-6.1-terra" and body["reasoning"] == {"effort": "high"}
    assert body["store"] is False and body["parallel_tool_calls"] is False
    assert body["tool_choice"] == "required" and body["tools"][0]["name"] == "answer"
    assert body["tools"][0]["strict"] is False
    assert "messages" not in body and "reasoning_effort" not in body
    assert isinstance(cli._llm("gpt-5.4-mini-2026-03-17", None), OpenAIChat)


def test_terra_tool_roundtrip(requests):
    llm = cli._llm("gpt-6.1-terra", "high")
    messages = [{"role": "user", "content": "run"}]
    tools = [{"type": "function", "function": {"name": "answer", "parameters": {"type": "object"}}}]
    first = llm.chat(messages, tools)
    assert first.tool_calls[0].id == "call_1"
    assert first.usage["prompt_tokens"] == 42 and first.usage["completion_tokens"] == 30
    assert first.usage["cached_tokens"] == 12 and first.usage["reasoning_tokens"] == 20
    messages.extend([first.raw_message, {"role": "tool", "tool_call_id": first.tool_calls[0].id,
                                         "content": "repair"}])
    assert "opaque" not in json.dumps(messages)
    second = llm.chat(messages, tools)
    assert second.tool_calls[0].id == "call_2"
    path, body = requests[1]
    assert path == "/v1/responses" and body["reasoning"]["effort"] == "high"
    assert body["input"][1]["encrypted_content"] == "opaque"
    assert body["input"][2]["call_id"] == "call_1"
    assert body["input"][3] == {"type": "function_call_output", "call_id": "call_1", "output": "repair"}
    llm.chat(messages[:1], tools)
    assert requests[2][1]["input"] == messages[:1]  # another worker cannot inherit tool history


def test_terra_does_not_fall_back_after_api_error(requests, monkeypatch):
    llm = cli._llm("gpt-6.1-terra", "high")

    def fail(**kwargs):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(llm.client.responses, "create", fail)
    with pytest.raises(LLMError, match="unavailable"):
        llm.chat([{"role": "user", "content": "run"}])
    assert not requests
