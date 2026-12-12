"""Use the real OpenAI SDK against an offline HTTP transport."""

import json

import httpx2 as httpx
import openai
import pytest

from cspace import cli
from cspace.agents.campaign import Campaign
from cspace.agents.llm import LLMError, OpenAIChat, OpenAIResponses


class Traffic(list):
    def __init__(self):
        super().__init__()
        self.counts = iter(())
        self.count_requests = []
        self.compacts = []


@pytest.fixture
def requests(monkeypatch):
    sent = Traffic()

    def respond(request):
        path, body = request.url.path, json.loads(request.content)
        if path == "/v1/responses/input_tokens":
            sent.count_requests.append(body)
            return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": next(sent.counts, 42)})
        if path == "/v1/responses/compact":
            sent.compacts.append(body)
            return httpx.Response(200, json={
                "id": "cmp_1", "object": "response.compaction", "created_at": 1800000000,
                "output": [
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "retained"}]},
                    {"type": "compaction", "id": "cmp_a", "encrypted_content": "compressed"},
                ],
                "usage": {"input_tokens": 250000, "output_tokens": 4000, "total_tokens": 254000,
                          "input_tokens_details": {"cached_tokens": 1000},
                          "output_tokens_details": {"reasoning_tokens": 50}},
            })
        sent.append((path, body))
        turn = len(sent)
        return httpx.Response(200, json={
            "id": f"resp_{turn}", "object": "response", "status": "completed", "created_at": 1800000000,
            "model": "gpt-6.1-terra", "reasoning": {"effort": "high", "context": "all_turns"},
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
    assert body["model"] == "gpt-6.1-terra" and body["reasoning"] == {"effort": "high", "context": "all_turns"}
    assert body["max_output_tokens"] == 128000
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


@pytest.fixture
def offline_control(monkeypatch):
    def control(camp, log=print):
        return {"candidate_id": camp.seed_id, "status": "checked", "checkpoints": []}
    monkeypatch.setattr(Campaign, "control", control)


def test_mini_uses_terra_responses_for_every_turn(requests, tmp_path, tiny_task, offline_control):
    # The mock returns an unsupported "answer" tool, so each worker needs a second turn.
    with Campaign.create("mini", root=tmp_path, task=str(tiny_task), condition="ordinary",
                         evaluation_mode="engineering", max_turns=2) as camp:
        expected = camp.primary_request()
        camp.run(1, cli._llm(camp.config["model_snapshot"], camp.config["reasoning_effort"]))
        assert len(requests) == 8
        for i, job in enumerate(camp.jobs(1)):
            first, second = requests[2*i:2*i+2]
            for path, body in (first, second):
                assert path == "/v1/responses" and body["reasoning"] == {"effort": "high", "context": "all_turns"}
                assert body["model"] == "gpt-6.1-terra"
                assert {t["name"] for t in body["tools"]} == {
                    "inspect_model", "record_hypothesis", "write_model", "edit_model", "run_checks",
                    "profile_model", "restore_draft", "submit_experiment"}
                assert all("extra" not in m for m in body["input"])
            assert first[1]["input"] == expected["messages"]
            items = second[1]["input"]
            assert items[2]["encrypted_content"] == "opaque"
            assert items[3]["call_id"] == items[4]["call_id"] == f"call_{2*i+1}"
            assert items[4]["type"] == "function_call_output" and "unknown tool" in items[4]["output"]
            for key in ("transcript", "trajectory"):
                assert b"opaque" not in camp.archive.get_bytes(job[key])
            assert job["usage"]["calls"] == 2 and job["usage"]["reasoning_tokens"] == 40


def test_terra_does_not_fall_back_after_api_error(requests, monkeypatch):
    llm = cli._llm("gpt-6.1-terra", "high")

    def fail(**kwargs):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(llm.client.responses, "create", fail)
    with pytest.raises(LLMError, match="unavailable"):
        llm.chat([{"role": "user", "content": "run"}])
    assert not requests


def test_legacy_terra_campaign_keeps_its_budget(requests):
    llm = cli._llm("gpt-6.1-terra", "high", config={"model": "gpt-6.1-terra"})
    llm.chat([{"role": "user", "content": "run"}])
    assert requests[0][1]["max_output_tokens"] == 32000
    assert requests[0][1]["reasoning"] == {"effort": "high"}
    assert not requests.count_requests and not requests.compacts


@pytest.mark.parametrize("before", [256000, 272000, 272001])
def test_compact_then_continue_without_replaying_old_prefix(requests, before):
    llm = OpenAIResponses("gpt-6.1-terra")
    tools = [{"type": "function", "function": {"name": "answer", "parameters": {"type": "object"}}}]
    messages = [{"role": "user", "content": "original"}]
    requests.counts = iter([255999, before, 2600, 3200])

    def step():
        reply = llm.chat(messages, tools)
        messages.extend([reply.raw_message, {"role": "tool", "tool_call_id": reply.tool_calls[0].id,
                                             "content": "repair"}])
        return reply

    step()
    assert not requests.compacts
    reply = step()
    [compact] = requests.compacts
    assert compact["model"] == "gpt-6.1-terra" and compact["reasoning"]["context"] == "all_turns"
    assert compact["tools"] == requests[0][1]["tools"] == requests.count_requests[1]["tools"]
    assert compact["input"][0]["content"] == "original"
    window = requests[1][1]["input"]
    assert window == requests.count_requests[2]["input"]
    assert window[0]["content"] == [{"type": "input_text", "text": "retained"}]
    assert window[1]["encrypted_content"] == "compressed"
    if before > 272000:
        assert len(compact["input"]) == 1
        assert window[2:] == requests.count_requests[1]["input"][1:]
    else:
        assert compact["input"] == requests.count_requests[1]["input"]
        assert compact["input"][-1]["call_id"] == "call_1" and len(window) == 2
    assert reply.usage["compaction"]["before_tokens"] == before
    assert reply.usage["compaction"]["after_tokens"] == 2600
    assert reply.usage["reasoning_context"] == "all_turns"
    step()
    followup = requests[2][1]["input"]
    assert followup[:-3] == window and followup[-3]["encrypted_content"] == "opaque"
    assert followup[-1]["call_id"] == followup[-2]["call_id"] == "call_2"
    assert "compressed" not in json.dumps(messages) and "opaque" not in json.dumps(messages)
    llm.chat(messages[:1], tools)
    assert requests[3][1]["input"] == messages[:1]


def test_failed_compaction_never_sends_long_generation(requests):
    llm = OpenAIResponses("gpt-6.1-terra")
    requests.counts = iter([256000, 272001])
    with pytest.raises(LLMError, match="still exceeds") as err:
        llm.chat([{"role": "user", "content": "run"}])
    assert err.value.compaction["completion_tokens"] == 4000
    assert len(requests.compacts) == 1 and not requests


def test_mini_charges_compaction_separately_from_agent_turns(requests, tmp_path, tiny_task, offline_control):
    with Campaign.create("compact", root=tmp_path, task=str(tiny_task), evaluation_mode="engineering",
                         max_turns=2) as camp:
        requests.counts = iter([12000, 256000, 5000] * 4)
        camp.run(1, cli._llm("gpt-6.1-terra", "high", config=camp.config))
        assert len(requests.compacts) == 4
        for j in camp.jobs(1):
            usage = j["usage"]
            assert usage["calls"] == 2 and len(usage["compactions"]) == 1
            assert usage["completion_tokens"] == 4060 and usage["prompt_tokens"] == 250084
            assert usage["cached_tokens"] == 1024 and usage["reasoning_tokens"] == 90
            for key in ("trajectory", "transcript"):
                assert b"compressed" not in camp.archive.get_bytes(j[key])
        totals = {r["unit"]: r["total"] for r in camp.archive.ledger_summary()}
        assert totals["output_tokens"] == 4060 * 4
