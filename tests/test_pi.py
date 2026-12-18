"""Exercise the pinned native Pi binary offline with scripted SSE and real MCP."""

import json
import os
from types import SimpleNamespace

import pytest

from cspace.agents import pi
from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.llm import ScriptedLLM
from cspace.agents.worker import SEED_PROPOSAL
from cspace.evaluator.version import evaluator_version
from experiments import harness
from experiments import harness_report


def function_events(n, name, args):
    item = {"id": f"fc_{n}", "call_id": f"call_{n}", "type": "function_call",
            "name": name, "arguments": json.dumps(args), "status": "completed"}
    response = {"id": f"resp_{n}", "model": pi.TERRA, "status": "completed", "output": [item]}
    return [json.dumps(e) for e in [
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "item": {**item, "arguments": ""}, "output_index": 0},
        {"type": "response.function_call_arguments.delta", "delta": item["arguments"], "output_index": 0},
        {"type": "response.output_item.done", "item": item, "output_index": 0},
        {"type": "response.completed", "response": response},
    ]]


@pytest.mark.skipif(not os.getenv("CSPACE_PI_HOME"), reason="requires pinned WSL Pi runtime")
def test_pi_cli_offline():
    calls = [
        ("read", {"path": "model.py"}),
        ("bash", {"command": """set -e
test "$PWD" = /work
test -z "$OPENAI_API_KEY"
test ! -e /mnt/d && test ! -e /archive && test ! -e /task
test "$(ls /sys/class/net 2>/dev/null || true)" = ""
python - <<'PY'
import os, socket, torch
assert torch.__version__.startswith('2.5.1')
assert not torch.cuda.is_available()
assert not os.path.exists("/home/mihir")
assert list(socket.if_nameindex()) == [(1,"lo")]
assert not os.path.isfile('/venv/lib/python3.12/site-packages/cspace/__init__.py')
print("ISOLATION_OK")
PY"""}),
        ("edit", {"path": "model.py", "oldText": "pass", "newText": "x = 1"}),
        ("mcp__research__run_checks", {"target": "main"}),
    ]
    init = {
        "brief": "Test the agent.",
        "model": {"id": pi.TERRA, "reasoning": True, "input": ["text"],
                  "contextWindow": 272384, "maxTokens": 128000},
        "tools": [{"name": "run_checks", "description": "Check the draft.",
                   "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}}}],
        "files": {"model.py": "pass\n", "train_config.json": "{}"},
    }
    history = []

    def handle(kind, body):
        if kind == "responses":
            params = pi.request(body)
            i = len(history)
            assert {n for n, _ in calls} <= {t["name"] for t in params["tools"]}
            assert body["reasoning"]["effort"] == "high"
            if i == 2:
                assert "ISOLATION_OK" in str(params["input"][-1]["output"])
            history.append(params)
            return function_events(i, *calls[i])
        if kind == "tool":
            assert body["name"] == "run_checks" and body["files"]["model.py"].strip() == "x = 1"
            history.append(body)
            return {"text": "done", "finished": True}
        if body.get("error"):
            pytest.fail(str(body["error"]))

    pi.sandbox(init, handle)
    assert len(history) == 5


def test_pi_request_is_restricted():
    request = {"model": pi.TERRA, "input": [], "store": True, "instructions": "hello",
               "base_url": "x", "reasoning": {"effort": "low"}, "previous_response_id": "other"}
    params = pi.request(request)
    assert params == {"input": [], "model": pi.TERRA, "instructions": "hello",
                      "reasoning": {"effort": "high", "context": "all_turns"}}
    for change in [{"model": "other"}, {"tools": [{"type": "web_search"}]},
                   {"input": [{"type": "item_reference"}]},
                   {"input": [{"content": [{"type": "input_file"}]}]}]:
        with pytest.raises(ValueError):
            pi.request({**request, **change})
    worker = SimpleNamespace(finished=False, turn=2, cfg={"max_turns": 2})
    with pytest.raises(pi.LLMError, match="limit"):
        pi.generate(worker, request)


@pytest.fixture()
def paired(tmp_path, monkeypatch):
    harness.prepare(tmp_path)
    rows = harness.verify(tmp_path)
    assert len(rows) == 16
    assert harness.status(tmp_path, rows) == {"planned": 16}
    assert {r["harness"] for r in rows[:2]} == {"mini", "pi"}
    assert len({r["task"] for r in rows}) == 8
    assert len({r["common"] for r in rows}) == 8

    def fake(self, bundle):
        from cspace.hashing import bundle_hash, bundle_manifest
        files = bundle_manifest(bundle)
        return {"status": "checked", "device": "cpu", "checks": {"passed": True},
                "files": files, "bundle_hash": bundle_hash(files),
                "params": {"total": 11, "nonembedding": 3}, "task_hash": self.task.task_hash,
                "evaluator_version": evaluator_version(), "profile": {"step_flops": 1,
                "resource": {"met": True, "value": 11, "limit": 2934784, "metric": "parameters",
                             "ratio": 11 / 2934784}},
                "started": 0, "finished": 1}

    monkeypatch.setattr(Campaign, "check_draft", fake)
    return rows


def test_matched_submission_and_stale_file(tmp_path, paired, monkeypatch):
    proposal = {k: k for k in SEED_PROPOSAL["required"]}
    submitted = []
    records = []
    for row in paired[:2]:
        with Campaign(row["name"], root=tmp_path / "jobs") as c:
            llm = ScriptedLLM([("record_hypothesis", proposal), ("write_model", {"model_py": "x=1"}),
                               ("run_checks", {}), ("submit_experiment", {})])
            worker = harness.HarnessWorker(c, llm, JobPlan(**c.jobs()[0]["plan"]))

            def script(init, handle):
                assert "mcp" not in init["files"]
                files = {"model.py": "x=1", "train_config.json": init["files"]["train_config.json"]}

                def call(name, args):
                    return handle("tool", {"name": name, "args": args, "files": files})["text"]

                assert "first" in call("run_checks", {})
                assert "locked" in call("record_hypothesis", proposal)
                assert "checked" in call("run_checks", {})
                files["model.py"] = "x=2"
                assert "ERROR" in call("submit_experiment", {})
                files["model.py"] = "x=1"
                call("submit_experiment", {})

            monkeypatch.setattr(pi, "sandbox", script)
            job = worker.run()
            assert job.status == "completed" and len(job.draft_checks) == 1
            submitted.append(c.archive.get_candidate(job.final_candidate_id)["bundle_hash"])
            assert submitted[-1] == job.draft_checks[0]["bundle_hash"]
            job.response_models = [pi.TERRA]
            frozen = harness.asdict(job)
            records.append(harness_report.summarize_job(c, row, frozen))
            frozen["draft_checks"] = []
            with pytest.raises(ValueError, match="No successful"):
                harness_report.summarize_job(c, row, frozen)
    assert submitted[0] == submitted[1]
    assert harness_report.summary(records)["met"] == {"pi_only": 0, "ties": 1, "mini_only": 0}


def test_interrupted_never_repeated(tmp_path, paired):
    row = paired[0]
    path = harness.job_path(tmp_path, row)
    (path / "started.json").write_text("{}")
    result = harness.run_one(tmp_path, row)
    assert result["status"] == "agent_failure"
    assert harness.run_one(tmp_path, row) == result
    (path / "campaign.json").write_text("{}")
    with pytest.raises((KeyError, ValueError)):
        harness.verify(tmp_path)
