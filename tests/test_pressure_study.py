"""No provider calls. The bridge is exercised with saved-style fake tool events."""
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from cspace.agents import pi
from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.worker import SEED_PROPOSAL
from cspace.evaluator.candidate import CandidateError
from cspace.evaluator.metrics import ACCOUNTING
from cspace.evaluator.resources import decode_profile, resource_report
from cspace.evaluator.version import evaluator_version
from experiments import harness
from experiments import pressure_study as study
from experiments import pressure_tasks as tasks
from experiments import pressure_validation as validation


def test_bounds_are_inclusive_and_misses_are_soft():
    target = {"metric": "parameters", "convention": ACCOUNTING, "length": 512, "limit": 100,
              "vocab_size": 64, "bounds": {"step_flops": [90, 105]}}
    for p, w, expected in [(100, 90, True), (99, 105, True), (100, 89, False), (101, 92, False), (93, 106, False)]:
        report = resource_report(target, {"total": p}, {"length": 512, "step_flops": w}, None, 64)
        assert report["met"] == expected
        assert report["secondary"]["step_flops"]["value"] == w
    for metric, task in tasks.tasks().items():
        tight, relaxed = (task["levels"][k] for k in ("tight", "relaxed"))
        assert {**tight, "limit": relaxed["limit"]} == relaxed
        assert tight["limit"] < task["controls"]["reference"]["value"] <= relaxed["limit"]
        assert tasks.brief(tight).replace(str(tight["limit"]), "X") == tasks.brief(relaxed).replace(str(relaxed["limit"]), "X")
        assert metric not in tight["bounds"]


class TraceOnly(torch.nn.Module):
    def forward(self, idx):
        return F.one_hot(idx, 8).float()

    def forward_chunk(self, idx, state):
        return self(idx) * (idx.size(1) in (384, 1, 127)), idx.clone()


def test_withheld_prefill_catches_public_trace_shortcut():
    model = TraceOnly()
    decode_profile(model, 8, 512, 4)
    for i in range(len(tasks.VALIDATION)):
        spec = tasks.hidden_spec({"resource_target": {"metric": "fork_bytes"}}, i)
        with pytest.raises(CandidateError, match="disagree"):
            decode_profile(model, 8, 512, 4, **spec["resource_target"]["decode_partition"])
    with pytest.raises(ValueError, match="partition"):
        decode_profile(model, 8, 512, 4, prefix_chunks=[2], suffix_chunks=[5])
    assert model.training


@pytest.fixture
def block(tmp_path):
    refs = tasks.tasks()
    tasks.pressure.prepare(tmp_path / "packs", refs)
    return [harness.prepare_job(tmp_path, r, refs, study.PressureWorker) for r in list(study.schedule())[:3]]


def test_matched_conditions(tmp_path, block):
    rows = list(study.schedule())
    assert len({r["name"] for r in rows}) == 72
    assert all({r["arm"] for r in rows[i:i + 3]} == set(study.ARMS) for i in range(0, 72, 3))
    for k in ("seed", "task", "plan", "tools", "common"):
        assert len({r[k] for r in block}) == 1
    assert len({r["messages"] for r in block}) == 3
    normalized = set()
    for row in block:
        with Campaign(row["name"], root=tmp_path / "jobs") as c:
            worker = study.PressureWorker(c, None, JobPlan(**c.jobs()[0]["plan"]))
            init = pi.init_session(worker, *worker.initial_request())
            assert {t["name"] for t in init["tools"]} == pi.MCP | {"record_analysis"}
            assert "You may retain or revise" in init["brief"]
            assert "validation_init" not in init["brief"]
            assert "prefix_chunks" not in init["brief"]
            normalized.add(init["brief"].replace(study.LESSONS[row["arm"]], "LESSON"))
    assert len(normalized) == 1


def test_first_request_is_analysis_only_and_no_request_after_close():
    params = []
    def count(**kwargs):
        params.append(kwargs)
        return SimpleNamespace(input_tokens=999999)

    api = SimpleNamespace(input_tokens=SimpleNamespace(count=count))
    worker = SimpleNamespace(finished=False, turn=0, cfg={"max_turns": 50, "pressure_arm": "ordinary"},
                             job=SimpleNamespace(initial_analysis=None),
                             llm=SimpleNamespace(client=SimpleNamespace(responses=api)))
    tools = ["read", "write", "edit", "bash"] + ["mcp__research__" + n for n in pi.allowed_tools(worker)]
    payload = {"model": pi.TERRA, "input": [], "tools": [{"name": t, "type": "function"} for t in tools]}
    with pytest.raises(pi.LLMError, match="input window"):
        pi.generate(worker, payload)
    assert [t["name"] for t in params[0]["tools"]] == ["mcp__research__record_analysis"]
    worker.job.initial_analysis = {"turn": 1}
    with pytest.raises(pi.LLMError, match="input window"):
        pi.generate(worker, payload)
    assert len(params[1]["tools"]) == len(tools) and "tool_choice" not in params[1]
    worker.finished = True
    assert pi.generate(worker, payload) == [] and len(params) == 2


def test_partial_trajectory_and_no_retry(tmp_path, block, monkeypatch):
    row = block[0]
    path = harness.job_path(tmp_path, row)
    with Campaign(row["name"], root=tmp_path / "jobs") as c:
        worker = study.PressureWorker(c, None, JobPlan(**c.jobs()[0]["plan"]))
        worker.job.started = 1
        hypothesis = {k: k for k in SEED_PROPOSAL["required"]}

        def script(init, handle):
            def tool(name, args):
                return handle("tool", {"name": name, "args": args, "files": init["files"]})["text"]
            worker.turn = 1
            assert "prior turn" in tool("record_hypothesis", hypothesis)
            assert "locked" in tool("record_analysis", {"items": [str(i) for i in range(6)]})
            assert "prior turn" in tool("record_hypothesis", hypothesis)
            worker.turn += 1
            assert "locked" in tool("record_hypothesis", hypothesis)
            init["files"]["train_config.json"] = "{}"
            assert "restore" in tool("run_checks", {})
            handle("event", {"type": "tool_execution_start", "toolName": "bash"})
            snap = c.jobs()[0]
            assert json.loads(c.archive.get_bytes(snap["trajectory"]))[-1]["toolName"] == "bash"
            raise RuntimeError("simulated stop")
        monkeypatch.setattr(pi, "sandbox", script)
        with pytest.raises(pi.LLMError, match="simulated stop"):
            pi.run_agent(worker, *worker.initial_request())
        assert asdict(worker.job)["initial_analysis"]["turn"] == 1
    harness.save(path / "started.json", {"assignment": harness.digest(row)})
    kept = harness.run_one(tmp_path, row, study.PressureWorker)
    assert kept["status"] == "agent_failure" and kept["trajectory"]
    assert harness.run_one(tmp_path, row, study.PressureWorker) == kept


def test_frozen_submission_survives_shutdown(tmp_path, block, monkeypatch):
    row = block[0]
    path = harness.job_path(tmp_path, row)
    with Campaign(row["name"], root=tmp_path / "jobs") as c:
        def check(bundle):
            from cspace.hashing import bundle_hash, bundle_manifest
            files = bundle_manifest(bundle)
            profile = {"length": 512, "step_flops": 15_000_000_000, "sample_flops": [15_000_000_000] * 3}
            params = {"total": 5_000_000, "nonembedding": 4_000_000}
            profile["resource"] = resource_report(c.task.spec["resource_target"], params, profile, None, 4096)
            return {"device": "cpu", "status": "checked", "files": files, "bundle_hash": bundle_hash(files),
                    "params": params, "task_hash": c.task.task_hash, "checks": {"passed": True},
                    "recipe": {}, "profile": profile, "evaluator_version": evaluator_version(),
                    "started": 0, "finished": 1}

        monkeypatch.setattr(c, "check_draft", check)
        worker = study.PressureWorker(c, None, JobPlan(**c.jobs()[0]["plan"]))
        worker.job.started = 1
        worker.job.response_models = [pi.TERRA]

        def script(init, handle):
            files = dict(init["files"], **{"model.py": "x = 1"})
            for name, args in [("record_analysis", {"items": list("abcdef")}),
                               ("record_hypothesis", {k: k for k in SEED_PROPOSAL["required"]}),
                               ("run_checks", {}), ("submit_experiment", {"revision": "unchanged"})]:
                worker.turn += 1
                reply = handle("tool", {"name": name, "args": args, "files": files})
                assert not reply["text"].startswith("ERROR")
            assert reply["finished"]
            assert handle("responses", {}) == []

        monkeypatch.setattr(pi, "sandbox", script)
        pi.run_agent(worker, *worker.initial_request())
        assert c.jobs()[0]["transcript"] and not c.jobs()[0]["finished"]
    harness.save(path / "started.json", {"assignment": harness.digest(row)})
    result = harness.run_one(tmp_path, row, study.PressureWorker)
    assert result["status"] == "completed"
    with Campaign(row["name"], root=tmp_path / "jobs") as c:
        _, metrics = validation.audit(tmp_path, row, c)
        assert metrics["met"] == 1
