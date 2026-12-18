"""Exercise the upstream mini loop, including real isolated CPU checks, without API calls."""

import json
from pathlib import Path

import pytest
from conftest import tiny_baseline_source

from cspace.agents.campaign import Campaign
from cspace.agents.llm import ScriptedLLM
from cspace.agents.worker import Worker
from cspace.hashing import bundle_hash, bundle_manifest
from cspace.review import review_wave

PROPOSAL = {k: k for k in ("commitment", "change", "mechanism", "prediction", "test", "control", "scope")}
COMMIT = ("record_hypothesis", PROPOSAL)
WRITE = ("write_model", {"model_py": "# original"})
CHECK = ("run_checks", {})
SUBMIT = ("submit_experiment", {})
REFLECT = (
    "record_reflection",
    {
        "observations": "result",
        "interpretation": "unclear",
        "evidence_class": "inconclusive",
        "next_question": "replicate?",
    },
)


def run(camp, script):
    worker = Worker(camp, ScriptedLLM(script), camp.plan_wave(1)[0])
    job = worker.run()
    transcript = json.loads(camp.archive.get_bytes(job.transcript))
    return job, [m["content"] for m in transcript if m["role"] == "tool"]


@pytest.fixture
def fake(monkeypatch):
    requests = []

    def execute(request):
        requests.append(request)
        path = Path(request["bundle_dir"])
        status = "checked" if request["engineering_only"] else "ok"
        if "broken" in (path / "model.py").read_text():
            status = "invalid"
        return {
            "status": status,
            "started": 0,
            "finished": 1,
            "device": request["device"],
            "checks": {"passed": status != "invalid"},
            "bundle_hash": bundle_hash(bundle_manifest(path)),
            "loss_trace": [] if request["engineering_only"] else [3.21],
        }

    monkeypatch.setattr(Campaign, "executor", property(lambda _: type("Fake", (), {"run": staticmethod(execute)})))
    monkeypatch.setattr(
        Campaign,
        "control",
        lambda self, log=print: {
            "checkpoints": [],
            "candidate_id": self.seed_id,
            "status": "checked" if self.engineering else "ok",
        },
    )
    return requests


def test_real_cpu_feedback_and_repair(tmp_path, tiny_task, monkeypatch):
    with Campaign.create("repair", root=tmp_path, task=str(tiny_task), evaluation_mode="engineering") as camp:
        monkeypatch.setattr(
            camp, "control", lambda: {"checkpoints": [], "candidate_id": camp.seed_id, "status": "checked"}
        )
        monkeypatch.setattr(camp, "evaluate", lambda *a, **kw: pytest.fail("unexpected second evaluation"))
        script = [
            ("inspect_model", {"target": "seed", "start": 1, "end": 2}),
            COMMIT,
            ("write_model", {"model_py": "import os\n" + tiny_baseline_source()}),
            CHECK,
            ("edit_model", {"find": "import os\n", "replace": ""}),
            CHECK,
            ("profile_model", {}),
            SUBMIT,
        ]
        job, obs = run(camp, script)
        assert job.status == "completed" and not job.error and job.usage["calls"] == 8
        assert "lint" in obs[3] and "modules" in obs[6]
        assert [d["status"] for d in job.draft_checks] == ["invalid", "checked"]
        (exp,) = camp.archive.list_experiments()
        assert exp["device"] == "cpu" and exp["bundle_hash"] == job.draft_checks[1]["bundle_hash"]
        assert not exp["checkpoints"] and not exp["costs"] and not job.reflection
        assert len(camp.archive.list_candidates()) == 2  # seed plus frozen model
        assert camp.jobs(1)[0]["proposal"] == PROPOSAL
        assert camp.archive.get_candidate(job.final_candidate_id)["proposal"] == PROPOSAL


def test_starting_profile_is_read_only_and_cached(tmp_path, tiny_task, fake, monkeypatch):
    from cspace.evaluator.version import evaluator_version

    with Campaign.create("profile", root=tmp_path, task=str(tiny_task), evaluation_mode="engineering") as camp:
        worker = Worker(camp, ScriptedLLM([]), camp.plan_wave(1)[0])
        ws = worker.workspace
        calls = []

        def cpu(bundle):
            calls.append(1)
            return dict(status="checked", device="cpu", bundle_hash=bundle_hash(bundle_manifest(bundle)),
                        evaluator_version=evaluator_version(), task_hash=camp.task.task_hash, seeds=camp.config["seeds"],
                        checks={"passed": True}, params={"total": 100}, log_tail="private",
                        profile={"step_flops": 5, "modules": {"private": {}}, "sample_flops": [5, 5, 5]})

        monkeypatch.setattr(camp, "check_draft", cpu)
        worker.tool_specs()
        assert "seed" in worker.schemas["profile_model"]["properties"]["target"]["enum"]
        assert "seed" not in worker.schemas["run_checks"]["properties"]["target"]["enum"]
        for _ in range(2):
            info = ws.run("profile_model", {"target": "seed"})
            assert json.loads(info)["profile"]["step_flops"] == 5 and "private" not in info
        assert calls == [1] and ws.remaining == 5 and not ws.versions and not ws.source
        assert not camp.archive.list_experiments() and not worker.job.draft_checks


def test_starting_profile_filters_old_and_trained_records(tmp_path, tiny_task, fake, monkeypatch):
    from cspace.evaluator.version import evaluator_version

    with Campaign.create("cached-profile", root=tmp_path, task=str(tiny_task), evaluation_mode="engineering") as camp:
        worker = Worker(camp, ScriptedLLM([]), camp.plan_wave(1)[0])
        record = {
            "bundle_hash": camp.archive.get_candidate(camp.seed_id)["bundle_hash"],
            "status": "checked", "device": "cpu", "task_hash": camp.task.task_hash,
            "evaluator_version": evaluator_version(), "seeds": camp.config["seeds"],
            "params": {"total": 100}, "checks": {"passed": True},
            "profile": {"step_flops": 42, "resource": {"met": False}, "modules": {"private": {}}},
        }
        stale = [
            {**record, "profile": {"step_flops": 99}, **bad}
            for bad in ({"task_hash": "another"}, {"bundle_hash": "other"}, {"seeds": {}},
                        {"evaluator_version": "old"}, {"checkpoints": [{"dev_loss": 1.23}]},
                        {"device": "cuda"}, {"status": "ok"}, {"checks": {"passed": False}})
        ]
        monkeypatch.setattr(camp.archive, "list_experiments", lambda pid: [*stale, record])
        monkeypatch.setattr(camp, "check_draft", lambda bundle: pytest.fail("duplicate base check"))
        data = json.loads(worker.workspace.run("profile_model", {"target": "seed"}))
        assert data["profile"] == {"step_flops": 42, "resource": {"met": False}}
        assert worker.workspace.remaining == 5


@pytest.mark.parametrize("harness", ["mini", "native"])
def test_freeze_smoke_and_matched_control(tmp_path, tiny_task, fake, harness):
    with Campaign.create(
        "frozen", root=tmp_path, task=str(tiny_task), harness=harness, condition="ordinary", device="cuda"
    ) as camp:
        script = [
            ("read_candidate", {}),
            ("submit_proposal", {}),
            WRITE,
            COMMIT,
            ("inspect_results", {}),
            ("record_hypothesis", dict(PROPOSAL, change="switch")),
            WRITE,
            CHECK,
            ("edit_model", {"target": "ablation", "find": "original", "replace": "control"}),
            ("submit_experiment", {"include_ablation": True}),
            ("run_checks", {"target": "ablation"}),
            ("submit_experiment", {"include_ablation": True}),
            WRITE,
            SUBMIT,
            CHECK,
            ("inspect_results", {"target": "ablation"}),
            REFLECT,
        ]
        job, obs = run(camp, script)
        assert job.status == "completed" and job.reflection["evidence_class"] == "inconclusive"
        assert all("unknown tool" in o for o in obs[:2])
        assert "record_hypothesis first" in obs[2] and "submit_experiment first" in obs[4]
        assert "already locked" in obs[5] and "ablation" in obs[9] and job.proposal == PROPOSAL
        assert all("frozen" in o for o in obs[12:15]) and "3.21" in obs[15]
        assert [(r["device"], r["engineering_only"]) for r in fake] == [
            ("cpu", True),
            ("cpu", True),
            ("cuda", False),
            ("cuda", False),
        ]
        assert all(not r["allow_sealed"] and r["split"] == "dev" for r in fake)
        ids = [job.final_candidate_id, job.ablation_candidate_id]
        assert [camp.archive.get_candidate(cid)["bundle_hash"] for cid in ids] == [
            d["bundle_hash"] for d in job.draft_checks
        ]
        assert len(job.candidates) == 1 and len(job.experiments) == 2 and not job.retrievals


def test_multiline_edits_match_inspection_across_line_endings(tmp_path, tiny_task, fake, monkeypatch):
    from cspace.agents.workspace import Workspace

    with Campaign.create("endings", root=tmp_path, task=str(tiny_task), evaluation_mode="engineering") as camp:
        worker = Worker(camp, ScriptedLLM([]), camp.plan_wave(1)[0])
        digest = camp.archive.get_candidate(camp.seed_id)["files"]["model.py"]
        read = camp.archive.get_bytes
        monkeypatch.setattr(camp.archive, "get_bytes", lambda h: b"a\r\nb\r\n" if h == digest else read(h))
        ws = Workspace(worker)
        find = json.loads(ws.inspect({}))["source"]
        assert find == "a\nb"
        assert ws.write(dict(find=find, replace="x\r\ny")).startswith("Saved")
        assert ws.source["main"] == "x\ny\n"
        ws.write(dict(target="ablation", find="x\r\ny", replace="u\nv"))
        assert ws.source["ablation"] == "u\nv\n"
        ws.write(dict(model_py="a\r\nb\r\na\nb"))
        assert "exactly once" in ws.write(dict(find=find, replace="wrong"))
        assert ws.source["main"] == "a\nb\na\nb"


def test_budget_and_restore_exact_draft(tmp_path, tiny_task, fake):
    with Campaign.create(
        "checks", root=tmp_path, task=str(tiny_task), evaluation_mode="engineering", max_checks=2
    ) as camp:
        script = [
            COMMIT,
            WRITE,
            CHECK,
            CHECK,
            ("edit_model", {"find": "missing", "replace": "wrong"}),
            ("write_model", {"model_py": "# original", "train_config": {"lr": 0.003}}),
            SUBMIT,
            ("profile_model", {}),
            ("write_model", {"model_py": "# broken"}),
            CHECK,
            ("run_checks", {"target": "main"}),
            ("restore_draft", {"check": 1}),
            SUBMIT,
        ]
        job, obs = run(camp, script)
        assert "Already passed" in obs[3] and "exactly once" in obs[4]
        assert "must pass" in obs[6] and "must pass" in obs[7] and "no checks left" in obs[10]
        assert job.status == "completed" and len(fake) == 2
        assert (
            camp.archive.get_candidate(job.final_candidate_id)["bundle_hash"] == job.draft_checks[0]["bundle_hash"]
        )


def test_invalid_drafts_stay_reviewable(tmp_path, tiny_task, fake):
    with Campaign.create("fail", root=tmp_path, task=str(tiny_task), evaluation_mode="engineering") as camp:
        script = [COMMIT, ("write_model", {"model_py": "# broken"})] + [CHECK] * 5
        camp.run(1, ScriptedLLM(script * 4))
        out = review_wave(camp)
        case = json.loads((out / "evidence.json").read_text())[0]
        assert case["status"] == "implementation_failure" and case["proposal"] == PROPOSAL
        assert case["candidate"] is None and len(case["draft_checks"]) == 5
        assert (out / "j001_0.check-5.model.py.txt").read_text() == "# broken"
        assert json.loads((out / case["draft_checks"][4]["result_file"]).read_text())["status"] == "invalid"
        assert not camp.archive.list_experiments() and len(fake) == 20


def test_no_second_run_after_failed_smoke(tmp_path, tiny_task, fake, monkeypatch):
    with Campaign.create("smoke", root=tmp_path, task=str(tiny_task)) as camp:

        def fail(cid, purpose, log):
            return camp.archive.add_experiment(
                {"status": "diverged", "error": "loss", "started": 0, "finished": 1}, cid
            )

        monkeypatch.setattr(camp, "evaluate", fail)
        job, obs = run(camp, [COMMIT, WRITE, CHECK, SUBMIT, WRITE, SUBMIT, REFLECT])
        assert "frozen" in obs[4] and "frozen" in obs[5]
        assert len(job.experiments) == 1 and job.status == "implementation_failure"
        assert job.reflection["evidence_class"] == "implementation_failure"


def test_default_cap_and_legacy_workflow(tmp_path, tiny_task, fake):
    with Campaign.create("limit", root=tmp_path, task=str(tiny_task)) as camp:
        job, obs = run(camp, [("inspect_model", {"end": 1})] * 50)
        assert len(obs) == job.usage["calls"] == 50 and "after 50 turns" in job.error
        assert job.status == "agent_failure" and not job.experiments
    with Campaign.create(
        "old", root=tmp_path, task=str(tiny_task), workflow="direct", max_turns=16, evaluation_mode="engineering"
    ) as camp:
        assert [t["function"]["name"] for t in camp.primary_request()["tools"]] == ["submit_proposal"]


def test_interrupted_submission_is_never_repeated(tmp_path, tiny_task, fake):
    with Campaign.create("interrupted", root=tmp_path, task=str(tiny_task)) as camp:
        script = [COMMIT, WRITE, CHECK, SUBMIT, REFLECT]
        # Simulate a crash before the scheduler saves the completed worker.
        first, _ = run(camp, script)
        camp.run(1, ScriptedLLM(script * 3))
        recovered = camp.jobs(1)[0]
        assert recovered["status"] == "agent_failure" and recovered["experiments"] == first.experiments
        assert recovered["proposal"] == PROPOSAL and recovered["transcript"]
        assert sum(not r["engineering_only"] for r in fake) == 4


def test_missing_reflection_keeps_experiment(tmp_path, tiny_task, fake):
    with Campaign.create("limit", root=tmp_path, task=str(tiny_task), max_turns=4) as camp:
        job, _ = run(camp, [COMMIT, WRITE, CHECK, SUBMIT])
        assert job.status == "agent_failure" and "phase reflect" in job.error
        assert job.summary["status"] == "ok" and len(job.experiments) == 1 and not job.reflection
