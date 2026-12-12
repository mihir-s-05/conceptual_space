"""Offline checks of the complete payload delivered to independent workers."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import write_bundle
from cspace.agents.campaign import JobPlan
from cspace.agents.llm import LLMError, Reply, ScriptedLLM, ToolCall
from cspace.agents.protocol import MINI_VERSION
from cspace.agents.worker import Worker
from cspace.archive.store import Archive


REGISTER = "Parent register\nUnique register contents."
PROPOSAL = {k: f"original {k}" for k in ("commitment", "change", "mechanism", "prediction", "control", "test", "scope")}
CONDITIONS = ("ordinary", "transform", "formalized")


@pytest.fixture
def campaign(tmp_path):
    archive = Archive(tmp_path / "archive")
    bundle = write_bundle(tmp_path / "seed", "# seed code", {"lr": 0.003})
    (bundle / "NOTES.md").write_text("PRIVATE notes")
    seed, _ = archive.add_candidate(bundle, action_mode="seed", notes="PRIVATE history")
    yield SimpleNamespace(
        archive=archive, seed_id=seed["id"], engineering=False,
        task=SimpleNamespace(corpus="tiny", vocab_size=64, context_length=16, batch_size=2),
        budget={"horizon_flops": 1e9, "checkpoint_fracs": [0.5]},
        config=dict(independent=True, max_repairs=1, max_turns=3, max_params=1000),
        formulation_of=Mock(return_value=(None, REGISTER)),
        get_snapshot=Mock(side_effect=AssertionError("unexpected snapshot")),
        render_bulletin=Mock(side_effect=AssertionError("unexpected bulletin")),
        record_candidate=Mock(), record_smoke=Mock(), log_usage=Mock(),
        summarize=Mock(return_value={"status": "ok"}),
    )
    archive.close()


def make_worker(campaign, condition, script):
    campaign.config["condition"] = condition
    plan = JobPlan(f"PRIVATE-{condition}", 2, 0, "challenge", "origin", campaign.seed_id, "snapshot",
                   followup={"change": "PRIVATE followup"}, note="PRIVATE note")
    return Worker(campaign, ScriptedLLM(script), plan)


@pytest.mark.parametrize("harness", ["mini", "native"])
@pytest.mark.parametrize("engineering", [True, False])
def test_worker_payload_and_repair(campaign, engineering, harness):
    campaign.engineering = engineering
    campaign.config.update(harness=harness, harness_version=MINI_VERSION, model="scripted")
    payloads = {}
    for condition in CONDITIONS:
        campaign.evaluate = Mock(side_effect=[dict(id="bad", status="invalid", error="bad model"),
                                              dict(id="good", status="ok")])
        turns = payloads[condition] = []

        def script(messages, tools):
            turns.append(deepcopy((messages, tools)))
            if len(turns) == 1:
                return "submit_proposal", dict(model_py="# broken", proposal=PROPOSAL)
            if len(turns) == 2:
                assert "IMPLEMENTATION FAILURE" in messages[-1]["content"]
                return "submit_proposal", dict(model_py="# fixed", proposal=PROPOSAL)
            assert "SMOKE TEST RESULT" in messages[-1]["content"]
            return "record_reflection", dict(observations="measured", interpretation="unclear",
                                             evidence_class="inconclusive", next_question="repeat?")

        job = make_worker(campaign, condition, script).run()
        assert job.status == "completed" and job.error is None
        assert job.retrievals == [] and job.change_type is None
        assert job.proposal == PROPOSAL and len(job.candidates) == 2
        assert campaign.record_candidate.call_args.args[4:] == (None, None, None)
        for cid in job.candidates:
            candidate = campaign.archive.get_candidate(cid)
            assert candidate["proposal"] == PROPOSAL
            assert candidate["research_parent_id"] == campaign.seed_id and candidate["donor_ids"] == []
        assert len(turns) == (2 if engineering else 3)
        assert job.usage["calls"] == len(turns)
        assert campaign.log_usage.call_count == len(payloads) * len(turns)
        assert all("extra" not in m for sent, _ in turns for m in sent)
        if harness == "mini":
            trajectory = json.loads(campaign.archive.get_bytes(job.trajectory))
            info = trajectory["info"]
            assert info["mini_version"] == MINI_VERSION
            assert info["config"]["agent_type"] == "minisweagent.agents.default.DefaultAgent"
            assert info["exit_status"] == "Submitted" and info["submission"] == job.final_candidate_id
            assert info["model_stats"]["api_calls"] == len(turns)
        else:
            assert job.trajectory is None
        assert (job.reflection is None) == engineering

    campaign.get_snapshot.assert_not_called()
    campaign.render_bulletin.assert_not_called()
    campaign.formulation_of.assert_called_once_with(campaign.seed_id)
    ordinary = json.dumps(payloads["ordinary"]).lower()
    for word in ("challenge", "assumption", "formulation", "transfer", "donor", "change_type", "tuning",
                 "component_switch", "register_revision", "space_patch", "archive", "bulletin", "graph", "label"):
        assert word not in ordinary
    assert "Unique register contents" not in json.dumps(payloads["transform"])
    assert "Unique register contents" not in ordinary
    for a, b, c in zip(*(payloads[k] for k in CONDITIONS), strict=True):
        assert "PRIVATE" not in json.dumps([a, b, c])
        assert a[1] == b[1] == c[1]
        names = {t["function"]["name"] for t in a[1]}
        assert names == ({"submit_proposal"} if engineering else {"submit_proposal", "record_reflection"})
        assert "# seed code" in a[0][1]["content"] and "train_config.json" in a[0][1]["content"]
        instruction = "\nIdentify a defining assumption of the starting model and replace it in your implementation."
        assert b[0][0]["content"].count(instruction) == 1
        assert b[0][0]["content"].replace(instruction, "") == a[0][0]["content"]
        assert a[0][1:] == b[0][1:]
        assert c[0][0] == b[0][0] and c[0][2:] == b[0][2:]
        assert c[0][1]["content"] == b[0][1]["content"] + "\n\n" + REGISTER


@pytest.mark.parametrize("condition", CONDITIONS)
def test_unadvertised_calls_and_fields_rejected(campaign, condition):
    worker = make_worker(campaign, condition, [])
    worker.tool_specs()
    for name in ("list_archive", "read_candidate", "read_formulation", "query_box"):
        assert "unknown tool" in worker._handle(ToolCall("id", name, "{}"))
    assert worker.job.retrievals == []
    for extra in ({"change_type": "uncertain"}, {"space_patch": []}, {"register_revision": "text"},
                  {"new_formulation": {}}, {"proposal": dict(PROPOSAL, transfers=[])}):
        args = {"model_py": "# test", "proposal": PROPOSAL, **extra}
        assert "invalid arguments" in worker._handle(ToolCall("id", "submit_proposal", json.dumps(args)))
    campaign.record_candidate.assert_not_called()


def test_mini_limits_and_rejects_other_tools(campaign):
    campaign.config.update(harness="mini", harness_version=MINI_VERSION, model="scripted", max_turns=2)
    campaign.formulation_of.return_value = None, "Literal {{ name }} and {% print 2 %}\n"
    worker = make_worker(campaign, "formalized", [("bash", {"command": "pwd"}), ("read_candidate", {})])
    expected, _ = worker.initial_request()
    job = worker.run()
    transcript = json.loads(campaign.archive.get_bytes(job.transcript))
    assert transcript[:2] == expected
    assert "unknown tool 'bash'" in transcript[3]["content"]
    assert "unknown tool 'read_candidate'" in transcript[5]["content"]
    assert job.status == "agent_failure" and job.usage["calls"] == 2
    assert "after 2 turns" in job.error and not job.retrievals
    assert json.loads(campaign.archive.get_bytes(job.trajectory))["info"]["exit_status"] == "LimitsExceeded"
    campaign.record_candidate.assert_not_called()


def test_mini_failure_preserves_history(campaign):
    campaign.config.update(harness="mini", harness_version=MINI_VERSION, model="scripted")
    worker = make_worker(campaign, "ordinary", [])
    worker.llm = Mock()
    worker.llm.chat.side_effect = [
        Reply("text", [], {}, {"role": "assistant", "content": "text"}), LLMError("offline")]
    job = worker.run()
    assert job.status == "agent_failure" and "offline" in job.error
    assert job.usage["calls"] == 1 and worker.llm.chat.call_count == 2
    transcript = json.loads(campaign.archive.get_bytes(job.transcript))
    assert transcript[-1] == {"role": "user", "content": "Respond with a tool call."}
    assert json.loads(campaign.archive.get_bytes(job.trajectory))["info"]["exit_status"] == "LLMError"


def test_seed_job_preconditions(campaign):
    campaign.formulation_of.return_value = (None, None)
    with pytest.raises(ValueError, match="register"):
        make_worker(campaign, "formalized", [])
    for condition in CONDITIONS:
        campaign.config["condition"] = condition
        plan = JobPlan("j", 1, 0, "challenge", "origin", "another-candidate", "snapshot")
        with pytest.raises(ValueError, match="seed"):
            Worker(campaign, ScriptedLLM([]), plan)
    campaign.config["independent"] = False
    with pytest.raises(ValueError, match="seed"):
        make_worker(campaign, "ordinary", [])
