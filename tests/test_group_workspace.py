"""Exercise the upstream mini loop and real campaign archive with offline agents."""

import json
from dataclasses import replace
from threading import Barrier

import pytest

from cspace import cli
from cspace.agents import campaign
from cspace.agents.campaign import Campaign
from cspace.agents.llm import ScriptedLLM, ToolCall
from cspace.agents.protocol import RULES
from cspace.agents.worker import Worker
from cspace.evaluator.version import evaluator_version
from cspace.reporting import check_match
from cspace.review import review_wave

from test_agents import BOX, node


PROPOSAL = {k: k for k in ("commitment", "change", "mechanism", "prediction", "control", "test", "scope")}
COMMIT = ("record_hypothesis", PROPOSAL)
WRITE = ("write_model", {"model_py": "# branch", "train_config": {"lr": 0.003}})
CHECK = ("run_checks", {})
SUBMIT = {"change_type": "formulation_change"}
REFLECT = dict(observations="loss measured", interpretation="unclear", evidence_class="inconclusive",
               next_question="would the effect survive a matched ablation?")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def check(camp, bundle):
        return dict(status="checked", device="cpu", started=0, finished=1, checks={"passed": True},
                    evaluator_version=evaluator_version(), task_hash=camp.task.task_hash)

    def evaluate(camp, cid, purpose, log):
        result = check(camp, None)
        if camp.engineering:
            assert cid == camp.seed_id  # final submissions reuse the private draft check
        else:
            loss = 3.1 if purpose == "smoke j001_1" else 3.5
            result.update(status="ok", checkpoints=[dict(frac=0.1, step=1, tokens=128, flops=10,
                                                         dev_loss=loss, train_seconds=1)])
        return camp.archive.add_experiment(result, cid, purpose=purpose)

    monkeypatch.setattr(Campaign, "check_draft", check)
    monkeypatch.setattr(Campaign, "evaluate", evaluate)


def test_parallel_group_inherits_checked_branches(tmp_path, tiny_task, monkeypatch, capsys):
    monkeypatch.setattr(campaign, "CAMPAIGNS_DIR", tmp_path)
    cli.main(["campaign", "init", "g", "--condition", "group", "--task", str(tiny_task),
              "--evaluation-mode", "engineering"])
    gate = Barrier(4, timeout=30)

    def script(messages, tools):
        brief = messages[1]["content"]
        if len(messages) == 2:
            gate.wait()  # all four agents are active, each in its own conversation
        recon = "MODE: RECONSTRUCTION" in brief
        if recon:
            actions = [("inspect_model", {}), COMMIT, WRITE, CHECK, ("submit_experiment", SUBMIT)]
        elif "WAVE 1." in brief:
            actions = [COMMIT, WRITE, CHECK]
        else:
            prior = "descendant" if "# descendant" in brief else "branch"
            actions = [("inspect_model", {"target": "parent"}), COMMIT,
                       ("edit_model", {"find": prior, "replace": "descendant"}), CHECK]
        actions.append(("submit_experiment", dict(SUBMIT, register_revision="Updated construction rule")))
        return actions[sum(m["role"] == "assistant" for m in messages)]

    with Campaign("g") as camp:
        assert camp.config["harness"] == "mini" and camp.config["workflow"] == "autonomous"
        assert not camp.config["independent"] and camp.config["parallel_jobs"] == 4
        assert camp.config["device"] == "cpu" and not camp.config["box"]
        assert all(rule in camp.formulation_of(camp.seed_id)[1] for rule in json.loads(RULES.read_text()).values())
        camp.run(1, ScriptedLLM(script))
        first = [j["final_candidate_id"] for j in camp.jobs(1)]
        assert len(set(first)) == 4  # even when peers independently propose identical code
        assert [p.research_parent_id for p in camp.plan_wave(2)] == [*first[:3], None]
        camp.record_revision(first[0], register_text="Changed after snapshot")

    with Campaign("g") as camp:
        camp.run(1, ScriptedLLM(script))
        assert not camp.valid_states()
        assert len(camp.archive.list_experiments()) == 9
        for wave in (1, 2):
            jobs = camp.jobs(wave)
            assert len({j["plan"]["evidence_snapshot_id"] for j in jobs}) == 1
            snapshot = camp.get_snapshot(jobs[0]["plan"]["evidence_snapshot_id"])
            assert [e["candidate_id"] for e in snapshot["entries"]] == [camp.seed_id] + (first if wave == 2 else [])
            for job in jobs:
                assert job["status"] == "completed" and job["trajectory"] and job["reflection"] is None
                assert len(job["draft_checks"]) == 1 and job["summary"]["checkpoints"] == []
                messages = json.loads(camp.archive.get_bytes(job["transcript"]))
                assert "submit_proposal" not in messages[1]["content"]
                outputs = [m["content"] for m in messages if m["role"] == "tool"]
                if job["plan"]["mode"] == "reconstruction":
                    assert "PARENT STATE" not in messages[1]["content"] and "CURRENT FORMULATION" not in messages[1]["content"]
                    assert "starts empty" in outputs[0] and "register_revision" in outputs[4]
                elif wave == 2:
                    assert "Updated construction rule" in messages[1]["content"]
                    assert "Changed after snapshot" not in str(messages)
                    inspected = json.loads(outputs[0].split("\nTurns left")[0])
                    assert inspected["source"] == "# branch" and inspected["train_config"]["lr"] == 0.003
                    files = camp.archive.get_candidate(job["final_candidate_id"])["files"]
                    assert camp.archive.get_bytes(files["model.py"]) == b"# descendant"
                    assert json.loads(camp.archive.get_bytes(files["train_config.json"]))["lr"] == 0.003
        second = [j["final_candidate_id"] for j in camp.jobs(2)]
        assert [p.research_parent_id for p in camp.plan_wave(3)] == [*second[:2], first[3], None]
        camp.run(1, ScriptedLLM(script))
        third = [j["final_candidate_id"] for j in camp.jobs(3)]
        assert all(third) and [p.research_parent_id for p in camp.plan_wave(4)][:2] == third[:2]
    cli.main(["campaign", "status", "g"])
    assert "shared group" in capsys.readouterr().out


def test_lineage_fallback_and_old_schedule(tmp_path, tiny_task):
    with Campaign.create("g", root=tmp_path, condition="group", task=str(tiny_task),
                         evaluation_mode="engineering", parallel_jobs=1) as camp:
        camp.run(1, ScriptedLLM([COMMIT, WRITE, CHECK, ("submit_experiment", dict(SUBMIT, register_revision="r"))] * 4))
        entries = camp.build_snapshot(3)[1]["entries"][1:]
        ids = [e["candidate_id"] for e in entries]
        entries[2]["wave"] = entries[3]["wave"] = 2
        entries[2]["status"] = "agent_failure"
        snap = dict(wave=3, entries=entries)
        assert camp._checked_parents(snap) == [ids[3], ids[0], ids[1]]
        del camp.config["engineering_schedule"]
        assert camp._checked_parents(snap) == [ids[0], ids[1], ids[3]]


def test_shared_preset_and_failure_fallback(tmp_path, tiny_task, monkeypatch):
    monkeypatch.setattr(campaign, "CAMPAIGNS_DIR", tmp_path)
    preset = tmp_path / "engineering.json"
    preset.write_text(json.dumps(dict(condition="formalized", independent=True, evaluation_mode="engineering",
                                      workflow="autonomous", parallel_jobs=1, max_turns=1)))
    args = ["campaign", "init", "g", "--task", str(tiny_task), "--config", str(preset), "--shared"]
    with pytest.raises(ValueError, match="primary conditions"):
        cli.main(args)
    cli.main([*args, "--condition", "group"])
    with Campaign("g") as camp:
        assert not camp.config["independent"] and camp.config["parallel_jobs"] == 1
        camp.run(1, ScriptedLLM([COMMIT] * 4))
        assert all(j["status"] == "agent_failure" for j in camp.jobs())
        plans = camp.plan_wave(2)
        assert [p.research_parent_id for p in plans] == [camp.seed_id] * 3 + [None]
        worker = Worker(camp, None, plans[-1])
        assert set(worker.visible) == {camp.seed_id}
        assert worker.workspace.base is None and worker.workspace.recipe == {}
        assert "model.py:" not in worker.initial_request()[0][1]["content"]
        assert "record_hypothesis" in worker._read_transcript({"ref": "g/j001_0"})
        assert "unknown tool" in worker._dispatch(ToolCall("1", "bash", "{}"))


def test_shared_history_is_on_demand_and_frozen(tmp_path, tiny_task, monkeypatch):
    monkeypatch.setattr(campaign, "CAMPAIGNS_DIR", tmp_path)
    for group, peer in (("left", "right"), ("right", "left")):
        cli.main(["campaign", "init", group, "--condition", "group", "--task", str(tiny_task),
                  "--evaluation-mode", "engineering", "--history-peer", peer, "--parallel-jobs", "1"])
    with Campaign("left") as left, Campaign("right") as right:
        submit = ("submit_experiment", dict(SUBMIT, register_revision="branch rules"))
        left.run(1, ScriptedLLM([COMMIT, WRITE, CHECK, submit] * 4))
        with pytest.raises(ValueError, match="Finish wave 1"):
            left.plan_wave(2)
        right.run(1, ScriptedLLM([("record_hypothesis", dict(PROPOSAL, change="right-only idea")),
                                  ("write_model", {"model_py": "# peer code"}), CHECK, submit] * 4))
        source = right.jobs(1)[0]
        original = right.archive.get_bytes(source["transcript"])
        folder = right.dir / "transcripts"
        assert (folder / "j001_0.json").read_bytes() == original
        assert "right-only idea" in (folder / "j001_0.txt").read_text(encoding="utf-8")
        cli.main(["campaign", "transcripts", "--all"])
        assert "right/transcripts/README.md" in (tmp_path / "transcripts.md").read_text(encoding="utf-8")
        plans = left.plan_wave(2)
        ref = "right/j001_0"
        donor = "right/" + source["final_candidate_id"]
        # Neither an edited export nor a later archive revision changes the frozen view.
        (folder / "j001_0.txt").write_text("replaced")
        right.record_revision(source["final_candidate_id"], register_text="new revision")
        for plan in plans:
            worker = Worker(left, None, plan)
            messages, tools = worker.initial_request()
            assert "right-only idea" not in str(messages) and "# peer code" not in str(messages)
            assert {"read_transcript", "list_history", "read_candidate"} <= {t["function"]["name"] for t in tools}
            assert not worker.job.retrievals
            page = json.loads(worker._list_history({"group": "right", "wave": 1}))
            assert page["group"] == "left" and page["peers"] == ["right"]
            assert len(page["jobs"]) == 4 and page["jobs"][0]["candidate_id"] == donor
            assert json.loads(worker._read_transcript({"ref": ref, "offset": 0, "limit": 5}))["next_offset"] == 5
            assert "right-only idea" in worker._read_transcript({"ref": ref, "limit": 16000})
            assert worker.donors == []
            for bad in ("../right/j001_0", "right/j002_0", "left/j002_1", "outside/j001_0"):
                assert worker._read_transcript({"ref": bad}).startswith("ERROR")
            assert "invalid arguments" in worker._dispatch(ToolCall("1", "read_transcript",
                                                                 json.dumps(dict(ref=ref, limit=16001))))
            data = json.loads(worker._read_candidate({"candidate_id": donor}))
            assert data["formulation"] == "branch rules" and data["files"]["model.py"] == "# peer code"
            assert worker.donors == [donor]
        transfer = dict(donor=donor, adopted="feature", integration="replace the gate")
        claim = ("record_hypothesis", dict(PROPOSAL, transfers=[transfer]))
        actions = [("read_transcript", {"ref": ref}), claim, ("read_candidate", {"candidate_id": donor}),
                   claim, WRITE, CHECK, submit]
        left.run(1, ScriptedLLM(actions * 4))
        job = left.jobs(2)[0]
        assert job["status"] == "completed" and job["proposal"]["transfers"] == [transfer]
        assert "non-parent donor" in left.archive.get_bytes(job["transcript"]).decode()
        assert job["retrievals"][0]["digest"] == source["transcript"]
        assert job["retrievals"][1]["target"] == donor
        case = json.loads((review_wave(left, 2) / "evidence.json").read_text())[0]
        assert case["history_access"] == job["retrievals"] and case["declared_transfers"] == [transfer]
        cli.main(["campaign", "transcripts", "right"])
        assert "right-only idea" in (folder / "j001_0.txt").read_text(encoding="utf-8")


def test_history_requires_group_membership(tmp_path, tiny_task):
    cfg = dict(root=tmp_path, task=str(tiny_task), evaluation_mode="engineering")
    with pytest.raises(ValueError, match="Independent"):
        Campaign.create("pilot", history_peers=["external"], **cfg)
    with pytest.raises(ValueError, match="campaign names"):
        Campaign.create("escape", condition="group", history_peers=["../outside"], **cfg)
    with Campaign.create("private", condition="ordinary", **cfg) as private:
        assert "history" not in str([t["function"]["name"] for t in private.primary_request()["tools"]])
        with Campaign.create("g", condition="group", history_peers=["private"], **cfg) as shared:
            with pytest.raises(ValueError, match="membership"):
                shared.plan_wave(1)


def test_matched_arms_need_equal_history_access():
    dag = dict(condition="dag", history_peers=["dag2"])
    assert check_match(dag, dict(condition="flat")) == ["history tools differ"]
    assert check_match(dag, dict(condition="flat", history_peers=[])) == ["number of linked history groups differs"]
    assert check_match(dag, dict(condition="flat", history_peers=["flat2"])) == []


@pytest.mark.parametrize("condition", ["group", "flat", "dag"])
def test_followup_recombination_and_clean_reconstruction(condition, tmp_path, tiny_task):
    box = tmp_path / "box.json"
    box.write_text(json.dumps(BOX))
    options = {} if condition == "group" else {"box": str(box)}
    dag = condition == "dag"
    freeze = {"space_patch": [{"op": "suspend", "node_id": "fixed_depth"}]} if dag else {"register_revision": "before"}
    revise = {"space_patch": [{"op": "suspend", "node_id": "kv_memory"}]} if dag else {"register_revision": "after"}
    fresh = {"new_formulation": {"context": BOX["context"], "nodes": [node("fresh")]}} if dag else {"register_revision": "fresh"}
    followup = dict(change="remove the gate", prediction="effect disappears", test="matched loss")
    with Campaign.create("s", root=tmp_path, condition=condition, workflow="autonomous", parallel_jobs=1,
                         task=str(tiny_task), device="cpu", **options) as camp:
        assert camp.config["harness"] == "mini"
        script = []
        for slot in range(4):
            script.extend([COMMIT, WRITE, CHECK])
            if dag and slot == 0:
                script.append(("submit_experiment", dict(SUBMIT, space_patch=[{"op": "suspend", "node_id": "missing"}])))
            script.append(("submit_experiment", dict(SUBMIT, **(fresh if slot == 3 else freeze))))
            script.append(("record_reflection", dict(REFLECT, followup=followup, **revise) if slot == 0 else REFLECT))
        camp.run(1, ScriptedLLM(script))
        jobs = camp.jobs(1)
        assert all(j["status"] == "completed" and len(j["candidates"]) == 1 for j in jobs)
        assert jobs[0]["reflection"]["followup_enqueued"]
        parent, donor, _, rebuilt = [j["final_candidate_id"] for j in jobs]
        plans = camp.plan_wave(2)
        assert [p.mode for p in plans] == ["continuation", "challenge", "challenge", "reconstruction"]
        assert plans[0].research_parent_id == parent and plans[0].origin_id == jobs[0]["plan"]["origin_id"]
        assert plans[0].followup == followup and plans[1].research_parent_id == donor
        assert plans[2].research_parent_id not in (parent, donor)
        assert plans[3].research_parent_id is None and camp.archive.get_candidate(rebuilt)["code_base_id"] is None
        transfer = dict(donor=donor, adopted="feedback", integration="apply before gate")
        commit = ("record_hypothesis", dict(PROPOSAL, transfers=[transfer]))
        actions = [("submit_proposal", {}), commit, ("read_candidate", {"candidate_id": donor}), commit,
                   ("edit_model", {"find": "branch", "replace": "merged"}), CHECK,
                   ("edit_model", {"target": "ablation", "find": "merged", "replace": "control"}),
                   ("run_checks", {"target": "ablation"}), ("submit_experiment", dict(SUBMIT, include_ablation=True)),
                   ("record_reflection", REFLECT)]
        worker = Worker(camp, ScriptedLLM(actions), plans[0])
        messages, tools = worker.initial_request()
        assert ("query_box" in {t["function"]["name"] for t in tools}) == dag
        assert "remove the gate" in messages[1]["content"]
        if dag:
            assert worker.base_space["version"] == 2
        else:
            assert worker.base_register == "after"
        job = worker.run()
        camp.save_job(job)
        assert job.status == "completed" and job.ablation_candidate_id and job.proposal["transfers"] == [transfer]
        # The first job has finished, but the wave has not closed.
        with pytest.raises(ValueError, match="Finish wave 2"):
            camp.plan_wave(3)
        preview = camp.build_snapshot(3)[1]
        assert "s/j002_0" not in preview["history"]
        assert all(e["wave"] < 2 for e in preview["entries"])
        assert camp.archive.get_candidate(job.final_candidate_id)["donor_ids"] == [donor]
        outputs = [m["content"] for m in json.loads(camp.archive.get_bytes(job.transcript)) if m["role"] == "tool"]
        assert "unknown tool" in outputs[0] and "non-parent donor" in outputs[1]
        assert ("fixed_depth" if dag else "before") in outputs[2]
        peer = Worker(camp, ScriptedLLM([("read_candidate", {"candidate_id": job.final_candidate_id}),
                                        COMMIT, WRITE, CHECK, ("submit_experiment", SUBMIT), ("record_reflection", REFLECT)]),
                      plans[1])
        other = peer.run()
        assert other.status == "completed" and not other.retrievals
        assert "not in this wave's snapshot" in camp.archive.get_bytes(other.transcript).decode()
        with pytest.raises(ValueError, match="outside"):
            Worker(camp, None, replace(plans[2], research_parent_id=job.final_candidate_id))
        with pytest.raises(ValueError, match="without a parent"):
            Worker(camp, None, replace(plans[3], research_parent_id=camp.seed_id))
        out = review_wave(camp, 1)
        assert json.loads((out / "evidence.json").read_text())[0]["after_results"]
