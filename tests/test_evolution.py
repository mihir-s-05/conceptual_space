"""Exercise concurrent sketch gates and group isolation with the upstream mini loop."""

import json

import pytest

from cspace import cli
from cspace.agents import campaign, evolution
from cspace.agents.campaign import Campaign
from cspace.agents.llm import LLMError, ScriptedLLM
from test_group_workspace import CHECK, PROPOSAL, SUBMIT, WRITE, offline  # noqa: F401

SKETCH = {key: key for key in ("assumption", "change", "motivation", "prediction", "test")}
COMMIT = ("record_hypothesis", dict(PROPOSAL, root_action="realize", sketch_review="same"))
SUBMISSION = ("submit_experiment", dict(SUBMIT, register_revision="revised"))


@pytest.mark.parametrize("open_revision", [False, True])
def test_parallel_discussion(tmp_path, tiny_task, monkeypatch, open_revision):
    monkeypatch.setattr(campaign, "CAMPAIGNS_DIR", tmp_path)
    flags = ["--open-revision"] if open_revision else []
    cli.main(["evolve", "init", "pilot", "--task", str(tiny_task), "--communication", *flags])

    def script(messages, tools):
        brief = messages[1]["content"]
        number = int(brief.split("Worker ")[1][0])
        root = brief.split("GROUP ORIGIN ")[1].splitlines()[0]
        assert "MODE: CHALLENGE" not in brief
        recipient = number % 4 + 1
        actions = [("list_group_sketches", {}), COMMIT,
                   ("publish_sketch", dict(SKETCH, change=f"secret {root} {number}")),
                   ("list_group_sketches", {}),
                   ("send_message", dict(worker_id=recipient, message=f"hello {root}")),
                   ("read_messages", {}), ("finish_round", {}), ("read_messages", {}),
                   ("post_discussion", dict(message="reply")), ("finish_round", {}),
                   ("read_discussion", {}), ("post_discussion", dict(message="too late")),
                   COMMIT, ("list_group_sketches", {}), WRITE, CHECK, SUBMISSION]
        return actions[(len(messages) - 2) // 2]

    monkeypatch.setattr(cli, "_llm", lambda *args, **kwargs: ScriptedLLM(script))
    args = ["evolve", "run", "pilot", "--through", "2"]
    cli.main(args)
    cli.main(args)
    from cspace.evolution_report import write_study
    folder = write_study("pilot", root=tmp_path, out_root=tmp_path / "study")
    report = json.loads((folder / "evidence.json").read_text())
    assert all(g["open_revision"] is open_revision for g in report["groups"].values())
    assert report["totals"]["jobs"] == report["totals"]["recipients"] == 24
    assert report["totals"]["messages"] == 48
    assert (folder / "index.md").is_file()
    for root, group in evolution.group_names("pilot").items():
        with Campaign(group) as camp:
            assert len(camp.jobs()) == 8
            assert camp.config["root_rule"]["key"] == evolution.ROOTS[root][0]
            first = camp.jobs(1)
            second = camp.jobs(2)
            ids = [j["final_candidate_id"] for j in first]
            assert [j["plan"]["research_parent_id"] for j in second] == [*ids[:3], ids[0]]
            assert [j["plan"]["role"] for j in first] == list(evolution.ROLES)
            assert len(camp.get_snapshot(second[0]["plan"]["evidence_snapshot_id"])["history"]) == 12
            for j in camp.jobs():
                assert j["status"] == "completed" and len(j["messages"]) == 2
                assert j["sketch"]["change"].startswith("secret ") and j["proposal"]["change"] == "change"
                conv = json.loads(camp.archive.get_bytes(j["transcript"]))
                active = open_revision and j["plan"]["role"] == "transformation" and j["plan"]["wave"] == 2
                system, brief = (m["content"] for m in conv[:2])
                assert ("All inherited construction rules are revisable" in system) is active
                assert ("You may replace, remove" in brief) is active
                if j["plan"]["role"] == "transformation":
                    assert ("challenge a further defining rule" in brief) is not active
                outputs = [m["content"].split("\nTurns left:")[0] for m in conv if m["role"] == "tool"]
                assert outputs[0].startswith("ERROR") and outputs[1].startswith("ERROR")
                assert all(f"secret {evolution.ROOTS[root][0]} {i}" in outputs[3] for i in range(1, 5))
                assert not json.loads(outputs[5])["messages"]
                assert len(json.loads(outputs[6])["messages"]) == 4
                assert len(json.loads(outputs[7])["messages"]) == 1
                assert len(json.loads(outputs[10])["messages"]) == 8
                assert outputs[11].startswith("ERROR") and outputs[13].startswith("ERROR")


def test_optional_discussion_and_dropout(tmp_path, tiny_task):
    def script(messages, tools):
        slot = int(messages[1]["content"].split("Worker ")[1][0])
        if slot == 1:
            raise LLMError("unavailable")
        actions = [("publish_sketch", SKETCH)]
        if slot == 3:
            actions += [("post_discussion", {"message": "idea"})] * 5
        if slot != 2:
            actions.extend([("finish_round", {}), ("finish_round", {})])
        return [*actions, COMMIT, WRITE, CHECK, SUBMISSION][(len(messages) - 2) // 2]

    cfg = dict(condition="group", task=str(tiny_task), root=tmp_path, evaluation_mode="engineering",
               evolution_root="depth")
    with Campaign.create("study", communication=True, **cfg) as camp:
        camp.run(1, ScriptedLLM(script))
        assert [j["status"] for j in camp.jobs()] == ["agent_failure", "completed", "completed", "completed"]
        assert len(camp.jobs()[2]["messages"]) == 4
        assert "four messages already" in camp.archive.get_bytes(camp.jobs()[2]["transcript"]).decode()
    with Campaign.create("solo", communication=False, parallel_jobs=1, **cfg) as camp:
        camp.run(1, ScriptedLLM([("publish_sketch", SKETCH), COMMIT, WRITE, CHECK, SUBMISSION] * 4))
        for j in camp.jobs():
            assert j["status"] == "completed" and j["sketch"] and not j["messages"]
            assert "read_discussion" not in camp.archive.get_bytes(j["tool_schema"]).decode()
    with pytest.raises(ValueError, match="four concurrent"):
        Campaign.create("serial", communication=True, parallel_jobs=1, **cfg)
    with pytest.raises(ValueError, match="open_revision"):
        Campaign.create("invalid", open_revision="false", **cfg)
    with pytest.raises(ValueError, match="evolution root"):
        Campaign.create("ungrouped", open_revision=True, **dict(cfg, evolution_root=None))


def test_no_board_control_and_resume(tmp_path, tiny_task):
    options = dict(root=tmp_path, task=str(tiny_task))
    with pytest.raises(ValueError, match="history peers"):
        evolution.initialize("external", history_peers=["other"], **options)
    with pytest.raises(ValueError, match="independent"):
        evolution.initialize("legacy", independent=True, **options)
    groups = evolution.initialize("control", condition="group", evaluation_mode="engineering", **options)
    with pytest.raises(FileExistsError):
        evolution.initialize("control", **options)

    def action(messages, tools):
        assert "list_group_sketches" not in {t["function"]["name"] for t in tools}
        steps = [("list_history", {"group": "c.fixed_depth"}), ("publish_sketch", SKETCH),
                 ("list_group_sketches", {}), COMMIT, WRITE, CHECK, SUBMISSION]
        return steps[(len(messages) - 2) // 2]

    with Campaign(groups["memory"], root=tmp_path) as leading:
        leading.run(1, ScriptedLLM(action))
        first = leading.jobs()
    evolution.run_through("control", 2, ScriptedLLM(action), root=tmp_path)
    for name in groups.values():
        with Campaign(name, root=tmp_path) as group:
            assert len(group.jobs()) == 8
            if name == groups["memory"]:
                assert group.jobs(1) == first
            for job in group.jobs():
                assert job["status"] == "completed" and not job["messages"]
                assert "unknown tool" in group.archive.get_bytes(job["transcript"]).decode()
                refs = job["retrievals"][0]["refs"]
                assert len(refs) == (4 if job["plan"]["wave"] == 2 else 0)
                assert all(ref.startswith(groups["depth"] + "/") for ref in refs)
