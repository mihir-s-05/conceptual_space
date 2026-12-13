import json

import pytest
from test_evolution import COMMIT, SKETCH, SUBMISSION
from test_group_workspace import CHECK, WRITE, offline  # noqa: F401

from cspace.agents import campaign, evolution
from cspace.agents.campaign import Campaign
from cspace.agents.llm import ScriptedLLM
from cspace.questions import export


def test_question_search_and_followup(tmp_path, tiny_task, monkeypatch):
    monkeypatch.setattr(campaign, "CAMPAIGNS_DIR", tmp_path)
    groups = evolution.initialize("linked", task=str(tiny_task), question_index=True)
    ref = "linked-depth/j001_0"

    def script(messages, tools):
        step = (len(messages) - 2) // 2
        if "Start from the seed code." in messages[1]["content"]:
            actions = [
                ("search_questions", {}),
                ("publish_sketch", SKETCH),
                ("record_hypothesis", dict(COMMIT[1], open_question="Does the gate collapse?")),
                WRITE,
                CHECK,
                SUBMISSION,
            ]
            if step == 1:
                assert json.loads(messages[-1]["content"].splitlines()[0])["results"] == []
        else:
            follow = ("record_hypothesis", dict(COMMIT[1], revisit_question=ref))
            actions = [
                ("publish_sketch", SKETCH),
                ("list_history", {}),
                follow,
                ("search_questions", {"group": "c.fixed_depth", "query": "COLLAPSE gate"}),
                follow,
                WRITE,
                CHECK,
                SUBMISSION,
            ]
            if step == 2:
                assert "Does the gate collapse?" not in messages[-1]["content"]
            if step == 3:
                assert "must cite" in messages[-1]["content"]
            if step == 4:
                result = json.loads(messages[-1]["content"].splitlines()[0])
                assert result["results"][0]["ref"] == ref
                assert all(row["wave"] == 1 for row in result["results"])
        return actions[step]

    evolution.run_through("linked", 2, ScriptedLLM(script))
    for name in groups.values():
        with Campaign(name) as c:
            for j in c.jobs(2):
                assert j["status"] == "completed"
                assert j["proposal"]["revisit_question"] == ref
                assert j["retrievals"][-1]["refs"] == [f"linked-depth/j001_{i}" for i in range(4)]
                assert not c.archive.get_candidate(j["final_candidate_id"])["donor_ids"]
    with pytest.raises(ValueError, match="question_index"):
        Campaign.create("bad", task=str(tiny_task), question_index=True)
    path = export("linked", "linked", dest=tmp_path / "report")
    rows = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert len(rows) == 24
    assert all(r["card"]["question"] == "Does the gate collapse?" for r in rows[:12])
    for row in rows[12:]:
        assert row["card"]["revisits"] == ref
        assert row["reads"][-1]["before_commit"] and not row["reads"][-1]["before_sketch"]
        assert row["timing"]["record_hypothesis"] == 5
        assert (path.parent / row["transcript"]).is_file()
