import csv
import json

import pytest
from test_evolution import (  # noqa: F401
    CHECK,
    COMMIT,
    SKETCH,
    SUBMISSION,
    WRITE,
    offline,
)

from cspace.agents import evolution, lineage
from cspace.agents.campaign import Campaign
from cspace.agents.llm import ScriptedLLM
from experiments import lineage_review as review

ANALYSIS = ("record_analysis", {"items": [f"observation {i}" for i in range(7)]})
RECORD = {k: k for k in lineage.RECORD["required"]}
SUBMIT = (
    "submit_experiment",
    dict(SUBMISSION[1], register_revision="child register", research_record=RECORD),
)


def test_evolving_analysis(tmp_path, tiny_task):
    groups = evolution.initialize("source", root=tmp_path, task=str(tiny_task))

    def prior(messages, tools):
        action = ("write_model", {"model_py": '# HIDDEN\n"""OLD NOTES"""\nx = 1'})
        return [("publish_sketch", SKETCH), COMMIT, action, CHECK, SUBMISSION][(len(messages) - 2) // 2]

    evolution.run_through("source", 2, ScriptedLLM(prior), root=tmp_path)
    dest = tmp_path / "study"
    study = lineage.prepare(dest, "source", root=tmp_path)
    assert len(study["initial"]) == 24

    def research(messages, tools):
        actions = {x["function"]["name"] for x in tools}
        start = (len(messages) - 2) // 2
        assert not any(s in messages[1]["content"] for s in ("OLD NOTES", "HIDDEN", "register", "source-"))
        assert "read_messages" not in actions
        if start == 0:
            return ("list_history", {})
        if start == 1:
            assert messages[-1]["content"].startswith("ERROR")
            return ANALYSIS
        context = messages[5]["content"]
        assert "locked" in context and ("revised" in context or "child register" in context)
        if start == 2:
            return COMMIT
        if start == 3:
            assert "publish_sketch" in messages[-1]["content"]
        sketch = dict(SKETCH, comparison="checked differences")
        if "priority (revisitation)" in context:
            if start == 3:
                return ("publish_sketch", sketch)
            if start == 4:
                assert "same-group" in messages[-1]["content"]
                return ("list_history", {})
            page = json.loads(messages[11]["content"].split("\nTurns left:")[0])
            ref = next(e["ref"] for e in page["jobs"] if e["group"] == page["group"])
            if start == 5:
                return ("read_transcript", {"ref": ref})
            sketch["revisit_ref"] = ref
            start -= 3
        if "list_history" not in actions:
            assert "read_candidate" not in actions and "read_formulation" not in actions
        return [("publish_sketch", sketch), COMMIT, WRITE, CHECK, SUBMIT][start - 3]

    lineage.run(dest, lambda *a, **kw: ScriptedLLM(research), through=3)
    lineage.run(dest, lambda *a, **kw: ScriptedLLM(lambda *_: pytest.fail("repeat")), through=3)
    for name in groups.values():
        with Campaign(name, root=tmp_path) as source:
            assert len(source.jobs()) == 8
        for arm in lineage.ARMS:
            with Campaign(name, root=dest / arm) as camp:
                assert len(camp.jobs()) == (12 if arm == "evolve" else 8)
                for job in camp.jobs()[4:]:
                    plan = job["plan"]
                    snap = camp.get_snapshot(plan["evidence_snapshot_id"])
                    assert len(snap["history"]) == 12 * (plan["wave"] - 1)
                    assert all(e["wave"] < plan["wave"] for e in snap["history"].values())
                    assert job["status"] == "completed"
                    assert job["initial_analysis"]["items"] == ANALYSIS[1]["items"]
                    assert job["space_report"] == RECORD
                    assert (
                        plan["research_parent_id"]
                        == camp.jobs(plan["wave"] - 1)[plan["slot"]]["final_candidate_id"]
                    )
                    if plan["wave"] == 3:
                        assert plan["role"] != camp.jobs(2)[plan["slot"]]["plan"]["role"]
                        assert any(e.get("research_record") == RECORD for e in snap["entries"])
                    if arm == "restart":
                        assert plan["role"] == "independent" and not job["retrievals"]
    with pytest.raises(ValueError, match="Only generations"):
        lineage.run(dest, None, through=7)
    with pytest.raises(ValueError, match="finish"):
        review.blind(dest)
    lineage.run(dest, lambda *a, **kw: ScriptedLLM(research))
    assert review.blind(dest) == {"completed": 84}
    key = review.load(dest / "key.json")
    ratings = dest / "blind.tsv"
    ratings.write_text(
        "case\tstate\tfamily\tevidence\n"
        + "".join(f"{case}\t\tidentity\tNo new structures\n" for case in key)
    )
    assert review.report(dest, ratings).is_file()
    with (dest / "readings.tsv").open(encoding="utf-8", newline="") as f:
        readings = list(csv.DictReader(f, delimiter="\t"))
    assert len(readings) == 72
    assert {r["case"] for r in readings} == {
        i for i, r in key.items() if r["arm"] != "origin"
    }
    for r in readings:
        assert r["reading_7"] == "observation 6"
        assert r["comparison"] == "checked differences"
        assert r["reviewer_evidence"] == "No new structures"
        assert r["child_register"] == "child register"
    rows = review.load(dest / "trajectories.json")
    for case, row in rows.items():
        assert len(row["chain"]) == row["wave"] - 1
        assert row["parent_distance"] == 0
        assert "role" not in review.load(dest / "blind" / f"{case}.json")
        if row["arm"] == "restart":
            assert all(key[i]["wave"] == 1 for i in row["prior_states"])
        if row["wave"] == 6:
            assert {row["role"], *[key[i]["role"] for i in row["chain"][1:]]} == set(lineage.ROLES)


def test_resource_recovery_and_return_to_prior_state():
    key = {}
    ratings = {}
    for wave, (label, params, flops) in enumerate([("tied", 10, 20), ("", 12, 18), ("tied", 9, 17)], 1):
        key[str(wave)] = {
            "arm": "origin" if wave == 1 else "evolve",
            "group": "g",
            "branch": "sharing1",
            "wave": wave,
            "candidate": wave,
            "parent": wave - 1,
            "source_hash": wave,
            "parent_hash": wave - 1,
            "resources": {"parameters": params, "step_flops": flops, "batch": 1, "length": 8},
        }
        ratings[str(wave)] = ({"sharing": label} if label else {}, "reuse", "example")
    rows = review.analyze(key, ratings)
    assert rows["2"]["restored"] == ["sharing"]
    assert rows["3"]["reappeared"] == ["sharing"]
    assert rows["3"]["resource_recoveries"] == {"parameters": ["2"], "step_flops": []}
    assert rows["2"]["frontier_at_wave"] and rows["3"]["frontier_at_wave"]
    assert rows["3"]["archive_distance"] == 0
