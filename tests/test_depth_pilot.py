import json
from dataclasses import asdict

import pytest
from test_group_workspace import CHECK, PROPOSAL, WRITE, offline  # noqa: F401

from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.llm import ScriptedLLM
from experiments import depth_pilot as pilot
from experiments import depth_results as results
from experiments import depth_selection as selection


def test_lock_before_reveal(tmp_path, tiny_task):
    with Campaign.create(
        "mock", root=tmp_path, task=str(tiny_task), condition="ordinary", evaluation_mode="engineering"
    ) as base:
        cfg = base.config
    parent = {
        "code": "x = 1\n",
        "recipe": {},
        "cfg": cfg,
        "question": "HIDDEN QUESTION",
        "ref": {"code": "HIDDEN CONTROL", "recipe": {}, "cost": {"flops": 40, "params": 20}},
    }
    sketch = ("publish_sketch", {k: k for k in ["problem", *pilot.old.discussion.SKETCH]})
    analysis = {"items": [f"reading {i}" for i in range(7)]}
    record = {k: k for k in pilot.old.lineage.RECORD["required"]}
    commit = ("record_hypothesis", dict(PROPOSAL, rival="rival", direction="new"))
    script = [
        sketch,
        ("record_analysis", analysis),
        ("record_analysis", dict(analysis, diagnosis="A risk", witness="x")),
        commit,
        sketch,
        commit,
        WRITE,
        CHECK,
        ("submit_experiment", {"research_record": record}),
    ]
    rows = []
    for slot, arm in enumerate("SN"):
        row = pilot.initialize(tmp_path, parent, "depth1-1", arm, 7, slot)
        rows.append(row)
        with Campaign(row["name"], root=tmp_path / "jobs") as c:
            worker = pilot.DepthWorker(
                c, ScriptedLLM(script, model=cfg["model_snapshot"]), JobPlan(**c.jobs()[0]["plan"])
            )
            msgs, tools = worker.initial_request()
            assert "HIDDEN" not in json.dumps([msgs, tools])
            job = worker.run()
            assert job.status == "completed", job.error
            assert selection.audit(c, row, asdict(job)) == {
                "record_analysis": 3,
                "publish_sketch": 5,
                "record_hypothesis": 6,
                "submit_experiment": 9,
            }
            transcript = c.archive.get_bytes(job.transcript).decode()
            for secret in ("HIDDEN QUESTION", "HIDDEN CONTROL"):
                assert transcript.count(secret) == 1
            with pytest.raises(ValueError, match="Incorrect material"):
                selection.audit(c, dict(row, reveal="bad"), asdict(job))
    for k in ("tools", "reveal", "parent"):
        assert rows[0][k] == rows[1][k]
    assert rows[0]["prompt"] != rows[1]["prompt"]


def test_protected_opening_can_be_resource_dominated():
    start = {
        "case": "01",
        "fact": 1,
        "uptake": 1,
        "test": 2,
        "flops": 10,
        "params": 10,
        "mechanism": "plain",
        "identity": "x",
        "opening": 0,
        "operation": "restoration",
    }
    same = dict(start, case="02", opening=2)
    detour = dict(
        start,
        case="03",
        flops=20,
        params=20,
        mechanism="other",
        identity="y",
        uptake=0,
        test=1,
        opening=2,
        operation="transformation",
    )
    rows = [detour, same, start]
    assert detour not in selection.frontier(rows)
    assert selection.select(rows) == [start, detour]
    assert selection.select([start]) == [start]
    assert selection.select([]) == []


def test_repeated_first_round_pairs_share_a_parent():
    rows = [
        dict.fromkeys(results.METRICS, value) | {"round": 1, "arm": arm, "root": "depth1", "branch": branch}
        for branch in (1, 2)
        for arm, value in [("S", int(branch == 1)), ("N", int(branch == 2))]
    ]
    assert results.summarize(rows)["metrics"]["fact"] == {
        "S": 1,
        "N": 1,
        "ahead": 0,
        "tied": 1,
        "behind": 0,
    }
    with pytest.raises(ValueError, match="Incomplete matched block"):
        results.summarize(rows[:-1])
