import json
from dataclasses import asdict

import pytest
from test_group_workspace import CHECK, PROPOSAL, WRITE, offline  # noqa: F401

from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.llm import ScriptedLLM
from experiments import blocked, handoff, handoff_review, inheritance
from experiments.inheritance_review import audit


def seed(tmp_path, tiny_task):
    with Campaign.create(
        "mock", root=tmp_path, task=str(tiny_task), condition="ordinary", evaluation_mode="engineering"
    ) as base:
        cfg = dict(base.config, executor={"kind": "wsl-bwrap-cpu", "slots": 3})
    return {
        "root": "memory1",
        "cfg": cfg,
        "question": "SECRET QUESTION",
        "recipe": {},
        "code": "x = 0\n",
        "cost": {"flops": 100, "params": 25},
        "ref": {"code": "SECRET REF", "recipe": {}, "cost": {"flops": 110, "params": 20}},
    }


def script(record=None):
    return [
        ("record_hypothesis", dict(PROPOSAL, rival="rival", direction="new")),
        ("record_analysis", {"items": [f"obs {i}" for i in range(7)], "diagnosis": "risk", "witness": "x"}),
        ("publish_sketch", {k: k for k in ["problem", *inheritance.discussion.SKETCH]}),
        ("record_hypothesis", dict(PROPOSAL, rival="rival", direction="new")),
        WRITE,
        CHECK,
        (
            "submit_experiment",
            {"research_record": record or {k: k for k in inheritance.lineage.RECORD["required"]}},
        ),
    ]


def test_design():
    rows = [
        dict(r, tools="same", parent=r["branch"], reveal=r["arm"], prompt=r["branch"])
        for r in handoff.schedule()
    ]
    assert len({r["name"] for r in rows}) == 68
    handoff.validate(rows)
    i = next(i for i, row in enumerate(rows) if row["branch"] == "depth1")
    for field in ("parent", "branch", "tools", "arm", "rep", "prompt", "wave", "reveal"):
        with pytest.raises(ValueError):
            handoff.validate([*rows[:i], dict(rows[i], **{field: "unexpected"}), *rows[i + 1 :]])


def test_handoff_delivery(tmp_path, tiny_task):
    p = seed(tmp_path, tiny_task)
    prompts = set()
    for r in handoff.schedule():
        if r["branch"] != p["root"] or r["rep"] != 1:
            continue
        row = blocked.initialize(tmp_path, r, p, handoff)
        with Campaign(row["name"], root=tmp_path / "jobs") as c:
            llm = ScriptedLLM(script(), model=c.config["model_snapshot"])
            w = handoff.worker(c, llm, JobPlan(**c.jobs()[0]["plan"]))
            messages, tools = w.initial_request()
            assert "SECRET" not in json.dumps([messages, tools])
            assert "factual observations" in messages[0]["content"]
            assert "checked comparison model" not in messages[0]["content"]
            prompts.add((row["prompt"], row["tools"]))
            job = w.run()
            assert job.status == "completed", job.error
            assert audit(c, row, asdict(job))["record_analysis"] == 2
            transcript = c.archive.get_bytes(job.transcript).decode()
            assert transcript.count("SECRET QUESTION") == 1
            assert transcript.count("SECRET REF") == int("R" in r["arm"])
            assert transcript.count("+10.00% and parameters by -5") == int("V" in r["arm"])
            with pytest.raises(ValueError, match="Incorrect material"):
                audit(c, dict(row, reveal="wrong"), asdict(job))
    assert len(prompts) == 1


def test_masked_classifier_cache(tmp_path):
    calls = []

    def classify(diff):
        calls.append(diff)
        return {"rating": {"label": "tuning", "evidence": "Constant changed."}}

    p = {
        "parent": "a=1",
        "child": "a=2",
        "recipe": {},
        "child_recipe": {},
        "arm": "secret",
        "status": "completed",
    }
    packets = {"1": p, "2": p, "3": {"status": "failure"}}
    grades = handoff_review.classify_diffs(tmp_path, packets, classify)
    assert grades["1"] == grades["2"]
    assert grades["3"]["label"] == "missing"
    assert len(calls) == 1 and "secret" not in calls[0]
    assert handoff_review.classify_diffs(tmp_path, packets) == grades


def test_parent_contrasts_and_bounds():
    rows = []
    for row in handoff.schedule():
        label = "restoration" if "V" not in row["arm"] or row["branch"].startswith("sharing") else "repair"
        rows.append(
            dict(
                row,
                root=row["branch"],
                label=label,
                calls=1,
                checks=2,
                ablation=1,
                program="p",
                matched_reference=0,
                status="completed",
            )
        )
    result = handoff_review.summarize(rows)
    assert result["screen"] == "cost follow-up threshold reached"
    assert result["primary"]["contrasts"]["cost_without_code"]["lower_tie_higher"] == [7, 0, 0]
    assert result["primary"]["contrasts"]["interaction"]["mean"] == 0
    assert result["sharing"]["contrasts"]["cost_given_code"]["mean"] == 0
    for r in rows:
        if r["arm"] == "QV":
            r.update(label="missing", status="agent_failure")
    result = handoff_review.summarize(rows)
    assert result["screen"] == "inspect missing bounds"
    assert result["primary"]["contrasts"]["cost_without_code"]["missing_bounds"] == [-1, 0]
    with pytest.raises(ValueError, match="Expected 68"):
        handoff_review.summarize(rows[:-1])
