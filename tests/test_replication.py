import json
from dataclasses import asdict

import pytest
from test_group_workspace import CHECK, PROPOSAL, WRITE, offline  # noqa: F401

from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.llm import ScriptedLLM
from experiments import replication as study
from experiments.inheritance_review import audit


def test_triplets():
    rows = [
        dict(r, tools="same", parent=r["branch"], reveal=r["branch"], prompt=r["arm"])
        for r in study.schedule()
    ]
    assert len({r["name"] for r in rows}) == 54
    study.validate(rows)
    for field in ["branch", "rep", "reveal", "prompt", "tools", "parent"]:
        with pytest.raises(ValueError):
            study.validate([dict(rows[0], **{field: "changed"}), *rows[1:]])


def test_triplet_delivery(tmp_path, tiny_task):
    with Campaign.create(
        "mock", root=tmp_path, task=str(tiny_task), condition="ordinary", evaluation_mode="engineering"
    ) as base:
        cfg = dict(base.config, executor={"kind": "wsl-bwrap-cpu", "slots": 3})
    p = {
        "root": "memory1",
        "cfg": cfg,
        "question": "SECRET QUESTION",
        "recipe": {},
        "code": "x = 0\n",
        "ref": {"code": "SECRET REF", "recipe": {}, "cost": {"flops": 10, "params": 20}},
    }
    analysis = {"items": [f"obs {i}" for i in range(7)], "diagnosis": "risk", "witness": "x"}
    sketch = {k: k for k in ["problem", *study.old.discussion.SKETCH]}
    commit = dict(PROPOSAL, rival="rival", direction="new")
    record = {k: k for k in study.old.lineage.RECORD["required"]}
    script = [
        ("record_hypothesis", commit),
        ("record_analysis", analysis),
        ("publish_sketch", sketch),
        ("record_hypothesis", commit),
        WRITE,
        CHECK,
        ("submit_experiment", {"research_record": record}),
    ]
    normalized = []
    for arm in study.ARMS:
        row = study.initialize(
            tmp_path, {"name": f"memory1-{arm}1", "branch": "memory1", "arm": arm, "rep": 1}, p
        )
        with Campaign(row["name"], root=tmp_path / "jobs") as c:
            worker = study.ReplicationWorker(
                c, ScriptedLLM(script, model=cfg["model_snapshot"]), JobPlan(**c.jobs()[0]["plan"])
            )
            messages, tools = worker.initial_request()
            assert "SECRET" not in json.dumps([messages, tools])
            prompt = messages[0]["content"]
            assert (study.PERMISSION in prompt) == (arm in "SD")
            assert ("Formulate the conceptual space" in prompt) == (arm == "S")
            assert ("factual observations" in prompt) == (arm == "D")
            assert ("experimental uncertainties" in prompt) == (arm == "N")
            normalized.append(
                (prompt.replace(study.instruction(arm), ""), row["parent"], row["tools"], row["reveal"])
            )
            job = worker.run()
            assert job.status == "completed", job.error
            assert audit(c, row, asdict(job))["record_analysis"] == 2
            transcript = c.archive.get_bytes(job.transcript).decode()
            assert transcript.count("SECRET QUESTION") == transcript.count("SECRET REF") == 1
            assert "dense causal access" in transcript
            assert "conditional FFN work" not in transcript
    assert len(set(normalized)) == 1
