import json
from dataclasses import asdict

import pytest
from test_group_workspace import CHECK, COMMIT, WRITE, offline  # noqa: F401

from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.llm import ScriptedLLM
from experiments import inheritance as study
from experiments import inheritance_review as review


def test_isolation(tmp_path, tiny_task):
    with Campaign.create(
        "base", root=tmp_path, task=str(tiny_task), condition="ordinary", evaluation_mode="engineering"
    ) as base:
        cfg = base.config
    parent = {
        "branch": "depth1",
        "code": "x = 1\n",
        "recipe": {},
        "slot": 0,
        "supplements": {"A": "REGISTER_TRACER", "B": "DETAIL_TRACER", "C": "QUESTION_TRACER", "D": ""},
    }
    analysis = ("record_analysis", {"items": [f"reading {n}" for n in range(7)]})
    sketch = ("publish_sketch", {k: k for k in ["problem", *study.discussion.SKETCH]})
    record = {k: k for k in study.lineage.RECORD["required"]}
    finish = ("submit_experiment", {"research_record": record})
    scenario = [
        COMMIT,
        ("read_candidate", {}),
        analysis,
        analysis,
        COMMIT,
        sketch,
        COMMIT,
        WRITE,
        CHECK,
        finish,
    ]
    for arm in study.ARMS:
        row = study.initialize(tmp_path, parent, cfg, arm, 1)
        with Campaign(row["name"], root=tmp_path / "jobs") as camp:
            (job,) = camp.jobs()
            worker = study.IsolatedWorker(
                camp, ScriptedLLM(scenario, model=cfg["model_snapshot"]), JobPlan(**job["plan"])
            )
            messages, tools = worker.initial_request()
            assert ("yourself" in messages[0]["content"]) == (arm == "D")
            assert "_TRACER" not in json.dumps([messages, tools])
            assert set(worker.schemas) == study.TOOLS
            result = worker.run()
            assert result.status == "completed", result.error
            assert review.audit(camp, row, asdict(result))["publish_sketch"] == 6
            with pytest.raises(ValueError, match="Incorrect material"):
                review.audit(camp, {**row, "reveal": "wrong"}, asdict(result))
            with pytest.raises(ValueError, match="historical"):
                review.audit(camp, row, {**asdict(result), "retrievals": ["archive"]})
            transcript = json.loads(camp.archive.get_bytes(result.transcript))
            outputs = [msg["content"] for msg in transcript if msg["role"] == "tool"]
            assert all(outputs[i].startswith("ERROR") for i in [0, 1, 3, 4])
            assert outputs[2].startswith(worker.reveal())
            for key, marker in parent["supplements"].items():
                if marker:
                    assert json.dumps(transcript).count(marker) == int(key == arm)
            assert result.space_report == record and result.sketch["problem"] == "problem"
            assert not result.retrievals and result.initial_analysis["turn"] == 3
            (camp.dir / "supplement.txt").write_text("tampered")
            with pytest.raises(ValueError):
                study.check_job(camp, parent, arm)


def test_all_matched_blocks():
    branches = [f"p{i}" for i in range(12)]
    queue = list(study.schedule(branches))
    assert len(set(queue)) == len(queue) == 144
    for i in range(0, 144, 4):
        batch = queue[i : i + 4]
        assert {a for _, a, _ in batch} == set("ABCD")
        assert len({(b, r) for b, _, r in batch}) == 1


def test_register_excludes_controls():
    lines = [f"- c.rule_{i}: rule" for i in range(7)]
    assert study.register_only("\n".join(lines + ["- Matched control: SECRET"])) == "\n".join(lines)
