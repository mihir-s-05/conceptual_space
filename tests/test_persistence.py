import json
from dataclasses import asdict

import pytest
from test_group_workspace import offline  # noqa: F401
from test_handoff import script, seed

from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.llm import ScriptedLLM
from experiments import blocked, handoff, handoff_review, inheritance, persistence
from experiments import persistence_review as review
from experiments.inheritance import load


def test_schedule_and_intervention():
    for step in persistence.STEPS:
        design = persistence.Round(step, {"choice": "Q"})
        rows = [
            dict(r, tools="same", parent=r["root"], prompt=r["root"], reveal=r["arm"])
            for r in design.schedule()
        ]
        assert len(rows) == len({r["name"] for r in rows}) == 12
        design.validate(rows)
        with pytest.raises(ValueError):
            design.validate([dict(rows[0], reveal=rows[1]["reveal"]), *rows[1:]])
        if step == 1:
            with pytest.raises(ValueError):
                design.validate([dict(rows[0], parent="wrong"), *rows[1:]])


@pytest.mark.parametrize(
    "primary,check,choice",
    [
        (("Q", "QR"), ("Q", "QR", "QV", "QRV"), "QV"),
        (("Q", "QR"), ("Q", "QR"), "Q"),
        (("Q", "QV"), ("Q", "QV"), "QR"),
        ((), (), "Q"),
    ],
)
def test_decision(primary, check, choice):
    rows = []
    for row in handoff.schedule():
        restores = check if row["branch"].startswith("sharing") else primary
        rows.append(
            dict(
                row,
                root=row["branch"],
                status="completed",
                matched_reference=0,
                program="hash",
                calls=4,
                checks=2,
                ablation=1,
                label="restoration" if row["arm"] in restores else "repair",
            )
        )
    assert persistence.choose(handoff_review.summarize(rows)) == choice
    for row in rows:
        if row["branch"] == "memory3" and row["arm"] == "QRV":
            row["label"] = "uncertain"
    assert persistence.choose(handoff_review.summarize(rows)) == "Q"


def test_notebook_inheritance(tmp_path, tiny_task, monkeypatch):
    p = seed(tmp_path, tiny_task)
    monkeypatch.setattr(persistence.pilot, "cost", lambda exp: {"flops": 95, "params": 26})
    seeds = {k: dict(p, root=k) for k in persistence.ROOTS}
    first = persistence.initial(seeds, "QV")
    design = persistence.Round(1, {"choice": "QV"})
    second = persistence.Round(2, {"choice": "QV"})
    initial = set()
    for row in design.schedule():
        if row["root"] != "memory1":
            continue
        parent = first[row["branch"]]
        frozen = blocked.initialize(tmp_path, row, parent, design)
        initial.add((frozen["prompt"], frozen["tools"]))
        notebook = [row["arm"] + str(i) for i in range(6)]
        report = {k: k for k in inheritance.lineage.RECORD["required"]}
        actions = script(dict(report, notebook=notebook))
        actions[2][1]["notebook"] = ["current"] * 6
        actions[3][1].update(predict_flops="lower", predict_params="higher")
        actions[4] = ("write_model", {"model_py": "x = 1\n"})
        with Campaign(row["name"], root=tmp_path / "jobs") as c:
            llm = ScriptedLLM(actions, model=c.config["model_snapshot"])
            w = design.worker(c, llm, JobPlan(**c.jobs()[0]["plan"]))
            job = w.run()
            assert job.status == "completed", job.error
            assert "SECRET REF" not in w.note
            assert "+10.00%" in w.note
            assert "notebook" not in inheritance.lineage.RECORD["properties"]
            child = persistence.advance(parent, frozen, c, asdict(job))
            assert child["code"] == "x = 1\n"
            assert child["notebook"] == notebook
            assert child["history"][0]["hypothesis"]["predict_flops"] == "lower"
            new = next(x for x in second.schedule() if x["branch"] == row["branch"])
            note = second.note(child, new)
            assert json.dumps(notebook) in note
            assert "SECRET REF" not in note and "+10.00%" not in note
            assert '"flops": 95' in note
            assert child["question"] == "new_question"
            assert parent["history"] == []
    assert len(initial) == 1


def test_offline_trajectory_and_scoring(tmp_path, tiny_task, monkeypatch):
    """Walk real archives, tool requests, masked packets and caches without a provider or training."""
    p = seed(tmp_path, tiny_task)
    monkeypatch.setattr(persistence, "ROOTS", ("memory1",))
    monkeypatch.setattr(persistence.pilot, "cost", lambda exp: p["cost"])
    parents = persistence.initial({"memory1": p}, "Q")
    for step in persistence.STEPS:
        path = tmp_path / f"round-{step}"
        design = persistence.Round(step, {"choice": "Q"})
        blocked.prepare(path, design, parents)
        rows = blocked.verify(path, design)
        for row in rows:
            report = {k: k for k in inheritance.lineage.RECORD["required"]}
            actions = script(dict(report, notebook=["unique inherited entry"] * 6))
            actions[2][1]["notebook"] = ["unique current entry"] * 6
            actions[3][1].update(predict_flops="tied", predict_params="tied")
            actions[4] = ("write_model", {"model_py": f"x = {step}\n"})
            with Campaign(row["name"], root=path / "jobs") as c:
                llm = ScriptedLLM(actions, model=c.config["model_snapshot"])
                worker = design.worker(c, llm, JobPlan(**c.jobs()[0]["plan"]))
                job = worker.run()
                assert job.status == "completed", job.error
                c.save_job(job)
        parents = persistence.next_parents(path, rows, parents)
        assert all(len(p["history"]) == step for p in parents.values())
        persistence.export(path)

    def classify(client, kind, packet):
        assert "unique inherited entry" not in json.dumps(packet)
        assert "unique current entry" not in json.dumps(packet)
        assert "SECRET REF" not in json.dumps(packet)
        assert "research_record" not in json.dumps(packet)
        result = {"programs": "transformation", "questions": "clear", "comparison": "parent"}
        return {"rating": {"label": result[kind], "evidence": "example"}}

    monkeypatch.setattr(review, "classify", classify)
    review.report(tmp_path, object())
    review.report(tmp_path, None)
    summary = load(tmp_path / "summary.json")
    assert summary["later_steps"]["space"]["tested"] == 2
    assert summary["later_steps"]["notes"]["hit_flops"] == 2
    assert summary["ties"] == 1
    assert summary["unknown_bounds"] == [0, 0]
    assert not summary["follow_up"]


def test_direction():
    assert review.direction(101, 100) == review.direction(100, 101) == "tied"
    assert review.direction(102, 100) == "lower"
    assert review.direction(100, 102) == "higher"
