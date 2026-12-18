import json
from collections import Counter
from dataclasses import asdict

import pytest
from test_group_workspace import offline  # noqa: F401
from test_handoff import script, seed

from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.llm import ScriptedLLM
from cspace.agents.replay import digest
from experiments import blocked, inheritance
from experiments import coverage_study as study
from experiments import mechanism_catalog as catalog
from experiments.inheritance_review import audit


def test_published_inventory():
    rows = catalog.table(study.DOC / "catalog.tsv")
    annotations = catalog.table(study.DOC / "assignments.tsv")
    assert len(rows) == len({(r["path"], r["job"]) for r in rows}) == 584
    assert len(annotations) == sum(bool(r["family"]) for r in rows) == 573
    assert sum(bool(r["control_program"]) for r in rows) == 418
    assert len({r["main_program"] for r in rows if r["family"]}) == 468
    assert catalog.summarize(rows) == catalog.read(study.DOC / "history.json")
    assert {r["family"] for r in annotations} == {
        r["family"] for r in catalog.table(study.DOC / "families.tsv")
    }
    for r, label in zip((r for r in rows if r["family"]), annotations, strict=True):
        assert (r["path"], r["job"], r["main_program"], r["family"]) == (
            label["path"],
            label["job"],
            label["program"],
            label["family"],
        )


def test_coverage_disclosures():
    roots = catalog.read(study.DOC / "roots.json")
    entries = catalog.read(study.DOC / "disclosures.json")
    labels = {
        r["family"]: r["description"] for r in catalog.table(study.DOC / "families.tsv")
    }
    catalog_rows = catalog.table(study.DOC / "catalog.tsv")
    assert set(entries) == set(roots) == set(study.ROOTS)
    for root, d in entries.items():
        index = roots[root]
        assert index["parent"] == d["parent"]
        historical = [
            r
            for r in catalog_rows
            if r["family"]
            and (
                r["parent"] == d["parent"]
                or (root == "dense1" and r["dense_parent"] == "1")
            )
        ]
        assert len(historical) == index["submissions"]
        assert sorted({r["family"] for r in historical}) == index["families"]
        assert (
            len(d["shown"].splitlines())
            == len(d["hidden"].splitlines())
            == len(index["families"])
        )
        for label in index["families"]:
            assert labels[label] in d["shown"] and labels[label] not in d["hidden"]
    lessons = catalog.read(study.DOC / "lessons.json")
    for text in lessons.values():
        assert text.count("Example ") == 2 and text.count("6. ") == 3
        assert "booking tool" in text and "document editor" in text


def test_schedule():
    rows = [
        {
            **r,
            "parent": r["root"],
            "prompt": r["root"],
            "tools": "matched",
            "reveal": r["arm"],
        }
        for r in study.schedule()
    ]
    study.validate(rows)
    assert len({r["name"] for r in rows}) == 96
    assert set(Counter((r["root"], r["arm"]) for r in rows).values()) == {4}
    with pytest.raises(ValueError):
        study.validate(rows[:-1])
    with pytest.raises(ValueError):
        study.validate([{**rows[0], "reveal": "extra"}, *rows[1:]])


def test_blind_lock_then_lessons(tmp_path, tiny_task, monkeypatch):
    p = seed(tmp_path, tiny_task)
    data = {
        "memory1": {
            "parent": digest([p["code"], p["recipe"]]),
            "shown": "EXPOSED",
            "hidden": "PLACEBO",
        }
    }
    lessons = catalog.read(study.DOC / "lessons.json")
    (tmp_path / "lessons.json").write_text(json.dumps(lessons))
    (tmp_path / "disclosures.json").write_text(json.dumps(data))
    monkeypatch.setattr(study, "DOC", tmp_path)
    prompts = set()
    for row in study.schedule():
        if row["root"] != p["root"] or row["rep"] != 1:
            continue
        frozen = blocked.initialize(tmp_path, row, p, study)
        prompts.add((frozen["prompt"], frozen["tools"]))
        report = {k: k for k in inheritance.lineage.RECORD["required"]}
        actions = script(dict(report, notebook=["final"] * 6))
        actions[2][1]["notebook"] = ["initial"] * 6
        actions[3][1].update(predict_flops="tied", predict_params="higher")
        with Campaign(row["name"], root=tmp_path / "jobs") as c:
            llm = ScriptedLLM(actions, model=c.config["model_snapshot"])
            w = study.worker(c, llm, JobPlan(**c.jobs()[0]["plan"]))
            assert "EXPOSED" not in str(w.initial_request())
            j = w.run()
            assert j.status == "completed", j.error
            assert audit(c, frozen, asdict(j))["record_analysis"] == 2
            policy, disclosure = row["arm"].split("-")
            assert lessons[policy] in w.note
            assert ("EXPOSED" in w.note) == (disclosure == "shown")
            assert ("PLACEBO" in w.note) == (disclosure == "hidden")
            assert "SECRET QUESTION" in w.note and "SECRET REF" not in w.note
    assert len(prompts) == 1
