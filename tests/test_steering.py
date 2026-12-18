from collections import Counter
from dataclasses import asdict

import pytest
from test_group_workspace import offline  # noqa: F401
from test_handoff import script, seed

from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.llm import ScriptedLLM
from experiments import blocked, inheritance, steering
from experiments import steering_analysis as analysis
from experiments import steering_review as review
from experiments.inheritance_review import audit


def test_matched_blocks():
    rows = [
        dict(r, tools="same", parent=r["branch"], prompt=r["root"], reveal=r["arm"])
        for r in steering.schedule()
    ]
    steering.validate(rows)
    assert len({r["name"] for r in rows}) == 108
    assert set(Counter((r["root"], r["arm"]) for r in rows).values()) == {3}
    for field in ("prompt", "tools", "branch", "rep", "arm", "reveal"):
        with pytest.raises(ValueError):
            steering.validate([dict(rows[0], **{field: "broken"}), *rows[1:]])
    with pytest.raises(ValueError):
        steering.validate(rows[:-1])


def test_lesson_follows_lock(tmp_path, tiny_task):
    p = seed(tmp_path, tiny_task)
    examples = inheritance.load(steering.DOC / "lessons.json")["examples"]
    initial, reveals = set(), set()
    for row in steering.schedule():
        if row["rep"] != 1 or row["root"] != p["root"]:
            continue
        frozen = blocked.initialize(tmp_path, row, p, steering)
        initial.add((frozen["prompt"], frozen["tools"]))
        reveals.add(frozen["reveal"])
        report = {k: k for k in inheritance.lineage.RECORD["required"]}
        actions = script(dict(report, notebook=["final"] * 6))
        actions[2][1]["notebook"] = ["initial"] * 6
        actions[3][1].update(predict_flops="tied", predict_params="higher")
        with Campaign(row["name"], root=tmp_path / "jobs") as c:
            llm = ScriptedLLM(actions, model=c.config["model_snapshot"])
            w = steering.worker(c, llm, JobPlan(**c.jobs()[0]["plan"]))
            messages = str(w.initial_request())
            assert "SECRET" not in messages and "parcel depot" not in messages
            assert "SECRET QUESTION" in w.note and "SECRET REF" not in w.note
            for ex in examples:
                assert ex["start"] in w.note
                assert [a for a in steering.ARMS if ex[a] in w.note] == [row["arm"]]
            j = w.run()
            assert j.status == "completed", j.error
            assert audit(c, frozen, asdict(j))["record_analysis"] == 2
    assert len(initial) == 1 and len(reveals) == 6


def test_independent_views():
    old = "x = 1"
    sketch = {
        "change": "As in the parcel depot. Make two bindings.",
        "assumption": "A single binding is shared.",
        "notebook": ["private"] * 5 + ["Use the stage manager's cue."],
    }
    packet = {
        "parent": old,
        "child": "x = 2",
        "recipe": {},
        "child_recipe": {},
        "status": "completed",
        "arm": "private",
    }
    data = review.views(old, sketch, packet)
    assert data["sketch"]["change"] == "Make two bindings."
    assert "private" not in str(data)
    assert "stage manager" in str(data["source"])
    assert "stage manager" not in str(data["sketch"])
    assert "binding" not in str(data["program"])
    assert "x = 2" in str(data["program"]) and "x = 2" not in str(data["sketch"])
    failed = review.views(old, sketch, {"status": "agent_failure"})
    assert failed["program"] is None and failed["sketch"] == data["sketch"]
    assert not any(review.views(old, None, {"status": "agent_failure"}).values())


def test_review_cache_and_locks(tmp_path, monkeypatch):
    requests = []

    def offline_request(client, config, data):
        requests.append(data)
        return {
            "rating": {
                "label": "other",
                "restoration": "no",
                "mechanism": "test",
                "evidence": "witness",
            }
        }

    monkeypatch.setattr(review, "request", offline_request)
    (tmp_path / "assessment").mkdir()
    packets = {"001": {"a": 1}, "002": {"a": 1}, "003": None}
    for _ in range(2):
        grades = review.grade(tmp_path, "sketch", packets, None)
        assert grades[0]["label"] == grades[1]["label"] == "other"
        assert grades[2]["label"] == "missing"
    assert requests == [{"a": 1}]
    assert review.automatic("source", {"attribution": "6. None."})["label"] == "none"
    assert (
        review.automatic("source", {"attribution": "None except for a queue."}) is None
    )
    inputs = {"sketch": packets}
    with pytest.raises(ValueError, match="Missing lock"):
        review.locks(tmp_path, inputs)
    (tmp_path / "rubric.md").write_bytes((steering.DOC / "rubric.md").read_bytes())
    monkeypatch.setattr(steering, "DOC", tmp_path)
    import openai

    monkeypatch.setattr(openai, "OpenAI", lambda **kw: None)
    locked = review.locks(tmp_path, inputs, True)
    assert review.locks(tmp_path, inputs) == locked
    sheet = tmp_path / "terra-sketch.tsv"
    sheet.write_text(sheet.read_text().replace("witness", "changed"))
    with pytest.raises(ValueError, match="Review changed"):
        review.locks(tmp_path, inputs)


def synthetic():
    for i, spec in enumerate(steering.schedule(), 1):
        op = spec["arm"] if spec["arm"] in steering.OPERATIONS else "other"
        yield {
            "root": spec["root"],
            "draw": spec["rep"],
            "arm": spec["arm"],
            "status": "completed",
            "hash": str(i),
            "calls": 1,
            "ablation": 0,
            "checks": 1,
            "sketch": op,
            "program": op,
            "sketch_restoration": "no",
            "program_restoration": "no",
            "source": "mapped" if spec["arm"] == "analogy" else "none",
            **{k + "_id": f"{i:03}" for k in review.VIEWS},
        }


def test_specific_steering_and_failed_programs():
    rows = list(synthetic())
    result = analysis.summary(rows)
    assert result["stages"]["sketch"]["overall"]["interval"] == [1, 1]
    assert result["primary_randomization"]["one_sided_p"] < 0.001
    assert result["structural_screen"] == "advance"
    assert result["retention"] == {"on_target": 72, "retained": 72}
    assert result["analogy"]["vs_others"]["mean"] == 1
    assert result["analogy"]["check_two_sources_in_code"]
    for row in rows:
        row["program_restoration"] = "yes"
    assert analysis.summary(rows)["structural_screen"] == "unresolved"
    for row in rows:
        row.update(program="missing", status="agent_failure", hash="")
    failed = analysis.summary(rows)
    assert failed["retention"] == {"on_target": 72, "retained": 0}
    assert failed["stages"]["program"]["overall"]["mean"] == 0
    assert failed["structural_screen"] == "unresolved"
    with pytest.raises(ValueError, match="Incomplete"):
        analysis.summary(rows[:-1])


def test_favorite_operation_is_not_steering():
    rows = list(synthetic())
    for row in rows:
        row.update(sketch="removal", program="removal", source="example")
    result = analysis.summary(rows)
    assert result["primary_randomization"] == {"matches": 18, "one_sided_p": 1}
    assert result["structural_screen"] == "pause"
    assert result["stages"]["sketch"]["overall"]["mean"] == 0
    assert not result["analogy"]["check_two_sources_in_code"]
