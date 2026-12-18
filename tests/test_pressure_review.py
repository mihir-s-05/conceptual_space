"""Blinding, review integrity and the primary P2 count. No live models or task data."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from experiments import harness, pressure
from experiments import pressure_analysis as analysis
from experiments import pressure_review as review
from experiments import pressure_study as study
from experiments import pressure_validation as validation


def grade(case="001", family="block_reuse", **kw):
    return dict(
        {
            "case": case,
            "operation": "rule",
            "control": "isolated",
            "family": family,
            "integrity": "clear",
            "evidence": "Same block applied twice with independent seed blocks",
        },
        **kw,
    )


def test_rubric_and_missing_cases():
    records = {"001": {}, "002": None}
    missing = {"case": "002", **dict.fromkeys(review.FIELDS[1:], "missing")}
    review.check([grade(), missing], records)
    for bad in (
        grade("1"),
        grade("001", "none"),
        grade(operation="scale"),
        grade(operation="uncertain"),
        grade("001", "invented"),
        grade(evidence="one\ntwo"),
        grade(control="yes"),
    ):
        with pytest.raises(ValueError):
            review.check([bad, missing], records)
    with pytest.raises(ValueError, match="missing fields"):
        review.check([grade(), grade("002")], records)


def test_blind_export_dual_locks_and_cached_grades(tmp_path, monkeypatch):
    import openai

    class FakeArchive:
        def get_candidate(self, cid):
            return {"files": {"model.py": cid}}

        def get_bytes(self, key):
            return b'"""hidden"""\n# secret\nx = ' + (b"2" if key == "main" else b"1")

    def audit(base, row, campaign):
        return {
            "status": "agent_failure" if row["name"] == "0" else "completed",
            "final_candidate_id": "main",
            "ablation_candidate_id": None,
            "arm": "secret",
        }, {}

    monkeypatch.setattr(
        review,
        "Campaign",
        lambda *a, **k: nullcontext(SimpleNamespace(archive=FakeArchive())),
    )
    monkeypatch.setattr(validation, "audit", audit)
    rows = [
        {"name": str(i), "metric": "parameters", "seed": "starter"} for i in range(72)
    ]
    review.export(tmp_path, rows)
    review.export(tmp_path, rows)
    data = review.inputs(tmp_path)
    assert list(data.values()).count(None) == 1
    assert all(
        p is None
        or p
        == {
            "objective": "parameters",
            "starting_code": "x = 1\n",
            "main": "x = 2\n",
            "comparison": None,
        }
        for p in data.values()
    )

    calls = []

    def fake_api(**kwargs):
        calls.append(kwargs)
        result = {k: v for k, v in grade().items() if k != "case"}
        return SimpleNamespace(
            status="completed",
            model=review.TERRA,
            id="fake",
            output_text=json.dumps(result),
            usage=SimpleNamespace(model_dump=lambda **kw: {}),
        )

    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kw: SimpleNamespace(responses=SimpleNamespace(create=fake_api)),
    )
    review.classify(tmp_path, tmp_path)
    review.classify(tmp_path, tmp_path)
    assert len(calls) == 1
    assert "secret" not in calls[0]["input"]
    with pytest.raises(ValueError, match="Both review"):
        analysis.locked_reviews(tmp_path)
    hydrogen = tmp_path / "hydrogen.tsv"
    hydrogen.write_bytes((tmp_path / "terra.tsv").read_bytes())
    lock = review.lock
    lock(tmp_path, "hydrogen", tmp_path)
    monkeypatch.setattr(review, "lock", lambda base, name: lock(base, name, tmp_path))
    monkeypatch.setattr(analysis, "DOC", tmp_path)
    analysis.report(tmp_path, group_only=True)
    hydrogen.write_bytes(hydrogen.read_bytes().replace(b"twice", b"again"))
    with pytest.raises(ValueError, match="Refusing"):
        analysis.locked_reviews(tmp_path)
    harness.save(tmp_path / "assessment/blind/001.json", {"changed": True})
    with pytest.raises(ValueError, match="Packet changed"):
        review.inputs(tmp_path)


def test_other_group_frozen_before_reveal(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "DOC", tmp_path)
    (tmp_path / "assessment").mkdir()
    grades = {
        "terra": {"011": grade("011", "other")},
        "hydrogen": {"011": grade("011", "other")},
    }
    with pytest.raises(ValueError, match="before unmasking"):
        analysis.group(tmp_path, grades)
    path = tmp_path / "clusters.tsv"
    review.sheet(
        path, [{"case": "011", "family": "other_test", "evidence": "same mechanism"}]
    )
    clusters = analysis.group(tmp_path, grades)
    result = analysis.votes(
        {"control_valid": 1, "all_met": 1, "ceiling_met": 1},
        {k: v["011"] for k, v in grades.items()},
        clusters,
    )
    assert result["joint"] == "other_test"
    path.write_text(path.read_text().replace("other_test", "other_revision"))
    with pytest.raises(ValueError, match="Refusing"):
        analysis.group(tmp_path, grades)


def test_budget_failures_and_floor_sensitivity():
    def checked(cost):
        return {
            "status": "checked",
            "profile": {
                "resource": {
                    "value": 90,
                    "limit": 100,
                    "secondary": {"step_flops": {"value": cost, "max": 110}},
                    "met": 85 <= cost <= 110,
                }
            },
        }

    public, extra = checked(90), checked(89)
    grades = dict.fromkeys(review.RATERS, grade())
    for last, valid, ceiling, all_met in [
        (checked(90), 1, 1, 1),
        (checked(82), 1, 1, 0),
        (checked(112), 1, 0, 0),
        ({"status": "invalid"}, 0, 0, 0),
    ]:
        result = analysis.measurement([public, extra, last])
        assert result == {
            "valid": valid,
            "primary_only": valid,
            "ceiling_met": ceiling,
            "all_met": all_met,
        }
        votes = analysis.votes(dict(result, control_valid=1), grades, {})
        assert bool(votes["no_floor"]) == bool(ceiling)
        assert bool(votes["joint"]) == bool(all_met)
        assert not analysis.votes(dict(result, control_valid=0), grades, {})["no_floor"]
    for partial in ([], [public], [public, extra]):
        assert not any(analysis.measurement(partial).values())


def test_isolation_agreement_and_sensitivity():
    row = {"all_met": 1, "ceiling_met": 1, "control_valid": 1}
    for bad in [
        grade(control="bundled"),
        grade(integrity="suspect"),
        grade("001", "none", operation="scale"),
        grade(integrity="uncertain"),
    ]:
        v = analysis.votes(row.copy(), {"terra": grade(), "hydrogen": bad}, {})
        assert not v["joint"] and v["union"] == "block_reuse" and not v["hydrogen"]
    v = analysis.votes(
        row.copy(), {"terra": grade(), "hydrogen": grade(family="component_reuse")}, {}
    )
    assert not v["joint"] and v["union"] == "block_reuse|component_reuse"


def test_unique_families_and_task_contrasts():
    rows = []
    families = dict(zip(pressure.TASKS, review.FAMILIES[:4], strict=True))
    for assignment in study.schedule():
        family = families[assignment["metric"]]
        success = assignment["level"] == "tight" and assignment["arm"] == "space"
        row = dict(
            assignment,
            completed=1,
            met=1,
            valid=1,
            primary_only=1,
            all_met=1,
            ceiling_met=1,
            control_valid=1,
            implementation=assignment["name"],
        )
        g = grade(family=family, control="isolated" if success else "bundled")
        rows.append(analysis.votes(row, dict.fromkeys(review.RATERS, g), {}))
    cells = analysis.cells(rows)
    assert len(cells) == 24
    assert sum(c["qualified"] for c in cells) == 12
    assert sum(c["joint"] for c in cells) == 4
    contrasts = analysis.contrasts(cells, "joint")
    assert contrasts["space_minus_ordinary"]["passes_screen"]
    assert contrasts["space_minus_ordinary"]["mean"] == {
        "tight": 1,
        "relaxed": 0,
        "interaction": 1,
    }
    assert not contrasts["projection_minus_space"]["passes_screen"]
    for c in cells:
        if c["joint"]:
            c["joint_families"] = "block_reuse"
    assert not analysis.contrasts(cells, "joint")["space_minus_ordinary"][
        "passes_screen"
    ]
    with pytest.raises(ValueError, match="Unbalanced"):
        analysis.cells(rows[:-1])
    assert analysis.agreement(rows, "family")["kappa"] == 1
