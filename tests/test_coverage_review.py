import json

import pytest

from cspace.agents.replay import digest
from experiments import coverage_analysis as analysis
from experiments import coverage_review as review
from experiments import coverage_study as study
from experiments import mechanism_catalog as catalog


def test_published_coverage_results():
    rows = catalog.table(study.DOC / "cases.tsv")
    roots = catalog.read(study.DOC / "roots.json")
    history = analysis.known(catalog.table(study.DOC / "catalog.tsv"))
    sheets = [catalog.table(study.DOC / f"{name}.tsv") for name in review.RATERS]
    assert [r["case"] for r in rows] == [f"{i:03d}" for i in range(1, 97)]
    for row, *ratings in zip(rows, *sheets, strict=True):
        repeated = row["program"] in history
        assert int(row["repeat"]) == repeated
        scores = []
        for name, rating in zip(review.RATERS, ratings, strict=True):
            assert rating["case"] == row["case"]
            for field in ("family", "operation", "isolation"):
                assert row[f"{name}_{field}"] == rating[field]
            score = analysis.credit(rating, roots[row["root"]]["families"], repeated)
            assert int(row[name]) == score["primary"]
            scores.append(score)
        for metric in scores[0]:
            aggregate = any if metric == "possible" else all
            assert int(row[metric]) == aggregate(s[metric] for s in scores)
    assert analysis.summary(rows) == catalog.read(study.DOC / "summary.json")


def test_packet():
    sample = {
        "status": "completed",
        "root": "SECRET",
        "parent": "x=0",
        "child": "x=1",
        "recipe": {},
        "child_recipe": {},
        "ablation": "x=2",
        "report": {"notebook": ["SECRET"], "new_question": "Does it count?"},
        "proposal": {
            "control": "Compare this ablation.",
            "prediction": "Expect a gain.",
            "mechanism": "The archive says SECRET. Measure the delta.",
        },
    }
    data = review.mask(sample)
    assert "SECRET" not in json.dumps(data)
    assert data["hypothesis"]["mechanism"] == "Measure the delta."
    assert "+x=2" in data["main_to_ablation"] and "+x=1" in data["main_diff"]
    assert review.mask({"status": "agent_failure"}) is None


def test_scores():
    d = {"family": "new", "isolation": "both", "operation": "transformation"}
    assert analysis.credit(d, [], False)["primary"]
    assert not analysis.credit(d, [], True)["possible"]
    assert not analysis.credit(dict(d, isolation="neither"), [], False)["possible"]
    assert not analysis.credit(dict(d, operation="restoration"), [], False)["primary"]
    assert analysis.credit(dict(d, family="uncertain"), [], False)["possible"]
    known = analysis.credit(dict(d, family="gqa"), ["other"], False)
    assert known["new_to_parent"] and not known["primary"]
    assert not analysis.credit(dict(d, family="gqa"), ["gqa"], False)["new_to_parent"]
    assert analysis.known(
        [{"parent": "old", "main_program": "a", "control_program": "b"}]
    ) == {"old", "a", "b"}


def test_lock_guards(tmp_path, monkeypatch):
    (tmp_path / "assessment").mkdir()
    inputs = {"001": {}, "002": None}
    monkeypatch.setattr(review, "packets_for", lambda _: inputs)
    complete = dict.fromkeys(review.FIELDS, "none")
    complete.update(
        case="001", operation="transformation", isolation="both", family="new"
    )
    missing = dict.fromkeys(review.FIELDS, "missing")
    missing["case"] = "002"
    with pytest.raises(ValueError):
        review.check([missing, complete], inputs)
    with pytest.raises(ValueError):
        review.check([dict(complete, operation="broken"), missing], inputs)
    for model in review.RATERS:
        catalog.write(tmp_path / (model + ".tsv"), [complete, missing])
        review.lock(tmp_path, model, tmp_path)
        if model == "terra":
            with pytest.raises(ValueError, match="Both independent"):
                analysis.locked_sheets(tmp_path, tmp_path)
    locked = analysis.locked_sheets(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="Group both-new"):
        analysis.clusters(tmp_path, tmp_path, locked)
    (tmp_path / "clusters.tsv").write_text("case\tcluster\n001\tmy_family\n")
    assert analysis.clusters(tmp_path, tmp_path, locked) == {"001": "new_my_family"}
    catalog.write(tmp_path / "terra.tsv", [dict(complete, family="gqa"), missing])
    with pytest.raises(ValueError, match="changed"):
        review.lock(tmp_path, "terra", tmp_path)


def test_pairing_and_bounds():
    rows = []
    for r in study.schedule():
        active = int(r["arm"] == "space-shown")
        row = dict.fromkeys(analysis.METRICS, 0)
        row.update(
            root=r["root"],
            arm=r["arm"],
            draw=r["rep"],
            status="completed",
            program=digest(r),
            calls=1,
            checks=2,
            ablation=1,
            primary=active,
            possible=int(r["arm"].endswith("shown")),
            family="new_test",
        )
        for k in review.RATERS:
            row[k] = active
            for f in ("family", "isolation", "operation"):
                row[k + "_" + f] = "same"
        rows.append(row)
    stats = analysis.summary(rows)
    p = stats["paired"]["primary"]["contrasts"]
    assert p["space"]["mean"] == p["shown"]["mean"] == 0.5
    assert p["interaction"]["mean"] == 1
    assert p["space"]["label_bounds"] == [0, 0.5]
    assert (
        p["space"]["wins"] == 6 and stats["reader_screen"] and not stats["pause_screen"]
    )
    assert stats["disclosure_screen_before_concentration"]
    assert stats["concentration"]["fraction"] == 1
    with pytest.raises(ValueError):
        analysis.summary(rows[:-1])
