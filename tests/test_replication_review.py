import csv
from types import SimpleNamespace

import pytest

from experiments import replication
from experiments import replication_analysis as analysis
from experiments import replication_review as review


def test_published_replication_from_locked_sheets():
    """Reproduce the reported endpoint without a local campaign archive or inference."""
    out = replication.PROTOCOL.parent
    with (out / "cases.tsv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    assert sorted((r["block"], r["arm"]) for r in rows) == sorted(
        (f"{r['branch']}/{r['rep']}", r["arm"]) for r in replication.schedule()
    )
    sheets = {}
    for kind in review.LABELS:
        for reader in ("manual", "model"):
            sheet = review.ratings(out / f"{reader}-{kind}.tsv", kind, len(rows))
            assert sorted(sheet) == sorted(r[kind] for r in rows)
            sheets[reader, kind] = sheet
    summary = replication.load(out / "summary.json")
    for r in rows:
        assert r["block"].split("/")[0] == r["root"]
        assert r["status"] == "completed"
        labels = {k: v[r[k[1]]]["label"] for k, v in sheets.items()}
        assert r["operation"] == labels["manual", "programs"]
        assert r["model_operation"] == labels["model", "programs"]
        assert r["model_uptake"] == labels["model", "questions"]
        changed = r["operation"] == "transformation"
        clear = labels["manual", "questions"] == "clear"
        alt = r["model_operation"] == "transformation" and r["model_uptake"] == "clear"
        expected = {
            "transformed": changed,
            "uptake": clear,
            "success": changed and clear,
            "model_success": alt,
            "both": changed and clear and alt,
        }
        for key, value in expected.items():
            assert int(r[key]) == value
            r[key] = int(value)
    assert analysis.overview(rows) == summary["contrasts"]
    for key, count in summary["generation"].items():
        assert sum(int(r[key]) for r in rows) == count
    assert (
        analysis.agreement([r["success"] for r in rows], [r["model_success"] for r in rows])
        == summary["success"]
    )


def test_live_status_includes_new_arms(monkeypatch):
    rows = [
        (
            {"arm": arm},
            {
                "status": "planned",
                "started": arm == "N",
                "usage": {"calls": int(arm == "N")},
                "draft_checks": [],
            },
        )
        for arm in "SDN"
    ]
    monkeypatch.setattr(replication.old, "records", lambda _: rows)
    report = replication.status(None)
    assert report["total"] == {"calls": 1, "checks": 0, "planned": 2, "running": 1}
    assert report["arms"]["N"] == {"running": 1}


def test_fingerprint_exception_is_narrow(monkeypatch):
    versions = replication.load(replication.PROTOCOL.with_name("runner.json"))
    launched = {"runner": versions["launched"], "protocol": "a"}
    fixed = dict(launched, runner=versions["status_fix"])
    monkeypatch.setattr(replication, "fingerprint", lambda: fixed)
    assert replication.compatible(launched)
    assert replication.compatible(fixed)
    assert not replication.compatible(dict(launched, protocol="b"))
    assert not replication.compatible(dict(launched, runner="unrelated"))
    monkeypatch.setattr(replication, "fingerprint", lambda: dict(fixed, runner="other"))
    assert not replication.compatible(launched)


def test_blind_views_and_freeze(tmp_path):
    proposal = dict.fromkeys(
        ["commitment", "change", "mechanism", "prediction", "control", "test", "rival"], "hypothesis"
    )
    packet = {
        "status": "completed",
        "question": "uncertainty",
        "arm": "secret",
        "report": "secret",
        "diagnosis": "secret",
        "proposal": dict(proposal, direction="secret", scope="secret"),
        "recipe": {},
        "child_recipe": {},
        "parent": "x = 2\n",
        "child": "x = 3\n",
    }
    data = review.views(packet)
    assert "secret" not in str(data)
    assert data["questions"] == {"question": "uncertainty", "proposal": proposal}
    assert "-x = 2" in data["programs"] and "+x = 3" in data["programs"]
    assert "hypothesis" not in data["programs"]
    assert review.views({"status": "agent_failure"}) == {"questions": None, "programs": None}
    path = tmp_path / "locked.json"
    review.freeze(path, data)
    review.freeze(path, data)
    with pytest.raises(ValueError):
        review.freeze(path, {})


def test_tool_free_classifier():
    def create(**kw):
        assert not kw["store"] and "tools" not in kw and kw["input"] == "only the diff"
        assert kw["text"]["format"]["strict"]
        assert "clear" not in kw["text"]["format"]["schema"]["properties"]["label"]["enum"]
        return SimpleNamespace(
            id="r1",
            model=review.MODEL,
            status="completed",
            output_text='{"label":"repair","evidence":"kept\\ntrigger"}',
            usage=SimpleNamespace(model_dump=lambda **kw: {}),
        )

    stub = SimpleNamespace(responses=SimpleNamespace(create=create))
    assert review.classify(stub, "programs", "only the diff")["rating"] == {
        "label": "repair",
        "evidence": "kept trigger",
    }


def test_lock_needs_all_ratings_in_order(tmp_path):
    out = tmp_path / "review"
    out.mkdir()
    review.save(out / "link.json", {"p": {"programs": "001", "questions": "001"}})
    row = {"case": "001", "label": "restoration", "evidence": "untying"}
    p = tmp_path / "manual-programs.tsv"
    q = tmp_path / "manual-questions.tsv"
    review.write_rows(p, [row])
    review.write_rows(q, [row])
    with pytest.raises(ValueError):
        review.lock(tmp_path, tmp_path)
    review.write_rows(q, [dict(row, label="clear")])
    review.lock(tmp_path, tmp_path)
    review.write_rows(p, [dict(row, label="repair")])
    with pytest.raises(ValueError):
        review.lock(tmp_path, tmp_path)
    review.write_rows(p, [row, row])
    with pytest.raises(ValueError):
        review.ratings(p, "programs", 2)


def test_probe_tolerance_and_seats():
    a = {
        "case": "03",
        "operation": "repair",
        "fact": 1,
        "uptake": 1,
        "test": 1,
        "opening": 0,
        "identity": "a",
        "mechanism": "gate",
        "params": 201,
        "flops": 10000,
    }
    b = dict(a, case="02", params=200, flops=10100)
    c = dict(a, case="01", params=190, flops=15000, identity="c", mechanism="stride")
    assert analysis.work_tied(a["flops"], b["flops"])
    assert not analysis.work_tied(10101, 10000)
    assert analysis.dominates(b, a)
    assert not analysis.dominates(a, b)
    assert analysis.selection([a, b, c]) == (["01", "02"], ["02", "01"])
    assert analysis.selection([a]) == (["03"], ["03"])
    assert analysis.selection([]) == ([], [])
    assert analysis.choose([a, b, dict(c, flops=10101)], lambda _: 0) == b


def test_clustered_differences():
    rows = [
        dict(r, root=r["branch"], hit=int(r["arm"] == "S" and r["branch"][:-1] != "sharing"))
        for r in replication.schedule()
    ]
    summary = analysis.contrast(rows, "hit", "D")
    assert summary["wins"] == 6 and summary["ties"] == 3 and summary["pp"] == 66.7
    assert summary["excluding_family_pp"] == {"depth": 50.0, "sharing": 100.0, "memory": 50.0}
    assert summary["follow_up"]
    broken = rows + [next(r for r in rows if r["arm"] == "D")]
    with pytest.raises(ValueError):
        analysis.contrast(broken, "hit", "D")
    assert analysis.agreement([0, 0], [0, 0])["kappa"] is None
    assert analysis.agreement([0, 1], [0, 1])["kappa"] == 1


def test_cues_exclude_root_and_preserve_triplets():
    rows = [
        dict(r, root=r["branch"], block=(r["branch"], r["rep"]), status="completed")
        for r in replication.schedule()
    ]
    cues = {"S": "assumption", "D": "operation", "N": "uncertain"}
    test = analysis.cue_test(rows, [cues[r["arm"]] for r in rows], 100)
    assert test["accuracy"] == 1 and test["permutation_p"] < 0.05
    assert analysis.cue_test(rows, ["same"] * 54, 100)["accuracy"] == 0.3333
    with pytest.raises(ValueError):
        analysis.cue_test(rows[1:], ["same"] * 53)
