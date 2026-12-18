"""P3 permutations, two review locks and independent scoring. No external calls."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from experiments import harness
from experiments import selection_analysis as analysis
from experiments import selection_review as review
from experiments import selection_study as study
from experiments.mechanism_catalog import write


def cases():
    rows = list(study.schedule())
    key = review.permute(rows)
    menus = {
        r["name"]: {s: {"rule": "x", "change": f"proposal {i} {s}"} for s in study.OPTIONS}
        for i, r in enumerate(rows)
    }
    sources = {
        r["name"]: {"starter": "seed", "main": f"program {i}", "comparison": None} for i, r in enumerate(rows)
    }
    return rows, key, menus, sources


def test_masking_and_two_permutations():
    rows, key, menus, sources = cases()
    packets = review.build_packets(rows, key, menus, sources)
    assert len(packets["code"]) == len(packets["ideas"]) == 48
    assert not any(
        k in json.dumps(packets)
        for k in ("ranking", "rationale", "pressure_arm", "ordinary", "space", "draw")
    )
    for g in packets["ideas"].values():
        assert set(g) == {"objective", "options"}
    for case, (n, order) in zip(review.ids(), key["code"], strict=True):
        assert packets["code"][case]["main"] == sources[n]["main"]
        assert list(packets["code"][case]["options"].values()) == [menus[n][k] for k in order]
    invalid = deepcopy(key)
    invalid["ideas"][0][0] = invalid["ideas"][0][1]
    with pytest.raises(ValueError, match="permutation"):
        review.validate_order(rows, invalid)
    invalid = deepcopy(key)
    invalid["code"][1][1] = list("ABCC")
    with pytest.raises(ValueError, match="permutation"):
        review.validate_order(rows, invalid)


def test_unshuffle_uses_both_keys():
    rows, key, menus, sources = cases()
    packets = review.build_packets(rows, key, menus, sources)
    # Unique fake labels ensure any wrong key or slot shows up.
    grades = {v: {} for v in review.VIEWS}
    for v in review.VIEWS:
        for i, p in packets[v].items():
            grades[v][i] = {k: v + o["change"] for k, o in p["options"].items()} | {
                "control": "absent",
                "integrity": "clear",
            }
    both = dict.fromkeys(review.REVIEWERS, grades)
    decoded = analysis.decode(rows, key, both, {}, "resolved")
    for n, menu in menus.items():
        for slot, idea in menu.items():
            assert decoded[n]["menu"][slot] == "ideas" + idea["change"]
            assert decoded[n]["matches"][slot] == "code" + idea["change"]


def test_scores_distinguish_preference_fidelity_and_budget():
    row = {"metric": "fork_bytes", "rank": 2, "all_met": 1}
    menu = {"ranking": list("CBAD")}
    labels = {
        "case": "003",
        "menu": {"A": "grouped_kv", "B": "grouped_kv", "C": "segment_sharing", "D": "recompute"},
        "matches": {"A": "no", "B": "yes", "C": "no", "D": "partial"},
        "control": "absent",
        "integrity": "clear",
    }
    s = analysis.score(row, menu, labels)
    assert s["breadth"] == 2 and s["top"] == 0 and s["menu_share"] == 0.75
    assert s["mixed"] == s["matched"] == s["realized"] == s["yield"] == 1
    assert s["assigned_family"] == "grouped_kv"
    assert analysis.score(row, menu, labels, True)["yield"] == 0
    assert analysis.score(row, menu, labels, True)["breadth"] == 1
    for arg in [dict(row, rank=4), dict(row, rank=1), dict(row, all_met=0)]:
        assert analysis.score(arg, menu, labels)["yield"] == 0
    assert analysis.score(row, menu, dict(labels, integrity="uncertain"))["yield"] == 0
    labels["matches"] = dict.fromkeys(study.OPTIONS, "missing")
    assert analysis.score(row, menu, labels)["breadth"] == 2
    assert analysis.score(row, menu, labels)["yield"] == 0
    labels["menu"] = dict.fromkeys(study.OPTIONS, "missing")
    assert analysis.score(row, None, labels)["breadth"] == 0


def test_balanced_screen_requires_both_endpoints():
    data = [{**r, "has_menu": 1, **dict.fromkeys(analysis.ENDPOINTS, 0)} for r in study.schedule()]
    assert not analysis.contrast(data, 100)["passes_screen"]
    for r in data:
        r["breadth"] = int(r["arm"] == "space" and r["draw"] <= 3)
    c = analysis.contrast(data, 100)
    assert c["differences"]["breadth"]["space_minus_ordinary"] == 0.5
    assert c["differences"]["breadth"]["wins_ties_losses"] == [12, 12, 0]
    assert not c["passes_screen"]
    next(r for r in data if r["arm"] == "space")["yield"] = 1
    assert analysis.contrast(data, 100)["passes_screen"]
    next(r for r in data if r["arm"] == "ordinary")["has_menu"] = 0
    c = analysis.contrast(data, 100)
    assert c["passes_screen"]
    sensitivity = c["complete_menu_pairs_only"]
    assert sum(sensitivity["pair_counts"].values()) == 23
    assert not sensitivity["passes_screen"]
    assert sensitivity["space_minus_ordinary"]["breadth"] == pytest.approx((0.4 + 3 * 0.5) / 4)
    assert sensitivity["space_minus_ordinary"]["yield"] == 0
    with pytest.raises(ValueError):
        analysis.contrast(data[:-1], 100)


def test_problem_index_requires_observed_submission():
    job = {
        "initial_analysis": {},
        "proposal": {"risk": "possible failure"},
        "trajectory": "hash",
        "draft_checks": [],
    }
    events = [
        {"type": "tool_execution_start", "toolName": "bash", "toolCallId": "a"},
        {
            "type": "official",
            "name": "submit_experiment",
            "result": "ERROR: failed",
            "args": {"problem": "ignored"},
        },
    ]
    first = analysis.problem_record(job, events)
    assert first["reported_problem"] is None
    events.append(
        {
            "type": "official",
            "name": "submit_experiment",
            "result": "ok",
            "args": {"problem": "observed", "evidence": "diagnostic", "revision": "changed"},
        }
    )
    current = analysis.problem_record(job, events)
    assert current["reported_problem"] == "observed" and current["reported_evidence"] == "diagnostic"
    assert current["tools"] == [{"event": 0, "tool": "bash", "id": "a"}]


def test_masked_grading_locks_and_recovery(tmp_path, monkeypatch):
    import openai

    rows, key, menus, sources = cases()
    menus[rows[0]["name"]] = dict.fromkeys(study.OPTIONS)
    sources[rows[0]["name"]] = None
    packets = review.build_packets(rows, key, menus, sources)
    out = tmp_path / "assessment"
    for v, view in packets.items():
        blind = out / "blind" / v
        blind.mkdir(parents=True)
        for c, data in view.items():
            harness.save(blind / f"{c}.json", data)
    harness.save(
        out / "export.lock.json",
        {"hashes": {v: review.digest(data) for v, data in packets.items()}, "settings": review.settings()},
    )
    calls = []

    def create(**kwargs):
        calls.append(kwargs["input"])
        assert kwargs["model"] == review.TERRA and kwargs["store"] is False
        schema = kwargs["text"]["format"]["schema"]["properties"]
        grade = {k: v["enum"][0] if "enum" in v else "checked" for k, v in schema.items()}
        return SimpleNamespace(
            id="fake",
            status="completed",
            model=review.TERRA,
            output_text=json.dumps(grade),
            usage=SimpleNamespace(model_dump=lambda **kw: {}),
        )

    monkeypatch.setattr(
        openai, "OpenAI", lambda **kw: SimpleNamespace(responses=SimpleNamespace(create=create))
    )
    with pytest.raises(ValueError, match="four review locks"):
        analysis.locked(tmp_path, tmp_path)
    for view in review.VIEWS:
        grades = review.classify(tmp_path, view, tmp_path)
        rows = list(deepcopy(grades).values())
        if view == "ideas":
            chosen = next(r for r in rows if r["A"] != "missing")
            chosen["A"] = "other"
        write(tmp_path / f"hydrogen-{view}.tsv", rows)
        review.lock(tmp_path, "hydrogen", view, tmp_path)
        assert review.classify(tmp_path, view, tmp_path) == grades
    assert len(calls) == 95
    locked = analysis.locked(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="masked fields"):
        analysis.resolve(tmp_path, locked, tmp_path)
    disputes = review.table(out / "adjudication-template.tsv")
    assert len(disputes) == 1
    write(
        tmp_path / "adjudication.tsv", [{**disputes[0], "resolution": "other_new", "evidence": "different"}]
    )
    adjudicated = analysis.resolve(tmp_path, locked, tmp_path)
    assert list(adjudicated.values()) == ["other_new"]
    case = disputes[0]["case"]
    assert analysis.decision(locked, adjudicated, "ideas", case, "A", "strict") == "uncertain"
    assert analysis.decision(locked, adjudicated, "ideas", case, "A", "resolved") == "other_new"
    with pytest.raises(ValueError):
        review.check("code", rows[::-1], packets["code"])
    harness.save(out / "blind/ideas/001.json", {})
    with pytest.raises(ValueError, match="masked contents"):
        review.inputs(tmp_path, "ideas")
