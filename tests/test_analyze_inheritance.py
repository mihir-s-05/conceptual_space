from itertools import product

import pytest

from experiments import analyze_inheritance as analysis


def test_duplicate_packet_and_mislabeled_arm_are_rejected():
    jobs = []
    key = {}
    for group, i, arm, rep in product(
        ("depth", "sharing", "memory"), range(1, 5), "ABCD", range(1, 4)
    ):
        name = f"{group}{i}-{arm}{rep}"
        jobs.append({"name": name, "branch": f"{group}{i}", "arm": arm, "rep": rep})
        key[name] = dict(
            jobs[-1],
            program=f"{len(jobs):03d}",
            question=f"{145 - len(jobs):03d}",
            status="completed",
        )
    analysis.check_design(jobs, key)
    key["depth1-A1"]["question"] = "143"
    with pytest.raises(ValueError, match="question"):
        analysis.check_design(jobs, key)
    key["depth1-A1"].update(question="144", arm="B")
    with pytest.raises(ValueError, match="depth1-A1"):
        analysis.check_design(jobs, key)


def test_matched_differences_use_the_parent_as_unit():
    cells = {
        name: {"A": {"clear": a}, "B": {"clear": b}}
        for name, a, b in [("one", 2, 1), ("two", 1, 1), ("three", 0, 3)]
    }
    assert analysis.contrast(cells, "A", "clear") == {
        "difference_pp": -22.22,
        "wins": 1,
        "ties": 1,
        "losses": 1,
    }


def test_frozen_review_totals():
    qs = analysis.ratings("questions")
    ps = analysis.ratings("programs")
    assert len(qs) == len(ps) == 144
    assert sum(q["uptake"] == "clear" for q in qs.values()) == 80
    assert sum(p["operation"] == "restoration" for p in ps.values()) == 126
    assert ps["004"]["operation"] == "local_repair"
