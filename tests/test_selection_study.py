"""Offline tests for the P3 commitment, assignment and recovery boundary."""

import json
from collections import Counter

import jsonschema
import pytest

from cspace.agents import pi
from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.worker import SEED_PROPOSAL
from cspace.evaluator.resources import resource_report
from cspace.evaluator.version import evaluator_version
from experiments import harness, pressure_tasks
from experiments import selection_study as study


def notes():
    return {
        "items": list("abcdef"),
        "menu": {k: {"rule": "a rule", "change": f"change {k}"} for k in study.OPTIONS},
        "ranking": list("CBDA"),
        "rationale": "capacity tradeoffs",
    }


def test_random_assignment():
    rows = list(study.schedule())
    assert len(rows) == len(study.ASSIGNED) == 48
    for arm in study.ARMS:
        assert Counter(r["rank"] for r in rows if r["arm"] == arm) == dict.fromkeys(study.RANKS, 6)
        for metric in study.DEFAULTS:
            group = [r for r in rows if r["metric"] == metric and r["arm"] == arm]
            assert sorted(Counter(r["rank"] for r in group).values()) == [1, 1, 2, 2]
            assert [r["draw"] for r in group] == list(range(1, 7))
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["arm"] != b["arm"]
        assert all(a[k] == b[k] for k in ("metric", "level", "rank", "draw"))
    for rank, option in enumerate("CBDA", 1):
        assert study.chosen(notes(), rank) == option


def test_incomplete_or_repeated_ideas():
    study.validate_menu(notes())
    for change in [{"ranking": list("AADC")}, {"items": ["foo"] * 6}, {"menu": {}}, {"rationale": "  "}]:
        with pytest.raises(jsonschema.ValidationError):
            study.validate_menu({**notes(), **change})
    bad = notes()
    bad["menu"]["A"]["change"] = "Change   B"
    with pytest.raises(ValueError, match="different"):
        study.validate_menu(bad)


@pytest.fixture
def pair(tmp_path):
    refs = pressure_tasks.tasks()
    pressure_tasks.pressure.prepare(tmp_path / "packs", refs)
    return [
        harness.prepare_job(tmp_path, r, refs, study.SelectionWorker)
        for r in study.schedule()
        if r["metric"] == "step_flops" and r["draw"] == 1
    ]


def session(c):
    w = study.SelectionWorker(c, None, JobPlan(**c.jobs()[0]["plan"]))
    return w, w.initial_request()


def test_blind_paired_inputs(pair, tmp_path):
    firsts = set()
    for row in pair:
        with Campaign(row["name"], root=tmp_path / "jobs") as c:
            w, req = session(c)
            ctx = pi.init_session(w, *req)
            assert "assigned rank" not in str(ctx).lower()
            assert "validation_init" not in str(ctx)
            assert row["name"] not in str(ctx)
            assert "option" in w.schemas["record_hypothesis"]["required"]
            assert "problem" in w.schemas["submit_experiment"]["required"]
            firsts.add(ctx["brief"].replace(study.pressure_study.LESSONS[row["arm"]], "LESSON"))
            assert ctx["tools"] == pi.init_session(w, *w.initial_request())["tools"]
    assert len(firsts) == 1
    assert len({r["tools"] for r in pair}) == 1


def test_assignment_and_audit(tmp_path, pair, monkeypatch):
    from cspace.hashing import bundle_hash, bundle_manifest

    row = pair[0]
    path = harness.job_path(tmp_path, row)
    with Campaign(row["name"], root=path.parent) as c:

        def check(bundle):
            files = bundle_manifest(bundle)
            profile = {"length": 512, "step_flops": 15_000_000_000, "sample_flops": [15_000_000_000] * 3}
            params = {"total": 5_000_000, "nonembedding": 4_000_000}
            profile["resource"] = resource_report(c.task.spec["resource_target"], params, profile, None, 4096)
            return {
                "device": "cpu",
                "status": "checked",
                "files": files,
                "bundle_hash": bundle_hash(files),
                "params": params,
                "task_hash": c.task.task_hash,
                "checks": {"passed": True},
                "recipe": {},
                "profile": profile,
                "evaluator_version": evaluator_version(),
                "started": 0,
                "finished": 1,
            }

        monkeypatch.setattr(c, "check_draft", check)
        w, req = session(c)
        w.job.started = 1
        w.job.response_models = [pi.TERRA]

        def script(init, handle):
            files = dict(init["files"], **{"model.py": "x = 1"})

            def call(name, args):
                return handle("tool", {"name": name, "args": args, "files": files})["text"]

            option = study.chosen(notes(), row["rank"])
            hyp = {k: k for k in SEED_PROPOSAL["required"]} | {"option": option, "risk": "risk"}
            w.turn = 1
            assert call("record_hypothesis", hyp).startswith("ERROR")
            assert call("record_analysis", {**notes(), "ranking": list("ABCC")}).startswith("ERROR")
            assert w.job.initial_analysis is None
            assert call("record_analysis", notes()).startswith(study.reveal(notes(), row["rank"]))
            assert c.jobs()[0]["initial_analysis"] == {"turn": 1, **notes()}
            assert call("record_hypothesis", hyp).startswith("ERROR")
            w.turn += 1
            assert call("record_analysis", {**notes(), "ranking": list("ABCD")}).startswith("ERROR")
            assert call(
                "record_hypothesis", dict(hyp, option=study.OPTIONS.replace(option, "")[0])
            ).startswith("ERROR")
            assert call("record_hypothesis", hyp).startswith("Hypothesis locked")
            w.turn += 1
            assert not call("run_checks", {}).startswith("ERROR")
            w.turn += 1
            assert not call(
                "submit_experiment", {"revision": "unchanged", "problem": "none", "evidence": "untested"}
            ).startswith("ERROR")

        monkeypatch.setattr(pi, "sandbox", script)
        pi.run_agent(w, *req)
    harness.save(path / "started.json", {"assignment": harness.digest(row)})
    result = harness.run_one(tmp_path, row, study.SelectionWorker)
    assert result["status"] == "completed"
    with Campaign(row["name"], root=path.parent) as c:
        verified, stats = study.audit(tmp_path, row, c)
        assert verified == result and stats["met"] == 1
        altered = json.loads(json.dumps(result))
        altered["initial_analysis"]["ranking"] = list("ABCD")
        harness.save(path / "result.json", altered)
        with pytest.raises(ValueError):
            study.audit(tmp_path, row, c)


def test_start_receipt_prevents_resampling(tmp_path, pair):
    row = pair[0]
    harness.save(harness.job_path(tmp_path, row) / "started.json", {"assignment": harness.digest(row)})
    failed = harness.run_one(tmp_path, row, study.SelectionWorker)
    assert failed["status"] == "agent_failure"
    assert harness.run_one(tmp_path, row, study.SelectionWorker) == failed
