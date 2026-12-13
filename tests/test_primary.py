"""Exercise real archives and model requests without an API key or training."""

import json
from datetime import datetime, timezone

import pytest

from cspace import cli, primary_review
from cspace.agents import campaign
from cspace.agents.campaign import Campaign
from cspace.agents.llm import ScriptedLLM
from cspace.agents.protocol import CONDITIONS, DEFAULT_SNAPSHOT, MINI_VERSION, RULES
from cspace.calibration import Cohort, CohortError
from cspace.evaluator.version import evaluator_version
from cspace.reporting import CampaignReport


def _checked(camp, candidate_id, purpose, log):
    return camp.archive.add_experiment(
        dict(status="checked", started=0, finished=1, evaluator_version=evaluator_version(),
             task_hash=camp.task.task_hash, checks={"passed": True}), candidate_id, purpose=purpose)


def _proposal():
    p = {k: k for k in ("commitment", "change", "mechanism", "control", "prediction", "test", "scope")}
    p["mechanism"] = "shared recurrent block with per-position halting"
    return [("record_hypothesis", p), ("write_model", {"model_py": "# mock implementation"}),
            ("run_checks", {}), ("submit_experiment", {})]


def test_primary_cli(tmp_path, tiny_task, monkeypatch, capsys):
    monkeypatch.setattr(campaign, "CAMPAIGNS_DIR", tmp_path)
    monkeypatch.setattr(primary_review, "STUDIES_DIR", tmp_path / "studies")
    monkeypatch.setattr(Campaign, "evaluate", _checked)
    monkeypatch.setattr(Campaign, "check_draft", lambda self, bundle: dict(
        status="checked", device="cpu", started=0, finished=1, evaluator_version=evaluator_version(),
        task_hash=self.task.task_hash, checks={"passed": True}))
    requests = []

    def offline(model, effort, *, config=None):
        if config:
            assert config["max_output_tokens"] == 128000 and config["compact_threshold"] == 256000
            assert config["reasoning_context"] == "all_turns"
        requests.append((model, effort))
        return ScriptedLLM(_proposal() * 4, model=model)

    monkeypatch.setattr(cli, "_llm", offline)
    rules = list(json.loads(RULES.read_text()).values())
    assert len(rules) == 7
    messages = {}
    for condition in CONDITIONS:
        cli.main(["campaign", "init", condition, "--task", str(tiny_task), "--condition", condition,
                  "--evaluation-mode", "engineering"])
        capsys.readouterr()
        cli.main(["campaign", "prompt", condition, "--json"])
        request = json.loads(capsys.readouterr().out)
        assert len(requests) == CONDITIONS.index(condition)
        cli.main(["campaign", "run", condition])
        with Campaign(condition) as camp:
            assert camp.config["box"] is None and camp._meta_get("reference_space_id") is None
            assert camp.db.execute("SELECT count(*) FROM spaces").fetchone()[0] == 0
            assert camp.config["knowledge_cutoff"] == "2026-06-01" and camp.config["independent"]
            assert camp.config["snapshot_release"] == "2026-10-26"
            assert camp.config["model_snapshot"] == "gpt-6.1-terra"
            assert camp.config["reasoning_effort"] == "high"
            assert camp.config["harness"] == "mini" and camp.config["harness_version"] == MINI_VERSION
            assert camp.config["workflow"] == "autonomous" and camp.config["max_turns"] == 50
            jobs = camp.jobs(1)
            assert len(jobs) == 4
            for j in jobs:
                assert j["status"] == "completed" and not j["retrievals"]
                assert j["response_models"] == [DEFAULT_SNAPSHOT]
                proposal = camp.archive.get_candidate(j["final_candidate_id"])
                assert datetime.fromisoformat(j["proposal_at"]) <= datetime.fromtimestamp(proposal["created"], timezone.utc)
                assert j["usage"]["calls"] == 4 and len(j["draft_checks"]) == 1
                sent = json.loads(camp.archive.get_bytes(j["transcript"]))[:2]
                assert sent == request["messages"]
                assert json.loads(camp.archive.get_bytes(j["tool_schema"])) == request["tools"]
                assert all((r in sent[1]["content"]) == (condition == "formalized") for r in rules)
                assert "arXiv" not in str(sent) and "Mixture-of-Recursions" not in str(sent)
                assert sent == messages.setdefault(condition, sent)
            report = CampaignReport(camp).write()
            assert report["summary"]["harness_version"] == MINI_VERSION
            assert report["summary"]["response_models"] == [DEFAULT_SNAPSHOT]
            assert report["summary"]["dependency_use"]["formulation_edited"] == 0
    assert requests == [(DEFAULT_SNAPSHOT, "high")] * 3
    capsys.readouterr()
    cli.main(["campaign", "job", "ordinary", "j001_0", "--trajectory"])
    trajectory = json.loads(capsys.readouterr().out)
    assert trajectory["info"]["mini_version"] == MINI_VERSION
    assert trajectory["messages"][:2] == messages["ordinary"]
    assert messages["ordinary"][1] == messages["transform"][1]
    assert messages["transform"][0] == messages["formalized"][0]
    assert messages["formalized"][1]["content"].startswith(messages["transform"][1]["content"])
    args = ["study", "review", "pilot", "--wave", "1", "--ordinary", "ordinary",
            "--transform", "transform", "--formalized", "formalized"]
    out = tmp_path / "studies/pilot/wave-001"
    cli.main([*args, "--blind"])
    assert len(json.loads((out / "blind/scores.json").read_text())["cases"]) == 12
    assert not (out / "comparison.json").exists()
    with pytest.raises(ValueError, match="reviewer"):
        cli.main([*args, "--finalize"])
    cli.main(args)
    rows = json.loads((out / "comparison.json").read_text())
    assert len(rows) == 12 and len(rows[-1]["same_implementation"]) == 8
    assert all(r["harness"] == "mini" and r["harness_version"] == MINI_VERSION for r in rows)
    assert all(row["ordinary_control_match"] is None for row in rows)
    notes = out / rows[-1]["review"]
    review = json.loads(notes.read_text())
    review.update(ordinary_control_match=True, ordinary_control_evidence="ordinary/j001_0")
    notes.write_text(json.dumps(review))
    cli.main(args)
    assert json.loads((out / "comparison.json").read_text())[-1]["ordinary_control_match"]
    with pytest.raises(ValueError, match="completed wave"):
        cli.main([*args, "--wave", "2"])
    with pytest.raises(ValueError, match="independent transform"):
        cli.main([*args, "--transform", "ordinary"])
    with Campaign.create("other", condition="transform", task=str(tiny_task),
                         evaluation_mode="engineering", max_turns=2) as camp:
        camp.run(1, offline(DEFAULT_SNAPSHOT, "high"))
    with pytest.raises(ValueError, match="max_turns"):
        cli.main([*args, "--transform", "other"])
    cli.main(["campaign", "init", "original", "--condition", "transform", "--task", str(tiny_task),
              "--evaluation-mode", "engineering", "--harness", "native"])
    cli.main(["campaign", "run", "original"])
    with pytest.raises(SystemExit, match="no mini-SWE-agent trajectory"):
        cli.main(["campaign", "job", "original", "j001_0", "--trajectory"])
    with pytest.raises(ValueError, match="differ in harness"):
        cli.main([*args, "--transform", "original"])
    with Cohort.create("reviewed", root=tmp_path / "cohorts", campaigns_root=str(tmp_path), sources=["ordinary"],
                       controls=[], task=str(tiny_task)) as cohort:
        agents = [m for m in cohort.enroll() if m["provenance"] == "agent"]
        assert [m["stratum"] for m in agents] == ["unclassified"]
    cohort_args = dict(root=tmp_path / "cohorts", campaigns_root=str(tmp_path), controls=[], task=str(tiny_task))
    pick = dict(source="formalized", candidate=rows[-1]["candidate"], stratum="reformulation")
    with Cohort.create("chosen", selection=[pick], **cohort_args) as cohort:
        agents = [m for m in cohort.enroll() if m["provenance"] == "agent"]
        assert [(m["source"], m["source_candidate_id"], m["stratum"]) for m in agents] == [
            ("formalized", pick["candidate"], "reformulation")]
        assert json.loads((cohort.dir / "enrollment.json").read_text())["selection"] == [pick]
    duplicate = dict(pick, source="ordinary", candidate=rows[0]["candidate"])
    with Cohort.create("duplicate", selection=[pick, duplicate], **cohort_args) as cohort:
        with pytest.raises(CohortError, match="duplicate source"):
            cohort.enroll()
        assert not cohort.members()
    with Cohort.create("invalid", selection=[dict(pick, candidate="missing")], **cohort_args) as cohort:
        with pytest.raises(CohortError, match="eligible final"):
            cohort.enroll()
    with pytest.raises(ValueError, match="selection replaces"):
        Cohort.create("conflicting", selection=[pick], cap=3, **cohort_args)
    with Campaign("transform") as camp:
        for job in camp.jobs():
            transcript = json.loads(camp.archive.get_bytes(job["transcript"]))
            transcript[0]["content"] += " Extra instruction."
            job["transcript"] = camp.archive.put_bytes(json.dumps(transcript).encode())
            camp.save_job(campaign.JobRecord(**job))
    with pytest.raises(ValueError, match="unmatched initial prompts"):
        cli.main(args)


def test_primary_settings(tmp_path, tiny_task):
    common = dict(task=str(tiny_task), root=tmp_path)
    with Campaign.create("custom", model="different", **common) as camp:
        assert camp.config["condition"] == "formalized"
        assert camp.config["reasoning_effort"] is None
        assert not any(camp.config[k] for k in ("model_snapshot", "snapshot_release", "knowledge_cutoff", "model_source"))
        path = camp.dir / "campaign.json"
    with Campaign.create("old", model="gpt-5.4-mini", **common) as camp:
        assert camp.config["model_snapshot"] == "gpt-5.4-mini-2026-03-17"
        assert camp.config["knowledge_cutoff"] == "2025-08-31"
        assert camp.config["reasoning_effort"] is None
    with Campaign.create("override", reasoning_effort="medium", **common) as camp:
        assert camp.config["reasoning_effort"] == "medium"
    cfg = json.loads(path.read_text())
    cfg["condition"] = "ordinary"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="settings changed"):
        Campaign("custom", root=tmp_path)
    with pytest.raises(ValueError, match="literature box"):
        Campaign.create("leak", condition="ordinary", box="no.json", **common)
    with Campaign.create("dossier", condition="dag", harness="mini", **common) as camp:
        assert camp.config["workflow"] == "autonomous" and not camp.config["independent"]
    with pytest.raises(ValueError, match="workflow"):
        Campaign.create("wrong", condition="dag", workflow="unknown", **common)
    with pytest.raises(ValueError, match="max_turns"):
        Campaign.create("unbounded", max_turns=0, **common)
    with pytest.raises(ValueError, match="max_checks"):
        Campaign.create("unchecked", max_checks=0, **common)
    with pytest.raises(ValueError, match="conflicts"):
        Campaign.create("cutoff", knowledge_cutoff="2019-03-01", **common)
    for day in ("2025-02-29", "20261002", "2026-05-15"):
        with pytest.raises(ValueError, match="knowledge_cutoff"):
            Campaign.create("invalid", model="different", model_snapshot="different-v1",
                            snapshot_release="2026-05-01", knowledge_cutoff=day, **common)
