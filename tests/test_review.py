import json
from types import SimpleNamespace

import pytest

from cspace.review import review_wave


@pytest.fixture
def camp(tmp_path):
    candidates = {
        "one": dict(files={"model.py": "missing"}, proposal={"mechanism": "first"}),
        "two": dict(files={"model.py": "code"}, code_base_id="one",
                    proposal={"mechanism": "share weights + depth"}),
    }

    def get_bytes(key):
        if key == "missing":
            raise FileNotFoundError
        return b"pass"

    jobs = [dict(plan=dict(id="j001_0", wave=1), candidates=["one", "two"], final_candidate_id="two",
                 status="implementation_failure", experiments={"two": "exp"},
                 response_models=["frozen"], proposal_at="2025-06-01T12:00:00Z"),
            dict(plan=dict(id="j001_1", wave=1), status="agent_failure", error="timeout")]
    config = dict(condition="formalized", model="alias", model_snapshot="frozen",
                  knowledge_cutoff="2024-01-01", snapshot_release="2025-01-01",
                  model_source="https://example.org/model")
    archive = SimpleNamespace(get_candidate=candidates.get, get_bytes=get_bytes,
                              get_experiment=lambda eid: dict(status="invalid", checks={"passed": False}))
    return SimpleNamespace(dir=tmp_path, config=config, seed_id="seed", jobs=lambda wave=None: jobs,
                           _meta_get=lambda *args: "2", archive=archive, meta=lambda cid: None)


def source(day, match="exact"):
    return dict(title="Example", kind="implementation", url="https://example.org/v1",
                public_date=day, match=match, mechanism="shared tensor", differences="different optimizer")


def assess(camp, sources, **changes):
    out = review_wave(camp)
    path = out / "j001_0.json"
    notes = json.loads(path.read_text())
    notes.update(reviewer="Reviewer", aliases=["a & b"], searches=["layer tying"], sources=sources,
                 search_date="2025-07-01", search_status="complete")
    notes.update(changes)
    path.write_text(json.dumps(notes))
    before = path.read_bytes()
    review_wave(camp, 1)
    assert path.read_bytes() == before
    report = json.loads((out / "synthesis.json").read_text())
    assert report["jobs"] == 2 and report["temporal_counts"]["no_proposal"] == 1
    row = report["cases"][0]
    assert row["temporal_class"] in (out / "synthesis.md").read_text(encoding="utf-8")
    return row


@pytest.mark.parametrize("day,label", [
    ("2023-12-31", "by_cutoff"), ("2024-01-01", "by_cutoff"),
    ("2024-01-02", "after_cutoff_before_proposal"),
    ("2025-01-01", "after_cutoff_before_proposal"),
    ("2025-01-02", "after_release_before_proposal"),
    ("2025-06-01", "proposal_same_day"), ("2025-06-02", "after_proposal"),
    (None, "equivalent_date_unknown"),
])
def test_temporal_boundaries(camp, day, label):
    row = assess(camp, [source("2023-01-01", "partial"), source("2025-06-12"), source(day)])
    assert row["temporal_class"] == label
    assert row["exposure"] == "unknown"
    if day:
        assert row["earliest_equivalent"]["public_date"] == day
    if day == "2025-01-01":
        assert row["relations"]["snapshot_release"] == "same_day"


def test_review_independent_dimensions(camp):
    row = assess(camp, [source("2025-05-01")], present_in_dossier=True, dossier_evidence="entry 3",
                 ordinary_control_match=False, ordinary_control_evidence="baseline 4",
                 fidelity="partial", historical_novelty="original")
    assert row["temporal_class"] == "after_release_before_proposal"
    assert row["exposure"] == "reported" and row["ordinary_control_match"] is False
    assert row["engineering_passed"] is False and row["assessment"]["fidelity"] == "partial"
    assert "a+%26+b" in row["queries"][1]["arxiv"]
    out = review_wave(camp)
    cases = json.loads((out / "evidence.json").read_text())
    assert cases[0]["attempt_history"][0]["proposal"]["mechanism"] == "first"
    assert cases[0]["missing_files"] == ["one.model.py.txt"]
    assert cases[0]["code_available"] and not cases[1]["code_available"]
    assert (out / "j001_1.json").exists()


def test_local_leads_are_not_evidence(camp):
    row = assess(camp, [], aliases=["Universal Transformers", "per-position dynamic halting"])
    assert any("1807.03819" in src for hit in row["literature_leads"] for src in hit["sources"])
    assert row["temporal_class"] == "no_equivalent_found"
    assert not row["earliest_equivalent"]
    assert "https://arxiv.org/abs/1807.03819" in (review_wave(camp) / "literature.md").read_text(encoding="utf-8")
    camp.jobs()[0]["response_models"] = []
    row = assess(camp, [source("2023-01-01")])
    assert row["relations"]["knowledge_cutoff"] == "unknown"
    assert row["temporal_class"] == "before_proposal"


@pytest.mark.parametrize("sources,label", [
    ([], "no_equivalent_found"), ([source(None, "partial")], "partial_only"),
    ([source("2025-02-30")], "invalid"), ([source("2025-08-01")], "invalid"),
    ([source("2025-02-01", "identical")], "invalid"),
    ([dict(source("2025-02-01"), url="bad")], "invalid"), ([None], "invalid"),
])
def test_inconclusive_and_invalid(camp, sources, label):
    row = assess(camp, sources)
    assert row["temporal_class"] == label and row["earliest_equivalent"] is None


def test_legacy(camp):
    camp.config = {"condition": "flat"}
    job = camp.jobs()[0]
    job.pop("proposal_at")
    job.pop("response_models")
    job.update(started=1700000000, finished=1700001000)
    row = assess(camp, [source("2025-01-01")])
    assert row["temporal_class"] == "proposal_time_unknown"
    assert set(row["relations"].values()) == {"unknown"}
    assert row["condition"] == "flat"
    path = review_wave(camp) / "j001_0.json"
    for text, label in [('{"candidate":"two","closest_papers":["paper"]}', "unassessed"),
                        ('{"candidate":"other"}', "invalid"), ("{", "invalid"), ("[]", "invalid")]:
        path.write_text(text)
        row = json.loads((review_wave(camp) / "synthesis.json").read_text())["cases"][0]
        assert row["temporal_class"] == label and path.read_text() == text


def test_model_mismatch(camp):
    camp.jobs()[0]["response_models"].append("another")
    row = assess(camp, [source("2025-04-01")])
    assert row["temporal_class"] == "before_proposal"
    assert row["relations"]["knowledge_cutoff"] == "unknown"
    assert row["warnings"]


def test_matching_controls_do_not_imply_exposure(camp):
    row = assess(camp, [], prior_campaign_match=True, prior_campaign_evidence="Job 1, not shared",
                 prior_campaign_exposure=False, present_in_dossier=False, dossier_evidence="Seed only",
                 transform_control_match=True, transform_control_evidence="B/j001_2")
    assert row["exposure"] == "none_reported"
    assert row["prior_campaign_match"] and row["transform_control_match"]


def test_unfinished_or_unsupported(camp):
    row = assess(camp, [source("2025-04-01")], search_status="in_progress", present_in_dossier=False)
    assert row["temporal_class"] == "in_progress"
    assert row["present_in_dossier"] is None
    assert row["warnings"]
    assert assess(camp, [], searches=[])["temporal_class"] == "invalid"


def test_missing_code_and_empty_wave(camp):
    job = camp.jobs()[0]
    job.update(candidates=["one"], final_candidate_id=None, status="agent_failure")
    row = assess(camp, [], fidelity="full")
    assert row["candidate"] == "one" and not row["code_available"]
    assert "cannot verify fidelity" in row["warnings"][0]
    camp.jobs().clear()
    out = review_wave(camp)
    assert json.loads((out / "synthesis.json").read_text())["jobs"] == 0
    assert (out / "j001_0.json").exists()
