"""Offline tests for blinded scoring, including all scheduled failures."""

import json
from types import SimpleNamespace

import pytest

from cspace.assessment import _form, _validate, assess_wave
from cspace.agents.protocol import CONDITIONS, RULES
from cspace.hashing import canonical_json, sha256_bytes


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _score():
    return dict(family="Local filter", variant="Mix the gates", transformation="rule_change",
                registered_rules=["c.mixing"], fidelity="full", excluded_by_parent="Only attention mixes positions",
                code_evidence="Block.forward reads the previous gate")


@pytest.fixture()
def camps():
    digest = sha256_bytes(canonical_json(_read(RULES)))
    result = {}
    for arm in CONDITIONS:
        name = f"pilot-{arm}"
        jobs = []
        for i in range(4):
            cid = f"private-{arm}-{i}" if i < 2 else None
            proposal = dict(commitment="PRIVATE INTENT", prediction="SECRET PREDICTION",
                            change=f"Condition {arm} at {name} j001_0 c.mixing",
                            mechanism="context for the gate") if i < 3 else None
            jobs.append(dict(plan=dict(id=f"j001_{i}"), proposal=proposal, final_candidate_id=cid,
                             experiments={cid: "pass" if not i else "fail"} if cid else {},
                             status="completed" if cid else "agent_failure", summary={"dev_loss": 8.89}))
        archive = SimpleNamespace(
            get_candidate=lambda cid: dict(files={"model.py": "model", "train_config.json": "recipe"}),
            get_bytes=lambda h: b"def transform(x): return x" if h == "model" else b"{}",
            get_experiment=lambda eid: dict(checks=dict(passed=eid == "pass"), status="checked"),
        )
        result[arm] = SimpleNamespace(name=name, seed_id="seed", config={"rules_hash": digest},
                                      archive=archive, jobs=lambda _, batch=jobs: batch)
    return result


def test_packet_and_finalization(camps, tmp_path):
    def review(finalize=False):
        return assess_wave(camps, 1, tmp_path, finalize=finalize)

    with pytest.raises(ValueError, match="--blind"):
        review(True)
    packet = review()
    public = "".join(p.read_text() for p in packet.iterdir())
    for secret in ["pilot-", "j001_", "PRIVATE INTENT", "SECRET PREDICTION", "private-", "dev_loss",
                   "agent_failure", "engineering_passed", "Condition formalized", "condition ordinary"]:
        assert secret not in public
    assert "def transform(x)" in public
    path = packet / "scores.json"
    scores = _read(path)
    with pytest.raises(ValueError, match="reviewer"):
        review(True)
    scores["reviewer"] = "reviewer one"
    _save(path, scores)
    with pytest.raises(ValueError, match="family"):
        review(True)
    assert not (tmp_path / "assessed.json").exists()
    assert len(scores["cases"]) == 12
    for name, form in scores["cases"].items():
        if form is None:
            continue
        if form["fidelity"] == "missing_code":
            form.update(family="Routing", variant="Top two", excluded_by_parent="Full FFN required")
        else:
            scores["cases"][name] = _score()
    _save(path, scores)
    assert _read(review() / "scores.json") == scores
    frozen = review(True)
    data = _read(frozen)
    for arm in CONDITIONS:
        stats = data["summary"][arm]
        assert (stats["scheduled"], stats["proposals"], stats["faithful_changes"]) == (4, 3, 1)
        assert stats["families"] == {"local filter": 2, "routing": 1}
        assert stats["registered_coverage"] == {"c.mixing": 1}
        assert stats["fidelity"] == {"full": 2, "missing_code": 1}
    assert _read(review(True)) == data
    _save(path, dict(scores, reviewer="changed"))
    with pytest.raises(ValueError, match="already frozen"):
        review(True)
    assert _read(frozen) == data


def test_mismatched_packet(camps, tmp_path):
    packet = assess_wave(camps, 1, tmp_path, finalize=False)
    path = packet / "scores.json"
    _save(path, dict(_read(path), packet_id="different"))
    with pytest.raises(ValueError, match="different packet"):
        assess_wave(camps, 1, tmp_path, finalize=True)
    _save(packet / "case-01.json", {})
    with pytest.raises(ValueError, match="altered"):
        assess_wave(camps, 1, tmp_path, finalize=False)
    camps["ordinary"].jobs(1)[0]["proposal"]["change"] = "new"
    with pytest.raises(ValueError, match="evidence changed"):
        assess_wave(camps, 1, tmp_path, finalize=True)


@pytest.mark.parametrize("override", [
    dict(family=" "), dict(variant=None), dict(transformation="invented"), dict(fidelity="missing_code"),
    dict(registered_rules=None), dict(registered_rules=["c.other"]), dict(registered_rules=["c.mixing"] * 2),
    dict(registered_rules=[{}]), dict(registered_rules=[]), dict(other_rule=""),
    dict(transformation="component_switch"), dict(code_evidence=None), dict(excluded_by_parent=""),
    dict(cross_domain={"source_domain": "OS"}), dict(utility="unobserved"),
])
def test_invalid_fields(override):
    assert _validate(dict(_score(), **override), True, True, _read(RULES))


def test_optional_fields_and_outside_register():
    rules = _read(RULES)
    form = dict(_score(), registered_rules=[], other_rule="Only the decoder head writes logits")
    assert not _validate(form, True, True, rules)
    form["cross_domain"] = {"source_domain": "Caching", "correspondence": "Reuse a cached successor."}
    assert not _validate(form, True, True, rules)
    assert not _validate(dict(_score(), registered_rules=[], transformation="exploration"), True, True, rules)
    assert _validate(_form(True, True), True, False, rules)
    assert _validate(form, False, False, rules)
