import json

import pytest
from test_evolution import COMMIT, SKETCH, SUBMISSION
from test_group_workspace import CHECK, WRITE, offline  # noqa: F401

from cspace.agents import evolution, replay
from cspace.agents.campaign import Campaign
from cspace.agents.llm import ScriptedLLM


def test_frozen_replay(tmp_path, tiny_task):
    def script(messages, tools):
        return [("publish_sketch", SKETCH), COMMIT, WRITE, CHECK, SUBMISSION][(len(messages) - 2) // 2]

    groups = evolution.initialize("pilot", root=tmp_path, task=str(tiny_task))
    evolution.run_through("pilot", 2, ScriptedLLM(script), root=tmp_path)
    dest = tmp_path / "study"
    manifest = replay.prepare(dest, "pilot", root=tmp_path)
    assert len(manifest["pairs"]) == 12
    assert all(p["open"] != p["cumulative"] for p in manifest["pairs"])
    for group in groups.values():
        with Campaign(group, root=tmp_path) as src:
            ids = [j["final_candidate_id"] for j in src.jobs(1)]
            sid = src.jobs(2)[0]["plan"]["evidence_snapshot_id"]
            for arm in replay.ARMS:
                with Campaign(group, root=dest / arm) as camp:
                    assert len(camp.jobs()) == 4
                    assert [j["plan"]["research_parent_id"] for j in camp.jobs()] == ids
                    assert camp.get_snapshot(sid) == src.get_snapshot(sid)
                    assert {c["id"] for c in camp.archive.list_candidates()} == {camp.seed_id, *ids}
                    with pytest.raises(ValueError, match="frozen"):
                        camp.plan_wave(3)
    replay.run(dest, lambda *a, **kw: ScriptedLLM(script))
    replay.run(dest, lambda *a, **kw: pytest.fail("extra budget"))
    key = replay.review(dest)
    assert len(key) == 24 and all(entry["request_verified"] for entry in key.values())
    assert len(list((dest / "cases").glob("*.json"))) == 24
    for pair in manifest["pairs"]:
        for arm in replay.ARMS:
            with Campaign(pair["group"], root=dest / arm) as camp:
                job = next(j for j in camp.jobs() if j["plan"]["id"] == pair["job"])
                assert job["status"] == "completed"
                messages = json.loads(camp.archive.get_bytes(job["transcript"]))
                assert replay.digest(messages[:2]) == pair[arm]
                assert replay.digest(json.loads(camp.archive.get_bytes(job["tool_schema"]))) == pair["tools"]
    manifest["pairs"][0]["parent"] = "modified"
    (dest / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="changed"):
        replay.run(dest, lambda *a, **kw: pytest.fail("unexpected call"))
