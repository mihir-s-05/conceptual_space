import json

import pytest
from test_evolution import COMMIT, SKETCH, SUBMISSION
from test_group_workspace import CHECK, PROPOSAL, WRITE, offline  # noqa: F401

from cspace.agents import evolution, formalization
from cspace.agents.campaign import Campaign
from cspace.agents.llm import ScriptedLLM
from cspace.hashing import implementation_hash
from experiments import formalization_review as review


def test_four_arm_replay(tmp_path, tiny_task, monkeypatch):
    groups = evolution.initialize("prior", root=tmp_path, task=str(tiny_task))

    def parent(messages, tools):
        name = messages[1]["content"].split("GROUP ORIGIN ")[1].splitlines()[0]
        index = messages[1]["content"].split("Worker ")[1][0]
        program = f'"""SECRET DOC"""\nidentity = "{name[2:]}{index}" # SECRET COMMENT\n'
        draft = ("write_model", {"model_py": program})
        return [("publish_sketch", SKETCH), COMMIT, draft, CHECK, SUBMISSION][(len(messages) - 2) // 2]

    evolution.run_through("prior", 2, ScriptedLLM(parent), root=tmp_path)
    catalog = tmp_path / "catalog.json"
    entries = {}
    for label, group in groups.items():
        with Campaign(group, root=tmp_path) as c:
            for i, job in enumerate(c.jobs(1), 1):
                h = implementation_hash(c.archive.get_candidate(job["final_candidate_id"]))
                entries[h] = {"parent": f"{label}{i}", "rules": [f"RULE {j}" for j in range(7)]}
    catalog.write_text(json.dumps({"parents": entries, "details": [f"DETAIL {i}" for i in range(7)]}))
    monkeypatch.setattr(formalization, "CATALOG", catalog)
    dest = tmp_path / "pilot"
    manifest = formalization.prepare(dest, "prior", root=tmp_path)
    assert len(manifest["jobs"]) == 48
    assert len({j["tools"] for j in manifest["jobs"]}) == 1
    assert len({j["common"] for j in manifest["jobs"]}) == 12

    def factory(*args, config):
        arm = config["formalization_arm"]

        def script(messages, tools):
            system, brief = [m["content"] for m in messages[:2]]
            assert ("yourself" in system) == (arm == "S")
            assert ("RULE 1" in brief) == (arm == "R")
            assert ("DETAIL 1" in brief) == (arm == "P")
            assert not any(s in brief for s in ("GROUP ORIGIN", "SECRET", "c.fixed_depth"))
            assert not {"read_candidate", "read_transcript", "search_questions", "read_formulation"} & {
                t["function"]["name"] for t in tools
            }
            step = (len(messages) - 2) // 2
            if step == 1:
                assert "previous turn" in messages[-1]["content"]
            if step == 2:
                assert "SECRET" not in messages[-1]["content"]
            if step == 4:
                assert "already locked" in messages[-1]["content"]
            analyze = ("record_analysis", {"items": [f"item {i}" for i in range(7)]})
            commit = ("record_hypothesis", PROPOSAL)
            return [
                commit,
                ("inspect_model", {}),
                analyze,
                analyze,
                commit,
                WRITE,
                CHECK,
                ("submit_experiment", {}),
            ][step]

        return ScriptedLLM(script)

    formalization.run(dest, factory)
    formalization.run(dest, lambda *a, **kw: pytest.fail("run spent twice"))
    for arm in formalization.ARMS:
        for group in groups.values():
            with Campaign(group, root=dest / arm) as c:
                for job in c.jobs():
                    assert job["status"] == "completed"
                    assert job["initial_analysis"]["turn"] == 3
    assert review.blind(dest) == {"completed": 48}
    key = review.load(dest / "key.json")
    assert len(key) == 48
    for case in key:
        data = review.load(dest / "blind" / f"{case}.json")
        assert set(data) == {"parent", "child", "parent_recipe", "child_recipe"}
        assert not any(s in str(data) for s in ("RULE", "DETAIL", "SECRET", "item 0"))
        assert key[case]["analysis_turn"] == 3 and key[case]["hypothesis_turn"] == 5
    ratings = tmp_path / "review.tsv"
    ratings.write_text(
        "case\tverdict\taxes\tfamily\tevidence\n"
        + "".join(f"{case}\tno\t\tunchanged\tNo new operation\n" for case in key)
    )
    ledger = dest / "ledger.tsv"
    result = review.report(dest, [ratings], export=ledger)
    assert result["ratings"][0]["totals"]["N"]["success"] == 0
    released = review.from_ledger(ledger)
    assert review.analyze(released, [ratings]) == result
    released[case]["common"] = "unmatched"
    with pytest.raises(ValueError, match="matched arms"):
        review.analyze(released, [ratings])
    case = next(iter(key))
    (dest / "blind" / f"{case}.json").write_text("{}")
    with pytest.raises(ValueError, match="packet changed"):
        review.report(dest, [ratings])
    catalog.write_text(catalog.read_text() + " ")
    with pytest.raises(ValueError, match="Changed pilot"):
        formalization.run(dest, factory)


def test_matched_counts_and_agreement():
    key, a, b = {}, {}, {}
    for parent in range(2):
        for arm in formalization.ARMS:
            case = f"{arm}{parent}"
            key[case] = {
                "parent": parent,
                "arm": arm,
                "status": "completed",
                "checks": 1,
                "usage": {"calls": 3},
            }
            yes = parent == 1 or arm == "S"
            a[case] = {
                "verdict": "yes" if yes else "no",
                "axes": "other" if parent else "depth",
                "family": "routing",
            }
            b[case] = dict(a[case], verdict="yes" if parent else "uncertain")
    assert review.agreement(a, b) == {"n": 8, "same": 7, "kappa": 0.75, "discordant": ["S0"]}
    result = review.summarize(key, a)
    assert result["contrasts"]["S-N"] == {"both": 1, "first_only": 1, "difference": 1}
    assert result["totals"]["S"]["strict"] == 1
    assert result["totals"]["N"]["strict"] == 0
    assert review.summarize(key, b)["totals"]["N"]["inclusive"] == 2
