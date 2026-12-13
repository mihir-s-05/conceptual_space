"""Audit the isolated jobs and export separate packets for question and source review."""

import argparse
import csv
import difflib
import json
import random
import secrets
from collections import Counter

from experiments import inheritance as study
from experiments.formalization_review import _program


def audit(camp, row, job):
    if job["status"] == "planned":
        raise ValueError("Incomplete study")
    if job["retrievals"] or job["messages"]:
        raise ValueError("Unexpected historical or peer access")
    transcript = json.loads(camp.archive.get_bytes(job["transcript"])) if job["transcript"] else []
    tools = json.loads(camp.archive.get_bytes(job["tool_schema"])) if job["tool_schema"] else []
    done = job["status"] == "completed"
    if (done or transcript) and (
        study.replay.digest(transcript[:2]) != row["prompt"] or study.replay.digest(tools) != row["tools"]
    ):
        raise ValueError("Actual initial request differs from manifest")
    accepted = {}
    turn = 0
    calls = {}
    for msg in transcript[2:]:
        if msg["role"] == "assistant":
            turn += 1
            calls = {c["id"]: c["function"] for c in msg.get("tool_calls", [])}
        elif msg["role"] == "tool":
            fn = calls.pop(msg["tool_call_id"])
            if msg["content"].startswith("ERROR:"):
                continue
            name = fn["name"]
            if name not in study.TOOLS:
                raise ValueError("Unexpected successful tool call")
            if name == "record_analysis":
                response = msg["content"].rsplit("\nTurns left:", 1)[0]
                if study.replay.digest(response) != row["reveal"]:
                    raise ValueError("Incorrect material delivered")
            if name in ("record_analysis", "publish_sketch", "record_hypothesis", "submit_experiment"):
                if name in accepted:
                    raise ValueError("Duplicate accepted phase")
                accepted[name] = turn, json.loads(fn["arguments"])
        elif msg["role"] != "user" or msg["content"] != "Respond with a tool call.":
            raise ValueError("Unexpected instruction")
    if done:
        a, analysis = accepted["record_analysis"]
        b, sketch = accepted["publish_sketch"]
        h, proposal = accepted["record_hypothesis"]
        f, submission = accepted["submit_experiment"]
        if not (
            a < b < h <= f <= camp.config["max_turns"]
            and job["initial_analysis"] == {"turn": a, "items": analysis["items"]}
            and len(analysis["items"]) == 7
            and job["sketch"] == sketch
            and job["proposal"] == proposal
            and job["space_report"] == submission["research_record"]
            and job["response_models"] == [camp.config["model_snapshot"]]
            and len(job["draft_checks"]) <= camp.config["max_checks"]
            and bool(submission.get("include_ablation")) == bool(job["ablation_candidate_id"])
        ):
            raise ValueError("Inconsistent research record")
        for target, cid in [
            ("main", job["final_candidate_id"]),
            ("ablation", job["ablation_candidate_id"]),
        ]:
            if target == "ablation" and not cid:
                continue
            exp = camp.archive.get_experiment(job["experiments"][cid])
            candidate = camp.archive.get_candidate(cid)
            if not (
                exp["candidate_id"] == cid
                and exp["device"] == "cpu"
                and exp["status"] == "checked"
                and not exp["checkpoints"]
                and exp["evaluator_version"] == study.evaluator_version()
                and exp["bundle_hash"] == candidate["bundle_hash"]
                and any(
                    check["status"] == "checked"
                    and check["target"] == target
                    and check["files"] == candidate["files"]
                    and check["bundle_hash"] == candidate["bundle_hash"]
                    for check in job["draft_checks"]
                )
            ):
                raise ValueError("Unverified draft")
    return {name: payload[0] for name, payload in accepted.items()}


def masked_programs(camp, job):
    parent, recipe = _program(camp, camp.seed_id)
    cid = job["final_candidate_id"]
    child, edited = _program(camp, cid) if cid and job["status"] == "completed" else (None, None)
    data = {"parent": parent, "recipe": recipe, "child": child, "child_recipe": edited}

    def lines(code, train):
        return ((code or "MISSING") + "\nrecipe = " + json.dumps(train, sort_keys=True) + "\n").splitlines(
            True
        )

    diff = difflib.unified_diff(
        lines(parent, recipe), lines(child, edited), fromfile="parent", tofile="child", n=2
    )
    return data, "".join(diff) or "No changes\n"


def export(dest):
    rows = study.verify(dest)
    parents = study.load(dest / "parents.json")
    if any(j["status"] == "planned" for _, j in study.records(dest)):
        raise ValueError("Wait for every scheduled job to finish")
    seed = dest / "review-seed.txt"
    if not seed.exists():
        seed.write_text(secrets.token_hex(32), encoding="ascii")
    seed_text = seed.read_text(encoding="ascii")
    # Use different numberings so the scientific justifications cannot inform the structural labels.
    index = {}
    for kind in ("programs", "questions"):
        order = sorted(r["name"] for r in rows)
        random.Random(seed_text + kind).shuffle(order)
        index[kind] = {name: f"{i:03d}" for i, name in enumerate(order, 1)}
        (dest / "blind" / kind).mkdir(exist_ok=True, parents=True)
    key = {}
    counts = Counter()
    for r in rows:
        name = r["name"]
        with study.Campaign(name, root=dest / "jobs") as camp:
            (job,) = camp.jobs()
            turns = audit(camp, r, job)
            counts[job["status"]] += 1
            counts["controls"] += bool(job["ablation_candidate_id"])
            counts["calls"] += job["usage"].get("calls", 0)
            counts.update("check_" + v["status"] for v in job["draft_checks"])
            for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"):
                counts[k] += job["usage"].get(k, 0)
            programs, diff = masked_programs(camp, job)
            p = index["programs"][name]
            q = index["questions"][name]
            study.save(dest / "blind/programs" / f"{p}.json", programs)
            (dest / "blind/programs" / f"{p}.diff").write_text(diff, encoding="utf-8", newline="\n")
            questions = {
                "reference_question": parents[r["branch"]]["supplements"]["C"],
                "identified_issue": (job["sketch"] or {}).get("problem"),
                "assumption": (job["sketch"] or {}).get("assumption"),
                "committed_proposal": job["proposal"],
            }
            study.save(dest / "blind/questions" / f"{q}.json", questions)
            key[name] = {
                "program": p,
                "question": q,
                "arm": r["arm"],
                "rep": r["rep"],
                "branch": r["branch"],
                "status": job["status"],
                "turns": turns,
                "source_hash": study.replay.digest(programs),
                "question_hash": study.replay.digest(questions),
                "candidate": job["final_candidate_id"],
                "ablation": job["ablation_candidate_id"],
                "summary": job["summary"],
                "usage": job["usage"],
                "checks": len(job["draft_checks"]),
            }
    study.save(dest / "review-key.json", key)
    study.save(dest / "audit.json", counts)
    print(dict(counts))
    for kind, fields in [
        ("questions", ["uptake", "other_issue", "cue", "evidence"]),
        ("programs", ["operation", "mechanism", "evidence"]),
    ]:
        with (dest / "blind" / kind / "template.tsv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, delimiter="\t", lineterminator="\n")
            writer.writerow(["case", *fields])
            for i in sorted(index[kind].values()):
                writer.writerow([i] + [""] * len(fields))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    export(study.replay.folder(parser.parse_args().study))
