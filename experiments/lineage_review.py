"""Audit a lineage run, mask chronological information and summarize trajectories."""

import argparse
import csv
import difflib
import json
import random
import secrets
import sqlite3
from collections import Counter
from pathlib import Path

from cspace.agents import evolution, lineage, replay
from cspace.agents.campaign import Campaign, JobPlan
from cspace.agents.worker import Worker
from experiments.formalization_review import AXES, _program, load, write_json


def status(dest):
    """Read counts without disclosing any cases to a reviewer."""
    expected = load(dest / "manifest.json")["jobs"]
    counts = Counter(expected=sum(expected.values()))
    for path in dest.glob("*/*/archive/archive.sqlite"):
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            for (record,) in db.execute("SELECT record FROM jobs WHERE wave > 1"):
                job = json.loads(record)
                counts["started"] += bool(job["started"])
                counts["self_formulated"] += bool(job["initial_analysis"])
                counts["compared"] += bool(job["sketch"])
                counts["committed"] += bool(job["proposal"])
                counts["calls"] += job["usage"].get("calls", 0)
                counts["checks"] += len(job["draft_checks"])
                counts["completed"] += job["status"] == "completed"
                counts["failed"] += job["status"] not in ("completed", "planned")
        finally:
            db.close()
    return dict(counts)


def resources(summary):
    profile = summary.get("synthetic_profile", {})
    params = summary.get("params_total")
    return {
        "parameters": params,
        "step_flops": profile.get("step_flops"),
        "batch": profile.get("batch"),
        "length": profile.get("length"),
        "weight_bytes_fp16": 2 * params if params else None,
    }


def audit(camp, job):
    """Compare accepted calls to stored artifacts without executing generated code."""
    plan = JobPlan(**job["plan"])
    worker = Worker(camp, None, plan)
    messages, tools = worker.initial_request()
    transcript = json.loads(camp.archive.get_bytes(job["transcript"]))
    if (
        transcript[:2] != messages
        or json.loads(camp.archive.get_bytes(job["tool_schema"])) != tools
        or job["messages"]
        or (worker.lineage == "restart" and job["retrievals"])
    ):
        raise ValueError("Unexpected messages, tools or access")
    calls = {}
    turn = 0
    accepted = {}
    for msg in transcript:
        if msg["role"] == "assistant":
            turn += 1
            calls = {call["id"]: call["function"] for call in msg.get("tool_calls", [])}
        if msg["role"] != "tool" or msg["content"].startswith("ERROR:"):
            continue
        fn = calls[msg["tool_call_id"]]
        name = fn["name"]
        if name not in ("record_analysis", "publish_sketch", "record_hypothesis", "submit_experiment"):
            continue
        if name in accepted:
            raise ValueError("Duplicate accepted phase")
        accepted[name] = (turn, json.loads(fn["arguments"]))
        if name == "record_analysis" and not msg["content"].startswith(lineage.reveal(worker)):
            raise ValueError("Mismatched inherited register")
    a, analysis = accepted["record_analysis"]
    s, sketch = accepted["publish_sketch"]
    h, hypothesis = accepted["record_hypothesis"]
    u, submission = accepted["submit_experiment"]
    cid = job["final_candidate_id"]
    if not (
        a < s < h <= u
        and len(analysis["items"]) == 7
        and job["initial_analysis"]
        == {"turn": a, "items": analysis["items"], "sketch_turn": s, "hypothesis_turn": h}
        and all(r["turn"] > a for r in job["retrievals"])
        and job["sketch"] == sketch
        and job["proposal"] == hypothesis
        and submission["research_record"] == job["space_report"]
        and submission["register_revision"] == camp.formulation_of(cid)[1]
    ):
        raise ValueError("Inconsistent independent analysis, sketch, commitment or submission")
    for target, candidate in (("main", cid), ("ablation", job["ablation_candidate_id"])):
        if not candidate:
            continue
        cand = camp.archive.get_candidate(candidate)
        exp = camp.archive.get_experiment(job["experiments"][candidate])
        if not (
            exp["device"] == "cpu"
            and exp["status"] == "checked"
            and not exp.get("checkpoints")
            and exp["evaluator_version"] == lineage.evaluator_version()
            and any(
                c["target"] == target
                and c["status"] == "checked"
                and c["bundle_hash"] == cand["bundle_hash"]
                and c["files"] == cand["files"]
                for c in job["draft_checks"]
            )
        ):
            raise ValueError("Submission does not match a passing CPU draft")
    return {"initial": a, "sketch": s, "proposal": h, "submission": u}


def collect(dest):
    study = lineage.verify(dest)
    cases = []
    for group, name in evolution.group_names(study["source"]).items():
        for arm in lineage.ARMS:
            with Campaign(name, root=dest / arm) as camp:
                last = lineage.LAST if arm == "evolve" else 2
                if int(camp._meta_get("next_wave")) != last + 1:
                    raise ValueError("Wait for all groups to finish")
                seen = {}
                for job in camp.jobs():
                    p = job["plan"]
                    wave = p["wave"]
                    slot = p["slot"]
                    cid = job["final_candidate_id"]
                    parent = p["research_parent_id"]
                    if parent != seen.get(slot, camp.seed_id) or job["status"] == "planned":
                        raise ValueError("Broken ancestry or unfinished job")
                    if job["status"] == "completed":
                        seen[slot] = cid
                    else:
                        cid = None
                    if arm == "restart" and wave == 1:
                        continue
                    turns = audit(camp, job) if cid and wave > 1 else None
                    src, recipe = _program(camp, parent)
                    child, new_recipe = _program(camp, cid) if cid else (None, None)
                    packet = {
                        "parent": src,
                        "parent_recipe": recipe,
                        "child": child,
                        "child_recipe": new_recipe,
                    }
                    info = {
                        "arm": arm if wave > 1 else "origin",
                        "branch": group + str(slot + 1),
                        "wave": wave,
                        "slot": slot,
                        "group": name,
                        "job": p["id"],
                        "role": p["role"],
                        "status": job["status"],
                        "error": job["error"],
                        "candidate": cid,
                        "parent": parent,
                        "source_hash": replay.digest([child, new_recipe]) if cid else None,
                        "parent_hash": replay.digest([src, recipe]),
                        "packet_hash": replay.digest(packet),
                        "transcript": job.get("transcript"),
                        "turns": turns,
                        "usage": job["usage"],
                        "response_models": job.get("response_models"),
                        "checks": len(job["draft_checks"]),
                        "check_status": Counter(c["status"] for c in job["draft_checks"]),
                        "ablation": job.get("ablation_candidate_id"),
                        "analysis": job.get("initial_analysis"),
                        "sketch": job.get("sketch"),
                        "proposal": job.get("proposal"),
                        "research_record": job.get("space_report"),
                        "retrievals": job["retrievals"],
                        "parent_register": camp.formulation_of(parent)[1],
                        "child_register": camp.formulation_of(cid)[1] if cid else None,
                        "resources": resources(job["summary"] or {}) if cid else {},
                    }
                    cases.append((info, packet))
    if Counter(r["arm"] for r, _ in cases) != {"evolve": 60, "restart": 12, "origin": 12}:
        raise ValueError("Incomplete study")
    return cases


def blind(dest):
    cases = collect(dest)
    seed = dest / "blind-seed.txt"
    if not seed.exists():
        seed.write_text(secrets.token_hex(32), encoding="ascii")
    random.Random(seed.read_text(encoding="ascii")).shuffle(cases)
    folder = dest / "blind"
    folder.mkdir(exist_ok=True)
    key = {}
    for n, (row, packet) in enumerate(cases, 1):
        case = f"{n:03d}"
        key[case] = row
        write_json(folder / f"{case}.json", packet)
        texts = [
            (packet[side] or "MISSING")
            + "\nrecipe = "
            + json.dumps(packet[side + "_recipe"], sort_keys=True)
            + "\n"
            for side in ("parent", "child")
        ]
        diff = difflib.unified_diff(
            *[v.splitlines(True) for v in texts], fromfile="parent", tofile="child", n=2
        )
        (folder / f"{case}.diff").write_text("".join(diff) or "No changes\n", encoding="utf-8", newline="\n")
    write_json(dest / "key.json", key)
    return Counter(x["status"] for x in key.values())


def dominates(first, second):
    """Lower measured parameter count and synthetic FLOPs are preferred on this projection only."""
    fields = ("parameters", "step_flops")
    return all(first[f] <= second[f] for f in fields) and any(first[f] < second[f] for f in fields)


def resource_summary(key):
    cohort = [r for r in key.values() if r["candidate"] and r["arm"] != "restart"]
    ready = [r for r in cohort if r["resources"].get("parameters") and r["resources"].get("step_flops")]
    if len({(r["resources"]["batch"], r["resources"]["length"]) for r in ready}) > 1:
        raise ValueError("Different probe settings")
    for row in key.values():
        row["frontier_at_wave"] = None
        if row["arm"] == "restart" or not row["resources"].get("step_flops"):
            continue
        row["frontier_at_wave"] = not any(
            prior["wave"] <= row["wave"] and dominates(prior["resources"], row["resources"])
            for prior in ready
        )


def read_states(path, key):
    """Each axis value is a mechanism label relative to the conventional decoder."""
    states = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            case = row["case"]
            if case in states or not row["family"] or not row["evidence"] or None in row:
                raise ValueError(f"Invalid review row {case}")
            state = {}
            for item in row["state"].split():
                axis, label = item.split("=")
                if axis not in AXES or not label or axis in state:
                    raise ValueError(f"Invalid axis or duplicate {case}")
                state[axis] = label
            if (row["family"] == "missing") != (key[case]["candidate"] is None):
                raise ValueError(f"Completion mismatch {case}")
            states[case] = (state, row["family"], row["evidence"])
    if states.keys() != key.keys():
        raise ValueError("Rate every case, including failures")
    return states


def distance(a, b):
    return sum(a.get(axis) != b.get(axis) for axis in AXES)


def analyze(key, ratings):
    resource_summary(key)
    ids = {
        (r["group"], r["candidate"]): case
        for case, r in key.items()
        if r["candidate"] and r["arm"] != "restart"
    }
    first = {r["branch"]: i for i, r in key.items() if r["arm"] == "origin"}
    for case, r in sorted(key.items(), key=lambda x: x[1]["wave"]):
        state, family, evidence = ratings[case]
        r.update(state=state, family=family, evidence=evidence)
        parent = ids[(r["group"], r["parent"])] if r["wave"] > 1 else None
        r["parent_case"] = parent
        r["chain"] = [*key[parent]["chain"], parent] if parent else []
        if not r["candidate"]:
            continue
        prev = ratings[parent][0] if parent else {}
        start = ratings[first[r["branch"]]][0]
        # Unseen by time, independent of whether this worker actually looked it up.
        earlier = [
            i
            for i, v in key.items()
            if v["candidate"]
            and v["arm"] != "restart"
            and v["wave"] < r["wave"]
            and (r["arm"] != "restart" or v["wave"] == 1)
        ]
        prior = [ratings[i][0] for i in earlier] + [{}]
        original_hash = key[first[r["branch"]]]["parent_hash"]
        r.update(
            seed_distance=len(state),
            parent_distance=distance(state, prev),
            origin_distance=distance(state, start),
            archive_distance=min(distance(state, v) for v in prior),
            exact_seed=r["source_hash"] == original_hash,
            exact_previous=[i for i in earlier if key[i]["source_hash"] == r["source_hash"]],
            changed=sorted(k for k in AXES if state.get(k) != prev.get(k)),
            retained=sorted(k for k in prev if state.get(k) == prev[k]),
            restored=sorted(k for k in prev if k not in state),
            reappeared=sorted(
                k
                for k in state
                if prev.get(k) != state[k] and any(ratings[i][0].get(k) == state[k] for i in r["chain"][:-1])
            ),
            prior_states=[i for i in earlier if ratings[i][0] == state],
            prior_family=[i for i in earlier if ratings[i][1] == family],
            concurrent_family=[
                i
                for i, v in key.items()
                if i != case and v["wave"] == r["wave"] and v["arm"] == r["arm"] and ratings[i][1] == family
            ],
        )
        r["resource_recoveries"] = {}
        for field in ("parameters", "step_flops"):
            seq = [key[i]["resources"].get(field) for i in r["chain"]] + [r["resources"].get(field)]
            if all(seq):
                r["resource_recoveries"][field] = [
                    r["chain"][i]
                    for i in range(1, len(seq) - 1)
                    if seq[i] > seq[i - 1] and seq[-1] <= seq[i - 1] and min(seq[i:-1]) > seq[i - 1]
                ]
    return key


def write_readings(dest, key):
    """One row per new job. Keep agent statements separate from the code rating."""
    with (dest / "readings.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "case",
                "branch",
                "arm",
                "wave",
                "role",
                "status",
                "parent_case",
                *(f"reading_{n}" for n in range(1, 8)),
                "comparison",
                "assumption",
                "root_action",
                "proposed_change",
                "reviewer_evidence",
                "new_question",
                "follow_up",
                "tradeoff",
                "memory_estimate",
                "child_register",
            ]
        )
        for case, r in sorted(
            key.items(), key=lambda p: (p[1]["branch"], p[1]["arm"], p[1]["wave"])
        ):
            if r["arm"] == "origin":
                continue
            analysis, sketch = r["analysis"] or {}, r["sketch"] or {}
            proposal, record = r["proposal"] or {}, r["research_record"] or {}
            cells = [
                case,
                r["branch"],
                r["arm"],
                r["wave"],
                r["role"],
                r["status"],
                r["parent_case"],
                *(analysis.get("items") or [""] * 7),
                sketch.get("comparison"),
                sketch.get("assumption"),
                proposal.get("root_action"),
                proposal.get("change"),
                r["evidence"],
                record.get("new_question"),
                record.get("follow_up"),
                record.get("tradeoff"),
                record.get("memory_estimate"),
                r["child_register"],
            ]
            writer.writerow(
                " ".join(str(v).split()) if v is not None else "" for v in cells
            )


def report(dest, path):
    key = load(dest / "key.json")
    for case, row in key.items():
        if replay.digest(load(dest / "blind" / f"{case}.json")) != row["packet_hash"]:
            raise ValueError("Source pair changed")
    analyze(key, read_states(path, key))
    write_json(dest / "trajectories.json", key)
    write_readings(dest, key)
    fields = [
        "case",
        "branch",
        "wave",
        "arm",
        "role",
        "status",
        "parent_case",
        "family",
        "evidence",
        "state",
        "seed_distance",
        "parent_distance",
        "origin_distance",
        "archive_distance",
        "changed",
        "retained",
        "restored",
        "reappeared",
        "prior_states",
        "prior_family",
        "concurrent_family",
        "exact_seed",
        "exact_previous",
        "parameters",
        "step_flops",
        "frontier_at_wave",
        "resource_recoveries",
        "calls",
        "checks",
    ]
    with (dest / "trajectories.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for i, r in sorted(
            key.items(), key=lambda pair: (pair[1]["branch"], pair[1]["wave"], pair[1]["arm"])
        ):
            flat = dict(r, case=i, calls=r["usage"].get("calls", 0), **r["resources"])
            writer.writerow(
                {
                    k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                    for k, v in flat.items()
                }
            )
    return dest / "trajectories.tsv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    parser.add_argument("ratings", nargs="?", type=Path)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    base = replay.folder(args.study)
    if args.status:
        print(json.dumps(status(base), indent=2))
    else:
        print(report(base, args.ratings) if args.ratings else blind(base))
