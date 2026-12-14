"""Masked assessment and selection for the paired depth pilot."""

import csv
import json
import random
import secrets

from cspace.agents.campaign import Campaign
from cspace.agents.replay import digest
from experiments import depth_pilot as pilot
from experiments.formalization_review import _accepted_turns, _program
from experiments.inheritance import load, save
from experiments.inheritance_review import audit, masked_programs

COLUMNS = ["case", "fact", "recognition", "uptake", "test", "operation", "mechanism", "opening", "evidence"]


def export(dest):
    parents = load(dest / "parents.json")
    out = dest / "masked"
    out.mkdir(exist_ok=True)
    seed = dest / "review-seed.txt"
    if not seed.exists():
        seed.write_text(secrets.token_hex(32), encoding="ascii")
    order = load(dest / "manifest.json")["jobs"]
    random.Random(seed.read_text(encoding="ascii")).shuffle(order)
    key = {}
    for i, row in enumerate(order, 1):
        case = f"{i:02}"
        parent = parents[row["branch"]]
        with Campaign(row["name"], root=dest / "jobs") as camp:
            (job,) = camp.jobs()
            audit(camp, row, job)
            done = job["status"] == "completed"
            packet = {"root": parent["root"], "status": job["status"], "question": parent["question"]}
            if done:
                messages = json.loads(camp.archive.get_bytes(job["transcript"]))
                _, args = _accepted_turns(messages)["record_analysis"]
                code, diff = masked_programs(camp, job)
                cid = job["final_candidate_id"]
                ctrl = job["ablation_candidate_id"]
                packet.update(
                    diagnosis=args["diagnosis"],
                    witness=args["witness"],
                    proposal=job["proposal"],
                    report=job["space_report"],
                    cost=pilot.cost(camp.archive.get_experiment(job["experiments"][cid])),
                    parent_cost=pilot.cost(camp.control()),
                    reference=parent["ref"]["code"],
                    reference_cost=parent["ref"]["cost"],
                    ablation=_program(camp, ctrl)[0] if ctrl else None,
                    **code,
                )
                (out / f"{case}.diff").write_text(diff, encoding="utf-8", newline="\n")
            save(out / f"{case}.json", packet)
            key[case] = {
                "name": row["name"],
                "branch": row["branch"],
                "arm": row["arm"],
                "candidate": job["final_candidate_id"],
                "packet": digest(packet),
            }
    save(dest / "key.json", key)
    print("Audited", len(key), "jobs. Masked packets in", out, flush=True)


def frontier(entries):
    def axes(r):
        return r["fact"], r["uptake"], r["test"], -r["params"], -r["flops"]

    def dominates(a, b):
        return axes(a) != axes(b) and all(x >= y for x, y in zip(axes(a), axes(b)))

    return [r for r in entries if not any(dominates(other, r) for other in entries)]


def select(entries):
    if not entries:
        return []
    first = min(
        frontier(entries),
        key=lambda r: (-r["fact"], -r["uptake"], -r["test"], r["flops"], r["params"], r["case"]),
    )
    others = [r for r in entries if r["case"] != first["case"]]
    if not others:
        return [first]
    different = [
        r for r in others if r["mechanism"] != first["mechanism"] and r["identity"] != first["identity"]
    ]
    second = min(
        different or others,
        key=lambda r: (
            -r["fact"],
            -r["opening"],
            r["operation"] != "transformation",
            -r["test"],
            r["flops"],
            r["params"],
            r["case"],
        ),
    )
    return [first, second]


def ratings(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != COLUMNS:
            raise ValueError(COLUMNS)
        rows = list(reader)
    result = {}
    for r in rows:
        k = r["case"]
        if k in result or None in r or not all(v and v.strip() for v in r.values()):
            raise ValueError(f"Invalid rating {k}")
        if r["operation"] not in ("transformation", "restoration", "repair", "tuning", "unchanged"):
            raise ValueError(k)
        for field in ("fact", "recognition", "uptake", "test", "opening"):
            r[field] = int(r[field])
            if not 0 <= r[field] <= (2 if field in ("test", "opening") else 1):
                raise ValueError(k)
        result[k] = r
    return result


def advance(dest):
    scores = ratings(dest / "ratings.tsv")
    key = load(dest / "key.json")
    parents = load(dest / "parents.json")
    if set(scores) != {k for k, v in key.items() if v["candidate"]}:
        raise ValueError("Score exactly the completed attempts")
    packets = {}
    for k, r in scores.items():
        p = load(dest / "masked" / f"{k}.json")
        if key[k]["packet"] != digest(p):
            raise ValueError("Changed packet")
        packets[k] = p
        r.update(root=p["root"], identity=digest([p["child"], p["child_recipe"]]), **p["cost"])
    survivors = {}
    selected = {}
    for root in pilot.REFERENCE:
        group = [r for r in scores.values() if r["root"] == root]
        choices = select(group)
        selected[root] = {
            "frontier": sorted(r["case"] for r in frontier(group)),
            "seats": [r["case"] for r in choices],
        }
        for i in range(2):
            branch = f"{root}-{i + 1}"
            if i >= len(choices):
                survivors[branch] = parents[branch]
                continue
            k = choices[i]["case"]
            p = packets[k]
            prev = parents[key[k]["branch"]]
            survivors[branch] = dict(
                prev,
                source=key[k]["candidate"],
                code=p["child"],
                recipe=p["child_recipe"],
                question=p["report"]["new_question"],
                prior_job=key[k]["name"],
            )
    decision = {
        "scores": digest(scores),
        "key": digest(key),
        "selection": selected,
        "survivors": digest(survivors),
    }
    if (dest / "decision.json").exists() and load(dest / "decision.json") != decision:
        raise ValueError("Selection already locked")
    save(dest / "decision.json", decision)
    save(dest / "survivors.json", survivors)
    print(json.dumps(selected))
