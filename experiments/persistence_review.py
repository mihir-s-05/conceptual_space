"""Blind program, comparison and question assessments for paired longitudinal trials."""

import argparse
import json
import random
import secrets
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from filelock import FileLock

from cspace.agents.replay import digest, folder
from experiments import persistence as study
from experiments import replication_review as review
from experiments.inheritance import load, save

CONTROL = """Assess experimental isolation from the committed mechanism and cleaned diffs.
Does either the immediate parent or an implemented ablation isolate the effect of the stated
mechanism in the main program? Require a distinct active computation, a relevant contrast and
no independent change that could readily account for the effect. Necessary implementation
consequences of the intended change are allowed. A missing ablation is fine if the immediate
parent is already a clean test. Merely naming a proposed control does not implement it.
Do not require training results or claim utility. A change of cost intrinsic to an operation
does not alone disqualify it. A separate width, capacity, optimizer or routing change is a
confound unless itself the sole target. Choose parent, ablation or both when the indicated
comparison(s) qualify, neither when neither qualifies, uncertain when evidence is insufficient.
Identify the exact comparison and the reason in one short sentence."""
OPTIONS = ["parent", "ablation", "both", "neither", "uncertain"]
KINDS = ("programs", "questions", "comparison")


def masked(p):
    parts = review.views(p)
    comp = None
    if p["status"] == "completed":
        candidate = p["ablation"]
        comp = {
            "mechanism": p["proposal"]["mechanism"],
            "prediction": p["proposal"]["prediction"],
            "control": p["proposal"]["control"],
            "parent_to_main": parts["programs"],
            "main_to_ablation": review.diff(
                {
                    "parent": p["child"],
                    "recipe": p["child_recipe"],
                    "child": candidate,
                    "child_recipe": p["child_recipe"],
                }
            )
            if candidate
            else None,
        }
    return {**parts, "comparison": comp}


def classify(client, kind, packet):
    if kind != "comparison":
        return review.classify(client, kind, packet)
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["label", "evidence"],
        "properties": {"label": {"type": "string", "enum": OPTIONS}, "evidence": {"type": "string"}},
    }
    response = client.responses.create(
        model=review.MODEL,
        reasoning={"effort": "high"},
        store=False,
        max_output_tokens=5000,
        instructions=review.INSTRUCTIONS + CONTROL,
        input=json.dumps(packet, ensure_ascii=False),
        text={"format": {"type": "json_schema", "name": "comparison", "strict": True, "schema": schema}},
    )
    if response.model != review.MODEL or response.status != "completed" or not response.usage:
        raise ValueError("Incomplete comparison")
    return {
        "rating": json.loads(response.output_text),
        "response": response.id,
        "usage": response.usage.model_dump(mode="json"),
    }


def grade(dest, inputs, client):
    cache = dest / "review"
    cache.mkdir(exist_ok=True)
    spec = {"base": review.dict_payload(), "comparison": CONTROL, "options": OPTIONS}
    review.freeze(cache / "protocol.json", spec)
    seed = cache / "seed.txt"
    if not seed.exists():
        seed.write_text(secrets.token_hex(32), encoding="ascii")
    links, jobs = {}, {}
    for kind in KINDS:
        order = sorted(inputs)
        random.Random(seed.read_text(encoding="ascii") + kind).shuffle(order)
        directory = cache / kind
        directory.mkdir(exist_ok=True)
        for i, name in enumerate(order, 1):
            payload = inputs[name][kind]
            code = f"{i:03d}"
            key = digest([spec, kind, payload])
            review.freeze(directory / f"{code}.json", payload)
            links.setdefault(name, {})[kind] = (code, key)
            jobs[key] = (kind, payload)
    review.freeze(cache / "link.json", json.loads(json.dumps(links)))

    def one(key):
        kind, payload = jobs[key]
        path = cache / (key + ".json")
        if not path.exists():
            if payload is None:
                answer = {"rating": {"label": "missing", "evidence": "No submission."}}
            elif client is None:
                raise ValueError("Missing cached grade")
            else:
                answer = classify(client, kind, payload)
            review.freeze(path, {"input_hash": key, **answer})
        result = load(path)
        label = result["rating"]["label"]
        allowed = review.LABELS.get(kind, OPTIONS) if payload is not None else ["missing"]
        if result["input_hash"] != key or label not in allowed or not result["rating"]["evidence"].strip():
            raise ValueError("Invalid grade")
        return key, result["rating"]

    with ThreadPoolExecutor(6) as pool:
        ratings = dict(pool.map(one, jobs))
    return {
        name: {kind: {"case": cid, **ratings[key]} for kind, (cid, key) in refs.items()}
        for name, refs in links.items()
    }


def direction(before, after):
    if 100 * max(before, after) <= 101 * min(before, after):
        return "tied"
    return "higher" if after > before else "lower"


def paired_outcomes(records):
    rows = []
    seen = {}
    for step, row, p, grades in records:
        root, arm = row["root"], row["arm"]
        operation = grades["programs"]["label"]
        control = grades["comparison"]["label"]
        answered = grades["questions"]["label"]
        done = p["status"] == "completed"
        tested = done and operation == "transformation" and control in OPTIONS[:3]
        plausible = done and operation in ("uncertain", "transformation") and control != "neither"
        item = {
            "root": root,
            "step": step,
            "arm": arm,
            "status": p["status"],
            "operation": operation,
            "isolation": control,
            "uptake": answered,
            "tested": int(tested),
            "upper": int(plausible),
            "returned": None,
            "ablation": int(bool(p.get("ablation"))),
        }
        lineage = seen.setdefault((root, arm), set())
        for measure in ("flops", "params"):
            actual = direction(p["parent_cost"][measure], p["cost"][measure]) if done else None
            predicted = p["proposal"]["predict_" + measure] if done else None
            item.update(
                {
                    measure: p["cost"][measure] if done else None,
                    "predicted_" + measure: predicted,
                    "actual_" + measure: actual,
                    "hit_" + measure: int(actual == predicted) if done else None,
                }
            )
        for kind, grade in grades.items():
            item[kind + "_id"] = grade["case"]
            item[kind + "_evidence"] = " ".join(grade["evidence"].split())
        if done:
            lineage.add(digest([p["parent"], p["recipe"]]))
            child = digest([p["child"], p["child_recipe"]])
            item["returned"] = int(child in lineage)
            lineage.add(child)
        rows.append(item)
    return rows


def summarize(rows):
    expected = {(s, r, a) for s in study.STEPS for r in study.ROOTS for a in study.ARMS}
    if len(rows) != len(expected) or expected != {(r["step"], r["root"], r["arm"]) for r in rows}:
        raise ValueError("Missing paired trajectory")
    parents, arms = {}, {}
    for root in study.ROOTS:
        parents[root] = {
            a: sum(r["tested"] for r in rows if r["root"] == root and r["arm"] == a and r["step"] > 1)
            for a in study.ARMS
        }
    for arm in study.ARMS:
        group = [r for r in rows if r["arm"] == arm and r["step"] > 1]
        arms[arm] = dict(
            first_step=sum(r["tested"] for r in rows if r["arm"] == arm and r["step"] == 1),
            n=len(group),
            completed=sum(r["status"] == "completed" for r in group),
            ever=sum(p[arm] > 0 for p in parents.values()),
            operations=dict(Counter(r["operation"] for r in group)),
            isolation=dict(Counter(r["isolation"] for r in group)),
            uptake=dict(Counter(r["uptake"] for r in group)),
            **{
                field: sum(r[field] or 0 for r in group)
                for field in ["tested", "upper", "hit_flops", "hit_params", "returned", "ablation"]
            },
        )
    d = [p["space"] - p["notes"] for p in parents.values()]
    wins, losses = sum(x > 0 for x in d), sum(x < 0 for x in d)
    n = arms["space"]["n"]
    gap = sum(d) / n
    bounds = [
        (arms["space"]["tested"] - arms["notes"]["upper"]) / n,
        (arms["space"]["upper"] - arms["notes"]["tested"]) / n,
    ]
    return {
        "parents": parents,
        "later_steps": arms,
        "space_minus_notes": gap,
        "unknown_bounds": bounds,
        "wins": wins,
        "ties": d.count(0),
        "losses": losses,
        "follow_up": bool(wins >= 4 and losses <= 1 and gap >= 0.20),
        "status": dict(Counter(r["status"] for r in rows)),
    }


def report(dest, client):
    packets = {}
    for step in study.STEPS:
        path = dest / f"round-{step}"
        for case, row in load(path / "key.json").items():
            packet = load(path / "masked" / f"{case}.json")
            if digest(packet) != row["packet"]:
                raise ValueError("Modified review packet")
            branch = row["branch"]
            parent = load(path / "parents.json")[branch]
            packets[row["name"]] = (step, {"root": parent["root"], "arm": row["arm"]}, packet)
    grades = grade(dest, {n: masked(p) for n, (_, _, p) in packets.items()}, client)
    rows = paired_outcomes([(*packets[n], grades[n]) for n in sorted(packets)])
    summary = summarize(rows)
    review.write_rows(dest / "cases.tsv", rows)
    save(dest / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["classify", "report"])
    parser.add_argument("study")
    args = parser.parse_args()
    dest = folder(args.study)
    source = folder(load(dest / "decision.json")["source"])
    study.run_study(dest, source, "audit")
    client = None
    if args.action == "classify":
        from openai import OpenAI

        client = OpenAI(max_retries=4, timeout=180)
    with FileLock(str(dest) + ".lock", timeout=0):
        report(dest, client)


if __name__ == "__main__":
    main()
