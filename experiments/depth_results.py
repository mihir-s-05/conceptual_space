"""Audit paired depth selection after locking each round. Local archive and no provider calls."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from cspace.agents.replay import digest, folder
from experiments import depth_pilot as pilot
from experiments import depth_selection as selection
from experiments.inheritance import load, records

METRICS = ("fact", "recognition", "uptake", "controlled", "transformed", "specific_opening", "selected")


def report(base):
    expected = None
    jobs = []
    for wave in range(1, 4):
        dest = base / f"round-{wave}"
        pilot.verify(dest)
        parents = load(dest / "parents.json")
        if expected is None:
            origin = pilot.roots()
            expected = {f"{g}-{i}": p for g, p in origin.items() for i in (1, 2)}
        if parents != expected:
            raise ValueError("Selection to next-round parent mismatch")
        expected = load(dest / "survivors.json")
        locked = load(dest / "decision.json")
        key = load(dest / "key.json")
        if digest(expected) != locked["survivors"] or digest(key) != locked["key"]:
            raise ValueError("Modified seed set or case key")
        scores = selection.ratings(dest / "ratings.tsv")
        graded = {}
        jobs_by_name = {row["name"]: j for row, j in records(dest)}
        for case, k in key.items():
            packet = load(dest / "masked" / f"{case}.json")
            if digest(packet) != k["packet"]:
                raise ValueError("Modified packet")
            j = jobs_by_name[k["name"]]
            parent = parents[k["branch"]]
            root = parent["root"]
            result = locked["selection"][root]
            seat = result["seats"]
            r = scores.get(case, {})
            if (packet["status"] == "completed") != bool(r):
                raise ValueError("Missing score or scored failure")
            cost = packet.get("cost", {})
            if r:
                graded[case] = dict(
                    r, root=root, identity=digest([packet["child"], packet["child_recipe"]]), **cost
                )
            jobs.append(
                {
                    "round": wave,
                    "case": case,
                    "root": root,
                    "branch": k["branch"],
                    "arm": k["arm"],
                    "parent": parent["source"],
                    "candidate": k["candidate"],
                    "status": packet["status"],
                    "fact": r.get("fact", 0),
                    "recognition": r.get("recognition", 0),
                    "uptake": r.get("uptake", 0),
                    "test": r.get("test", 0),
                    "operation": r.get("operation", "missing"),
                    "mechanism": r.get("mechanism", "missing"),
                    "opening": r.get("opening", 0),
                    "controlled": int(r.get("test") == 2),
                    "transformed": int(r.get("operation") == "transformation"),
                    "specific_opening": int(r.get("opening") == 2),
                    "frontier": int(case in result["frontier"]),
                    "selected": int(case in seat),
                    "seat": ("investigation", "exploration")[seat.index(case)] if case in seat else "-",
                    "params": cost.get("params"),
                    "flops": cost.get("flops"),
                    "parent_params": packet.get("parent_cost", {}).get("params"),
                    "parent_flops": packet.get("parent_cost", {}).get("flops"),
                    "reference_flops": packet.get("reference_cost", {}).get("flops"),
                    "ablation": int(bool(j["ablation_candidate_id"])),
                    "checks": len(j["draft_checks"]),
                    "calls": j["usage"].get("calls", 0),
                    "evidence": r.get("evidence", "missing"),
                }
            )
        if digest(graded) != locked["scores"]:
            raise ValueError("Changed ratings")
        for root in pilot.REFERENCE:
            group = [r for r in graded.values() if r["root"] == root]
            if [r["case"] for r in selection.select(group)] != locked["selection"][root]["seats"]:
                raise ValueError("Different selected cases")
    return jobs


def summarize(rows):
    # The first two pairs per root are repeats. Average within that root first.
    units = defaultdict(lambda: defaultdict(list))
    for r in rows:
        units[r["round"], r["root"] if r["round"] == 1 else r["branch"]][r["arm"]].append(r)
    counts = Counter(r["arm"] for r in rows)
    result = {}
    for metric in METRICS:
        diffs = []
        for (rnd, _), u in units.items():
            size = 2 if rnd == 1 else 1
            if set(u) != {"S", "N"} or any(len(group) != size for group in u.values()):
                raise ValueError("Incomplete matched block")
            diffs.append((sum(r[metric] for r in u["S"]) - sum(r[metric] for r in u["N"])) / size)
        result[metric] = {
            "S": sum(r[metric] for r in rows if r["arm"] == "S"),
            "N": sum(r[metric] for r in rows if r["arm"] == "N"),
            "ahead": sum(d > 0 for d in diffs),
            "tied": diffs.count(0),
            "behind": sum(d < 0 for d in diffs),
        }
    return {"jobs": counts, "metrics": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    base = folder(args.study)
    jobs = report(base)
    out = args.out or base
    if not out.is_dir():
        raise ValueError("Output directory must exist")
    with (out / "cases.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=jobs[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(jobs)
    for stage in [(1,), (2, 3)]:
        print(stage, json.dumps(summarize([r for r in jobs if r["round"] in stage])))
    print("Seat counts", Counter((r["seat"], r["arm"]) for r in jobs))
    print("Checks", sum(r["checks"] for r in jobs), "Calls", sum(r["calls"] for r in jobs))


if __name__ == "__main__":
    main()
