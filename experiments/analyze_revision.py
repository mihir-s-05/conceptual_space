"""Join the December pilot's fixed case judgments to its separately exported key."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from cspace.agents.replay import ARMS, folder

HERE = Path(__file__).resolve().parents[1]
RATINGS = HERE / "docs" / "revision" / "ratings.csv"


def analyze(dest):
    key = json.loads((dest / "key.json").read_text(encoding="utf-8"))
    with RATINGS.open(encoding="utf-8", newline="") as stream:
        ratings = {row["case"]: row for row in csv.DictReader(stream)}
    if len(key) != 24 or len(ratings) != 24 or set(ratings) != {case[:4] for case in key}:
        raise ValueError("These ratings apply only to the completed December study")
    pairs = defaultdict(dict)
    counts = {arm: Counter() for arm in ARMS}
    for case, job in key.items():
        rating = ratings[case[:4]]
        arm = job["arm"]
        pair = (job["group"], job["job"])
        if arm in pairs[pair] or not job["request_verified"] or job["status"] != "completed":
            raise ValueError(f"Missing, duplicate or unverified proposal for {pair}")
        obs = job["observations"]
        abl = obs.get("ablation", {})
        if obs["status"] != "checked":
            raise ValueError("Expected CPU-checked submissions")
        row = {
            "case": case,
            "group": pair[0],
            "job": pair[1],
            "parent": job["parent"],
            "arm": arm,
            "candidate": job["candidate"],
            "agent_root_action": job["root_action"],
            "parameters": obs["params_total"],
            "step_flops": obs["synthetic_profile"]["step_flops"],
            "control_step_flops": abl.get("synthetic_profile", {}).get("step_flops"),
            "transcript": f"{arm}/{pair[0]}/transcripts/{pair[1]}.txt",
            "additional": bool(rating["new_axis"]),
            "restored": bool(rating["restored_axis"]),
            "replaced": bool(int(rating["replaces_requirement"])),
            "removed": bool(int(rating["removes_operation"])),
            "simplified": bool(int(rating["simpler"])),
            "specific_obstacle": rating["obstacle"] == "new",
            **{k: v for k, v in rating.items() if k != "case"},
        }
        pairs[pair][arm] = row
        counts[arm].update(
            {
                "jobs": 1,
                "calls": job["usage"]["calls"],
                "checks": job["checks"],
                "checked_controls": int(abl.get("status") == "checked"),
                rating["prior_art"]: 1,
            }
        )
    outcomes = {}
    for metric in ("additional", "restored", "replaced", "removed", "simplified", "specific_obstacle"):
        table = Counter()
        for pair in pairs.values():
            a, b = [pair[arm] for arm in ARMS]
            if a["parent"] != b["parent"]:
                raise ValueError("Mismatched parent")
            table[
                ("both" if b[metric] else "cumulative_only")
                if a[metric]
                else ("open_only" if b[metric] else "neither")
            ] += 1
            for arm in ARMS:
                counts[arm][metric] += int(pair[arm][metric])
        outcomes[metric] = table
    summary = {"totals": counts, "pairs": outcomes}
    (dest / "outcomes.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (dest / "outcomes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        for _, pair in sorted(pairs.items()):
            writer.writerows(pair[arm] for arm in ARMS)
    return summary


if __name__ == "__main__":
    print(json.dumps(analyze(folder("revision-20261212")), indent=2))
