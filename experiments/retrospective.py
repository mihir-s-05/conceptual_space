"""Offline post-hoc audit of the frozen corpus through steering. Never loads model code."""

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

from experiments.mechanism_catalog import ARCH, DOC, blob, program, read, table

LATEST = {"coverage": "coverage-20261214", "steering": "steering-20261215"}


def outcomes(row):
    pair = {row["terra_operation"], row["opus_operation"]}
    return {
        "rule_change": pair <= {"transformation", "restoration"},
        "restored": pair == {"restoration"},
        "disputed_direction": pair == {"transformation", "restoration"},
        "controlled": bool(int(row["controlled_change"])),
        "new_to_project": bool(int(row["primary"])),
    }


def contrasts(rows):
    """Pair lesson variants within parent, disclosure condition and draw."""
    pairs = defaultdict(dict)
    for row in rows:
        lesson, disclosure = row["arm"].split("-")
        pair = pairs[row["root"], disclosure, row["draw"]]
        if lesson in pair:
            raise ValueError("Duplicate lesson assignment")
        pair[lesson] = outcomes(row)
    if not pairs or any(set(p) != {"space", "notes"} for p in pairs.values()):
        raise ValueError("Unmatched assignment")
    stats = {}
    for metric in next(iter(pairs.values()))["space"]:
        by_root = defaultdict(Counter)
        discordant = Counter()
        for (root, _, _), p in pairs.items():
            a, b = p["space"][metric], p["notes"][metric]
            by_root[root].update(space=a, notes=b, pairs=1)
            discordant[a - b] += 1
        wins, losses = discordant[1], discordant[-1]
        n = wins + losses
        tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
        stats[metric] = dict(
            space=sum(c["space"] for c in by_root.values()),
            notes=sum(c["notes"] for c in by_root.values()),
            pairs=len(pairs), by_root=dict(by_root), space_only=wins, notes_only=losses,
            exploratory_p_two_sided=min(1.0, 2 * tail),
        )
    return stats


def steering_cells(rows):
    labels = {"inversion", "ownership", "cardinality", "removal"}
    cells = defaultdict(Counter)
    for row in rows:
        if row["arm"] in labels:
            cells[row["root"]][row["sketch"]] += 1
    return {root: {k: counts[k] for k in sorted(labels)} for root, counts in sorted(cells.items())}


def audit_archives(catalog, roots):
    """Check job identities, actual main measurements and draft content against each starting program."""
    folders = {ARCH / r["path"] for r in catalog}
    for name in LATEST.values():
        folders.update(p.parent.parent for p in (ARCH / "studies" / name / "jobs").glob("*/archive/archive.sqlite"))
    hashes = {r["parent"] for r in roots.values()}
    g5 = {r["parent"] for r in catalog if r["path"].startswith("studies/g6-inheritance-20261213/jobs/")}
    if len(g5) != 12 or len(hashes) != 6:
        raise ValueError("Unexpected starting-program catalog")
    pooled = hashes | {r["parent"] for r in catalog if r["dense_parent"] == "1"}
    seen, total, studies = set(), Counter(), defaultdict(Counter)
    for folder in sorted(folders):
        path = folder / "archive"
        objects = path / "objects"
        uri = (path / "archive.sqlite").resolve().as_uri() + "?mode=ro"
        name = folder.relative_to(ARCH).parts[1]
        with closing(sqlite3.connect(uri, uri=True)) as db:
            for (raw,) in db.execute("SELECT record FROM jobs ORDER BY id"):
                job = json.loads(raw)
                identity = job["started"], job["plan"]["id"], job.get("transcript")
                if not job["started"] or job["status"] == "planned" or identity in seen:
                    continue
                seen.add(identity)
                total[job["status"]] += 1
                total["calls"] += job["usage"].get("calls", 0)
                for key in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"):
                    total[key] += job["usage"].get(key, 0)
                total["compactions"] += len(job["usage"].get("compactions", []))
                checks = job.get("draft_checks", [])
                total["draft_checks"] += len(checks)
                total["checked"] += sum(x["status"] == "checked" for x in checks)
                if job["status"] != "completed":
                    continue
                cid = job["final_candidate_id"]
                result = json.loads(db.execute(
                    "SELECT record FROM experiments WHERE id=? AND candidate_id=?", (job["experiments"][cid], cid)
                ).fetchone()[0])
                total["with_training_checkpoints"] += bool(result.get("checkpoints"))
                pid = job["plan"]["research_parent_id"]
                parent = program(db, objects, pid)
                total["six_exact"] += parent.get("program") in hashes
                total["g5_exact"] += parent.get("program") in g5
                total["six_dense_pooled"] += parent.get("program") in pooled
                if name not in LATEST.values():
                    continue
                stats = studies[name]
                stats["completed"] += 1
                unused = result["checks"]["checks"]["unused_parameters"]
                stats["unused_warning"] += unused["passed"] is False
                files = json.loads(db.execute("SELECT record FROM candidates WHERE id=?", (pid,)).fetchone()[0])["files"]
                original = json.loads(blob(objects, files["train_config.json"])) if "train_config.json" in files else {}
                same = 0
                for check in checks:
                    draft = check["files"]
                    if draft["model.py"] != files["model.py"]:
                        continue
                    recipe = json.loads(blob(objects, draft["train_config.json"])) if "train_config.json" in draft else {}
                    if recipe == original:
                        same += 1
                        stats["via_" + check["target"]] += 1
                stats["jobs_with_parent_check"] += bool(same)
                stats["parent_checks"] += same
    parents = read(ARCH / "studies" / "handoff-20261214" / "parents.json")
    deltas = {
        name: {key: round(100 * (row["ref"]["cost"][key] / row["cost"][key] - 1), 2)
               for key in ("params", "flops")}
        for name, row in parents.items()
    }
    return {"total": total, "recent": dict(studies), "restoration_delta_pct": deltas}


def audit(local=False):
    coverage = table(DOC / "cases.tsv")
    steering = table(DOC.parent / "steering" / "cases.tsv")
    catalog = table(DOC / "catalog.tsv")
    roots = read(DOC / "roots.json")
    if (len(coverage), len(steering), len(catalog)) != (96, 108, 584):
        raise ValueError("This report describes the frozen December 2026 cohort")
    result = {"coverage": contrasts(coverage), "steering": steering_cells(steering)}
    if local:
        result["archives"] = audit_archives(catalog, roots)
        if len(catalog) + len(coverage) + len(steering) != sum(
            result["archives"]["total"][key] for key in ("completed", "agent_failure")
        ):
            raise ValueError("Archive cohort does not match the published case counts")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", action="store_true", help="also verify private local SQLite records")
    args = parser.parse_args()
    print(json.dumps(audit(args.archives), indent=2, sort_keys=True))
