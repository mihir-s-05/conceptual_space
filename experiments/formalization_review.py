"""Blind export and paired analysis for the matched conceptual-space pilot.

Use as a module from the project root. Never run a submitted model during review.
"""

import argparse
import csv
import difflib
import json
import random
import secrets
from collections import Counter, defaultdict
from pathlib import Path

from cspace.agents import formalization, replay
from cspace.agents.campaign import Campaign
from cspace.hashing import sha256_file

AXES = {"tokens", "stream", "depth", "sharing", "memory", "ffn", "mixing", "other"}
LABELS = {"yes", "no", "uncertain", "missing"}
CONTRASTS = (("R", "N"), ("R", "P"), ("S", "N"), ("S", "R"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _program(camp, cid):
    files = camp.archive.get_candidate(cid)["files"]
    src = camp.archive.get_bytes(files["model.py"]).decode()
    recipe = (
        json.loads(camp.archive.get_bytes(files["train_config.json"])) if "train_config.json" in files else {}
    )
    return formalization.clean_source(src), recipe


def _accepted_turns(messages):
    pending = {}
    turn = 0
    accepted = {}
    for msg in messages:
        if msg["role"] == "assistant":
            turn += 1
            pending = {c["id"]: c["function"] for c in msg.get("tool_calls", [])}
        if msg["role"] != "tool":
            continue
        fn = pending.get(msg["tool_call_id"])
        if not fn or msg["content"].lstrip().startswith("ERROR:"):
            continue
        if fn["name"] in ("record_analysis", "record_hypothesis"):
            if fn["name"] in accepted:
                raise ValueError("Multiple accepted analysis or hypothesis records")
            accepted[fn["name"]] = (turn, json.loads(fn["arguments"]))
    return accepted


def _audit(camp, job, expected):
    """Verify the actual request, before-commit record and checked source of each submission."""
    done = job["status"] == "completed"
    if job["status"] == "planned":
        raise ValueError("Study still running")
    if job.get("retrievals") or job.get("messages"):
        raise ValueError("Unexpected archive or discussion access")
    messages = json.loads(camp.archive.get_bytes(job["transcript"])) if job.get("transcript") else []
    tools = json.loads(camp.archive.get_bytes(job["tool_schema"])) if job.get("tool_schema") else None
    verified = (
        replay.digest(messages[:2]) == expected["messages"] and replay.digest(tools) == expected["tools"]
    )
    if (messages or done) and not verified:
        raise ValueError("Request mismatch")
    analysis = job.get("initial_analysis")
    accepted = _accepted_turns(messages)
    if done:
        a, items = accepted["record_analysis"]
        h, proposal = accepted["record_hypothesis"]
        if not (
            a < h
            and items["items"] == analysis["items"]
            and len(items["items"]) == 7
            and a == analysis["turn"]
            and proposal == job["proposal"]
        ):
            raise ValueError("Analysis or commitment timing mismatch")
    for target, cid in (("main", job["final_candidate_id"]), ("ablation", job["ablation_candidate_id"])):
        if not done or not cid:
            continue
        cand = camp.archive.get_candidate(cid)
        if not any(
            chk["target"] == target
            and chk["status"] == "checked"
            and chk["bundle_hash"] == cand["bundle_hash"]
            and chk["files"] == cand["files"]
            for chk in job["draft_checks"]
        ):
            raise ValueError(f"Unverified {target} draft")
        for h in cand["files"].values():
            camp.archive.get_bytes(h)
        exp = camp.archive.get_experiment(job["experiments"][cid])
        if (
            exp["status"] != "checked"
            or exp.get("device") != "cpu"
            or exp.get("evaluator_version") != formalization.evaluator_version()
            or exp.get("checkpoints")
        ):
            raise ValueError("Unexpected evaluation evidence")
    if done and not job["final_candidate_id"]:
        raise ValueError("Missing checked implementation")
    return {
        "verified": verified,
        "analysis_turn": accepted.get("record_analysis", (None,))[0],
        "hypothesis_turn": accepted.get("record_hypothesis", (None,))[0],
        "models": job.get("response_models"),
        "usage": job["usage"],
        "checks": len(job["draft_checks"]),
        "status": job["status"],
        "candidate": job["final_candidate_id"],
        "ablation": job["ablation_candidate_id"],
        "transcript": job.get("transcript"),
        "observations": job.get("summary"),
    }


def blind(dest):
    study = formalization.verify(dest)
    seed_file = dest / "shuffle-seed.txt"
    if not seed_file.exists():
        seed_file.write_text(secrets.token_hex(32), encoding="ascii")
    order = list(range(1, len(study["jobs"]) + 1))
    random.Random(seed_file.read_text(encoding="ascii")).shuffle(order)
    key = {}
    packets = {}
    for i, expected in zip(order, study["jobs"], strict=True):
        case = f"{i:03d}"
        arm, group = expected["arm"], expected["group"]
        with Campaign(group, root=dest / arm) as camp:
            job = next(j for j in camp.jobs() if j["plan"]["id"] == expected["job"])
            info = _audit(camp, job, expected)
            parent, recipe = _program(camp, expected["parent"])
            code, new_recipe = (
                _program(camp, info["candidate"]) if info["status"] == "completed" else (None, None)
            )
            packets[case] = {
                "parent": parent,
                "parent_recipe": recipe,
                "child": code,
                "child_recipe": new_recipe,
            }
            key[case] = dict(
                expected,
                **info,
                analysis=job.get("initial_analysis"),
                proposal=job.get("proposal"),
                packet_hash=replay.digest(packets[case]),
            )
    # Write in opaque order, including mtimes, rather than treatment order.
    out = dest / "blind"
    out.mkdir(exist_ok=True)
    for case, data in sorted(packets.items()):
        write_json(out / f"{case}.json", data)
        parts = []
        for label in ("parent", "child"):
            parts.append(
                (
                    (data[label] or "MISSING")
                    + "\nrecipe = "
                    + json.dumps(data[label + "_recipe"], sort_keys=True)
                    + "\n"
                ).splitlines(keepends=True)
            )
        patch = "".join(difflib.unified_diff(*parts, fromfile="parent", tofile="child", n=2))
        (out / f"{case}.diff").write_text(patch or "No changes\n", encoding="utf-8", newline="\n")
    write_json(dest / "key.json", key)
    return Counter(row["status"] for row in key.values())


def read_ratings(path, cases):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            case = row["case"]
            axes = set(row["axes"].split("+")) if row["axes"] else set()
            if (
                case in rows
                or row["verdict"] not in LABELS
                or axes - AXES
                or (row["verdict"] == "yes" and not axes)
                or (row["verdict"] in ("no", "missing") and axes)
                or None in row
                or not row["family"]
                or not row["evidence"]
            ):
                raise ValueError(f"Invalid rating {case}")
            rows[case] = row
    if set(rows) != set(cases):
        raise ValueError(f"Case mismatch {set(cases) ^ set(rows)}")
    return rows


def agreement(a, b):
    """Binary primary endpoint. Uncertain and missing both score zero."""
    n = len(a)
    cells = Counter((a[i]["verdict"] == "yes", b[i]["verdict"] == "yes") for i in a)
    same = cells[True, True] + cells[False, False]
    expected = (
        sum(
            sum(cells[y, x] for x in (True, False)) * sum(cells[x, y] for x in (True, False))
            for y in (True, False)
        )
        / n**2
    )
    kappa = (same / n - expected) / (1 - expected) if expected < 1 else None
    return {
        "n": n,
        "same": same,
        "kappa": kappa,
        "discordant": [i for i in sorted(a) if (a[i]["verdict"] == "yes") != (b[i]["verdict"] == "yes")],
    }


def summarize(key, ratings):
    pairs = defaultdict(dict)
    totals = {}
    for arm in formalization.ARMS:
        rows = [case for case, meta in key.items() if meta["arm"] == arm]
        families = Counter()
        axes = Counter()
        stats = Counter()
        for case in rows:
            row, meta = ratings[case], key[case]
            if (meta["status"] != "completed") != (row["verdict"] == "missing"):
                raise ValueError("Incorrect completion judgment")
            if arm in pairs[meta["parent"]]:
                raise ValueError("Repeated parent")
            yes = row["verdict"] == "yes"
            pairs[meta["parent"]][arm] = yes
            stats["success"] += yes
            stats["inclusive"] += row["verdict"] in ("yes", "uncertain")
            stats["strict"] += yes and bool(set(row["axes"].split("+")) & (AXES - {"other"}))
            stats["calls"] += meta["usage"].get("calls", 0)
            stats["checks"] += meta["checks"]
            stats["ablations"] += bool(meta.get("ablation"))
            if meta["status"] == "completed":
                families[row["family"]] += 1
            if yes:
                axes.update(set(row["axes"].split("+")))
        totals[arm] = dict(
            stats,
            n=len(rows),
            family_counts=families,
            axis_counts=axes,
            families=len(families),
            largest=max(families.values(), default=0),
        )
    contrasts = {}
    for first, second in CONTRASTS:
        counts = Counter(
            ("both" if p[second] else "first_only")
            if p[first]
            else ("second_only" if p[second] else "neither")
            for p in pairs.values()
        )
        contrasts[first + "-" + second] = dict(
            counts, difference=counts["first_only"] - counts["second_only"]
        )
    return {"totals": totals, "contrasts": contrasts}


def export_ledger(key, path):
    """Release the pairing and denominators without releasing model transcripts."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "case",
                "arm",
                "parent",
                "implementation",
                "status",
                "calls",
                "checks",
                "ablation",
                "analysis_turn",
                "hypothesis_turn",
                "common",
                "packet_hash",
            ]
        )
        for case, row in sorted(key.items()):
            writer.writerow(
                [
                    case,
                    row["arm"],
                    row["parent"],
                    row["implementation"],
                    row["status"],
                    row["usage"].get("calls", 0),
                    row["checks"],
                    row["ablation"],
                    row["analysis_turn"],
                    row["hypothesis_turn"],
                    row["common"],
                    row["packet_hash"],
                ]
            )


def from_ledger(path):
    key = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            case = row.pop("case")
            if case in key:
                raise ValueError("Repeated case")
            row["usage"] = {"calls": int(row.pop("calls"))}
            row["checks"] = int(row["checks"])
            key[case] = row
    return key


def analyze(key, paths):
    parents = defaultdict(list)
    for row in key.values():
        parents[row["parent"]].append(row)
    if len(parents) != 12 or any(
        sorted(item["arm"] for item in group) != sorted(formalization.ARMS)
        or len({(item["implementation"], item["common"]) for item in group}) != 1
        for group in parents.values()
    ):
        raise ValueError("Expected four matched arms on each of twelve parents")
    ratings = [read_ratings(path, key) for path in paths]
    result = {
        "ratings": [
            dict(file=path.name, hash=sha256_file(path), **summarize(key, rows))
            for rows, path in zip(ratings, paths, strict=True)
        ]
    }
    if len(paths) >= 2:
        result["agreement"] = agreement(*ratings[:2])
    return result


def report(dest, paths, *, export=None):
    key = load(dest / "key.json")
    for case, row in key.items():
        if replay.digest(load(dest / "blind" / f"{case}.json")) != row["packet_hash"]:
            raise ValueError("Blind packet changed")
    result = analyze(key, paths)
    if export:
        export_ledger(key, export)
    write_json(dest / "outcomes.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", help="Study name, or the exported TSV path with --ledger")
    parser.add_argument("ratings", nargs="*", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path, help="Export pairing after the blind review")
    mode.add_argument("--ledger", action="store_true", help="Recalculate from an exported pairing")
    args = parser.parse_args()
    if (args.export or args.ledger) and not args.ratings:
        parser.error("Rating files required")
    if args.ledger:
        print(json.dumps(analyze(from_ledger(Path(args.study)), args.ratings), indent=2))
    elif args.ratings:
        print(json.dumps(report(replay.folder(args.study), args.ratings, export=args.export), indent=2))
    else:
        print(blind(replay.folder(args.study)))
