"""Offline P3 adjudication, verification and paired estimates."""

import argparse
import json
import random
import re
from collections import Counter
from statistics import mean

from filelock import FileLock

from cspace.agents.campaign import Campaign
from cspace.agents.replay import digest, folder
from cspace.task import load_task
from experiments import harness, pressure_tasks, pressure_validation
from experiments import selection_review as review
from experiments import selection_study as study
from experiments.mechanism_catalog import table
from experiments.pressure_analysis import measurement
from experiments.pressure_review import freeze, sheet
from experiments.selection_study import ARMS, DEFAULTS, DOC, OPTIONS, RANKS

VIEWS = ("resolved", "terra", "hydrogen", "strict", "broader_defaults")
EXTRA = {"fork_bytes": {"grouped_kv"}, "step_flops": {"grouped_kv", "lexical_tying"}}
EXCLUDE = {"none", "uncertain", "missing"}
ENDPOINTS = ("breadth", "top", "menu_share", "assigned_outside", "matched", "realized", "yield")


def locked(base, ratings=DOC):
    out = base / "assessment"
    if not all((out / f"{r}-{v}.lock.json").exists() for r in review.REVIEWERS for v in review.VIEWS):
        raise ValueError("All four review locks required")
    return {r: {v: review.lock(base, r, v, ratings) for v in review.VIEWS} for r in review.REVIEWERS}


def conflicts(grades):
    for view in review.VIEWS:
        for case in review.ids():
            a, b = (grades[r][view][case] for r in review.REVIEWERS)
            for field in review.LABELS[view]:
                pair = a[field], b[field]
                if (
                    pair[0] != pair[1]
                    or "other" in pair
                    or (field == "integrity" and pair[0] in ("uncertain", "suspect"))
                ):
                    yield {"view": view, "case": case, "field": field, "terra": pair[0], "hydrogen": pair[1]}


def resolve(base, grades, ratings=DOC):
    """No assignment key, original menus or validation data are accessed here."""
    out = base / "assessment"
    template = [{**r, "resolution": "", "evidence": ""} for r in conflicts(grades)]
    path = ratings / "adjudication.tsv"
    if template and not path.exists():
        sheet(out / "adjudication-template.tsv", template)
        raise ValueError(f"Resolve {len(template)} masked fields using the template before unmasking")
    rows = table(path) if template else []
    resolved = {}
    for r, t in zip(rows, template, strict=True):
        k = r["view"], r["case"], r["field"]
        value = r["resolution"]
        labelled = r["view"] == "ideas" and re.fullmatch("other_[a-z0-9_]+", value)
        if (
            list(r) != list(t)
            or any(r[f] != v for f, v in t.items() if v)
            or not r["evidence"].strip()
            or any(c in r["evidence"] for c in "\t\n\r")
            or value == "other"
            or not (labelled or value in review.LABELS[r["view"]][r["field"]])
        ):
            raise ValueError(f"Invalid masked resolution {k}")
        resolved[k] = value
    freeze(out / "adjudication.lock.json", {"reviews": digest(grades), "rows": rows})
    return resolved


def decision(grades, resolved, view, case, field, method):
    a, b = (grades[r][view][case][field] for r in review.REVIEWERS)
    final = resolved.get((view, case, field), a)
    if method in review.REVIEWERS:
        answer = grades[method][view][case][field]
        return final if answer == "other" and final.startswith("other_") else answer
    if method == "strict" and (a != b or a == "other"):
        return "uncertain"
    return final


def decode(rows, key, grades, resolved, method):
    review.validate_order(rows, key)
    families = {r["name"]: {} for r in rows}
    for case, group in zip(review.ids(), key["ideas"], strict=True):
        for slot, (n, k) in zip(OPTIONS, group, strict=True):
            families[n][k] = decision(grades, resolved, "ideas", case, slot, method)
    decoded = {}
    for case, (n, order) in zip(review.ids(), key["code"], strict=True):

        def vote(f, case=case):
            return decision(grades, resolved, "code", case, f, method)

        decoded[n] = {
            "case": case,
            "menu": families[n],
            "matches": {k: vote(s) for s, k in zip(OPTIONS, order, strict=True)},
            "integrity": vote("integrity"),
            "control": vote("control"),
        }
    return decoded


def score(row, notes, labels, broader=False):
    metric, rank = row["metric"], row["rank"]
    defaults = DEFAULTS[metric] | (EXTRA.get(metric, set()) if broader else set())
    order = notes["ranking"] if notes else OPTIONS
    fam = [labels["menu"][k] for k in order]
    outside = [int(f not in defaults | EXCLUDE) for f in fam]
    match = [labels["matches"][k] for k in order]
    selected = rank - 1
    matched = int(match[selected] == "yes" and bool(notes))
    realized = int(matched and row["all_met"] and labels["integrity"] == "clear")
    return {
        **row,
        "case": labels["case"],
        "has_menu": int(bool(notes)),
        **{f"family_{i}": fam[i - 1] for i in RANKS},
        **{f"outside_{i}": outside[i - 1] for i in RANKS},
        "breadth": len(set(fam) - defaults - EXCLUDE),
        "top": outside[0],
        "menu_share": sum(outside) / 4,
        "mixed": int(any(outside) and any(f in defaults for f in fam)),
        "familiar_first": int(fam[0] in defaults),
        "assigned_family": fam[selected],
        "assigned_outside": outside[selected],
        "assigned_match": match[selected],
        "matched": matched,
        "realized": realized,
        "yield": realized * outside[selected],
        "other_matches": sum(m == "yes" for i, m in enumerate(match) if i != selected),
        "integrity": labels["integrity"],
        "control": labels["control"],
    }


def problem_record(job, events):
    """Index claims and diagnostics for manual inspection, without treating claims as measurements."""
    official = [e for e in events if e["type"] == "official" and not e["result"].startswith("ERROR")]
    submission = next((e["args"] for e in official if e["name"] == "submit_experiment"), {})
    tools = [
        {"event": i, "tool": e["toolName"], "id": e.get("toolCallId")}
        for i, e in enumerate(events)
        if e["type"] == "tool_execution_start" and e["toolName"] in ("edit", "write", "bash")
    ]
    return {
        "opening": job["initial_analysis"],
        "hypothesis": job["proposal"],
        "reported_problem": submission.get("problem"),
        "reported_evidence": submission.get("evidence"),
        "revision": submission.get("revision"),
        "trajectory": job["trajectory"],
        "tools": tools,
        "checks": [
            {k: c[k] for k in ("turn", "target", "status", "result", "files")} for c in job["draft_checks"]
        ],
    }


def collect(base, row, ledger, case):
    root = base / "packs" / row["metric"] / row["level"]
    with Campaign(row["name"], root=base / "jobs") as c:
        job, metrics = study.audit(base, row, c)
        events = json.loads(c.archive.get_bytes(job["trajectory"])) if job["trajectory"] else []
        freeze(base / "evidence" / f"{case}.json", problem_record(job, events))
        main = []
        control = []
        if job["status"] == "completed":
            for records, cid in [(main, job["final_candidate_id"]), (control, job["ablation_candidate_id"])]:
                if not cid:
                    continue
                bundle = c.archive.get_candidate(cid)["bundle_hash"]
                records.append(c.archive.get_experiment(job["experiments"][cid]))
                for i in range(len(pressure_tasks.VALIDATION)):
                    task = load_task(root / f"validation-{i}")
                    key = digest([bundle, task.task_hash])
                    record = harness.load(base / "validation" / f"{key}.json")
                    if digest(record) != ledger[key]:
                        raise ValueError("Changed validation receipt")
                    pressure_validation.check_record(record, bundle, task)
                    records.append(record)
        return (
            {
                **metrics,
                **measurement(main),
                "rank": row["rank"],
                "arm": row["arm"],
                "draw": row["draw"],
                "held_out": "|".join(r["status"] for r in main[1:]),
                "comparison_valid": measurement(control)["valid"] if control else None,
            },
            job["initial_analysis"],
        )


def totals(rows):
    mixed = [r for r in rows if r["mixed"]]
    return {
        "sessions": len(rows),
        **{
            field: sum(r[field] or 0 for r in rows)
            for field in (
                "completed",
                "has_menu",
                "all_met",
                "valid",
                "matched",
                "realized",
                "yield",
                "top",
                "familiar_first",
                "assigned_outside",
                "mixed",
                "failed_checks",
                "revisions",
                "checks",
                "calls",
                "prompt_tokens",
                "cached_tokens",
                "completion_tokens",
                "compactions",
            )
        },
        "mean_breadth": mean(r["breadth"] for r in rows),
        "menu_share": mean(r["menu_share"] for r in rows),
        "outside_by_rank": [sum(r[f"outside_{i}"] for r in rows) for i in RANKS],
        "mixed_outside_first": sum(r["top"] for r in mixed),
        "mixed_familiar_first": sum(r["familiar_first"] for r in mixed),
        "isolated": sum(r["control"] == "isolated" for r in rows),
        "families": dict(Counter(r[f"family_{i}"] for r in rows for i in RANKS)),
        "all_statuses": dict(Counter(r["status"] for r in rows)),
        "ranks": {
            str(i): {
                k: sum(r[k] for r in rows if r["rank"] == i)
                for k in ("has_menu", "assigned_outside", "matched", "realized", "yield")
            }
            for i in RANKS
        },
    }


def paired_sensitivity(differences, available):
    """Drop both members when either menu is missing, retaining equal weight per objective."""
    sizes = {task: len(idx) for task, idx in available.items()}
    if not all(sizes.values()):
        return {"pair_counts": sizes, "space_minus_ordinary": None}
    delta = {
        k: mean(mean(values[i] for i in idx) for idx in available.values())
        for k, values in differences.items()
    }
    return {
        "pair_counts": sizes,
        "space_minus_ordinary": delta,
        "passes_screen": delta["breadth"] >= 0.5 and delta["yield"] > 0,
    }


def contrast(cases, replicates=10000):
    by_key = {(r["metric"], r["draw"], r["arm"]): r for r in cases}
    if len(by_key) != len(cases) or len(cases) != review.N:
        raise ValueError("Unbalanced analysis")
    differences = {k: [] for k in ENDPOINTS}
    available = {task: [] for task in DEFAULTS}
    for task in DEFAULTS:
        for draw in range(1, study.DRAWS + 1):
            a, b = (by_key[task, draw, arm] for arm in ARMS)
            if a["rank"] != b["rank"]:
                raise ValueError("Unmatched ranks")
            if a["has_menu"] and b["has_menu"]:
                available[task].append(len(differences["breadth"]))
            for k, values in differences.items():
                values.append(b[k] - a[k])
    report = {}
    d = study.DRAWS
    n = d * len(DEFAULTS)
    rng = random.Random(study.SEED)
    samples = [
        [idx for i in range(0, n, d) for idx in rng.choices(range(i, i + d), k=d)] for _ in range(replicates)
    ]
    for k, values in differences.items():
        boot = sorted(sum(values[i] for i in sample) / n for sample in samples)
        report[k] = {
            "space_minus_ordinary": mean(values),
            "per_task": {task: mean(values[i * d : (i + 1) * d]) for i, task in enumerate(DEFAULTS)},
            "wins_ties_losses": [sum(v > 0 for v in values), values.count(0), sum(v < 0 for v in values)],
            "interval": [boot[int(0.025 * replicates)], boot[int(0.975 * replicates)]],
        }
    return {
        "differences": report,
        "complete_menu_pairs_only": paired_sensitivity(differences, available),
        "passes_screen": mean(differences["breadth"]) >= 0.5 and sum(differences["yield"]) > 0,
    }


def agreement(grades, view, fields):
    pairs = [
        tuple(grades[r][view][i][k] for r in review.REVIEWERS)
        for i in review.ids()
        for k in fields
        if grades["terra"][view][i][k] != "missing"
    ]
    if not pairs:
        return {"n": 0}
    a, b = (Counter(p[j] for p in pairs) for j in (0, 1))
    same = sum(x == y for x, y in pairs)
    expected = sum(a[k] * b[k] for k in a) / len(pairs) ** 2
    return {
        "n": len(pairs),
        "same": same,
        "kappa": (same / len(pairs) - expected) / (1 - expected) if expected < 1 else None,
    }


def report(base, group_only=False, ratings=DOC):
    grades = locked(base, ratings)
    resolved = resolve(base, grades, ratings)
    if group_only:
        print("Masked adjudication locked")
        return
    ledger = harness.load(base / "validation.lock.json")
    rows = study.verify(base)
    review.export(base, rows)
    if set(ledger) != set(pressure_validation.bundles(base, rows)):
        raise ValueError("Wrong validation coverage")
    key = harness.load(base / "assessment/order.json")
    (base / "evidence").mkdir(exist_ok=True)
    code_ids = {name: case for case, (name, _) in zip(review.ids(), key["code"], strict=True)}
    metrics = {r["name"]: collect(base, r, ledger, code_ids[r["name"]]) for r in rows}
    summary = {
        "manifest": digest(harness.load(base / "manifest.json")),
        "validation_records": len(ledger),
        "agreement": {
            k: agreement(grades, v, fields)
            for k, v, fields in [
                ("family", "ideas", OPTIONS),
                ("implementation", "code", OPTIONS),
                ("control", "code", ["control"]),
                ("integrity", "code", ["integrity"]),
            ]
        },
        "views": {},
    }
    for view in VIEWS:
        decoded = decode(rows, key, grades, resolved, view)
        cases = [score(*metrics[r["name"]], decoded[r["name"]], view == "broader_defaults") for r in rows]
        summary["views"][view] = {
            **contrast(cases),
            "arms": {arm: totals([r for r in cases if r["arm"] == arm]) for arm in ARMS},
        }
        if view == "resolved":
            summary["tasks"] = {
                task: {
                    arm: totals([r for r in cases if r["arm"] == arm and r["metric"] == task]) for arm in ARMS
                }
                for task in DEFAULTS
            }
            sheet(
                ratings / "cases.tsv",
                [
                    {k: "" if v is None else str(v) for k, v in r.items()}
                    for r in sorted(cases, key=lambda r: r["case"])
                ],
            )
    freeze(ratings / "summary.json", summary)
    print(summary["views"]["resolved"]["differences"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("--group-only", action="store_true")
    args = parser.parse_args()
    base = folder(args.study)
    # Blind adjudication and CPU validation have disjoint inputs and outputs.
    # Full analysis needs exclusive access to both sets of artifacts.
    with FileLock(str(base) + ".adjudication.lock", timeout=0):
        if args.group_only:
            report(base, group_only=True)
        else:
            with FileLock(str(base) + ".lock", timeout=0):
                report(base)
