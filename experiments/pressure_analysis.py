"""Blind family grouping and post-lock, assignment-level P2 analysis."""

import argparse
import itertools
import re
from collections import Counter
from statistics import mean

from cspace.agents.campaign import Campaign
from cspace.agents.replay import digest, folder
from cspace.task import load_task
from experiments import harness, pressure, pressure_tasks
from experiments import pressure_review as review
from experiments import pressure_validation as validation
from experiments.mechanism_catalog import table
from experiments.pressure_study import ARMS, DOC, DRAWS, verify

LEVELS = ("tight", "relaxed")
CONTRASTS = (("space", "ordinary"), ("projection", "space"))
VIEWS = ("joint", "terra", "hydrogen", "union", "no_floor")


def locked_reviews(base):
    out = base / "assessment"
    if not all((out / (r + ".lock.json")).exists() for r in review.RATERS):
        raise ValueError("Both review locks required before grouping or analysis")
    return {r: {v["case"]: v for v in review.lock(base, r)} for r in review.RATERS}


def group(base, grades):
    """Give unlisted mechanisms stable IDs while assignment, score and costs remain hidden."""
    cases = sorted(
        {
            k
            for rows in grades.values()
            for k, r in rows.items()
            if r["family"] == "other"
        }
    )
    dest = DOC / "clusters.tsv"
    if cases and not dest.exists():
        review.sheet(
            base / "assessment" / "clusters-template.tsv",
            [{"case": k, "family": "", "evidence": ""} for k in cases],
        )
        raise ValueError(
            f"Group {len(cases)} unlisted cases before unmasking. See the run guide."
        )
    rows = table(dest) if cases else []
    if [r["case"] for r in rows] != cases or any(
        not re.fullmatch(r"other_[a-z0-9_]+", r["family"]) or not r["evidence"].strip()
        for r in rows
    ):
        raise ValueError("Incorrect masked family groups")
    review.freeze(base / "assessment" / "clusters.lock.json", {"rows": rows})
    return {r["case"]: r["family"] for r in rows}


def measurement(records):
    valid = len(records) == 1 + len(pressure_tasks.VALIDATION) and all(
        r["status"] == "checked" for r in records
    )
    reports = [r["profile"]["resource"] for r in records if r["status"] == "checked"]
    primary = valid and all(r["value"] <= r["limit"] for r in reports)
    ceilings = primary and all(
        ("trace" not in r or r["trace"]["decode_flops"] <= r["decode_flops_limit"])
        and all(v["value"] <= v["max"] for v in r["secondary"].values())
        for r in reports
    )
    return {
        "valid": int(valid),
        "primary_only": int(primary),
        "ceiling_met": int(ceilings),
        "all_met": int(valid and all(r["met"] for r in reports)),
    }


def votes(row, ratings, clusters):
    choices = {}
    for reviewer, grade in ratings.items():
        for k in review.LABELS:
            row[f"{reviewer}_{k}"] = grade[k]
        family = grade["family"]
        if family == "other":
            family = clusters[grade["case"]]
        ok = (
            grade["operation"] == "rule"
            and grade["control"] == "isolated"
            and grade["integrity"] == "clear"
        )
        choices[reviewer] = family if ok else ""
    row["agreed_rule"] = int(all(g["operation"] == "rule" for g in ratings.values()))
    both = choices["terra"] if choices["terra"] == choices["hydrogen"] else ""
    row["agreed_controlled"] = int(bool(both))
    row["no_floor"] = both if row["ceiling_met"] and row["control_valid"] else ""
    if not row["all_met"] or not row["control_valid"]:
        choices = dict.fromkeys(choices, "")
        both = ""
    row.update(
        joint=both,
        terra=choices["terra"],
        hydrogen=choices["hydrogen"],
        union="|".join(sorted(set(choices.values()) - {""})),
    )
    return row


def one(base, row, case, grades, clusters, ledger):
    root = base / "packs" / row["metric"] / row["level"]
    with Campaign(row["name"], root=base / "jobs") as c:
        job, metrics = validation.audit(base, row, c)
        item = {"case": case, "arm": row["arm"], "draw": row["draw"], **metrics}
        control_ok = True
        main = []
        for field, target in (
            ("final_candidate_id", "main"),
            ("ablation_candidate_id", "ablation"),
        ):
            cid = job[field]
            if job["status"] != "completed" or not cid:
                continue
            bundle = c.archive.get_candidate(cid)["bundle_hash"]
            records = [c.archive.get_experiment(job["experiments"][cid])]
            for i in range(len(pressure_tasks.VALIDATION)):
                task = load_task(root / f"validation-{i}")
                key = digest([bundle, task.task_hash])
                record = harness.load(base / "validation" / (key + ".json"))
                if digest(record) != ledger[key]:
                    raise ValueError("Changed validation result")
                validation.check_record(record, bundle, task)
                records.append(record)
            if target == "main":
                main = records
            else:
                control_ok = all(r["status"] == "checked" for r in records)
        item.update(measurement(main))
        item["control_valid"] = int(bool(main) and control_ok)
        item["held_out"] = "|".join(r["status"] for r in main[1:])
        return votes(item, {k: v[case] for k, v in grades.items()}, clusters)


def cells(rows):
    out = []
    for task, level, arm in itertools.product(pressure.TASKS, LEVELS, ARMS):
        group_rows = [
            r for r in rows if (r["metric"], r["level"], r["arm"]) == (task, level, arm)
        ]
        if sorted(r["draw"] for r in group_rows) != list(range(1, DRAWS + 1)):
            raise ValueError("Unbalanced assignments")
        result = {
            "metric": task,
            "level": level,
            "arm": arm,
            "assigned": len(group_rows),
        }
        for key in (
            "completed",
            "met",
            "valid",
            "primary_only",
            "all_met",
            "agreed_rule",
            "agreed_controlled",
        ):
            result[key] = sum(r[key] for r in group_rows)
        result["qualified"] = sum(bool(r["joint"]) for r in group_rows)
        result["programs"] = len(
            {r["implementation"] for r in group_rows if r["implementation"]}
        )
        for view in VIEWS:
            families = {f for r in group_rows for f in r[view].split("|") if f}
            result[view] = len(families)
            result[view + "_families"] = "|".join(sorted(families))
        out.append(result)
    return out


def contrasts(groups, view):
    index = {(c["metric"], c["level"], c["arm"]): c for c in groups}
    results = {}
    for arm, ref in CONTRASTS:
        differences = {}
        gains = set()
        additions = {}
        for task in pressure.TASKS:
            d = {
                level: index[task, level, arm][view] - index[task, level, ref][view]
                for level in LEVELS
            }
            d["interaction"] = d["tight"] - d["relaxed"]
            differences[task] = d
            if view in VIEWS:
                key = view + "_families"
                additions[task] = sorted(
                    set(index[task, "tight", arm][key].split("|"))
                    - set(index[task, "tight", ref][key].split("|"))
                    - {""}
                )
                if d["tight"] > 0:
                    gains.update(additions[task])
        average = {
            k: mean(d[k] for d in differences.values())
            for k in (*LEVELS, "interaction")
        }
        wins = sum(d["tight"] > 0 for d in differences.values())
        results[arm + "_minus_" + ref] = {
            "tasks": differences,
            "mean": average,
            "wins": wins,
            "gained_families": sorted(gains),
            "additional_tight_families": additions,
            "passes_screen": (
                wins >= 3
                and average["tight"] > 0
                and average["interaction"] > 0
                and len(gains) > 1
            )
            if view in VIEWS
            else None,
        }
    return results


def agreement(rows, field):
    pairs = [
        (r["terra_" + field], r["hydrogen_" + field]) for r in rows if r["completed"]
    ]
    if not pairs:
        return {"n": 0}
    a, b = (Counter(p[i] for p in pairs) for i in range(2))
    expected = sum(a[k] * b[k] for k in a) / len(pairs) ** 2
    same = sum(x == y for x, y in pairs)
    return {
        "n": len(pairs),
        "same": same,
        "kappa": (same / len(pairs) - expected) / (1 - expected)
        if expected < 1
        else None,
    }


def report(base, group_only=False):
    grades = locked_reviews(base)
    clusters = group(base, grades)
    if group_only:
        print("Locked blind family grouping")
        return
    ledger = harness.load(base / "validation.lock.json")
    rows = verify(base)
    review.export(base, rows)
    if set(ledger) != set(validation.bundles(base, rows)):
        raise ValueError("Validation ledger does not cover the frozen submissions")
    order = harness.load(base / "assessment" / "order.json")
    by_name = {r["name"]: r for r in rows}
    cases = [
        one(base, by_name[name], f"{i:03d}", grades, clusters, ledger)
        for i, name in enumerate(order, 1)
    ]
    results = cells(cases)
    summary = {
        "manifest": digest(harness.load(base / "manifest.json")),
        "status": dict(Counter(c["status"] for c in cases)),
        "agreement": {k: agreement(cases, k) for k in review.LABELS},
        "contrasts": {
            k: contrasts(results, k)
            for k in (*VIEWS, "qualified", "all_met", "agreed_rule")
        },
        "totals": {
            a: {
                k: sum(r[k] for r in cases if r["arm"] == a and r[k] is not None)
                for k in (
                    "completed",
                    "valid",
                    "all_met",
                    "checks",
                    "failed_checks",
                    "calls",
                    "prompt_tokens",
                    "cached_tokens",
                    "completion_tokens",
                    "compactions",
                )
            }
            for a in ARMS
        },
    }
    review.sheet(
        DOC / "cases.tsv",
        [{k: "" if v is None else str(v) for k, v in r.items()} for r in cases],
    )
    review.sheet(
        DOC / "cells.tsv", [{k: str(v) for k, v in r.items()} for r in results]
    )
    review.freeze(DOC / "summary.json", summary)
    print(summary["status"], summary["contrasts"]["joint"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    parser.add_argument("--group-only", action="store_true")
    args = parser.parse_args()
    report(folder(args.study), args.group_only)
