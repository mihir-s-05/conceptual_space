"""Join the locked sheets, then compute contrasts by parent. No inference."""

import json
from collections import Counter

import numpy as np

from cspace.agents.replay import digest
from experiments import blocked, depth_selection
from experiments import coverage_review as rating
from experiments import coverage_study as study
from experiments import mechanism_catalog as cat
from experiments.inheritance import load, records
from experiments.replication_review import freeze

METRICS = (
    "primary",
    "possible",
    "terra",
    "opus",
    "new_to_parent",
    "controlled_change",
    "restoration",
    "repeat",
    "transfer",
)


def known(rows):
    return {
        r[k]
        for r in rows
        for k in ("parent", "main_program", "control_program")
        if r[k]
    }


def credit(r, existing, duplicate):
    active = r["operation"] == "transformation"
    isolated = r["isolation"] in ("parent", "ablation", "both")
    change = active and isolated
    possible = (
        not duplicate
        and (active or r["operation"] == "uncertain")
        and (isolated or r["isolation"] == "uncertain")
        and r["family"] in ("new", "uncertain")
    )
    return {
        "controlled_change": change,
        "primary": change and not duplicate and r["family"] == "new",
        "possible": possible,
        "restoration": r["operation"] == "restoration",
        "new_to_parent": change
        and r["family"] not in (*existing, "uncertain")
        and not duplicate,
    }


def agreement(a, b):
    if not a:
        return {"n": 0, "agree": 0, "kappa": None}
    n = len(a)
    hits = sum(x == y for x, y in zip(a, b, strict=True))
    ca, cb = Counter(a), Counter(b)
    chance = sum(ca[k] * cb[k] for k in ca) / n**2
    return {
        "n": n,
        "agree": hits,
        "kappa": (hits / n - chance) / (1 - chance) if chance < 1 else None,
    }


def locked_sheets(base, ratings):
    for rater in rating.RATERS:
        if not (base / "assessment" / (rater + ".lock.json")).is_file():
            raise ValueError("Both independent reviews must be locked before analysis")
    return {k: rating.lock(base, k, ratings) for k in rating.RATERS}


def clusters(base, ratings, sheets):
    """Name unseen families without exposing the study key. Both ratings stay unchanged."""
    needed = [
        a["case"]
        for a, b in zip(*sheets.values(), strict=True)
        if a["family"] == b["family"] == "new"
    ]
    path = ratings / "clusters.tsv"
    if not path.exists():
        path.write_text(
            "case\tcluster\n" + "".join(c + "\t?\n" for c in needed),
            encoding="utf8",
            newline="\n",
        )
    rows = cat.table(path)
    if [r["case"] for r in rows] != needed or any(
        not r.get("cluster")
        or "?" in r["cluster"]
        or not r["cluster"].replace("_", "").isalnum()
        for r in rows
    ):
        raise ValueError(
            "Group both-new cases in clusters.tsv from the blind packets first"
        )
    freeze(base / "assessment/clusters.lock.json", rows)
    return {r["case"]: "new_" + r["cluster"] for r in rows}


def join(base, ratings):
    sheets = locked_sheets(base, ratings)
    groups = clusters(base, ratings, sheets)
    blocked.verify(base, study)
    depth_selection.export(base)
    links = load(base / "assessment/link.json")
    key = load(base / "key.json")
    cases = {r["name"]: (r, j) for r, j in records(base)}
    history = cat.table(study.DOC / "catalog.tsv")
    originals = known(history)
    roots = load(study.DOC / "roots.json")
    results = []
    for left, right in zip(*sheets.values(), strict=True):
        case = left["case"]
        source = links[case]["source"]
        raw = load(base / "masked" / (source + ".json"))
        if (
            digest(raw) != key[source]["packet"]
            or digest(rating.mask(raw)) != links[case]["packet"]
        ):
            raise ValueError("Changed packet " + case)
        row, job = cases[key[source]["name"]]
        root = row["root"]
        complete = raw["status"] == "completed"
        program = digest([raw["child"], raw["child_recipe"]]) if complete else ""
        repeated = program in originals
        if complete and roots[root]["parent"] != digest([raw["parent"], raw["recipe"]]):
            raise ValueError("Unmatched starting point " + case)
        labels = roots[root]["families"]
        values = [credit(r, labels, repeated) for r in (left, right)]
        both = {k: int(all(v[k] for v in values)) for k in values[0]}
        both["possible"] = int(any(v["possible"] for v in values))
        family = left["family"] if left["family"] == right["family"] else "disputed"
        result = {
            "case": case,
            "root": root,
            "arm": row["arm"],
            "draw": row["rep"],
            "status": raw["status"],
            "program": program,
            "repeat": int(repeated),
            "family": groups.get(case, family),
            "calls": job["usage"].get("calls", 0),
            "checks": len(job["draft_checks"]),
            "ablation": int(bool(job["ablation_candidate_id"])),
            "flops": raw.get("cost", {}).get("flops"),
            "params": raw.get("cost", {}).get("params"),
            "transfer": int(
                both["new_to_parent"] and left["family"] == right["family"] != "new"
            ),
            **both,
        }
        for k, r, v in zip(rating.RATERS, (left, right), values, strict=True):
            result[k] = int(v["primary"])
            result[k + "_operation"] = r["operation"]
            result[k + "_family"] = r["family"]
            result[k + "_isolation"] = r["isolation"]
        results.append(result)
    return results


def deltas(counts):
    sh, sv, nh, nv = [counts[k] / study.DRAWS for k in study.ARMS]
    return {
        "space": ((sh - nh) + (sv - nv)) / 2,
        "shown": ((sv - sh) + (nv - nh)) / 2,
        "space_shown": sv - nv,
        "space_hidden": sh - nh,
        "shown_space": sv - sh,
        "shown_notes": nv - nh,
        "interaction": (sv - sh) - (nv - nh),
    }


def contrasts(blocks, resample):
    output = {}
    for k in next(iter(blocks.values())):
        x = np.array([blocks[root][k] for root in study.ROOTS])
        output[k] = {
            "mean": float(x.mean()),
            "without_dense": float(np.delete(x, study.ROOTS.index("dense1")).mean()),
            "wins": int((x > 0).sum()),
            "ties": int((x == 0).sum()),
            "losses": int((x < 0).sum()),
            "interval": np.quantile(x[resample].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return output


def concentration(rows):
    increments = {}
    for root in study.ROOTS:
        counts = Counter()
        for r in rows:
            if r["root"] == root and int(r["primary"]):
                counts[r["family"]] += 1 if r["arm"].endswith("-shown") else -1
        increments[root] = dict(+counts)
    total = sum(sum(v.values()) for v in increments.values())
    leading = sum(max(v.values(), default=0) for v in increments.values())
    return {
        "increments": increments,
        "total": total,
        "leading": leading,
        "fraction": leading / total if total else None,
    }


def summary(rows):
    design = {(r["root"], r["arm"], r["rep"]) for r in study.schedule()}
    observed = {(r["root"], r["arm"], int(r["draw"])) for r in rows}
    if len(rows) != len(design) or observed != design:
        raise ValueError("Missing or duplicate trial cells")
    parents = {}
    n = len(study.ROOTS)
    resample = np.random.default_rng(20261214).integers(n, size=(20000, n))
    for metric in METRICS:
        counts = {
            root: {
                arm: sum(
                    int(r[metric])
                    for r in rows
                    if r["root"] == root and r["arm"] == arm
                )
                for arm in study.ARMS
            }
            for root in study.ROOTS
        }
        effects = {root: deltas(cell) for root, cell in counts.items()}
        parents[metric] = {
            "counts": counts,
            "differences": effects,
            "contrasts": contrasts(effects, resample),
        }
    primary = parents["primary"]["contrasts"]
    for k, v in primary.items():
        lower, upper = [], []
        for root in study.ROOTS:
            observed = parents["primary"]["counts"][root]
            possible = parents["possible"]["counts"][root]
            weights = {
                arm: deltas({k2: int(k2 == arm) for k2 in study.ARMS})[k]
                for arm in study.ARMS
            }
            lower.append(
                sum(
                    w * (observed[a] if w > 0 else possible[a])
                    for a, w in weights.items()
                )
            )
            upper.append(
                sum(
                    w * (possible[a] if w > 0 else observed[a])
                    for a, w in weights.items()
                )
            )
        v["label_bounds"] = [float(np.mean(lower)), float(np.mean(upper))]
    done = [r for r in rows if r["status"] == "completed"]
    matches = {
        field: agreement(*[[r[k] for r in done] for k in keys])
        for field, keys in (
            ("primary", rating.RATERS),
            ("operation", ("terra_operation", "opus_operation")),
            ("family", ("terra_family", "opus_family")),
            ("isolation", ("terra_isolation", "opus_isolation")),
        )
    }
    counts = {}
    for arm in study.ARMS:
        g = [r for r in rows if r["arm"] == arm]
        counts[arm] = {
            "n": len(g),
            "completed": sum(r["status"] == "completed" for r in g),
            "programs": len({r["program"] for r in g if r["program"]}),
            "distinct_agreed_families": len(
                {
                    r["family"]
                    for r in g
                    if r["family"] not in ("missing", "uncertain", "disputed")
                }
            ),
            "distinct_primary_families": len(
                {r["family"] for r in g if int(r["primary"])}
            ),
            **{
                k: sum(int(r[k]) for r in g)
                for k in (*METRICS, "calls", "checks", "ablation")
            },
        }
    space, shown = primary["space"], primary["shown"]
    return {
        "status": dict(Counter(r["status"] for r in rows)),
        "cells": counts,
        "paired": parents,
        "agreement": matches,
        "concentration": concentration(rows),
        "reader_screen": space["mean"] >= 0.15
        and space["wins"] >= 4
        and space["losses"] <= 1,
        "pause_screen": space["mean"] <= 0.05
        and primary["space_shown"]["mean"] <= 0.05,
        "disclosure_screen_before_concentration": shown["mean"] >= 0.20
        and shown["wins"] >= 4,
    }


def report(base, ratings):
    rows = join(base, ratings)
    result = summary(rows)
    cat.write(ratings / "cases.tsv", rows)
    (ratings / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(result["cells"], indent=2))
