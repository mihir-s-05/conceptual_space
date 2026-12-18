"""Offline contrasts for the six example conditions, paired within starting model."""

from collections import Counter
from itertools import permutations

import numpy as np

from cspace.agents.replay import digest
from experiments import mechanism_catalog as catalog
from experiments import steering as study
from experiments.inheritance import load, records, save
from experiments.steering_review import VIEWS


def join(base, sheets):
    key = load(base / "key.json")
    links = load(base / "assessment/link.json")
    jobs = {r["name"]: (r, j) for r, j in records(base)}
    for packet_id, link in links.items():
        entry = key[packet_id]
        spec, job = jobs[entry["name"]]
        raw = load(base / "masked" / f"{packet_id}.json")
        if digest(raw) != entry["packet"] or entry["arm"] != spec["arm"]:
            raise ValueError("Mismatched study key")
        row = {
            "case": link["sketch"],
            "root": spec["root"],
            "draw": spec["rep"],
            "arm": spec["arm"],
            "status": job["status"],
            "calls": job["usage"].get("calls", 0),
            "checks": len(job["draft_checks"]),
            "ablation": int(bool(job["ablation_candidate_id"])),
            "flops": raw.get("cost", {}).get("flops"),
            "params": raw.get("cost", {}).get("params"),
            "hash": digest([raw["child"], raw["child_recipe"]])
            if raw["status"] == "completed"
            else "",
        }
        for kind in VIEWS:
            grade = sheets[kind][link[kind]]
            row[kind + "_id"] = link[kind]
            row[kind] = grade["label"]
            if kind != "source":
                row[kind + "_restoration"] = grade["restoration"]
        yield row


def randomization(rows):
    """Condition on the four structural jobs in each parent x draw block.

    Each label can match at most one target. The total number of structural
    labels is invariant, so the contrast is strictly increasing in diagonal hits.
    """
    ops = study.OPERATIONS
    lookup = {(r["root"], int(r["draw"]), r["arm"]): r["sketch"] for r in rows}
    orders = np.array(list(permutations(ops)))
    rng = np.random.default_rng(20261215)
    null = np.zeros(50_000, dtype=int)
    observed = 0
    for root in study.ROOTS:
        for draw in range(1, study.DRAWS + 1):
            labels = [lookup[root, draw, a] for a in ops]
            hits = (orders == labels).sum(axis=1)
            observed += int(hits[0])
            null += rng.choice(hits, size=len(null))
    return {
        "matches": observed,
        "one_sided_p": (1 + int(np.sum(null >= observed))) / (1 + len(null)),
    }


def contrast(values, resamples):
    a = np.array([values[root] for root in study.ROOTS], dtype=float)
    a[np.abs(a) < 1e-12] = 0
    return {
        "parents": dict(zip(study.ROOTS, a.tolist(), strict=True)),
        "mean": float(a.mean()),
        "positive": int((a > 0).sum()),
        "ties": int((a == 0).sum()),
        "negative": int((a < 0).sum()),
        "interval": np.quantile(a[resamples].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def structural(rows, stage, resamples, exclude_restoration=False):
    ops = study.OPERATIONS
    counts = Counter(
        (r["root"], r["arm"], r[stage])
        for r in rows
        if not exclude_restoration or r[stage + "_restoration"] != "yes"
    )
    effects, comparisons = {}, {}
    for op in ops:
        own, other, neutral = {}, {}, {}
        for root in study.ROOTS:
            own[root] = counts[root, op, op] / study.DRAWS
            other[root] = sum(counts[root, a, op] for a in ops if a != op) / (
                (len(ops) - 1) * study.DRAWS
            )
            neutral[root] = counts[root, "neutral", op] / study.DRAWS
        effects[op] = {r: own[r] - other[r] for r in study.ROOTS}
        comparisons[op] = {
            "vs_others": contrast(effects[op], resamples),
            "vs_neutral": contrast(
                {r: own[r] - neutral[r] for r in study.ROOTS}, resamples
            ),
        }
    overall = {r: sum(effects[op][r] for op in ops) / len(ops) for r in study.ROOTS}
    return {"overall": contrast(overall, resamples), "operations": comparisons}


def analogy(rows, resamples):
    counts = Counter((r["root"], r["arm"]) for r in rows if r["source"] == "mapped")
    other, neutral = {}, {}
    for root in study.ROOTS:
        own = counts[root, "analogy"]
        others = sum(counts[root, a] for a in study.ARMS if a != "analogy")
        other[root] = (own - others / (len(study.ARMS) - 1)) / study.DRAWS
        neutral[root] = (own - counts[root, "neutral"]) / study.DRAWS
    delta = contrast(other, resamples)
    roots = sum(counts[r, "analogy"] > 0 for r in study.ROOTS)
    return {
        "vs_others": delta,
        "vs_neutral": contrast(neutral, resamples),
        "mapped_parents": roots,
        "check_two_sources_in_code": delta["mean"] >= 0.15 and roots >= 3,
    }


def summary(rows):
    design = {(r["root"], r["arm"], r["rep"]) for r in study.schedule()}
    actual = {(r["root"], r["arm"], int(r["draw"])) for r in rows}
    if len(rows) != len(design) or actual != design:
        raise ValueError("Incomplete or duplicate study cells")
    for k in VIEWS:
        if sorted(r[k + "_id"] for r in rows) != [
            f"{i:03}" for i in range(1, len(rows) + 1)
        ]:
            raise ValueError("Missing or repeated masked ID")
    n = len(study.ROOTS)
    resamples = np.random.default_rng(20261215).integers(n, size=(20_000, n))
    stats = {}
    for stage in ("sketch", "program"):
        stats[stage] = structural(rows, stage, resamples)
        stats[stage]["excluding_restorations"] = structural(
            rows, stage, resamples, True
        )["overall"]
    first, final = stats["sketch"]["overall"], stats["program"]
    go = (
        first["mean"] >= 0.15
        and first["positive"] >= 4
        and final["overall"]["mean"] > 1e-12
        and final["excluding_restorations"]["mean"] > 1e-12
    )
    screen = (
        "advance" if go else "pause" if first["mean"] <= 0.05 + 1e-12 else "unresolved"
    )
    matches = [
        r for r in rows if r["arm"] in study.OPERATIONS and r["sketch"] == r["arm"]
    ]
    arms = {}
    for arm in study.ARMS:
        group = [r for r in rows if r["arm"] == arm]
        arms[arm] = {
            "n": len(group),
            "completed": sum(r["status"] == "completed" for r in group),
            "distinct_programs": len({r["hash"] for r in group if r["hash"]}),
            **{k: dict(Counter(r[k] for r in group)) for k in VIEWS},
        }
    return {
        "status": dict(Counter(r["status"] for r in rows)),
        "arms": arms,
        **{k: sum(int(r[k]) for r in rows) for k in ("checks", "calls", "ablation")},
        "distinct_programs": len({r["hash"] for r in rows if r["hash"]}),
        "stages": stats,
        "primary_randomization": randomization(rows),
        "retention": {
            "on_target": len(matches),
            "retained": sum(r["program"] == r["arm"] for r in matches),
        },
        "analogy": analogy(rows, resamples),
        "structural_screen": screen,
    }


def report(base, sheets):
    rows = sorted(join(base, sheets), key=lambda r: r["case"])
    result = summary(rows)
    catalog.write(study.DOC / "cases.tsv", rows)
    save(study.DOC / "summary.json", result)
    print(
        result["status"], result["structural_screen"], result["primary_randomization"]
    )
