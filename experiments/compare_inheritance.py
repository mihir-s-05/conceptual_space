"""Compare independent locked G6 ratings. No training or provider calls."""

import csv
import json
from collections import Counter

from cspace.hashing import sha256_bytes
from experiments import analyze_inheritance as first

OPUS = {
    "programs": "0a54c98b6032ae3edbccf454409be2c586035a94a43d688bdd255e23ac092a70",
    "questions": "7df25949f94ccefddbefa1e4cefa44d79625c861b4d2b7f718be8c7162eda0f1",
}


def second_sheet(kind):
    path = first.REPORT / f"opus-{kind}.tsv"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    first.require(sha256_bytes(data) == OPUS[kind], f"Edited Opus {kind}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    first.require(
        len(rows) == 144 and {r["case"] for r in rows} == set(first.ratings(kind)), kind
    )
    return {r["case"]: r for r in rows}


def agreement(pairs):
    """Exact agreement and unweighted Cohen's kappa on matched labels."""
    left, right = map(Counter, zip(*pairs))
    n = len(pairs)
    same = sum(a == b for a, b in pairs)
    expected = sum(left[k] * right[k] for k in left)
    kappa = (same * n - expected) / (n * n - expected) if expected != n * n else None
    return {
        "same": same,
        "n": n,
        "kappa": kappa,
        "cells": dict(Counter(f"{a} to {b}" for a, b in pairs)),
    }


def compare(rows, questions, programs):
    # Join only by the two independent identifiers in each audited row.
    pairs = [(r, questions[r["question"]], programs[r["program"]]) for r in rows]
    uptake = [(r["uptake"], q["uptake"]) for r, q, _ in pairs]
    original = [(r["original_operation"], p["operation"]) for r, _, p in pairs]
    corrected = [(r["operation"], p["operation"]) for r, _, p in pairs]
    result = {
        "uptake": agreement(uptake),
        "clear": agreement([(a == "clear", b == "clear") for a, b in uptake]),
        "operation": agreement(original),
        "operation_corrected": agreement(corrected),
        "opus": {},
        "both": {},
    }
    for arm in (*first.ARMS, "all"):
        group = [(r, q, p) for r, q, p in pairs if arm in (r["arm"], "all")]
        counts = Counter()
        common = Counter()
        for r, q, p in group:
            u, o = q["uptake"], p["operation"]
            counts.update([u, o])
            if u == "clear":
                counts["clear_" + o] += 1
            if q["other_issue"]:
                counts["raw_additional"] += 1
            if r["uptake"] == u:
                common[u] += 1
            if r["original_operation"] == o:
                common[o] += 1
                if r["uptake"] == u == "clear":
                    common["clear_" + o] += 1
        result["opus"][arm] = counts
        result["both"][arm] = common
    cells = {
        b: {
            a: Counter(
                q["uptake"] for r, q, _ in pairs if r["arm"] == a and r["parent"] == b
            )
            for a in first.ARMS
        }
        for b in sorted({r["parent"] for r in rows})
    }
    result["opus_clear_vs_B"] = {a: first.contrast(cells, a, "clear") for a in "ACD"}
    return result


if __name__ == "__main__":
    questions = second_sheet("questions")
    programs = second_sheet("programs")
    rows = list(first.joined())
    result = compare(rows, questions, programs)
    with (first.REPORT / "reviewer-disagreements.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as out:
        w = csv.writer(out, delimiter="\t", lineterminator="\n")
        w.writerow(
            ["packet", "case", "astra_locked", "opus_locked", "astra_after_correction"]
        )
        for packet, field, name, scores in [
            ("questions", "uptake", "question", questions),
            ("programs", "operation", "program", programs),
        ]:
            for r in sorted(rows, key=lambda r: r[name]):
                left = r["original_operation"] if name == "program" else r[field]
                right = scores[r[name]][field]
                if left != right:
                    w.writerow([packet, r[name], left, right, r[field]])
    print(json.dumps(result, indent=2))
