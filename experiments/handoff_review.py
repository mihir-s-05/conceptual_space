"""Cache one blind structural judgment per unique diff and compare matched handoffs."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from filelock import FileLock

from cspace.agents.replay import digest, folder
from experiments import blocked, depth_selection, handoff
from experiments import replication_review as review
from experiments.inheritance import load, records, save

CONTRASTS = {
    "cost_without_code": {"QV": 1, "Q": -1},
    "code_without_cost": {"QR": 1, "Q": -1},
    "cost_given_code": {"QRV": 1, "QR": -1},
    "code_given_cost": {"QRV": 1, "QV": -1},
    "interaction": {"QRV": 1, "QV": -1, "QR": -1, "Q": 1},
}


def classify_diffs(dest, packets, classify=None):
    """The classifier gets no keys, job names, questions, summaries or handoff text."""
    cache = dest / "structural-review"
    cache.mkdir(exist_ok=True)
    review.freeze(cache / "protocol.json", review.dict_payload())
    keys, inputs = {}, {}
    for case, packet in packets.items():
        data = review.diff(packet) if packet["status"] == "completed" else None
        key = digest([review.dict_payload(), "programs", data])
        inputs[key] = data
        keys[case] = key

    def grade(key):
        path = cache / (key + ".json")
        data = inputs[key]
        if not path.exists():
            if data is None:
                result = {"rating": {"label": "missing", "evidence": "No completed submission."}}
            elif classify is not None:
                result = classify(data)
            else:
                raise ValueError("Missing rating. Run the classify step first.")
            review.freeze(path, {"key": key, **result})
        result = load(path)
        row = result["rating"]
        allowed = review.LABELS["programs"] if data is not None else ("missing",)
        if result["key"] != key or row["label"] not in allowed or not row["evidence"].strip():
            raise ValueError("Invalid structural rating")
        return key, row

    order = sorted(inputs)
    with ThreadPoolExecutor(6) as pool:
        ratings = dict([grade(order[0])])
        ratings.update(pool.map(grade, order[1:]))
    return {case: ratings[key] for case, key in keys.items()}


def rows_for(dest, classify=None):
    blocked.verify(dest, handoff)
    depth_selection.export(dest)
    packets = {k.split("/")[-1]: v for k, v in review.packets(dest)}
    ratings = classify_diffs(dest, packets, classify)
    key = load(dest / "key.json")
    jobs = {r["name"]: (r, job) for r, job in records(dest)}
    result = []
    for case, p in packets.items():
        r, job = jobs[key[case]["name"]]
        row = dict(
            case=case,
            root=r["branch"],
            arm=r["arm"],
            rep=r["rep"],
            status=job["status"],
            **ratings[case],
            calls=job["usage"].get("calls", 0),
            checks=len(job["draft_checks"]),
            ablation=int(bool(job["ablation_candidate_id"])),
            matched_reference=None,
            program=None,
            flops=None,
            params=None,
        )
        if p["status"] == "completed":
            row.update(
                matched_reference=int((p["child"], p["child_recipe"]) == (p["reference"], p["recipe"])),
                program=digest([p["child"], p["child_recipe"]]),
                **p["cost"],
            )
        result.append(row)
    return result


def compare(rows, roots):
    groups = {
        (root, arm): [r for r in rows if (r["root"], r["arm"]) == (root, arm)]
        for root in roots
        for arm in handoff.ARMS
    }
    counts = {}
    for (root, arm), group in groups.items():
        if sorted(r["rep"] for r in group) != ([1] if root.startswith("sharing") else [1, 2]):
            raise ValueError("Incomplete block")
        totals = Counter(r["label"] for r in group)
        counts.setdefault(root, {})[arm] = {
            "n": len(group),
            "restored": totals["restoration"],
            "unknown": totals["missing"] + totals["uncertain"],
        }

    def rate(root, arm, upper=False):
        x = counts[root][arm]
        return (x["restored"] + int(upper) * x["unknown"]) / x["n"]

    arms = {}
    for arm in handoff.ARMS:
        selected = [r for root in roots for r in groups[root, arm]]
        arms[arm] = {
            "n": len(selected),
            "labels": dict(Counter(r["label"] for r in selected)),
            "reference_matches": sum(r["matched_reference"] or 0 for r in selected),
            "unique_sources": len({r["program"] for r in selected if r["program"]}),
            "restoration_bounds": [
                sum(rate(root, arm, u) for root in roots) / len(roots) for u in (False, True)
            ],
        }
    # Sample whole parents. Signs in the reported contrast determine worst-case bounds.
    indices = np.random.default_rng(1412).integers(len(roots), size=(20000, len(roots)))
    contrasts = {}
    for name, weights in CONTRASTS.items():

        def delta(root, upper=None, weights=weights):
            return sum(
                w * rate(root, arm, upper is not None and upper == (w > 0)) for arm, w in weights.items()
            )

        values = np.array([delta(root) for root in roots])
        contrasts[name] = {
            "mean": float(values.mean()),
            "lower_tie_higher": [int(f.sum()) for f in (values < 0, values == 0, values > 0)],
            "interval": np.quantile(values[indices].mean(axis=1), [0.025, 0.975]).tolist(),
            "missing_bounds": [float(np.mean([delta(root, u) for root in roots])) for u in (False, True)],
        }
    return {"parents": counts, "arms": arms, "contrasts": contrasts}


def summarize(rows):
    if len(rows) != 68:
        raise ValueError("Expected 68 attempts")
    primary, check = [[r for r in handoff.ROOTS if r.startswith("sharing") == v] for v in (False, True)]
    main = compare(rows, primary)
    controls = compare(rows, check)
    q = main["arms"]["Q"]["restoration_bounds"][0]
    delta = main["contrasts"]["cost_without_code"]
    effect = main["contrasts"]["code_given_cost"]["mean"]
    if any(r["label"] in ("missing", "uncertain") and r["root"] in primary for r in rows):
        signal = "inspect missing bounds"
    elif q <= 0.45:
        signal = "low Q baseline"
    elif q >= 0.65 and delta["mean"] <= -0.30 and delta["lower_tie_higher"][0] >= 5 and abs(effect) <= 0.15:
        signal = "cost follow-up threshold reached"
    else:
        signal = "inconclusive for cost"
    return dict(
        primary=main,
        sharing=controls,
        screen=signal,
        status=dict(Counter(r["status"] for r in rows)),
        **{k: sum(r[k] for r in rows) for k in ["checks", "calls", "ablation"]},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["classify", "report"])
    parser.add_argument("study")
    args = parser.parse_args()
    dest = folder(args.study)
    classifier = None
    if args.action == "classify":
        from openai import OpenAI

        client = OpenAI(max_retries=4, timeout=180)

        def classifier(data):
            return review.classify(client, "programs", data)

    with FileLock(str(dest) + ".lock", timeout=0):
        rows = rows_for(dest, classifier)
        summary = summarize(rows)
        review.write_rows(dest / "cases.tsv", rows)
        save(dest / "summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
