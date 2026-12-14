"""Analyze locked reviews, blocked prompt effects and sensitivity to probe precision."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from cspace.agents.campaign import Campaign
from cspace.agents.replay import digest, folder
from experiments import depth_selection, replication
from experiments.inheritance import load, save
from experiments.inheritance_review import audit, masked_programs
from experiments.replication_review import (
    LABELS,
    PILOT,
    dict_payload,
    directories,
    packets,
    ratings,
    views,
    write_rows,
)


def work_tied(a, b):
    """Treat estimated work within 1% of the smaller probe count as indistinguishable."""
    return 100 * max(a, b) <= 101 * min(a, b)


def dominates(a, b):
    axes = ("fact", "uptake", "test", "params")
    delta = [(a[k] - b[k]) * (-1 if k == "params" else 1) for k in axes]
    if not work_tied(a["flops"], b["flops"]):
        delta.append(b["flops"] - a["flops"])
    return min(delta) >= 0 and max(delta) > 0


def choose(group, priority):
    # Compare to the cheapest tied candidate, never chain overlapping intervals.
    best = min(map(priority, group))
    tied = [r for r in group if priority(r) == best]
    low = min(r["flops"] for r in tied)
    return min((r for r in tied if work_tied(low, r["flops"])), key=lambda r: (r["params"], r["case"]))


def selection(group):
    front = [a for a in group if not any(dominates(b, a) for b in group)]
    if not group:
        return [], []
    a = choose(front, lambda r: (-r["fact"], -r["uptake"], -r["test"]))
    rest = [r for r in group if r["case"] != a["case"]]
    seats = [a]
    if rest:
        distinct = [r for r in rest if r["mechanism"] != a["mechanism"] and r["identity"] != a["identity"]]
        b = choose(
            distinct or rest,
            lambda r: (-r["fact"], -r["opening"], r["operation"] != "transformation", -r["test"]),
        )
        seats.append(b)
    return sorted(r["case"] for r in front), [r["case"] for r in seats]


def sensitivity(base):
    changes = []
    for dest in directories(base):
        original = load(dest / "decision.json")["selection"]
        scores = depth_selection.ratings(dest / "ratings.tsv")
        by_root = {k: [] for k in original}
        for case, r in scores.items():
            p = load(dest / "masked" / f"{case}.json")
            by_root[p["root"]].append(dict(r, **p["cost"], identity=digest([p["child"], p["child_recipe"]])))
        for root, group in by_root.items():
            prior = original[root]
            if [r["case"] for r in depth_selection.select(group)] != prior["seats"] or sorted(
                r["case"] for r in depth_selection.frontier(group)
            ) != prior["frontier"]:
                raise ValueError("Prior selections cannot be reproduced")
            front, seats = selection(group)
            changes.append(
                {
                    "round": dest.name,
                    "root": root,
                    "old_frontier": " ".join(prior["frontier"]),
                    "new_frontier": " ".join(front),
                    "old_seats": " ".join(prior["seats"]),
                    "new_seats": " ".join(seats),
                }
            )
    return changes


def agreement(a, b):
    n = len(a)
    if not n or len(b) != n:
        raise ValueError("Unmatched ratings")
    same = sum(x == y for x, y in zip(a, b))
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca) / n
    return {
        "agree": same,
        "total": n,
        "kappa": round((same - expected) / (n - expected), 3) if expected != n else None,
    }


def cue_test(rows, texts, draws=2000):
    """Leave a whole original root out. Compare mean cosine similarity to each other-root arm.
    Only balanced, completed trial sets. Refit after shuffling labels inside original matched blocks.
    """
    arms = sorted({r["arm"] for r in rows})
    blocks = {}
    for i, r in enumerate(rows):
        blocks.setdefault(r["block"], []).append(i)
    if len(texts) != len(rows) or any(sorted(rows[i]["arm"] for i in b) != arms for b in blocks.values()):
        raise ValueError("Unbalanced cue test")
    if any(r["status"] != "completed" for r in rows):
        return {"skipped": "Incomplete block. Avoid inferring arm from failure."}
    # No fitted vocabulary weights, no generated code, reference questions, model calls or metadata.
    tokens = [Counter(re.findall("[a-z]{3,}", s.lower())) for s in texts]
    vocab = {t: i for i, t in enumerate(sorted({t for c in tokens for t in c}))}
    x = np.zeros((len(rows), len(vocab)))
    for i, c in enumerate(tokens):
        for t, n in c.items():
            x[i, vocab[t]] = 1 + np.log(n)
    x /= np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True))
    roots = np.array([r["root"] for r in rows])
    sim = (x @ x.T) * (roots[:, None] != roots[None, :])
    truth = np.array([arms.index(r["arm"]) for r in rows])
    rng = np.random.default_rng(5523)
    perm = np.tile(truth, (draws + 1, 1))
    for b in blocks.values():
        perm[1:, b] = rng.permuted(perm[1:, b], axis=1)
    votes = sim @ np.eye(len(arms))[perm]
    maxima = votes.max(axis=2, keepdims=True)
    hits = votes == maxima
    scores = ((hits * np.eye(len(arms))[perm]).sum(axis=2) / hits.sum(axis=2)).mean(axis=1)
    return {
        "accuracy": round(float(scores[0]), 4),
        "chance": round(1 / len(arms), 4),
        "permutation_p": round(float((scores >= scores[0]).mean()), 4),
        "shuffles": draws,
    }


def contrast(rows, target, against):
    roots = sorted({r["root"] for r in rows})
    values = []
    for root in roots:
        scores = [
            [r[target] for r in rows if r["root"] == root and r["arm"] == arm] for arm in ("S", against)
        ]
        if any(len(s) != 2 for s in scores):
            raise ValueError("Each parent requires two attempts per arm")
        values.append((sum(scores[0]) - sum(scores[1])) / 2)
    v = np.array(values)
    reps = np.random.default_rng(981).choice(v, (20000, len(v))).mean(axis=1)
    wins, losses = int((v > 0).sum()), int((v < 0).sum())
    return {
        "pp": round(100 * float(v.mean()), 1),
        "wins": wins,
        "ties": int((v == 0).sum()),
        "losses": losses,
        "follow_up": bool(v.mean() >= 0.2 and wins * 4 >= 3 * (wins + losses)),
        "bootstrap95_pp": np.round(np.percentile(reps, [2.5, 97.5]) * 100, 1).tolist(),
        "excluding_family_pp": {
            k: round(100 * float(np.mean([d for d, r in zip(v, roots) if r[:-1] != k])), 1)
            for k in sorted({r[:-1] for r in roots})
        },
    }


def overview(rows):
    results = {}
    for field in ("transformed", "uptake", "success", "model_success", "both"):
        results[field] = {
            "counts": {a: sum(r[field] for r in rows if r["arm"] == a) for a in replication.ARMS},
            **{"S-" + a: contrast(rows, field, a) for a in "DN"},
        }
    return results


def verify_submission(dest, meta, key, p, parent):
    """Verify the blinded inputs against the transcript and checked implementation before joining."""
    if p["root"] != meta["branch"] or p["question"] != parent["question"]:
        raise ValueError("Wrong inherited question")
    with Campaign(meta["name"], root=dest / "jobs") as c:
        (job,) = c.jobs()
        audit(c, meta, job)
        if job["final_candidate_id"] != key["candidate"] or job["status"] != p["status"]:
            raise ValueError("Wrong submission")
        if job["status"] == "completed":
            program, _ = masked_programs(c, job)
            if any(p[k] != v for k, v in program.items()) or p["proposal"] != job["proposal"]:
                raise ValueError("Review does not match job")
            exp = c.archive.get_experiment(job["experiments"][key["candidate"]])
            if replication.pilot.cost(exp) != p["cost"]:
                raise ValueError("Wrong profile")
        return job


def analyze(base, out):
    prior = base.name == PILOT
    links = load(base / "review/link.json")
    review = base / "review"
    n = len(links)
    if load(review / "rubric.json") != dict_payload():
        raise ValueError("Review rubric mismatch")
    if prior:
        from experiments.depth_results import report

        report(base)
        write_rows(out / "frontiers.tsv", sensitivity(base))
    else:
        replication.verify(base)
        if n != 54:
            raise ValueError("Incomplete review")
    model = {t: ratings(review / f"model-{t}.tsv", t, n) for t in LABELS}
    if not prior:
        manual = {t: ratings(out / f"manual-{t}.tsv", t, n) for t in LABELS}
        if load(review / "manual-lock.json") != {t: digest(v) for t, v in manual.items()}:
            raise ValueError("Manual ratings changed")
    raw = dict(packets(base))
    if set(raw) != set(links) or any(len({v[t] for v in links.values()}) != n for t in LABELS):
        raise ValueError("Invalid blind key")
    rows = []
    texts = []
    full = []
    requests = {}
    for dest in directories(base):
        if prior:
            scores = depth_selection.ratings(dest / "ratings.tsv")
        else:
            parents = load(dest / "parents.json")
            jobs = {j["name"]: j for j in load(dest / "manifest.json")["jobs"]}
            seen = set()
        for case, key in load(dest / "key.json").items():
            k = f"{dest.name}/{case}"
            p = raw[k]
            indices = links[k]
            done = p["status"] == "completed"
            for kind, data in views(p).items():
                i = indices[kind]
                code = digest([kind, data, dict_payload()])
                record = load(review / "responses" / f"{code}.json")
                if (
                    load(review / kind / f"{i}.json") != data
                    or record["input_hash"] != code
                    or {"case": i, **record["rating"]} != model[kind][i]
                ):
                    raise ValueError("Changed review")
                if "usage" in record:
                    requests[code] = record["usage"]
            if prior:
                operation = scores[case]["operation"]
                uptake = scores[case]["uptake"]
                block = f"{dest.name}/{key['branch']}"
                stats = {}
                full.append(
                    " ".join([p["diagnosis"], p["witness"], *p["proposal"].values(), *p["report"].values()])
                )
            else:
                name = key["name"]
                meta = jobs[name]
                if (meta["arm"], meta["branch"]) != (key["arm"], key["branch"]) or name in seen:
                    raise ValueError("Bad job linkage")
                seen.add(name)
                job = verify_submission(dest, meta, key, p, parents[meta["branch"]])
                block = f"{meta['branch']}/{meta['rep']}"
                operation = manual["programs"][indices["programs"]]["label"]
                target = manual["questions"][indices["questions"]]["label"]
                if any((label == "missing") == done for label in (operation, target)):
                    raise ValueError("Unexpected missing score")
                uptake = int(target == "clear")
                stats = {
                    "parent": parents[meta["branch"]]["source"],
                    "candidate": key["candidate"],
                    "ablation": int(bool(job["ablation_candidate_id"])),
                    "checks": len(job["draft_checks"]),
                    "calls": job["usage"].get("calls", 0),
                    **{
                        k: job["usage"].get(k, 0)
                        for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")
                    },
                    "params": p.get("cost", {}).get("params"),
                    "flops": p.get("cost", {}).get("flops"),
                }
            mo = model["programs"][indices["programs"]]["label"]
            mq = model["questions"][indices["questions"]]["label"]
            success = int(done and operation == "transformation" and uptake)
            alt = int(done and mo == "transformation" and mq == "clear")
            rows.append(
                {
                    "block": block,
                    "case": case,
                    "root": p["root"],
                    "arm": key["arm"],
                    "status": p["status"],
                    **indices,
                    "operation": operation,
                    "transformed": int(operation == "transformation"),
                    "uptake": uptake,
                    "success": success,
                    "model_operation": mo,
                    "model_uptake": mq,
                    "model_success": alt,
                    "both": success * alt,
                    **stats,
                }
            )
            packet = views(p)["questions"]
            texts.append(" ".join(packet["proposal"].values()) if done else "")
    summary = {
        metric: agreement([r[metric] for r in rows], values)
        for metric, values in (
            ("operation", [r["model_operation"] for r in rows]),
            ("transformed", [int(r["model_operation"] == "transformation") for r in rows]),
            ("uptake", [int(r["model_uptake"] == "clear") for r in rows]),
            ("success", [r["model_success"] for r in rows]),
        )
    }
    summary["cues"] = cue_test(rows, texts)
    if prior:
        summary["original_cues"] = cue_test(rows, full)
    else:
        summary["contrasts"] = overview(rows)
        summary["generation"] = {
            k: sum(r[k] for r in rows)
            for k in (
                "calls",
                "checks",
                "ablation",
                "prompt_tokens",
                "cached_tokens",
                "completion_tokens",
                "reasoning_tokens",
            )
        }
    summary["classifier"] = {
        "calls": len(requests),
        **{t: sum(u[t] for u in requests.values()) for t in ("input_tokens", "output_tokens")},
    }
    for t in LABELS:
        write_rows(out / f"model-{t}.tsv", list(model[t].values()))
    write_rows(out / "cases.tsv", rows)
    save(out / "summary.json", summary)
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    analyze(folder(args.study), args.out)


if __name__ == "__main__":
    main()
