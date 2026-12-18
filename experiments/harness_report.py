"""Offline reconciliation of the two P1.5 harnesses. Never imports generated source."""

import csv
import json
import math
from collections import Counter
from statistics import median

from cspace.agents.campaign import Campaign
from cspace.agents.protocol import TERRA
from cspace.evaluator.resources import budget_checks
from cspace.evaluator.version import evaluator_version
from cspace.hashing import bundle_hash, implementation_hash
from experiments.harness import DOC, VERSIONS, digest, job_path, load, save


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def checked(c, job, target, cid):
    candidate = c.archive.get_candidate(cid)
    r = c.archive.get_experiment(job["experiments"][cid])
    manifest = candidate["files"]
    for key in manifest.values():
        c.archive.get_bytes(key)
    require(r["bundle_hash"] == bundle_hash(manifest) == candidate["bundle_hash"], "Wrong submitted bundle")
    require(r["candidate_id"] == cid and r["device"] == "cpu" and r["status"] == "checked", "Wrong experiment")
    require(r["task_hash"] == c.task.task_hash and r["evaluator_version"] == evaluator_version(), "Wrong version")
    require(r["seeds"] == c.config["seeds"] and r["checks"]["passed"] and not r["checkpoints"], "Bad evidence")
    require(not r.get("final") and not r.get("costs", {}).get("train_flops"), "Unexpected training")
    matches = [d for d in job["draft_checks"] if d["target"] == target and d["status"] == "checked"
               and d["bundle_hash"] == r["bundle_hash"] and d["files"] == manifest]
    require(matches, f"No successful {target} draft")
    archived = json.loads(c.archive.get_bytes(matches[-1]["result"]))
    require(all(r.get(k) == v for k, v in archived.items()), "Submitted draft and experiment differ")
    spec = c.task.spec["resource_target"]
    resource = r["profile"]["resource"]
    metric, limit = spec["metric"], spec["limit"]
    require(resource["metric"] == metric and resource["limit"] == limit, "Wrong objective")
    value = resource["value"]
    if metric == "parameters":
        measured = r["params"]["total"]
    elif metric == "step_flops":
        measured = sum(r["profile"]["sample_flops"]) / 3
    else:
        trace = resource["trace"]
        measured = trace["peak_retained_bytes"]
        require(trace["branches"] == (1 if metric == "stream_bytes" else 4), "Wrong trace")
        require(resource["work_met"] == (trace["decode_flops"] <= spec["decode_flops_limit"]), "Bad work flag")
    require(value == measured and math.isclose(resource["ratio"], value / limit), "Bad measurement")
    secondary = budget_checks(spec, r["params"]["total"], r["profile"]["step_flops"])
    require(resource.get("secondary", {}) == secondary, "Wrong secondary costs")
    require(resource["met"] == (value <= limit and resource.get("work_met", True)
                                and all(v["met"] for v in secondary.values())), "Bad target flag")
    return candidate, r


def recorded_usage(c, job):
    """A stopped worker can have logged full responses after its last job snapshot."""
    rows = c.db.execute(
        "SELECT unit, amount, meta FROM ledger WHERE ledger='inference' AND ref=? ORDER BY id",
        (job["plan"]["id"],),
    )
    amounts = Counter()
    units = Counter()
    calls = reasoning = compactions = 0
    for unit, amount, meta in rows:
        if unit not in ("input_tokens", "cached_input_tokens", "output_tokens"):
            continue
        amounts[unit] += int(amount)
        units[unit] += 1
        if unit == "output_tokens":
            details = json.loads(meta)
            reasoning += details["reasoning_tokens"]
            if details.get("operation") == "compaction":
                compactions += 1
            else:
                calls += 1
    require(units["input_tokens"] == units["cached_input_tokens"] == units["output_tokens"],
            "Incomplete inference ledger")
    usage = {
        "calls": calls, "prompt_tokens": amounts["input_tokens"] + amounts["cached_input_tokens"],
        "cached_tokens": amounts["cached_input_tokens"], "completion_tokens": amounts["output_tokens"],
        "reasoning_tokens": reasoning, "compactions": compactions,
    }
    saved = job["usage"]
    for key, value in usage.items():
        prior = len(saved.get(key, [])) if key == "compactions" else saved.get(key, 0)
        require(value == prior or (not job.get("finished") and value > prior),
                f"Inference ledger disagrees with {key}")
    return usage


def summarize_job(c, row, job):
    usage = recorded_usage(c, job)
    done = job["status"] == "completed"
    checks = job["draft_checks"]
    require(len(checks) <= 5 and usage.get("calls", 0) <= 50, "Over budget")
    actions = Counter()
    compactions = usage["compactions"] if row["harness"] == "mini" else None
    if job.get("transcript"):
        transcript = json.loads(c.archive.get_bytes(job["transcript"]))
        if row["harness"] == "pi":
            events = json.loads(c.archive.get_bytes(job["trajectory"]))
            actions.update(e["toolName"] for e in events if e["type"] == "tool_execution_start")
            compactions = sum(e["type"] == "auto_compaction_end" for e in events)
            if done:
                require(any(e["type"] == "official" and e["name"] == "submit_experiment" and
                            not e["result"].startswith("ERROR") for e in events), "Missing Pi submission")
        else:
            actions.update(t["function"]["name"] for m in transcript for t in m.get("tool_calls", ()))
    edits = sum(actions[k] for k in ("write", "edit", "edit_model", "write_model"))
    main_checks = sum(d["target"] == "main" for d in checks)
    item = {k: row[k] for k in ("metric", "level", "harness")}
    item.update(status=job["status"], completed=int(done), met=0, ratio=None, value=None, limit=None,
                params=None, flops=None, decode_flops=None, implementation=None, changed=None,
                ablation=0, checks=len(checks), failed_checks=sum(d["status"] != "checked" for d in checks),
                main_checks=main_checks,
                ablation_checks=sum(d["target"] == "ablation" for d in checks),
                revisions=max(0, main_checks - 1),
                receipt_calls=job["usage"].get("calls", 0), trajectory_saved=int(bool(job.get("trajectory"))),
                edits=edits if job.get("transcript") else None,
                bash=actions["bash"] if job.get("transcript") else None, compactions=compactions,
                seconds=round(job["finished"] - job["started"], 1) if job.get("finished") and job.get("started") else None)
    for key in ("calls", "prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"):
        item[key] = usage.get(key, 0)
    if done:
        require(job["response_models"] == [TERRA], "Wrong model")
        require(job["proposal"] and job["transcript"] and job["trajectory"], "Missing research record")
        cid = job["final_candidate_id"]
        candidate, r = checked(c, job, "main", cid)
        require(candidate["research_parent_id"] == c.seed_id, "Wrong starting program")
        profile = r["profile"]
        resource = profile["resource"]
        item.update(met=int(resource["met"]), ratio=resource["ratio"], value=resource["value"],
                    limit=resource["limit"], params=r["params"]["total"], flops=profile["step_flops"],
                    decode_flops=resource.get("trace", {}).get("decode_flops"),
                    implementation=implementation_hash(candidate),
                    changed=int(candidate["files"]["model.py"] != c.archive.get_candidate(c.seed_id)["files"]["model.py"]))
        if job["ablation_candidate_id"]:
            _, other = checked(c, job, "ablation", job["ablation_candidate_id"])
            require(r["recipe"] == other["recipe"], "Unmatched ablation recipe")
            item["ablation"] = 1
    return item


def summary(cases):
    groups = {h: [c for c in cases if c["harness"] == h] for h in VERSIONS}
    pairs = [(r["metric"], r["level"]) for r in groups["pi"]]
    require(len(set(pairs)) == len(pairs) and pairs == [(r["metric"], r["level"]) for r in groups["mini"]],
            "Unmatched results")
    stats = {}
    for arm, rows in groups.items():
        totals = {k: sum(r[k] for r in rows if r[k] is not None) for k in (
            "completed", "met", "ablation", "checks", "failed_checks", "revisions", "edits", "bash",
            "main_checks", "ablation_checks", "receipt_calls", "trajectory_saved",
            "compactions", "calls", "prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens",
        )}
        medians = {k: median(r[k] for r in rows if r[k] is not None)
                   for k in ("calls", "completion_tokens", "seconds") if any(r[k] is not None for r in rows)}
        stats[arm] = {"assigned": len(rows), "totals": totals, "medians": medians,
                      "status": dict(Counter(r["status"] for r in rows))}
    for outcome in ("met", "completed"):
        delta = Counter(p[outcome] - m[outcome] for p, m in zip(groups["pi"], groups["mini"], strict=True))
        stats[outcome] = {"pi_only": delta[1], "ties": delta[0], "mini_only": delta[-1]}
    return stats


def report(base, rows):
    cases = []
    for row in rows:
        path = job_path(base, row)
        require((path / "result.json").is_file(), f"Unsettled job {row['name']}")
        require(load(path / "started.json")["assignment"] == digest(row), "Changed job")
        with Campaign(row["name"], root=path.parent) as c:
            job = load(path / "result.json")
            if job["status"] == "completed":
                require(c.jobs() == [job], "Database and final record disagree for " + row["name"])
            cases.append(summarize_job(c, row, job))
    result = summary(cases)
    result["manifest"] = digest(load(base / "manifest.json"))
    result["evaluator"] = evaluator_version()
    with (DOC / "cases.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cases[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    save(DOC / "summary.json", result)
    print(json.dumps(result))
