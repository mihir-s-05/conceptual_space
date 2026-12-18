"""Independent post-submission validation of exactly the frozen main and control files."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from filelock import FileLock

from cspace.agents.campaign import Campaign
from cspace.agents.replay import digest, folder
from cspace.evaluator.resources import budget_checks
from cspace.evaluator.version import evaluator_version
from cspace.task import load_task
from experiments import harness, harness_report, pressure_study, pressure_tasks


def audit(base, row, campaign):
    path = harness.job_path(base, row)
    job = harness.load(path / "result.json")
    if harness.load(path / "started.json")["assignment"] != digest(row):
        raise ValueError("Unknown start marker")
    if job["status"] == "completed":
        if campaign.jobs() != [job] or not job["initial_analysis"] or len(job["initial_analysis"]["items"]) != 6:
            raise ValueError("Missing initial observations or changed final receipt")
        events = json.loads(campaign.archive.get_bytes(job["trajectory"]))
        official = [e for e in events if e["type"] == "official" and not e["result"].startswith("ERROR")]
        committed = [e for e in official if e["name"] == "record_hypothesis"]
        notes = [e for e in official if e["name"] == "record_analysis"]
        if (len(notes) != 1 or len(committed) != 1 or notes[0]["args"]["items"] != job["initial_analysis"]["items"]
                or committed[0]["args"] != job["proposal"]
                or not notes[0]["turn"] < committed[0]["turn"] <= min(d["turn"] for d in job["draft_checks"])):
            raise ValueError("Analysis and hypothesis order could not be verified")
    metrics = harness_report.summarize_job(campaign, row, job)
    return job, metrics


def bundles(base, rows):
    """Deduplicate only byte-identical bundles on exactly the same validation task."""
    result = {}
    for row in rows:
        with Campaign(row["name"], root=base / "jobs") as c:
            job, _ = audit(base, row, c)
            if job["status"] != "completed":
                continue
            for cid in (job["final_candidate_id"], job["ablation_candidate_id"]):
                if not cid:
                    continue
                bundle = c.archive.get_candidate(cid)["bundle_hash"]
                for index in range(len(pressure_tasks.VALIDATION)):
                    path = base / "packs" / row["metric"] / row["level"] / f"validation-{index}"
                    key = digest([bundle, load_task(path).task_hash])
                    result[key] = (row["name"], bundle, path)
    return result


def check_record(result, bundle, task):
    if (result["task_hash"] != task.task_hash or result["bundle_hash"] != bundle
            or result["seeds"] != {"init": task.spec["validation_init"], "data": 0}
            or result["device"] != "cpu" or result["evaluator_version"] != evaluator_version()
            or result.get("checkpoints") or result.get("final") or result["status"] not in ("checked", "invalid")):
        raise ValueError("Invalid withheld record")
    if result["status"] == "invalid":
        return False
    target, profile = task.spec["resource_target"], result["profile"]
    rc = profile["resource"]
    values = {"parameters": result["params"]["total"], "step_flops": sum(profile["sample_flops"]) / 3}
    ok = True
    if target["metric"] in ("stream_bytes", "fork_bytes"):
        trace = rc["trace"]
        split = target["decode_partition"]
        if (trace["prefix_chunks"] != split["prefix_chunks"] or trace["suffix_chunks"] != split["suffix_chunks"]
                or trace["branches"] != (4 if target["metric"] == "fork_bytes" else 1)):
            raise ValueError("Unexpected withheld trace")
        values[target["metric"]] = trace["peak_retained_bytes"]
        ok = trace["decode_flops"] <= target["decode_flops_limit"]
    secondary = budget_checks(target, values["parameters"], values["step_flops"])
    value = values[target["metric"]]
    met = ok and value <= target["limit"] and all(v["met"] for v in secondary.values())
    if (not result["checks"]["passed"] or rc["value"] != value or rc["limit"] != target["limit"]
            or rc["secondary"] != secondary or rc["met"] != met or rc["metric"] != target["metric"]):
        raise ValueError("Inconsistent withheld measurement")
    return met


def validate(base, rows):
    cache = base / "validation"
    cache.mkdir(exist_ok=True)
    work = bundles(base, rows)

    def one(key):
        name, bundle, path = work[key]
        dest = cache / (key + ".json")
        if not dest.exists():
            with tempfile.TemporaryDirectory(prefix="cs_validate_") as tmp:
                with Campaign(name, root=base / "jobs") as c:
                    c.archive.materialize(bundle, tmp)
                record = pressure_tasks.measure(Path(tmp), path)
            check_record(record, bundle, load_task(path))
            harness.save(dest, record)
        saved = harness.load(dest)
        check_record(saved, bundle, load_task(path))
        return key, digest(saved)

    checks = {}
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(one, k) for k in work]
        for future in as_completed(futures):
            key, value = future.result()
            checks[key] = value
            print(f"Verified {len(checks)}/{len(work)}", flush=True)
    lock = base / "validation.lock.json"
    if lock.exists() and harness.load(lock) != checks:
        raise ValueError("Changed validation ledger")
    if not lock.exists():
        harness.save(lock, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    base = folder(parser.parse_args().study)
    with FileLock(str(base) + ".lock", timeout=0):
        harness.runtime()
        validate(base, pressure_study.verify(base))
