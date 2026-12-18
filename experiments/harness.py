"""P1.5 pilot. Fresh engineering-only campaigns, paired by starting task and limit."""

import argparse
import json
import os
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from filelock import FileLock

from cspace.agents import mini, pi, prompts
from cspace.agents.campaign import DEFAULT_CONFIG, Campaign, JobPlan, JobRecord
from cspace.agents.llm import OpenAIResponses
from cspace.agents.protocol import MINI_VERSION, TERRA, TERRA_EFFORT, configure_model
from cspace.agents.replay import digest, folder
from cspace.agents.worker import Worker
from cspace.evaluator.version import evaluator_version
from cspace.hashing import sha256_file
from cspace.paths import ROOT
from cspace.task import record_task
from experiments import pressure

DOC = ROOT / "docs/harness"
REF = ROOT / "docs/pressure/preflight.json"
VERSIONS = {"pi": pi.VERSION, "mini": MINI_VERSION}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def schedule():
    pairs = [(k, level) for k in pressure.TASKS for level in ("tight", "relaxed")]
    pairs.remove(("parameters", "tight"))
    rng = random.Random(20261216)
    rng.shuffle(pairs)
    pairs.insert(0, ("parameters", "tight"))
    for metric, level in pairs:
        for harness in rng.sample(list(VERSIONS), 2):
            yield {"name": f"{metric}-{level}-{harness}", "metric": metric, "level": level, "harness": harness}


def runtime():
    install = os.environ["CSPACE_PI_HOME"]
    node = os.environ["CSPACE_PI_NODE"]
    env = os.environ["CSPACE_WSL_VENV"]
    script = """
set -eu
"$1" --version
"$1" -p "require('./node_modules/@earendil-works/pi-coding-agent/package.json').version"
sha256sum package-lock.json | cut -d' ' -f1
cd /tmp
"$2/bin/python" -c 'from cspace.evaluator.version import evaluator_version; print(evaluator_version())'
"""
    observed = subprocess.check_output(
        ["wsl.exe", "-d", "Ubuntu", "--cd", install, "--exec", "/bin/bash", "-c", script, "_", node, env],
        text=True, timeout=60,
    ).splitlines()
    expected = ["v24.11.0", pi.VERSION, sha256_file(ROOT / "tools/pi/package-lock.json"), evaluator_version()]
    if observed != expected or mini.VERSION != MINI_VERSION:
        raise ValueError(f"Runtime mismatch {observed!r}, expected {expected!r}")


def fingerprint():
    paths = [ROOT / "tools/pi" / f for f in ("package.json", "package-lock.json", "bridge.py")]
    paths += [Path(__file__), Path(pressure.__file__), DOC / "protocol.md", REF, ROOT / "cspace/executor.py",
              ROOT / "cspace/wsl_cpu.py", *sorted((ROOT / "cspace/agents").glob("*.py"))]
    return {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths}


def common_brief(c):
    reference = load(REF)["tasks"][c.config["metric"]]["controls"]["reference"]
    costs = {k: reference[k] for k in ("parameters", "step_flops", "value", "trace")}
    contract = prompts.contract(c.task, c.budget, c.config["max_params"]).split("- Smoke test:")[0]
    return "\n\n".join([
        "You are an autonomous research agent. Improve the supplied decoder for this task.",
        pressure.brief(c.task.spec["resource_target"]).strip(),
        contract.replace("on a frozen corpus (synthetic)", "with synthetic engineering checks only").strip(),
        "Starting CPU estimates " + json.dumps(costs),
        "You have 50 model turns and five official CPU checks shared by main and optional ablation. "
        "Consider alternatives. Record one testable hypothesis before the first official check. "
        "Use the same recipe for any ablation. Check and submit your chosen implementation with the tools. "
        "An unchanged starting model may be used as a comparison. A passing check does not measure loss. "
        "Do not hardcode the trace, hide request state, read external data or modify the evaluator.",
    ])


class HarnessWorker(Worker):
    def initial_request(self):
        if self.cfg["harness"] == "pi":
            interface = (
                "Use your native coding tools in /work. You may run independent local diagnostics "
                "with CPU PyTorch. Work on model.py, train_config.json and optionally ablation.py. "
                "Use the research MCP tools record_hypothesis, run_checks and submit_experiment. "
                "They read the current files from /work. After a change, check again before submitting. "
                "Submission ends the job."
            )
        else:
            interface = (
                "Use the private drafting tools. Every response must be a tool call. Use record_hypothesis "
                "before writing, write_model or edit_model to implement, run_checks to verify, and "
                "submit_experiment to finish. After a change, check again before submitting. "
                "Submission ends the job."
            )
        return [{"role": "system", "content": interface},
                {"role": "user", "content": common_brief(self.c) + "\n\n" + self._parent_block()}], self.tool_specs()


def describe(c, worker_cls=HarnessWorker):
    (record,) = c.jobs()
    worker = worker_cls(c, None, JobPlan(**record["plan"]))
    messages, tools = worker.initial_request()
    return {"version": c.config["harness_version"], "task": c.task.task_hash, "seed": c.seed_id,
            "common": digest(messages[1]), "messages": digest(messages), "tools": digest(tools),
            "plan": digest(record["plan"]), "config": sha256_file(c.dir / "campaign.json")}


def prepare_job(base, row, refs, worker_cls=HarnessWorker):
    metric, harness = row["metric"], row["harness"]
    pack = base / "packs" / metric / row["level"]
    if sha256_file(pack / "bundle/model.py") != refs[metric]["controls"]["reference"]["sha256"]:
        raise ValueError("Starting model differs from the preflight")
    cfg = dict(DEFAULT_CONFIG, condition="ordinary", evaluation_mode="engineering", independent=True,
               workflow="autonomous", harness=harness, harness_version=VERSIONS[harness], metric=metric,
               device="cpu", executor={"kind": "wsl-bwrap-cpu", "slots": 4}, max_turns=50, max_checks=5)
    if "arm" in row:
        cfg["pressure_arm"] = row["arm"]
    configure_model(cfg)
    record_task(cfg, pack / "task")
    path = base / "jobs" / row["name"]
    path.mkdir(parents=True)
    save(path / "campaign.json", cfg)
    with Campaign(row["name"], root=path.parent) as c:
        seed, _ = c.archive.add_candidate(pack / "bundle", action_mode="seed")
        cid = seed["id"]
        c.record_candidate(cid, None, 0, None, "seed", None, None)
        snapshot = {"wave": 1, "entries": []}
        sid = "snap_" + digest(snapshot)[:12]
        with c.db:
            c._meta_set("seed_id", cid)
            c._meta_set("config_hash", digest(cfg))
            c.db.execute("INSERT INTO snapshots VALUES (?, ?, ?)", (sid, 1, json.dumps(snapshot)))
        plan = JobPlan("j001_0", 1, 0, "challenge", c._new_origin(1, 0), cid, sid, role="independent")
        c.save_job(JobRecord(plan=asdict(plan)))
        return {**row, **describe(c, worker_cls)}


def prepare(base):
    base.mkdir(parents=True, exist_ok=True)
    if (base / "manifest.json").exists() or (base / "jobs").exists():
        raise FileExistsError("Use verify for an existing study")
    refs = load(REF)["tasks"]
    pressure.prepare(base / "packs", refs)
    rows = []
    for row in schedule():
        rows.append(prepare_job(base, row, refs))
    save(base / "manifest.json", {"rows": rows, "files": fingerprint(), "evaluator": evaluator_version()})


def verify(base):
    data = load(base / "manifest.json")
    if data["files"] != fingerprint() or data["evaluator"] != evaluator_version():
        raise ValueError("Frozen dependency changed")
    rows = data["rows"]
    for row, expected in zip(rows, schedule(), strict=True):
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Wrong assignment")
        with Campaign(row["name"], root=base / "jobs") as c:
            if {**expected, **describe(c)} != row:
                raise ValueError("Changed input " + row["name"])
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if any(a[k] != b[k] for k in ("task", "seed", "common", "plan")):
            raise ValueError("Unmatched pair")
    return rows


def job_path(base, row):
    return base / "jobs" / row["name"]


def run_one(base, row, worker_cls=HarnessWorker):
    path = job_path(base, row)
    marker = path / "started.json"
    final = path / "result.json"
    if final.exists():
        return load(final)
    with Campaign(row["name"], root=path.parent) as c:
        (record,) = c.jobs()
        if marker.exists() or record["started"]:
            if marker.exists() and load(marker).get("assignment", digest(row)) != digest(row):
                raise ValueError("Changed started assignment")
            if record["finished"] or (record["status"] == "completed" and record["final_candidate_id"]
                                      and record["trajectory"] and record["transcript"]):
                result = record
            else:
                result = {**record, "status": "agent_failure", "error": "Interrupted attempt. Retained without retry."}
        else:
            llm = OpenAIResponses(TERRA, reasoning_effort=TERRA_EFFORT)
            worker = worker_cls(c, llm, JobPlan(**record["plan"]))
            with marker.open("x", encoding="utf-8") as f:
                json.dump({"time": time.time(), "assignment": digest(row)}, f)
            print("started", row["name"], flush=True)
            try:
                job = worker.run()
            except Exception as exc:
                job = worker.job
                job.status = "agent_failure"
                job.error = "Runner error " + type(exc).__name__
                job.finished = time.time()
            c.save_job(job)
            result = asdict(job)
        save(final, result)
        print(row["name"], result["status"], result["usage"].get("calls", 0), flush=True)
        return result


def run(base, rows):
    runtime()
    with ThreadPoolExecutor(max_workers=6) as pool:
        def batch(block):
            results = list(pool.map(lambda r: run_one(base, r), block))
            if any(r["status"] != "completed" for r in results):
                raise RuntimeError("Paused after failed assignment. Review recorded outcomes before continuing.")
        batch(rows[:2])
        for start in range(2, len(rows), 6):
            batch(rows[start:start + 6])


def status(base, rows):
    counts = Counter()
    for row in rows:
        path = job_path(base, row)
        if (path / "result.json").exists():
            counts[load(path / "result.json")["status"]] += 1
        else:
            counts["started" if (path / "started.json").exists() else "planned"] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "status", "run", "report"))
    parser.add_argument("study")
    args = parser.parse_args()
    base = folder(args.study)
    if args.action == "status":
        print(status(base, load(base / "manifest.json")["rows"]))
        return
    base.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(base) + ".lock", timeout=0):
        if args.action == "prepare":
            runtime()
            prepare(base)
        rows = verify(base)
        if args.action == "run":
            run(base, rows)
        if args.action == "report":
            from experiments.harness_report import report
            report(base, rows)
        print(status(base, rows))


if __name__ == "__main__":
    main()
