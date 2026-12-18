"""Run a frozen block of isolated CPU workers without modifying previous study protocols."""

import json
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from cspace.agents.campaign import Campaign, JobPlan, JobRecord
from cspace.agents.history import export_transcripts
from cspace.agents.mini import check_version
from cspace.agents.replay import digest
from cspace.hashing import sha256_file
from experiments import depth_pilot as pilot
from experiments import inheritance, replication
from experiments.inheritance import load, save
from experiments.inheritance_review import audit


def describe(c, row, parent, design):
    (job,) = c.jobs()
    plan = JobPlan(**job["plan"])
    worker = design.worker(c, None, plan)
    messages, tools = worker.initial_request()
    check_version(c.config)
    cfg = c.config
    note = design.note(parent, row)
    evidence = {"wave": plan.wave, "parent": c.seed_id, "supplement": digest(note)}
    if (
        cfg != dict(parent["cfg"], depth_arm="N", study_arm=row["arm"])
        or cfg["executor"]["kind"] != "wsl-bwrap-cpu"
        or (cfg["model_snapshot"], cfg["reasoning_effort"], cfg["max_checks"], cfg["max_turns"])
        != ("gpt-6.1-terra", "high", 5, 50)
        or worker.note != note
        or worker.workspace.base != parent["code"]
        or worker.workspace.recipe != parent["recipe"]
        or plan.wave != row["wave"]
        or plan.research_parent_id != c.seed_id
        or c.get_snapshot(plan.evidence_snapshot_id) != evidence
    ):
        raise ValueError("Unmatched input " + c.name)
    return {
        "parent": c.seed_id,
        "tools": digest(tools),
        "prompt": digest(messages),
        "reveal": digest(worker.reveal()),
        "plan": digest(job["plan"]),
    }


def initialize(dest, row, p, design):
    folder = dest / "jobs" / row["name"]
    folder.mkdir(parents=True)
    # N supplies the common depth-pilot tool interface. The design replaces its exercise.
    save(folder / "campaign.json", dict(p["cfg"], depth_arm="N", study_arm=row["arm"]))
    note = design.note(p, row)
    (folder / "supplement.txt").write_text(note, encoding="utf-8", newline="\n")
    with Campaign(row["name"], root=folder.parent) as c:
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "model.py").write_text(p["code"], encoding="utf-8", newline="\n")
            if p["recipe"]:
                save(Path(temp) / "train_config.json", p["recipe"])
            seed, _ = c.archive.add_candidate(temp, action_mode="seed")
        cid = seed["id"]
        wave = row["wave"]
        c.record_candidate(cid, None, wave - 1, None, "seed", None, None)
        packet = {"wave": wave, "parent": cid, "supplement": digest(note)}
        sid = "snap_" + digest(packet)[:12]
        with c.db:
            c._meta_set("config_hash", digest(c.config))
            c._meta_set("seed_id", cid)
            c.db.execute("INSERT INTO snapshots VALUES (?, ?, ?)", (sid, wave, json.dumps(packet)))
        slot = int(p["root"][-1]) - 1
        plan = JobPlan(
            f"j{wave:03d}_{slot}", wave, slot, "challenge", c._new_origin(wave, slot),
            cid, sid, role="independent",
        )
        c.save_job(JobRecord(plan=asdict(plan)))
        return {**row, **describe(c, row, p, design)}


def fingerprint(design):
    return {
        "dependencies": replication.fingerprint(),
        "engine": sha256_file(Path(__file__)),
        "design": design.fingerprint(),
    }


def prepare(dest, design, parents):
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "manifest.json").exists() or (dest / "jobs").exists():
        raise ValueError("Study already exists")
    save(dest / "parents.json", parents)
    rows = [initialize(dest, r, parents[r["branch"]], design) for r in design.schedule()]
    design.validate(rows)
    save(dest / "manifest.json", {
        "created": datetime.now(UTC).isoformat(), "files": fingerprint(design),
        "parents": digest(parents), "jobs": rows,
    })


def verify(dest, design):
    manifest = load(dest / "manifest.json")
    parents = load(dest / "parents.json")
    rows = manifest["jobs"]
    if (
        manifest["parents"] != digest(parents)
        or manifest["files"] != fingerprint(design)
        or set(parents) != {row["branch"] for row in rows}
    ):
        raise ValueError("Changed study or dependencies")
    design.validate(rows)
    for r in rows:
        with Campaign(r["name"], root=dest / "jobs") as c:
            if r != {**r, **describe(c, r, parents[r["branch"]], design)}:
                raise ValueError("Modified job " + r["name"])
    return rows


def preflight(dest, rows):
    pilot.preflight(dest, rows)
    parents = load(dest / "parents.json")
    for row in rows:
        with Campaign(row["name"], root=dest / "jobs") as c:
            if pilot.cost(c.control()) != parents[row["branch"]]["cost"]:
                raise ValueError("Common-work probe changed for " + row["name"])


def run(dest, rows, design, concurrency=18):
    from cspace.cli import _llm

    with Campaign(rows[0]["name"], root=dest / "jobs") as c:
        llm = _llm(c.config["model_snapshot"], c.config["reasoning_effort"], config=c.config)

    def one(r):
        with Campaign(r["name"], root=dest / "jobs") as c:
            (job,) = c.jobs()
            if job["status"] == "planned":
                if job["started"]:
                    job.update(status="agent_failure", error="Interrupted attempt retained.")
                    record = JobRecord(**job)
                else:
                    c.save_job(JobRecord(plan=job["plan"], started=time.time()))
                    record = design.worker(c, llm, JobPlan(**job["plan"]), log=lambda m: None).run()
                c.save_job(record)
                job = asdict(record)
            audit(c, r, job)
            export_transcripts(c)
            print(r["name"], job["status"], job["usage"].get("calls"), flush=True)
            return job["status"]

    # A failed first call must not exhaust a whole study on an unavailable endpoint.
    first = next((r for r, j in inheritance.records(dest) if j["status"] == "planned" and not j["started"]), None)
    if first:
        state = one(first)
        if state != "completed":
            raise RuntimeError(f"First new attempt ended with {state}. Check the saved record before resuming.")
    with ThreadPoolExecutor(concurrency) as pool:
        print(Counter(pool.map(one, [r for r in rows if not first or r["name"] != first["name"]])), flush=True)


def status(dest):
    counts = Counter()
    for _, job in inheritance.records(dest):
        state = job["status"]
        counts["running" if state == "planned" and job["started"] else state] += 1
        counts["calls"] += job["usage"].get("calls", 0)
        counts["checks"] += len(job["draft_checks"])
    return counts
