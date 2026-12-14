"""Non-adaptive, blocked S/D/N replication. Keep the hashed pilot implementation intact."""

import argparse
import json
import random
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock

from cspace.agents import formalization, replay
from cspace.agents.campaign import Campaign, JobPlan, JobRecord
from cspace.agents.history import export_transcripts
from cspace.agents.mini import check_version
from cspace.agents.worker import Worker
from cspace.evaluator.version import evaluator_version
from cspace.hashing import sha256_file
from cspace.paths import ROOT
from experiments import depth_pilot as pilot
from experiments import inheritance as old
from experiments.formalization_review import _program
from experiments.inheritance import load, save

ARMS = "SDN"
REFERENCES = {
    "depth1": "A1",
    "depth2": "C1",
    "depth4": "A2",
    **{f"{family}{i}": "C1" for family in ("memory", "sharing") for i in range(1, 4)},
}
PROTOCOL = ROOT / "docs/replication/protocol.md"
PERMISSION = "You may revise any defining architectural rule within the task requirements."


def instruction(arm):
    if arm == "N":
        return formalization.analysis_instruction("N")
    if arm == "S":
        task = formalization.analysis_instruction("S")
    elif arm == "D":
        task = (
            "Before choosing a modification, use record_analysis exactly once. "
            "Write seven short observations, one per item. Do not propose solutions in this step. "
            "Describe the starting implementation. State seven distinct factual observations "
            "about operations in the code, each directly verifiable from the source. "
            "Commit your hypothesis in a later reply."
        )
    else:
        raise ValueError(arm)
    return task + " " + PERMISSION


class ReplicationWorker(pilot.DepthWorker):
    def __init__(self, camp, llm, plan, log=print):
        Worker.__init__(self, camp, llm, plan, log)
        self.arm = self.screen = self.cfg["replication_arm"]
        self.sketch_turn = None
        self.note = (camp.dir / "supplement.txt").read_text(encoding="utf-8")
        if (
            self.arm not in tuple(ARMS)
            or self.cond != "ordinary"
            or not self.seed_only
            or not camp.engineering
            or self.lineage
            or self.cfg["device"] != "cpu"
            or self.cfg["workflow"] != "autonomous"
            or self.cfg["harness"] != "mini"
            or any(self.cfg.get(k) for k in ("communication", "history_peers", "evolution_root"))
            or (plan.wave, plan.role, plan.mode) != (6, "independent", "challenge")
        ):
            raise ValueError("Unexpected replication configuration")

    def initial_request(self):
        messages, tools = super().initial_request()
        original = formalization.analysis_instruction(self.arm)
        system = messages[0]["content"]
        if system.count(original) != 1:
            raise ValueError("Unexpected pilot prompt")
        messages[0]["content"] = system.replace(original, instruction(self.arm))
        return messages, tools


def parents():
    source = replay.folder(pilot.SOURCE)
    prior = load(source / "manifest.json")
    seeds = load(source / "parents.json")
    if (
        prior["parents"] != replay.digest(seeds)
        or prior["files"] != old.fingerprint()
        or prior["evaluator"] != evaluator_version()
    ):
        raise ValueError("Changed G5 parents or harness")
    key = load(source / "review-key.json")
    result = {}
    for root, suffix in REFERENCES.items():
        name = root + "-" + suffix
        row = key[name]
        seed = seeds[root]
        pair = load(source / "blind/programs" / (row["program"] + ".json"))
        with Campaign(name, root=source / "jobs") as c:
            (job,) = c.jobs()
            cid = job["final_candidate_id"]
            cfg = dict(c.config)
            # One CPU thread per sandbox. Keep two WSL CPUs available for the host.
            cfg["executor"] = {**cfg["executor"], "slots": 6}
            if (
                cfg.pop("inheritance_arm") != suffix[0]
                or job["status"] != "completed"
                or row["candidate"] != cid
                or row["source_hash"] != replay.digest(pair)
                or (pair["parent"], pair["recipe"]) != (seed["code"], seed["recipe"])
                or _program(c, cid) != (pair["child"], seed["recipe"])
                or pair["child_recipe"] != seed["recipe"]
            ):
                raise ValueError("Reference mismatch " + name)
            ref = {
                "source": name,
                "code": pair["child"],
                "recipe": seed["recipe"],
                "cost": pilot.cost(c.archive.get_experiment(job["experiments"][cid])),
            }
        result[root] = {
            "root": root,
            "source": seed["source"],
            "code": seed["code"],
            "recipe": seed["recipe"],
            "question": seed["supplements"]["C"],
            "cfg": cfg,
            "ref": ref,
        }
    if len({p["code"] for p in result.values()}) != len(REFERENCES):
        raise ValueError("Duplicate parent")
    return result


def supplement(p):
    family = p["root"][:-1]
    claim = {
        "depth": "Its conditional FFN work runs on every token.",
        "memory": "Its attention has dense causal access to past tokens.",
        "sharing": "It uses independent weights across layers.",
    }[family]
    return pilot.supplement(p).replace("Its conditional FFN work runs on every token.", claim)


def schedule():
    rng = random.Random(121324)
    for rep in (1, 2):
        for root in rng.sample(sorted(REFERENCES), len(REFERENCES)):
            for arm in rng.sample(ARMS, len(ARMS)):
                yield {"name": f"{root}-{arm}{rep}", "branch": root, "arm": arm, "rep": rep}


def describe(c, row, p):
    (job,) = c.jobs()
    plan = JobPlan(**job["plan"])
    worker = ReplicationWorker(c, None, plan)
    messages, tools = worker.initial_request()
    check_version(c.config)
    cfg = c.config
    note = supplement(p)
    if (
        cfg != dict(p["cfg"], replication_arm=row["arm"])
        or cfg["executor"]["kind"] != "wsl-bwrap-cpu"
        or (cfg["model_snapshot"], cfg["reasoning_effort"], cfg["max_checks"], cfg["max_turns"])
        != ("gpt-6.1-terra", "high", 5, 50)
        or worker.note != note
        or worker.workspace.base != p["code"]
        or worker.workspace.recipe != p["recipe"]
        or c.get_snapshot(plan.evidence_snapshot_id) != evidence(c.seed_id, note)
    ):
        raise ValueError("Unmatched input " + c.name)
    return {
        "parent": c.seed_id,
        "tools": replay.digest(tools),
        "prompt": replay.digest(messages),
        "reveal": replay.digest(worker.reveal()),
        "plan": replay.digest(job["plan"]),
    }


def evidence(seed_id, note):
    return {"wave": 6, "parent": seed_id, "supplement": replay.digest(note)}


def initialize(dest, row, p):
    folder = dest / "jobs" / row["name"]
    folder.mkdir(parents=True)
    save(folder / "campaign.json", dict(p["cfg"], replication_arm=row["arm"]))
    note = supplement(p)
    (folder / "supplement.txt").write_text(note, encoding="utf-8", newline="\n")
    with Campaign(row["name"], root=folder.parent) as c:
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "model.py").write_text(p["code"], encoding="utf-8", newline="\n")
            if p["recipe"]:
                save(Path(temp) / "train_config.json", p["recipe"])
            seed, _ = c.archive.add_candidate(temp, action_mode="seed")
        cid = seed["id"]
        c.record_candidate(cid, None, 5, None, "seed", None, None)
        packet = evidence(cid, note)
        sid = "snap_" + replay.digest(packet)[:12]
        with c.db:
            c._meta_set("config_hash", replay.digest(c.config))
            c._meta_set("seed_id", cid)
            c.db.execute("INSERT INTO snapshots VALUES (?, ?, ?)", (sid, 6, json.dumps(packet)))
        slot = int(p["root"][-1]) - 1
        plan = JobPlan(
            f"j006_{slot}", 6, slot, "challenge", c._new_origin(6, slot), cid, sid, role="independent"
        )
        c.save_job(JobRecord(plan=asdict(plan)))
        return {**row, **describe(c, row, p)}


def validate(rows):
    expected = list(schedule())
    if len(rows) != 54 or len(rows) != len(expected) or len({r["tools"] for r in rows}) != 1:
        raise ValueError("Incomplete or mismatched study")
    for row, plan in zip(rows, expected):
        if any(row[k] != v for k, v in plan.items()):
            raise ValueError("Modified schedule")
    for root in REFERENCES:
        group = [r for r in rows if r["branch"] == root]
        if (
            len({(r["reveal"], r["parent"]) for r in group}) != 1
            or len({r["prompt"] for r in group}) != 3
            or len({(r["arm"], r["prompt"]) for r in group}) != 3
        ):
            raise ValueError("Mismatched triplets")


def fingerprint():
    return {
        "pilot": pilot.fingerprint(),
        "runner": sha256_file(Path(__file__)),
        "protocol": sha256_file(PROTOCOL),
        "evaluator": evaluator_version(),
    }


def prepare(dest):
    seeds = parents()
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "parents.json", seeds)
    rows = [initialize(dest, row, seeds[row["branch"]]) for row in schedule()]
    validate(rows)
    save(
        dest / "manifest.json",
        {
            "created": datetime.now(UTC).isoformat(),
            "files": fingerprint(),
            "parents": replay.digest(seeds),
            "jobs": rows,
        },
    )


def compatible(files):
    current = fingerprint()
    if current == files:
        return True
    # The first launch predates the CLI status fix. Recognize only that exact
    # pair of builds and still require identical dependencies and protocol.
    versions = load(PROTOCOL.with_name("runner.json"))
    return (
        files["runner"] == versions["launched"]
        and current["runner"] == versions["status_fix"]
        and current == dict(files, runner=versions["status_fix"])
    )


def verify(dest):
    manifest = load(dest / "manifest.json")
    seeds = load(dest / "parents.json")
    if (
        manifest["parents"] != replay.digest(seeds)
        or set(seeds) != set(REFERENCES)
        or not compatible(manifest["files"])
    ):
        raise ValueError("Changed study")
    rows = manifest["jobs"]
    validate(rows)
    for r in rows:
        with Campaign(r["name"], root=dest / "jobs") as c:
            if r != {**r, **describe(c, r, seeds[r["branch"]])}:
                raise ValueError("Modified job " + r["name"])
    return rows


def run(dest, rows):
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
                    record = ReplicationWorker(c, llm, JobPlan(**job["plan"]), log=lambda m: None).run()
                c.save_job(record)
                job = asdict(record)
            export_transcripts(c)
            print(r["name"], job["status"], job["usage"].get("calls"), flush=True)
            return job["status"]

    with ThreadPoolExecutor(18) as pool:
        print(Counter(pool.map(one, rows)), flush=True)


def status(dest):
    arms = {arm: Counter() for arm in ARMS}
    total = Counter()
    for row, job in old.records(dest):
        state = job["status"]
        if state == "planned" and job["started"]:
            state = "running"
        arms[row["arm"]][state] += 1
        total[state] += 1
        total["calls"] += job["usage"].get("calls", 0)
        total["checks"] += len(job["draft_checks"])
    return {"total": total, "arms": arms}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["verify", "run", "status", "export"])
    parser.add_argument("study")
    args = parser.parse_args()
    dest = replay.folder(args.study)
    if args.action == "status":
        print(json.dumps(status(dest)))
        return
    with FileLock(str(dest) + ".lock", timeout=0):
        if not dest.exists() and args.action in ("verify", "run"):
            prepare(dest)
        rows = verify(dest)
        if args.action in ("verify", "run"):
            pilot.preflight(dest, rows)
        if args.action == "run":
            run(dest, rows)
        if args.action in ("export", "run"):
            from experiments.depth_selection import export

            export(dest)


if __name__ == "__main__":
    main()
