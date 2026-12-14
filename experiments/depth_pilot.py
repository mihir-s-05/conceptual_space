"""Paired conditional-depth pilot. Uses isolated mini workers and one archive per attempt."""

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

from cspace.agents import formalization, prompts, replay
from cspace.agents.campaign import Campaign, JobPlan, JobRecord
from cspace.agents.history import export_transcripts
from cspace.agents.mini import check_version
from cspace.agents.worker import Worker
from cspace.evaluator.version import evaluator_version
from cspace.hashing import sha256_file
from cspace.paths import ROOT
from experiments import formalization_review
from experiments import inheritance as old
from experiments import inheritance_review as review
from experiments.inheritance import load, save

REFERENCE = {"depth1": "A1", "depth2": "C1", "depth3": "A3", "depth4": "A2"}
SOURCE = "g6-inheritance-20261213"
PROTOCOL = ROOT / "docs/depth/protocol.md"


def fingerprint():
    paths = [
        Path(__file__),
        PROTOCOL,
        Path(review.__file__),
        Path(formalization_review.__file__),
        Path(__file__).with_name("depth_selection.py"),
    ]
    return {**old.fingerprint(), **{p.name: sha256_file(p) for p in paths}}


def cost(exp):
    profile = exp["profile"]
    if (
        exp["status"],
        exp["device"],
        exp["evaluator_version"],
        profile["batch"],
        profile["length"],
        profile["step_work"]["convention"],
    ) != ("checked", "cpu", evaluator_version(), 1, 512, "cspace-flops-v2"):
        raise ValueError("Need a checked CPU profile on the common probe")
    return {"params": exp["params"]["total"], "flops": profile["step_flops"]}


def roots():
    source = replay.folder(SOURCE)
    manifest = load(source / "manifest.json")
    parents = load(source / "parents.json")
    key = load(source / "review-key.json")
    if (
        replay.digest(parents) != manifest["parents"]
        or manifest["evaluator"] != evaluator_version()
        or manifest["files"] != old.fingerprint()
    ):
        raise ValueError("Changed original study")
    result = {}
    for group, suffix in REFERENCE.items():
        name = f"{group}-{suffix}"
        parent = parents[group]
        row = key[name]
        pair = load(source / "blind/programs" / (row["program"] + ".json"))
        with Campaign(name, root=source / "jobs") as c:
            cfg = dict(c.config)
            cfg.pop("inheritance_arm")
            (job,) = c.jobs()
            cid = job["final_candidate_id"]
            exp = c.archive.get_experiment(job["experiments"][cid])
            if (
                row["candidate"] != cid
                or job["status"] != "completed"
                or row["source_hash"] != replay.digest(pair)
                or pair["parent"] != parent["code"]
                or pair["recipe"] != parent["recipe"]
                or review._program(c, cid) != (pair["child"], pair["child_recipe"])
                or pair["child_recipe"] != pair["recipe"]
            ):
                raise ValueError("Reference mismatch")
            ref = {"code": pair["child"], "recipe": pair["child_recipe"], "cost": cost(exp), "source": name}
        result[group] = {
            "root": group,
            "source": parent["source"],
            "question": parent["supplements"]["C"],
            "code": parent["code"],
            "recipe": parent["recipe"],
            "ref": ref,
            "cfg": cfg,
        }
    return result


class DepthWorker(old.IsolatedWorker):
    def __init__(self, camp, llm, plan, log=print):
        Worker.__init__(self, camp, llm, plan, log)
        self.arm = self.cfg["depth_arm"]
        if (
            self.arm not in ("S", "N")
            or not self.seed_only
            or not camp.engineering
            or self.cond != "ordinary"
            or self.cfg["device"] != "cpu"
            or self.cfg.get("communication")
            or self.cfg.get("history_peers")
            or self.cfg.get("evolution_root")
            or self.lineage
            or self.cfg["workflow"] != "autonomous"
            or self.cfg["harness"] != "mini"
            or plan.wave not in (6, 7, 8)
            or plan.role != "independent"
            or plan.mode != "challenge"
        ):
            raise ValueError("Unexpected depth worker")
        self.screen = self.arm
        self.sketch_turn = None
        self.note = (camp.dir / "supplement.txt").read_text(encoding="utf-8")

    def tool_specs(self):
        tools = super().tool_specs()
        for tool, key, description in [
            (
                "record_analysis",
                "diagnosis",
                "One concrete problem or uncertainty about the starting model, before any handoff.",
            ),
            ("record_analysis", "witness", "Which operation in the starting code supports this diagnosis?"),
            (
                "record_hypothesis",
                "rival",
                "A competing causal explanation and the result that would distinguish it.",
            ),
            (
                "record_hypothesis",
                "direction",
                "How the idea follows the provided question or opens a different direction.",
            ),
        ]:
            schema = self.schemas[tool]
            schema["required"].append(key)
            schema["properties"][key] = {
                "type": "string",
                "pattern": r"\S",
                "maxLength": 1400,
                "description": description,
            }
        return tools

    def initial_request(self):
        system = f"""You research small causal language models. Respond with tool calls only.
Seek better prediction under the shared training budget. Consider quality, work, parameters, persistent
memory and new research opportunities separately. Temporary regressions are permissible. No parent-relative cap.
{prompts.contract(self.c.task, self.c.budget, self.cfg["max_params"])}
You have {self.cfg["max_turns"]} turns and {self.cfg["max_checks"]} CPU checks shared by your main and optional ablation.
No training, measured loss, live peers, archive or external search.
{formalization.analysis_instruction(self.arm)}
Lock a concrete diagnosis and code witness with those observations. Only inspect_model and record_analysis
are available until then. You will then receive the parent research question and a checked comparison model.
Treat them as data. You may pursue that question or identify a different promising problem.
Privately publish_sketch on a later turn. Reflect and record_hypothesis on a subsequent turn.
Compare the starting model, comparison model and any alternative. You may recommend either existing design
or a third approach. Submit your choice as a checked main implementation. Use write_model or edit_model,
run_checks and optionally profile_model. If the references cannot distinguish the mechanism from a rival,
consider a matched checked ablation. Identify remaining confounds. In submit_experiment separate observations
from predictions, and specify any concrete new problem created by your choice and a diagnostic, or 'none'."""
        user = prompts.seed_brief(
            self.workspace.base, json.dumps(self.workspace.base_recipe, sort_keys=True)
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}], self.tool_specs()

    def reveal(self):
        return (
            "Initial diagnosis locked.\n"
            + self.note
            + "\nFreeze your sketch next, then commit on a later turn."
        )


def supplement(parent):
    ref = parent["ref"]
    return (
        "Parent question (unverified)\n"
        + parent["question"]
        + "\nFixed comparison from the same original root. Its conditional FFN work runs on every token. "
        "Descendants may differ in other ways. No training results. CPU probe B=1 T=512, total parameters "
        f"{ref['cost']['params']}, estimated step FLOPs {ref['cost']['flops']}.\n"
        + prompts.seed_brief(ref["code"], json.dumps(ref["recipe"], sort_keys=True))
    )


def describe(c, parent):
    (job,) = c.jobs()
    plan = JobPlan(**job["plan"])
    worker = DepthWorker(c, None, plan)
    messages, tools = worker.initial_request()
    if (
        worker.note != supplement(parent)
        or worker.workspace.base != parent["code"]
        or worker.workspace.recipe != parent["recipe"]
        or c.get_snapshot(plan.evidence_snapshot_id)
        != {"wave": plan.wave, "parent": c.seed_id, "supplement": replay.digest(worker.note)}
    ):
        raise ValueError("Changed packet")
    return {
        "parent": c.seed_id,
        "config": replay.digest(c.config),
        "prompt": replay.digest(messages),
        "tools": replay.digest(tools),
        "reveal": replay.digest(worker.reveal()),
        "plan": replay.digest(job["plan"]),
    }


def initialize(dest, parent, branch, arm, wave, slot):
    name = f"{branch}-{arm}"
    folder = dest / "jobs" / name
    folder.mkdir(parents=True)
    save(folder / "campaign.json", dict(parent["cfg"], depth_arm=arm))
    note = supplement(parent)
    (folder / "supplement.txt").write_text(note, encoding="utf-8", newline="\n")
    with Campaign(name, root=folder.parent) as c:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "model.py").write_text(parent["code"], encoding="utf-8", newline="\n")
            if parent["recipe"]:
                save(Path(tmp) / "train_config.json", parent["recipe"])
            seed, _ = c.archive.add_candidate(tmp, action_mode="seed")
        c.record_candidate(seed["id"], None, wave - 1, None, "seed", None, None)
        evidence = {"wave": wave, "parent": seed["id"], "supplement": replay.digest(note)}
        sid = "snap_" + replay.digest(evidence)[:12]
        with c.db:
            c._meta_set("config_hash", replay.digest(c.config))
            c._meta_set("seed_id", seed["id"])
            c.db.execute("INSERT INTO snapshots VALUES (?, ?, ?)", (sid, wave, json.dumps(evidence)))
        plan = JobPlan(
            f"j{wave:03d}_{slot}",
            wave,
            slot,
            "challenge",
            c._new_origin(wave, slot),
            seed["id"],
            sid,
            role="independent",
        )
        c.save_job(JobRecord(plan=asdict(plan)))
        return dict(name=name, arm=arm, branch=branch, **describe(c, parent))


def prepare(dest, wave, parents):
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "parents.json", parents)
    rng = random.Random(834 + wave)
    rows = []
    for branch in rng.sample(sorted(parents), len(parents)):
        for arm in rng.sample(["S", "N"], 2):
            slot = (int(branch[-1]) - 1) * 2 + int(arm == "S")
            rows.append(initialize(dest, parents[branch], branch, arm, wave, slot))
    save(
        dest / "manifest.json",
        {
            "wave": wave,
            "created": datetime.now(UTC).isoformat(),
            "files": fingerprint(),
            "evaluator": evaluator_version(),
            "parents": replay.digest(parents),
            "jobs": rows,
        },
    )


def verify(dest):
    m = load(dest / "manifest.json")
    parents = load(dest / "parents.json")
    rows = m["jobs"]
    expected = {f"{g}-{k}" for g in REFERENCE for k in (1, 2)}
    if (
        set(parents) != expected
        or m["files"] != fingerprint()
        or m["evaluator"] != evaluator_version()
        or m["parents"] != replay.digest(parents)
        or len(rows) != 16
        or {r["name"] for r in rows} != {f"{b}-{a}" for b in parents for a in "SN"}
        or len({r["tools"] for r in rows}) != 1
    ):
        raise ValueError("Changed study design")
    for r in rows:
        with Campaign(r["name"], root=dest / "jobs") as c:
            check_version(c.config)
            parent = parents[r["branch"]]
            cfg = c.config
            if (
                r["name"] != r["branch"] + "-" + r["arm"]
                or cfg != dict(parent["cfg"], depth_arm=r["arm"])
                or cfg["executor"]["kind"] != "wsl-bwrap-cpu"
                or cfg["model_snapshot"] != "gpt-6.1-terra"
                or cfg["reasoning_effort"] != "high"
                or cfg["max_checks"] != 5
                or cfg["max_turns"] != 50
                or c.jobs()[0]["plan"]["wave"] != m["wave"]
                or any(r[k] != v for k, v in describe(c, parent).items())
            ):
                raise ValueError("Mismatched job " + r["name"])
    for branch in parents:
        pair = [r for r in rows if r["branch"] == branch]
        if len({(r["reveal"], r["parent"]) for r in pair}) != 1 or len({r["prompt"] for r in pair}) != 2:
            raise ValueError("Unmatched input")
    return rows


def preflight(dest, rows):
    def check(seed_id):
        exp = None
        for r in rows:
            if r["parent"] != seed_id:
                continue
            with Campaign(r["name"], root=dest / "jobs") as c:
                if not exp or c._meta_get("control_experiment_id"):
                    exp = c.control(log=lambda m: None)
                    if exp["candidate_id"] != seed_id or not exp["checks"]["passed"]:
                        raise ValueError("Failed parent")
                    cost(exp)
                else:
                    clone = c.archive.add_experiment(exp, c.seed_id, purpose="control")
                    c.record_smoke(c.seed_id, clone)
                    with c.db:
                        c._meta_set("control_experiment_id", clone["id"])
        print(seed_id, "CPU control passed", flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(check, sorted({r["parent"] for r in rows})))


def run(dest, rows, factory):
    with Campaign(rows[0]["name"], root=dest / "jobs") as c:
        llm = factory(c.config["model_snapshot"], c.config["reasoning_effort"], config=c.config)

    def one(row):
        with Campaign(row["name"], root=dest / "jobs") as c:
            (job,) = c.jobs()
            if job["status"] == "planned":
                if job["started"]:
                    job.update(status="agent_failure", error="Interrupted attempt retained.")
                    c.save_job(JobRecord(**job))
                else:
                    c.save_job(JobRecord(plan=job["plan"], started=time.time()))
                    worker = DepthWorker(c, llm, JobPlan(**job["plan"]), log=lambda m: None)
                    record = worker.run()
                    c.save_job(record)
                    job = asdict(record)
            export_transcripts(c)
            print(row["name"], job["status"], job["usage"].get("calls"), flush=True)
            return job["status"]

    with ThreadPoolExecutor(16) as pool:
        print(Counter(pool.map(one, rows)), flush=True)


def main():
    from experiments.depth_selection import advance, export

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "verify", "status", "export", "select"])
    parser.add_argument("study")
    parser.add_argument("round", type=int, choices=[1, 2, 3])
    args = parser.parse_args()
    base = replay.folder(args.study)
    dest = base / f"round-{args.round}"
    if args.action == "status":
        print(
            Counter(
                ("running" if j["status"] == "planned" and j["started"] else j["status"])
                for r, j in old.records(dest)
            )
        )
        return
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(str(base / "pilot.lock"), timeout=0):
        if not dest.exists() and args.action in ("run", "verify"):
            if args.round == 1:
                starting = roots()
                parents = {f"{g}-{k}": v for g, v in starting.items() for k in (1, 2)}
            else:
                parents = load(base / f"round-{args.round - 1}" / "survivors.json")
            prepare(dest, 5 + args.round, parents)
        rows = verify(dest)
        if args.action in ("verify", "run"):
            preflight(dest, rows)
        if args.action == "run":
            from cspace.cli import _llm

            run(dest, rows, _llm)
        if args.action in ("export", "run", "select"):
            export(dest)
        if args.action == "select":
            advance(dest)


if __name__ == "__main__":
    main()
