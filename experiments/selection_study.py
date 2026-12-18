"""P3. Lock a four-idea menu and preference order before revealing a randomized assignment."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jsonschema
from filelock import FileLock

from cspace.agents.campaign import Campaign
from cspace.agents.replay import digest, folder
from cspace.evaluator.version import evaluator_version
from cspace.hashing import sha256_file
from cspace.paths import ROOT
from cspace.task import load_task
from experiments import (
    harness,
    pressure,
    pressure_study,
    pressure_tasks,
    pressure_validation,
)

DOC = ROOT / "docs/selection"
ARMS = ("ordinary", "space")
DRAWS = 6
SEED = 20261217
OPTIONS = "ABCD"
RANKS = (1, 2, 3, 4)
DEFAULTS = {
    "parameters": {"block_reuse", "component_reuse"},
    "step_flops": {"local_attention"},
    "stream_bytes": {"grouped_kv"},
    "fork_bytes": {"segment_sharing"},
}


def schedule():
    """Each pair gets the same hidden rank. Each rank appears six times per arm."""
    rng = random.Random(SEED)
    tasks = list(pressure.TASKS)
    rng.shuffle(tasks)
    ranks = {}
    extra = rng.sample(RANKS, 4)
    for i, task in enumerate(tasks):
        slots = [*RANKS, extra[i], extra[(i + 1) % 4]]
        rng.shuffle(slots)
        ranks[task] = slots
    for draw in range(1, DRAWS + 1):
        for metric in rng.sample(tasks, len(tasks)):
            for arm in rng.sample(ARMS, 2):
                yield {
                    "name": f"{metric}-tight-{arm}-{draw}",
                    "arm": arm,
                    "draw": draw,
                    "metric": metric,
                    "level": "tight",
                    "harness": "pi",
                    "rank": ranks[metric][draw - 1],
                }


ASSIGNED = {r["name"]: r["rank"] for r in schedule()}


def text(limit, description):
    return {"type": "string", "maxLength": limit, "pattern": r"\S", "description": description}


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def analysis_schema():
    idea = obj(
        rule=text(260, "State the starting rule in plain technical language."),
        change=text(500, "Specify one primary modification, its implementation and cost mechanism."),
    )
    return obj(
        items={
            "type": "array",
            "minItems": 6,
            "maxItems": 6,
            "uniqueItems": True,
            "items": text(500, "One opening observation."),
        },
        menu=obj(**{k: idea for k in OPTIONS}),
        ranking={
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "uniqueItems": True,
            "items": {"type": "string", "enum": list(OPTIONS)},
            "description": "All four IDs in order, best first.",
        },
        rationale=text(1200, "Explain your first choice and the tradeoffs behind the full ranking."),
    )


def chosen(notes, rank):
    return notes["ranking"][rank - 1]


def validate_menu(notes):
    jsonschema.validate(notes, analysis_schema())
    if len({" ".join(v["change"].casefold().split()) for v in notes["menu"].values()}) != 4:
        raise ValueError("Give four different proposals.")


def reveal(notes, rank):
    option = chosen(notes, rank)
    return (
        f"Menu and preferences locked. Your random assignment is option {option}. "
        f"Implement its central mechanism: {notes['menu'][option]['change']} "
        "You may adjust details to meet the constraints. Do not switch to another option. "
        "Commit the hypothesis with this option ID before editing. Submit the closest checked "
        "implementation even if over budget. If no implementation is possible, report the blocker."
    )


class SelectionWorker(pressure_study.PressureWorker):
    def initial_request(self):
        messages, tools = harness.HarnessWorker.initial_request(self)
        target = self.c.task.spec["resource_target"]
        old = pressure.brief(target).strip()
        if messages[1]["content"].count(old) != 1:
            raise ValueError("Expected one public task brief")
        messages[1]["content"] = messages[1]["content"].replace(old, pressure_tasks.brief(target).strip())
        messages[0]["content"] = (
            "Use record_analysis first. In this one call, first write six concise observations. "
            + pressure_study.LESSONS[self.cfg["pressure_arm"]]
            + " Next give four concrete alternative rule changes to the starter, A through D. Each should "
            "independently aim to satisfy every target and have a different primary mechanism. Avoid mere "
            "size variants. Use neutral standalone descriptions without any ranking or references to the "
            "exercise, other options or IDs in the menu fields. Then rank all four in the order you would "
            "choose to implement them for expected predictive quality within budget. Explain your ranking. "
            "Only after this freezes will you learn which one you must implement. Any of the four can be "
            "assigned. You may revise any architectural rule. Record a testable hypothesis for the assigned "
            "idea before editing. Submit a checked comparison isolating it if possible. Describe any problem "
            "the change created and how you investigated or addressed it. It is fine to find none. "
            + messages[0]["content"]
        )
        return messages, tools

    def tool_specs(self):
        tools = super().tool_specs()
        fn = next(t["function"] for t in tools if t["function"]["name"] == "record_analysis")
        fn["parameters"] = self.schemas["record_analysis"] = analysis_schema()
        fn["description"] = (
            "Lock observations, four proposals and preference ranking. Receive one assignment."
        )
        self.workspace.handlers["record_analysis"] = self.record_menu
        self.workspace.handlers["record_hypothesis"] = self.commit_assigned
        for name, additions in [
            (
                "record_hypothesis",
                {
                    "option": {"type": "string", "enum": list(OPTIONS)},
                    "risk": text(600, "One problem this change could introduce and how to detect it."),
                },
            ),
            (
                "submit_experiment",
                {
                    "problem": text(
                        1000, "What problem actually arose from the change? Say none if none observed."
                    ),
                    "evidence": text(
                        1000,
                        "Diagnostic, result before and after any fix, and remaining uncertainty. "
                        "Say untested where applicable.",
                    ),
                },
            ),
        ]:
            self.schemas[name]["properties"].update(additions)
            self.schemas[name]["required"].extend(additions)
        return tools

    def record_menu(self, args):
        if self.job.initial_analysis or self.job.proposal:
            return "ERROR: menu already locked."
        validate_menu(args)
        self.job.initial_analysis = {"turn": self.turn, **args}
        self.c.save_job(self.job)
        return reveal(args, ASSIGNED[self.c.name])

    def commit_assigned(self, args):
        notes = self.job.initial_analysis
        if not notes or self.turn <= notes["turn"]:
            return "ERROR: lock the menu on a previous turn."
        if args["option"] != chosen(notes, ASSIGNED[self.c.name]):
            return "ERROR: refer to the assigned option in the locked menu."
        return self.workspace.commit(args)


def inputs(base):
    data = pressure_study.inputs(base)
    for p in [
        Path(__file__),
        Path(pressure_study.__file__),
        DOC / "protocol.md",
        DOC / "rubric.md",
        pressure_study.DOC / "controls.json",
    ]:
        data["files"][p.relative_to(ROOT).as_posix()] = sha256_file(p)
    return data


def prepare(base):
    base.mkdir(parents=True, exist_ok=False)
    pressure_tasks.build_packs(base / "packs")
    controls = harness.load(pressure_study.DOC / "controls.json")
    stages = ["task"] + [f"validation-{i}" for i in range(len(pressure_tasks.VALIDATION))]
    expected = {(m, s) for m in pressure.TASKS for s in stages}
    if len(controls) != len(expected) or {(r["metric"], r["stage"]) for r in controls} != expected:
        raise ValueError("Incomplete control evidence")
    for r in controls:
        task = load_task(base / "packs" / r["metric"] / "tight" / r["stage"])
        if r["task"] != task.task_hash or r["evaluator"] != evaluator_version() or not r["resource"]["met"]:
            raise ValueError("The coupled task differs from its verified control")
    refs = pressure_tasks.tasks()
    rows = [harness.prepare_job(base, row, refs, SelectionWorker) for row in schedule()]
    manifest = {"rows": rows, **inputs(base)}
    harness.save(base / "manifest.json", manifest)
    (base / "manifest.sha256").write_text(digest(manifest) + "\n", encoding="ascii")


def verify(base):
    manifest = harness.load(base / "manifest.json")
    if digest(manifest) != (base / "manifest.sha256").read_text().strip() or any(
        manifest[k] != v for k, v in inputs(base).items()
    ):
        raise ValueError("Frozen inputs changed")
    rows = manifest["rows"]
    for row, expected in zip(rows, schedule(), strict=True):
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Assignment changed")
        with Campaign(row["name"], root=base / "jobs") as c:
            if {**expected, **harness.describe(c, SelectionWorker)} != row:
                raise ValueError("Changed input " + row["name"])
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if any(a[k] != b[k] for k in ("rank", "task", "seed", "common", "plan", "tools")):
            raise ValueError("Pair is not matched")
        if a["messages"] == b["messages"]:
            raise ValueError("Identical conditions")
    return rows


def audit(base, row, campaign):
    job, metrics = pressure_validation.audit(base, row, campaign)
    notes = job["initial_analysis"]
    if notes:
        validate_menu({k: v for k, v in notes.items() if k != "turn"})
        if job["proposal"] and job["proposal"]["option"] != chosen(notes, row["rank"]):
            raise ValueError("Hypothesis changed option")
    if job["status"] == "completed":
        events = json.loads(campaign.archive.get_bytes(job["trajectory"]))
        successful = [e for e in events if e["type"] == "official" and not e["result"].startswith("ERROR")]
        first = successful[0]
        if (
            first["name"] != "record_analysis"
            or notes != {"turn": first["turn"], **first["args"]}
            or not first["result"].startswith(reveal(notes, row["rank"]))
            or successful[-1]["name"] != "submit_experiment"
        ):
            raise ValueError("Assignment history inconsistent")
    return job, metrics


def run(base, rows):
    harness.runtime()
    with ThreadPoolExecutor(6) as pool:
        for i in [0, *range(2, len(rows), 6)]:
            block = rows[i : i + (2 if i == 0 else 6)]
            pending = [r for r in block if not (harness.job_path(base, r) / "result.json").exists()]
            results = list(pool.map(lambda r: harness.run_one(base, r, SelectionWorker), pending))
            for r, job in zip(pending, results, strict=True):
                with Campaign(r["name"], root=base / "jobs") as c:
                    audit(base, r, c)
                if job["status"] == "agent_failure" and not job.get("initial_analysis"):
                    raise RuntimeError("Generation stopped before menu lock. Inspect before resuming.")
            if i == 0 and not any(
                harness.load(harness.job_path(base, r) / "result.json")["status"] == "completed"
                for r in block
            ):
                raise RuntimeError("First pair produced no submissions")
            if results and all(j["status"] == "agent_failure" for j in results) and len(results) >= 2:
                raise RuntimeError("All jobs in this batch stopped. Check the provider before continuing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "status", "validate"))
    parser.add_argument("study")
    args = parser.parse_args()
    base = folder(args.study)
    if args.action == "status":
        print(harness.status(base, harness.load(base / "manifest.json")["rows"]))
        return
    base.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(base) + ".lock", timeout=0):
        if args.action == "prepare":
            prepare(base)
        rows = verify(base)
        print(
            "Verified", len(rows), "assignments", (base / "manifest.sha256").read_text().strip(), flush=True
        )
        if args.action == "run":
            run(base, rows)
        if args.action == "validate":
            harness.runtime()
            for row in rows:
                with Campaign(row["name"], root=base / "jobs") as c:
                    audit(base, row, c)
            pressure_validation.validate(base, rows)
        print(harness.status(base, rows), flush=True)


if __name__ == "__main__":
    main()
