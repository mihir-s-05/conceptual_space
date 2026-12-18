"""Independent, blocked ordinary / space / projection study. Only 'run' invokes generators."""

import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filelock import FileLock

from cspace.agents.campaign import Campaign
from cspace.agents.replay import digest, folder
from cspace.evaluator.version import evaluator_version
from cspace.hashing import sha256_file
from cspace.paths import ROOT
from cspace.task import load_task
from experiments import harness, pressure, pressure_tasks

DOC = ROOT / "docs/pressure"
ARMS = ("ordinary", "space", "projection")
DRAWS = 3
SEED = 20261216
NOTES = (
    "Write four engineering observations about the starting implementation. Cover how inputs are "
    "processed, how intermediate values are represented, how the current costs arise, and a detail "
    "that could affect interpretation of a measurement."
)
SPACE = (
    "Construct the starting conceptual space in four observations. Separate immutable task requirements "
    "from a revisable design rule, state what valid designs the rule excludes, identify an operation "
    "that depends on it, and relate that dependency to the resource budgets."
)
LOCAL = (
    "In two further observations, describe an interaction between parts of the existing program and "
    "one circumstance in which that interaction could behave differently. Stay with the supplied design."
)
CROSS = (
    "In two further observations, project that dependency into a field outside machine learning. Map "
    "entities and their relationship back to the decoder, then state where the analogy breaks down."
)
LESSONS = {"ordinary": NOTES + " " + LOCAL, "space": SPACE + " " + LOCAL, "projection": SPACE + " " + CROSS}


class PressureWorker(harness.HarnessWorker):
    def initial_request(self):
        messages, tools = super().initial_request()
        target = self.c.task.spec["resource_target"]
        old = pressure.brief(target).strip()
        if old not in messages[1]["content"]:
            raise ValueError("Expected the paired task brief")
        messages[1]["content"] = messages[1]["content"].replace(old, pressure_tasks.brief(target).strip())
        messages[0]["content"] = (
            "First, use record_analysis once with six concise observations in order. The complete starting "
            "source is below. Do this before selecting a problem or proposing a replacement. "
            + LESSONS[self.cfg["pressure_arm"]]
            + " Then consider alternatives and choose one on its merits. You may retain or revise any "
            "architectural rule. No particular kind of change is required. Record a testable hypothesis "
            "before implementation. Submit a checked comparison isolating the main decision if possible. "
            "Report any revision from the original plan and the evidence behind it when submitting. "
            + messages[0]["content"]
        )
        return messages, tools

    def tool_specs(self):
        tools = super().tool_specs()
        analysis = {
            "type": "object", "additionalProperties": False, "required": ["items"],
            "properties": {"items": {
                "type": "array", "minItems": 6, "maxItems": 6, "uniqueItems": True,
                "items": {"type": "string", "maxLength": 500, "pattern": r"\S"},
            }},
        }
        tools.append({"type": "function", "function": {
            "name": "record_analysis", "description": "Freeze six brief observations before choosing a change.",
            "parameters": analysis,
        }})
        self.schemas["record_analysis"] = analysis
        self.workspace.handlers["record_analysis"] = self.workspace.record_analysis
        submit = self.schemas["submit_experiment"]
        submit["properties"]["revision"] = {
            "type": "string", "pattern": r"\S", "maxLength": 1000,
            "description": "What changed after the hypothesis, and why? Say unchanged if applicable.",
        }
        submit["required"].append("revision")
        return tools


def schedule():
    rng = random.Random(SEED)
    for draw in range(1, DRAWS + 1):
        blocks = [(m, level) for m in pressure.TASKS for level in ("tight", "relaxed")]
        rng.shuffle(blocks)
        for metric, level in blocks:
            for arm in rng.sample(ARMS, len(ARMS)):
                yield {"metric": metric, "level": level, "arm": arm, "draw": draw, "harness": "pi",
                       "name": f"{metric}-{level}-{arm}-{draw}"}


def inputs(base):
    paths = [
        Path(__file__), Path(pressure_tasks.__file__), Path(harness.__file__).with_name("harness_report.py"),
        Path(__file__).with_name("pressure_validation.py"),
        DOC / "protocol.md", DOC / "rubric.md", harness.REF, ROOT / "cspace/archive/store.py",
        ROOT / "cspace/seeds/baseline_decoder/train_config.json", pressure.SEED,
    ]
    return {
        "files": harness.fingerprint() | {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths},
        "packs": {p.relative_to(base).as_posix(): sha256_file(p) for p in sorted((base / "packs").rglob("*"))
                  if p.is_file()},
        "evaluator": evaluator_version(),
    }


def prepare(base, controls):
    if base.exists():
        raise FileExistsError("Use verify for an existing study")
    base.mkdir(parents=True)
    pressure_tasks.build_packs(base / "packs")
    stages = ["task"] + [f"validation-{i}" for i in range(len(pressure_tasks.VALIDATION))]
    control_rows = harness.load(controls)
    expected = {(m, s) for m in pressure.TASKS for s in stages}
    if len(control_rows) != len(expected) or {(r["metric"], r["stage"]) for r in control_rows} != expected:
        raise ValueError("Incomplete control verification")
    for item in control_rows:
        task = load_task(base / "packs" / item["metric"] / "tight" / item["stage"])
        if (item["task"] != task.task_hash or item["evaluator"] != evaluator_version()
                or not item["resource"]["met"]):
            raise ValueError("Wrong control evidence")
    refs = pressure_tasks.tasks()
    rows = [harness.prepare_job(base, row, refs, PressureWorker) for row in schedule()]
    manifest = {"rows": rows, "controls": control_rows, **inputs(base)}
    harness.save(base / "manifest.json", manifest)
    (base / "manifest.sha256").write_text(digest(manifest) + "\n", encoding="ascii")
    return rows


def verify(base):
    manifest = harness.load(base / "manifest.json")
    if (digest(manifest) != (base / "manifest.sha256").read_text().strip()
            or any(manifest[k] != v for k, v in inputs(base).items())):
        raise ValueError("Frozen input changed")
    rows = manifest["rows"]
    for row, expected in zip(rows, schedule(), strict=True):
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Assignment changed")
        with Campaign(row["name"], root=base / "jobs") as c:
            if {**expected, **harness.describe(c, PressureWorker)} != row:
                raise ValueError("Changed assignment " + row["name"])
    for i in range(0, len(rows), len(ARMS)):
        block = rows[i:i + len(ARMS)]
        if any(len({r[k] for r in block}) != 1 for k in ("task", "seed", "common", "plan", "tools")):
            raise ValueError("Unmatched inputs")
        if len({r["messages"] for r in block}) != len(ARMS):
            raise ValueError("Interventions are identical")
    return rows


def run(base, rows):
    harness.runtime()
    with ThreadPoolExecutor(6) as pool:
        for start in [0, *range(3, len(rows), 6)]:
            block = rows[start:start + (3 if start == 0 else 6)]
            pending = [r for r in block if not (harness.job_path(base, r) / "result.json").exists()]
            fresh = [r for r in pending if not (harness.job_path(base, r) / "started.json").exists()]
            for row in pending:
                if row not in fresh:
                    harness.run_one(base, row, PressureWorker)
            results = list(pool.map(lambda r: harness.run_one(base, r, PressureWorker), fresh))
            if any(j["status"] == "agent_failure" for j in results):
                raise RuntimeError("Paused after a new agent failure. Diagnose before resuming unstarted jobs.")
            if start == 0 and results and not any(j["status"] == "completed" for j in results):
                raise RuntimeError("No initial submission. Inspect the first block.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "status"))
    parser.add_argument("study")
    parser.add_argument("--controls", type=Path, default=DOC / "controls.json")
    args = parser.parse_args()
    base = folder(args.study)
    if args.action == "status":
        print(harness.status(base, harness.load(base / "manifest.json")["rows"]))
        return
    base.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(base) + ".lock", timeout=0):
        if args.action == "prepare":
            prepare(base, args.controls)
        rows = verify(base)
        print("Verified", len(rows), "assignments", (base / "manifest.sha256").read_text().strip(), flush=True)
        if args.action == "run":
            run(base, rows)
        print(harness.status(base, rows), flush=True)


if __name__ == "__main__":
    main()
