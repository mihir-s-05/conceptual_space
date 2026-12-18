"""Do worked examples steer the operation agents choose? Independent, fixed parents."""

import argparse
import json
import random
import sys
from pathlib import Path

from filelock import FileLock

from cspace.agents.replay import digest, folder
from cspace.hashing import sha256_file
from cspace.paths import ROOT
from experiments import blocked, coverage_study, depth_selection, handoff, persistence
from experiments.inheritance import load

DOC = ROOT / "docs/steering"
ROOTS = coverage_study.ROOTS
OPERATIONS = ("removal", "inversion", "ownership", "cardinality")
ARMS = (*OPERATIONS, "analogy", "neutral")
DRAWS = 3
worker = persistence.NotebookWorker


def fingerprint():
    paths = [
        Path(__file__),
        Path(coverage_study.__file__),
        Path(persistence.__file__),
        Path(handoff.__file__),
        DOC / "protocol.md",
        DOC / "lessons.json",
        DOC / "rubric.md",
        coverage_study.DOC / "roots.json",
    ]
    return {p.name: sha256_file(p) for p in paths}


def schedule():
    rng = random.Random(2026121501)
    for rep in range(1, DRAWS + 1):
        for root in rng.sample(ROOTS, len(ROOTS)):
            for arm in rng.sample(ARMS, len(ARMS)):
                yield dict(
                    name=f"{root}-{arm}-{rep}",
                    root=root,
                    branch=root,
                    arm=arm,
                    wave=6,
                    rep=rep,
                )


def validate(rows):
    if len({r["tools"] for r in rows}) != 1:
        raise ValueError("Tools must match")
    for row, expected in zip(rows, schedule(), strict=True):
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Changed schedule")
    for root in ROOTS:
        group = [r for r in rows if r["root"] == root]
        if (
            len({(r["prompt"], r["parent"]) for r in group}) != 1
            or len({(r["arm"], r["reveal"]) for r in group}) != len(ARMS)
            or len({r["reveal"] for r in group}) != len(ARMS)
        ):
            raise ValueError("Unmatched examples for " + root)


def note(parent, row):
    arm = row["arm"]
    if arm not in ARMS or row["branch"] != parent["root"]:
        raise ValueError("Unknown example or parent")
    examples = load(DOC / "lessons.json")["examples"]
    if len(examples) != 2 or any(set(e) != {"start", *ARMS} for e in examples):
        raise ValueError("Incomplete examples")
    return "\n\n".join(
        [
            handoff.note(parent, {"arm": "Q"}),
            "Describe the conceptual space of the starting program. A defining rule separates "
            "designs that belong from alternatives that could still solve the task. Distinguish "
            "such a rule from a numerical setting. Here are two worked examples of reasoning "
            "about a design and a test in unrelated settings.",
            *(
                f"Example {i}. {e['start']}\n{e[arm]}"
                for i, e in enumerate(examples, 1)
            ),
            "Choose a research direction on its merits. No particular kind of change is required. "
            "In publish_sketch write six concise notebook entries in order.\n"
            "1. State a task requirement that every valid solution must preserve.\n"
            "2. Identify a revisable rule with a specific witness in the code.\n"
            "3. Name a valid design the rule excludes and explain why.\n"
            "4. Identify a dependent operation you would have to check.\n"
            "5. State a possible revision, an observable consequence and what remains uncertain.\n"
            "6. If a specific outside idea informed this revision, name its source, the relation "
            "you carried over and a limit. Otherwise write 'none'. Either is fine.\n"
            "At commitment predict work and parameter directions relative to the starting model. "
            "At submission update the six entries for the checked program. Separate facts from predictions.",
        ]
    )


def seeds():
    parents = coverage_study.seeds()
    index = load(coverage_study.DOC / "roots.json")
    for root, p in parents.items():
        if digest([p["code"], p["recipe"]]) != index[root]["parent"]:
            raise ValueError("Starting model changed for " + root)
    return parents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "run", "status"))
    parser.add_argument("study")
    args = parser.parse_args()
    base = folder(args.study)
    if args.action == "status":
        print(json.dumps(blocked.status(base)))
        return
    design = sys.modules[__name__]
    with FileLock(str(base) + ".lock", timeout=0):
        if not (base / "manifest.json").exists():
            blocked.prepare(base, design, seeds())
        rows = blocked.verify(base, design)
        blocked.preflight(base, rows)
        if args.action == "run":
            blocked.run(base, rows, design, concurrency=16)
            depth_selection.export(base)


if __name__ == "__main__":
    main()
