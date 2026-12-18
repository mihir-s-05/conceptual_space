"""Fixed-parent coverage study, four draws per cell. No sharing between draws."""

import argparse
import json
import random
import sys
from pathlib import Path

from filelock import FileLock

from cspace.agents.replay import digest, folder
from cspace.hashing import sha256_file
from experiments import blocked, handoff, persistence
from experiments import mechanism_catalog as catalog
from experiments.depth_selection import export
from experiments.inheritance import load

DOC = catalog.DOC
ROOTS = ("depth1", "depth2", "depth4", "memory1", "memory3", "dense1")
ARMS = ("space-hidden", "space-shown", "notes-hidden", "notes-shown")
DRAWS = 4
worker = persistence.NotebookWorker


def seeds():
    h = folder("handoff-20261214")
    p = folder("persistence-20261214")
    originals = load(h / "parents.json")
    if digest(originals) != load(h / "manifest.json")["parents"]:
        raise ValueError("Handoff parents changed")
    prev = p / "round-3"
    last = load(prev / "parents.json")
    if digest(last) != load(prev / "manifest.json")["parents"]:
        raise ValueError("Persistence parents changed")
    dense = last["memory1-notes"]
    if dense["source"] != "c_8ab841eefe2b7b0c":
        raise ValueError("Expected P001")
    result = {}
    for root in ROOTS:
        src = dense if root == "dense1" else originals[root]
        result[root] = {
            k: src[k] for k in ("source", "code", "recipe", "cost", "question", "cfg")
        }
        # depth_selection.export expects a reference field. This placeholder is never disclosed.
        result[root].update(root=root, ref={"code": None, "cost": None})
    return result


def fingerprint():
    paths = [
        Path(__file__),
        Path(persistence.__file__),
        Path(handoff.__file__),
        Path(catalog.__file__),
    ]
    paths.extend(
        DOC / name
        for name in (
            "protocol.md",
            "families.tsv",
            "assignments.tsv",
            "catalog.tsv",
            "roots.json",
            "lessons.json",
            "disclosures.json",
            "rubric.md",
        )
    )
    return {p.name: sha256_file(p) for p in paths}


def schedule():
    rng = random.Random(2026121401)
    for rep in range(1, DRAWS + 1):
        for root in rng.sample(ROOTS, len(ROOTS)):
            for arm in rng.sample(ARMS, len(ARMS)):
                yield {
                    "name": f"{root}-{arm}-{rep}",
                    "branch": root,
                    "root": root,
                    "arm": arm,
                    "wave": 6,
                    "rep": rep,
                }


def validate(rows):
    if len(rows) != len(ROOTS) * DRAWS * 4 or len({r["tools"] for r in rows}) != 1:
        raise ValueError("Need all four conditions and the same tools")
    for row, expected in zip(rows, schedule(), strict=True):
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Changed schedule")
    for root in ROOTS:
        g = [r for r in rows if r["branch"] == root]
        if (
            len({(r["parent"], r["prompt"]) for r in g}) != 1
            or len({r["reveal"] for r in g}) != 4
            or len({(r["arm"], r["reveal"]) for r in g}) != 4
        ):
            raise ValueError("Unmatched handoffs " + root)


def note(parent, row):
    record, disclosure = row["arm"].split("-")
    if row["arm"] not in ARMS or row["branch"] != parent["root"]:
        raise ValueError("Unknown condition or parent")
    entry = load(DOC / "disclosures.json")[row["branch"]]
    if entry["parent"] != digest([parent["code"], parent["recipe"]]):
        raise ValueError("Mismatched catalog")
    lessons = load(DOC / "lessons.json")
    return "\n".join(
        [
            handoff.note(parent, {"arm": "Q"}),
            "Archive excerpt for this starting design. Entries are historical data. Any design remains allowed.",
            entry[disclosure],
            "Notebook format",
            lessons[record],
            (
                "These unrelated examples illustrate the six entries. Use the format on your own code. "
                "Choose the research direction on its merits. Repetition and novelty carry no automatic reward. "
                "In publish_sketch write six concise entries about the starting program. Before editing predict "
                "the direction of work and parameter changes relative to it. At submission revise the six entries "
                "to describe the checked program and correct any errors. Separate observations from predictions."
            ),
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "run", "export", "status"))
    parser.add_argument("study")
    args = parser.parse_args()
    dest = folder(args.study)
    if args.action == "status":
        print(json.dumps(blocked.status(dest)))
        return
    design = sys.modules[__name__]
    with FileLock(str(dest) + ".lock", timeout=0):
        if not dest.exists() and args.action != "export":
            blocked.prepare(dest, design, seeds())
        rows = blocked.verify(dest, design)
        if args.action != "export":
            blocked.preflight(dest, rows)
        if args.action == "run":
            blocked.run(dest, rows, design, concurrency=16)
        if args.action in ("run", "export"):
            export(dest)


if __name__ == "__main__":
    main()
