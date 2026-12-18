"""Reconstruct the pre-coverage candidate census offline without importing generated code."""

import argparse
import ast
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache

from cspace.agents.formalization import clean_source
from cspace.agents.replay import digest
from cspace.paths import ROOT

DOC = ROOT / "docs/coverage"
ARCH = ROOT / "archive"
STUDIES = [
    "revision-20261212",
    "formalization-20261212",
    "deep-s-20261213",
    "g6-inheritance-20261213",
    "depth-pairs-20261213",
    "sdn-pairs-20261213",
    "handoff-20261214",
    "persistence-20261214",
]
CAMPAIGNS = [
    "pilot-smoke-dag",
    *[f"ideas-20261212-{i}" for i in "abc"],
    *[f"autonomous-20261212-{i}" for i in "abc"],
    "evolution-20261212",
    *[
        f"{group}-20261212-{i}"
        for group in ("independent", "discussion")
        for i in ("depth", "memory", "sharing")
    ],
]


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def table(f):
    with f.open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp, delimiter="\t"))


def write(f, rows):
    with f.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(
            fp, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


def databases():
    for name in CAMPAIGNS:
        yield ARCH / "campaigns" / name
    for name in STUDIES:
        folder = ARCH / "studies" / name
        pattern = (
            "*/jobs/*"
            if name.startswith(("depth-pairs", "persistence"))
            else (
                "*/*"
                if name.startswith(("revision", "formalization", "deep-s"))
                else "jobs/*"
            )
        )
        paths = sorted(
            d for d in folder.glob(pattern) if (d / "archive/archive.sqlite").exists()
        )
        if not paths:
            raise ValueError(f"No jobs in {folder}")
        yield from paths


def blob(objects, key):
    data = (objects / key[:2] / key).read_bytes()
    if hashlib.sha256(data).hexdigest() != key:
        raise ValueError("Wrong object digest")
    return data


@lru_cache(maxsize=2048)
def normalize(raw):
    code = clean_source(raw.decode("utf-8"))
    return code, digest(ast.dump(ast.parse(code)))


def program(db, objects, cid):
    if not cid:
        return {}
    files = json.loads(
        db.execute("SELECT record FROM candidates WHERE id=?", (cid,)).fetchone()[0]
    )["files"]
    code, tree = normalize(blob(objects, files["model.py"]))
    recipe = (
        json.loads(blob(objects, files["train_config.json"]))
        if "train_config.json" in files
        else {}
    )
    return {"code": code, "ast": tree, "program": digest([code, recipe])}


def evidence(db, objects, job, cid):
    if not cid:
        return {}
    item = program(db, objects, cid)
    eid = job["experiments"][cid]
    result = json.loads(
        db.execute(
            "SELECT record FROM experiments WHERE id=? AND candidate_id=?", (eid, cid)
        ).fetchone()[0]
    )
    probe = result.get("profile") or {}
    item.update(
        status=result["status"],
        params=(result.get("params") or {}).get("total"),
        flops=probe.get("step_flops"),
        convention=(probe.get("step_work") or {}).get("convention"),
        batch=probe.get("batch"),
        length=probe.get("length"),
    )
    return item


def census():
    seen = set()
    for folder in databases():
        base = folder / "archive"
        objects = base / "objects"
        uri = (base / "archive.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            for (record,) in db.execute("SELECT record FROM jobs ORDER BY id"):
                job = json.loads(record)
                if not job["started"] or job["status"] == "planned":
                    continue
                key = (job["started"], job["plan"]["id"], job.get("transcript"))
                if key in seen:
                    continue
                seen.add(key)
                main = (
                    job["final_candidate_id"] if job["status"] == "completed" else None
                )
                control = job.get("ablation_candidate_id") if main else None
                yield {
                    "path": folder.relative_to(ARCH).as_posix(),
                    "job": job["plan"]["id"],
                    "started": job["started"],
                    "status": job["status"],
                    "candidate": main,
                    "change": (job.get("proposal") or {}).get("change", ""),
                    "parent": program(db, objects, job["plan"]["research_parent_id"]),
                    "main": evidence(db, objects, job, main),
                    "control": evidence(db, objects, job, control),
                }


def extract():
    rows = list(census())
    print(
        Counter(r["status"] for r in rows),
        Counter(r["main"].get("convention") for r in rows),
    )
    return rows


DENSE_PARENTS = {
    ("campaigns/ideas-20261212-a", "j001_0"),  # original decoder
    ("studies/persistence-20261214/round-3/jobs/memory1-notes-3", "j008_0"),
    ("studies/persistence-20261214/round-3/jobs/memory3-space-3", "j008_2"),
}


def index(rows, assignments):
    vocabulary = {r["family"]: r["description"] for r in table(DOC / "families.tsv")}
    labels = {(r["path"], r["job"], r["program"]): r["family"] for r in assignments}
    if len(labels) != len(assignments) or set(labels.values()) != set(vocabulary):
        raise ValueError("Missing or duplicate labels")
    dense = {
        r["parent"]["program"] for r in rows if (r["path"], r["job"]) in DENSE_PARENTS
    }
    if len(dense) != 3:
        raise ValueError("Check dense equivalence witnesses")
    catalog, transitions = [], {}
    for r in rows:
        m = r["main"]
        parent = r["parent"].get("program", "")
        family = labels.pop((r["path"], r["job"], m["program"])) if m else ""
        if m and transitions.setdefault((parent, m["program"]), family) != family:
            raise ValueError("Inconsistent annotation of identical transition")
        item = {
            "path": r["path"],
            "job": r["job"],
            "status": r["status"],
            "family": family,
            "parent": parent,
            "dense_parent": int(parent in dense),
        }
        for kind in ("main", "control"):
            prog = r[kind]
            for key in (
                "program",
                "ast",
                "status",
                "params",
                "flops",
                "convention",
                "batch",
                "length",
            ):
                value = prog.get(key)
                item[f"{kind}_{key}"] = "" if value is None else str(value)
        item["has_control"] = int(bool(r["control"]))
        catalog.append(item)
    if labels:
        raise ValueError("Unmatched annotation")
    return catalog


def root_lists(catalog, seeds):
    answers = {}
    for root, seed in seeds.items():
        parent = digest([seed["code"], seed["recipe"]])
        rows = [
            r
            for r in catalog
            if r["family"]
            and (r["parent"] == parent or root == "dense1" and int(r["dense_parent"]))
        ]
        if not rows or not any(r["parent"] == parent for r in rows):
            raise ValueError("Missing exact starting program " + root)
        answers[root] = {
            "parent": parent,
            "submissions": len(rows),
            "families": sorted({r["family"] for r in rows}),
        }
    return answers


def summarize(catalog):
    previous, result = set(), {}
    batches = {}
    for r in catalog:
        study = r["path"].split("/")[1].split("-2026")[0]
        batches.setdefault(study, []).append(r)
    for study, group in batches.items():
        main = [r for r in group if r["family"]]
        families = {r["family"] for r in main}
        result[study] = {
            "completed": len(main),
            "failed": len(group) - len(main),
            "unique_programs": len({r["main_program"] for r in main}),
            "families": len(families),
            "new_families": len(families - previous),
            "earlier_family": sum(r["family"] in previous for r in main),
            "controls": sum(bool(r["control_program"]) for r in group),
        }
        previous.update(families)
    return result


def build(rows, check=False):
    from experiments.coverage_study import seeds

    items = index(rows, table(DOC / "assignments.tsv"))
    roots = root_lists(items, seeds())
    counts = summarize(items)
    if check:
        assert table(DOC / "catalog.tsv") == [
            {k: str(v) for k, v in row.items()} for row in items
        ]
        if counts != read(DOC / "history.json") or roots != read(DOC / "roots.json"):
            raise ValueError("Catalog differs from the published snapshot")
    else:
        write(DOC / "catalog.tsv", items)
        for name, data in (("roots", roots), ("history", counts)):
            (DOC / (name + ".json")).write_text(
                json.dumps(data, indent=2) + "\n", encoding="utf-8"
            )
    print(
        len(items),
        "attempts",
        len({r["main_program"] for r in items if r["family"]}),
        "unique mains",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    build(extract(), parser.parse_args().check)
