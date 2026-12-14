"""Summarize the locked first review of g6-inheritance-20261213, offline."""

import csv
import json
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import product
from pathlib import Path
from statistics import median

from cspace.hashing import canonical_json, sha256_bytes

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "archive/studies/g6-inheritance-20261213"
REPORT = ROOT / "docs/inheritance"
ARMS = "ABCD"
RATINGS = {
    "questions": "ad42611f1a44ed9127ee220abfa8051c6a2023d51b38bd682ab9dca4674e943d",
    "programs": "a49202da2b8d37b61dc807576d1ee702e6ddec551f4f33a3c67004318c902fce",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return sha256_bytes(canonical_json(data))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ratings(kind):
    path = REPORT / f"astra-{kind}.tsv"
    require(
        sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n")) == RATINGS[kind],
        f"Edited {kind}",
    )
    with path.open(encoding="utf-8", newline="") as stream:
        return {r["case"]: r for r in csv.DictReader(stream, delimiter="\t")}


def check_design(jobs, key):
    expected = {
        f"{family}{i}-{a}{r}"
        for family, i, a, r in product(
            ["depth", "memory", "sharing"], range(1, 5), ARMS, range(1, 4)
        )
    }
    require(
        len(jobs) == len(expected)
        and {j["name"] for j in jobs} == set(key) == expected,
        "Incomplete grid",
    )
    for field in ("program", "question"):
        require(
            {r[field] for r in key.values()} == {f"{i:03d}" for i in range(1, 145)},
            field,
        )
    for job in jobs:
        name = job["name"]
        row = key[name]
        for record in (job, row):
            require(f"{record['branch']}-{record['arm']}{record['rep']}" == name, name)
        require(
            row["status"] == "completed",
            f"Unexpected failure in this frozen study: {name}",
        )


def resources(job, row):
    path = STUDY / "jobs" / job["name"] / "archive/archive.sqlite"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        records = {
            cid: json.loads(data)
            for cid, data in conn.execute(
                "SELECT candidate_id, record FROM experiments WHERE status = 'checked'"
            )
        }
        ((raw,),) = conn.execute("SELECT record FROM jobs")
        job_data = json.loads(raw)
    parent, child = records[job["parent"]], records[row["candidate"]]
    require(
        job_data["final_candidate_id"] == row["candidate"]
        and job_data["ablation_candidate_id"] == row["ablation"]
        and job_data["proposal"]
        == read(STUDY / "blind/questions" / f"{row['question']}.json")[
            "committed_proposal"
        ],
        job["name"],
    )
    for data in (parent, child):
        prof = data["profile"]
        require(
            (prof["batch"], prof["length"], prof["step_work"]["convention"])
            == (1, 512, "cspace-flops-v2"),
            job["name"],
        )
    flops = child["profile"]["step_flops"] / parent["profile"]["step_flops"]
    params = child["params"]["total"] / parent["params"]["total"]
    return 100 * (flops - 1), 100 * (params - 1), job_data["initial_analysis"]["items"]


def joined():
    key, manifest, parents = [
        read(STUDY / name)
        for name in ("review-key.json", "manifest.json", "parents.json")
    ]
    check_design(manifest["jobs"], key)
    require(digest(parents) == manifest["parents"], "Parent digest mismatch")
    questions, programs = ratings("questions"), ratings("programs")
    with (REPORT / "astra-followup.tsv").open(encoding="utf-8", newline="") as stream:
        notes = list(csv.DictReader(stream, delimiter="\t"))
    followup = {r["question"]: r for r in notes}
    require(
        len(notes) == len(followup) and set(followup) == set(questions),
        "Incomplete follow-up",
    )
    for job in sorted(manifest["jobs"], key=lambda j: j["name"]):
        name = job["name"]
        row = key[name]
        q, p = row["question"], row["program"]
        qs, ps = questions[q], programs[p]
        note = followup[q]
        parent = parents[job["branch"]]
        prompt = read(STUDY / "blind/questions" / f"{q}.json")
        code = read(STUDY / "blind/programs" / f"{p}.json")
        require(
            digest(prompt) == row["question_hash"]
            and digest(code) == row["source_hash"],
            name,
        )
        require(
            parent["code"] == code["parent"]
            and prompt["reference_question"] == parent["supplements"]["C"],
            name,
        )
        require(bool(qs["other_issue"]) == bool(note["issue_check"]), q)
        require(note["issue_check"] in {"", "overlap", "unreliable", "additional"}, q)
        require(
            prompt["committed_proposal"]
            and code["child"]
            and note["main_change"] == "present",
            q,
        )
        operation, mechanism = ps["operation"], ps["mechanism"]
        # Post-key erratum. The two-layer version is the control in P004 and the main in P015.
        if p == "004":
            require("exact_memory=True) for i in range(n_layers)" in code["child"], p)
            operation, mechanism = "restoration", "full_memory"
        work, weights, observations = resources(job, row)
        witness = ""
        if note["observation"]:
            require(job["arm"] == "D" and len(observations) == 7, q)
            witness = observations[int(note["observation"]) - 1]
        yield {
            "name": name,
            "parent": job["branch"],
            "arm": job["arm"],
            "question": q,
            "program": p,
            "uptake": qs["uptake"],
            "operation": operation,
            "mechanism": mechanism,
            "original_operation": ps["operation"],
            "issue": note["issue_check"],
            "first_reading": witness,
            "implementation": note["main_change"],
            "ablation": bool(row["ablation"]),
            "work_pct": work,
            "parameters_pct": weights,
            "source": digest([code["child"], code["child_recipe"]]),
        }


def stats(rows):
    op = Counter(r["operation"] for r in rows)
    uptake = Counter(r["uptake"] for r in rows)
    clear = Counter(r["operation"] for r in rows if r["uptake"] == "clear")
    return {
        "n": len(rows),
        "clear": uptake["clear"],
        "partial": uptake["partial"],
        "no": uptake["no"],
        "restoration": op["restoration"],
        "transformation": op["transformation"],
        "local_repair": op["local_repair"],
        "clear_restoration": clear["restoration"],
        "clear_transformation": clear["transformation"],
        "additional": sum(r["issue"] == "additional" for r in rows),
        "flagged": sum(bool(r["issue"]) for r in rows),
        "controls": sum(r["ablation"] for r in rows),
        "programs": len({r["source"] for r in rows}),
        "mechanisms": len({r["mechanism"] for r in rows}),
    }


def contrast(cells, arm, outcome):
    deltas = [values[arm][outcome] - values["B"][outcome] for values in cells.values()]
    return {
        "difference_pp": round(100 * sum(deltas) / (3 * len(deltas)), 2),
        "wins": sum(x > 0 for x in deltas),
        "ties": deltas.count(0),
        "losses": sum(x < 0 for x in deltas),
    }


def summarize(rows):
    cells = {
        b: {
            a: stats([r for r in rows if r["parent"] == b and r["arm"] == a])
            for a in ARMS
        }
        for b in sorted({r["parent"] for r in rows})
    }
    families = {}
    for family in ("depth", "memory", "sharing"):
        subset = [r for r in rows if r["parent"].startswith(family)]
        restored = [r for r in subset if r["operation"] == "restoration"]
        families[family] = dict(
            stats(subset),
            restoration_costs={
                k: {
                    "median_pct": round(median(r[k] for r in restored), 3),
                    "increases": sum(r[k] > 0 for r in restored),
                }
                for k in ("work_pct", "parameters_pct")
            },
        )
    return {
        "overall": stats(rows),
        "arms": {a: stats([r for r in rows if r["arm"] == a]) for a in ARMS},
        "paired_vs_B": {
            a: {
                k: contrast(cells, a, k)
                for k in ("clear", "transformation", "additional")
            }
            for a in "ACD"
        },
        "original_operations": Counter(r["original_operation"] for r in rows),
        "families": families,
        "parents": cells,
    }


if __name__ == "__main__":
    rows = list(joined())
    result = summarize(rows)
    with (STUDY / "astra-linked.tsv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    with (REPORT / "astra-parents.tsv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["parent", "arm", *result["overall"]])
        for branch, cells in result.pop("parents").items():
            for arm, summary in cells.items():
                writer.writerow([branch, arm, *summary.values()])
    (REPORT / "astra-summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(result["overall"], indent=2))
