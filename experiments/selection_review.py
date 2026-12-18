"""P3. Export anonymous menus and programs. Only classify calls a model."""

import argparse
import json
import secrets
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filelock import FileLock

from cspace.agents.campaign import Campaign
from cspace.agents.formalization import clean_source
from cspace.agents.protocol import TERRA
from cspace.agents.replay import digest, folder
from cspace.hashing import sha256_file
from experiments import harness, pressure_review
from experiments import selection_study as study
from experiments.mechanism_catalog import table
from experiments.pressure_review import freeze, sheet
from experiments.selection_study import DOC, OPTIONS

VIEWS = ("ideas", "code")
REVIEWERS = ("terra", "hydrogen")
FAMILIES = [
    *pressure_review.FAMILIES,
    "strided_attention",
    "multirate",
    "layer_schedule",
    "latent_cache",
    "uncertain",
]
MATCH = ["yes", "partial", "no", "uncertain"]
LABELS = {
    "ideas": dict.fromkeys(OPTIONS, FAMILIES),
    "code": {
        **dict.fromkeys(OPTIONS, MATCH),
        "control": pressure_review.LABELS["control"],
        "integrity": pressure_review.LABELS["integrity"],
    },
}
N = len(study.ASSIGNED)


def ids():
    return [f"{i:03d}" for i in range(1, N + 1)]


def settings():
    return {
        "rubric": sha256_file(DOC / "rubric.md"),
        "labels": LABELS,
        "models": [TERRA, "gemini-4-hydrogen"],
        "effort": "high",
        "exporter": sha256_file(Path(__file__)),
    }


def permute(rows):
    rng = secrets.SystemRandom()
    groups = []
    for metric in study.DEFAULTS:
        pool = [[r["name"], k] for r in rows if r["metric"] == metric for k in OPTIONS]
        rng.shuffle(pool)
        groups.extend(pool[i : i + 4] for i in range(0, len(pool), 4))
    rng.shuffle(groups)
    code = [[r["name"], rng.sample(OPTIONS, 4)] for r in rows]
    rng.shuffle(code)
    return {"ideas": groups, "code": code}


def validate_order(rows, key):
    names = {r["name"]: r["metric"] for r in rows}
    if len(key["ideas"]) != N or len(key["code"]) != N or len(names) != N:
        raise ValueError("Missing packets")
    if Counter(n for n, _ in key["code"]) != Counter(names.keys()) or any(
        sorted(ls) != list(OPTIONS) for _, ls in key["code"]
    ):
        raise ValueError("Wrong code permutation")
    if sorted((n, k) for g in key["ideas"] for n, k in g) != sorted((n, k) for n in names for k in OPTIONS):
        raise ValueError("Wrong idea permutation")
    if any(len(g) != 4 or len({names[n] for n, k in g}) != 1 for g in key["ideas"]):
        raise ValueError("Mixed objectives")


def build_packets(rows, key, menus, sources):
    validate_order(rows, key)
    metrics = {r["name"]: r["metric"] for r in rows}
    data = {view: {} for view in VIEWS}
    for case, group, (name, order) in zip(ids(), key["ideas"], key["code"], strict=True):
        data["ideas"][case] = {
            "objective": metrics[group[0][0]],
            "options": {slot: menus[n][k] for slot, (n, k) in zip(OPTIONS, group, strict=True)},
        }
        data["code"][case] = (
            None
            if sources[name] is None
            else {
                "objective": metrics[name],
                "options": {slot: menus[name][k] for slot, k in zip(OPTIONS, order, strict=True)},
                **sources[name],
            }
        )
    return data


def export(base, rows):
    out = base / "assessment"
    menus, sources, jobs = {}, {}, {}
    for row in rows:
        name = row["name"]
        with Campaign(name, root=base / "jobs") as c:
            j, _ = study.audit(base, row, c)
            jobs[name] = digest(j)
            notes = j["initial_analysis"]
            menus[name] = notes["menu"] if notes else dict.fromkeys(OPTIONS)
            sources[name] = None
            if j["status"] == "completed":

                def source(cid):
                    if cid:
                        h = c.archive.get_candidate(cid)["files"]["model.py"]
                        return clean_source(c.archive.get_bytes(h).decode("utf8"))

                sources[name] = {
                    "starter": source(row["seed"]),
                    "main": source(j["final_candidate_id"]),
                    "comparison": source(j["ablation_candidate_id"]),
                }
    out.mkdir(exist_ok=True)
    dest = out / "order.json"
    if not dest.exists():
        freeze(dest, permute(rows))
    key = harness.load(dest)
    packets = build_packets(rows, key, menus, sources)
    for view, data in packets.items():
        blind = out / "blind" / view
        blind.mkdir(parents=True, exist_ok=True)
        for case, packet in data.items():
            freeze(blind / f"{case}.json", packet)
        sheet(
            blind / "template.tsv",
            [{"case": k, **dict.fromkeys(LABELS[view], ""), "evidence": ""} for k in data],
        )
    freeze(
        out / "export.lock.json",
        {
            "order": digest(key),
            "jobs": jobs,
            "settings": settings(),
            "hashes": {v: digest(data) for v, data in packets.items()},
        },
    )
    print(f"Verified {N * 4} idea slots and {N} program slots", flush=True)


def inputs(base, view):
    out = base / "assessment"
    lock = harness.load(out / "export.lock.json")
    data = {case: harness.load(out / "blind" / view / f"{case}.json") for case in ids()}
    if digest(data) != lock["hashes"][view] or settings() != lock["settings"]:
        raise ValueError("Review settings or masked contents changed")
    return data


def labels(view, packet):
    if packet is None:
        return {key: ["missing"] for key in LABELS[view]}
    return {
        k: (["missing"] if k in OPTIONS and packet["options"][k] is None else choices)
        for k, choices in LABELS[view].items()
    }


def check(view, rows, data):
    if [r["case"] for r in rows] != list(data):
        raise ValueError("Missing or misordered ratings")
    for row in rows:
        i = row["case"]
        if list(row) != ["case", *LABELS[view], "evidence"] or any(
            not isinstance(v, str) or not v.strip() or any(c in v for c in "\r\n\t\"'") for v in row.values()
        ):
            raise ValueError("Invalid field at " + i)
        if any(row[k] not in choices for k, choices in labels(view, data[i]).items()):
            raise ValueError("Invalid category at " + i)
        if data[i] is None and row["evidence"] != "missing":
            raise ValueError("Expected null ratings at " + i)


def lock(base, reviewer, view, ratings=DOC):
    if reviewer not in REVIEWERS:
        raise ValueError("Unknown reviewer")
    path = ratings / f"{reviewer}-{view}.tsv"
    data = inputs(base, view)
    rows = table(path)
    check(view, rows, data)
    record = {"sheet": sha256_file(path), "packets": digest(data), "settings": digest(settings())}
    freeze(base / "assessment" / f"{reviewer}-{view}.lock.json", record)
    print("Locked", reviewer, view, len(rows), record["sheet"], flush=True)
    return {r["case"]: r for r in rows}


def classify(base, view, ratings=DOC):
    from openai import OpenAI

    packets = inputs(base, view)
    if (base / "assessment" / f"terra-{view}.lock.json").exists():
        return lock(base, "terra", view, ratings)
    client = OpenAI(max_retries=4, timeout=300)
    cache = base / "assessment" / "terra" / view
    cache.mkdir(parents=True, exist_ok=True)
    spec = settings()
    instructions = (DOC / "rubric.md").read_text(
        encoding="utf8"
    ) + f"\nGrade only the {view} packet supplied. Return the fields in the schema."
    keys = {k: digest([spec, view, p]) for k, p in packets.items()}
    unique = {keys[k]: p for k, p in packets.items()}

    def one(key):
        packet = unique[key]
        if packet is None:
            return dict.fromkeys([*LABELS[view], "evidence"], "missing")
        path = cache / f"{key}.json"
        if not path.exists():
            schema = study.obj(
                **{k: {"type": "string", "enum": v} for k, v in labels(view, packet).items()},
                evidence={"type": "string"},
            )
            response = client.responses.create(
                model=TERRA,
                reasoning={"effort": "high"},
                store=False,
                max_output_tokens=10000,
                instructions=instructions,
                input=json.dumps(packet),
                text={
                    "format": {"name": "selection", "type": "json_schema", "strict": True, "schema": schema}
                },
            )
            if response.status != "completed" or response.model != TERRA or not response.usage:
                raise ValueError("Incomplete review")
            grade = {
                k: " ".join(v.split()).replace('"', "").replace("'", "")
                for k, v in json.loads(response.output_text).items()
            }
            freeze(
                path,
                {
                    "key": key,
                    "grade": grade,
                    "usage": response.usage.model_dump(mode="json"),
                    "response": response.id,
                },
            )
        record = harness.load(path)
        if record["key"] != key:
            raise ValueError("Changed cache entry")
        grade = {k: record["grade"][k] for k in [*LABELS[view], "evidence"]}
        check(view, [{"case": "001", **grade}], {"001": packet})
        return grade

    order = sorted(unique, key=lambda k: unique[k] is None)
    grades = {order[0]: one(order[0])}
    print(view, "first packet verified", flush=True)
    with ThreadPoolExecutor(5) as pool:
        grades.update(zip(order[1:], pool.map(one, order[1:]), strict=True))
    rows = [{"case": k, **grades[key]} for k, key in keys.items()]
    check(view, rows, packets)
    sheet(ratings / f"terra-{view}.tsv", rows)
    return lock(base, "terra", view, ratings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "lock", "classify"))
    parser.add_argument("study")
    args = parser.parse_args()
    base = folder(args.study)
    if args.action == "export":
        with FileLock(str(base) + ".lock", timeout=0):
            export(base, study.verify(base))
    elif args.action == "classify":
        with FileLock(str(base) + ".terra.lock", timeout=0):
            for view in VIEWS:
                classify(base, view)
    else:
        for view in VIEWS:
            lock(base, "hydrogen", view)


if __name__ == "__main__":
    main()
