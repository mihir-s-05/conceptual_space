"""P2 masked packets and two independent review locks. Only classify uses the provider."""

import argparse
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filelock import FileLock

from cspace.agents.campaign import Campaign
from cspace.agents.formalization import clean_source
from cspace.agents.protocol import TERRA
from cspace.agents.replay import digest, folder
from cspace.hashing import sha256_file
from experiments import harness, pressure_study, pressure_validation
from experiments.mechanism_catalog import table, write
from experiments.pressure_study import DOC

FAMILIES = [
    "block_reuse",
    "component_reuse",
    "tied_correction",
    "factorized_linear",
    "lexical_factor",
    "lexical_tying",
    "grouped_kv",
    "local_attention",
    "pooled_memory",
    "selected_memory",
    "segment_sharing",
    "recompute",
    "precision",
    "conditional_work",
    "recurrent_state",
    "new_path",
    "other",
    "none",
]
LABELS = {
    "operation": ["rule", "scale", "unchanged", "uncertain"],
    "control": ["isolated", "bundled", "absent", "uncertain"],
    "family": FAMILIES,
    "integrity": ["clear", "suspect", "uncertain"],
}
FIELDS = ("case", *LABELS, "evidence")
RATERS = ("terra", "hydrogen")
SOURCES = ("starting_code", "main", "comparison")


def freeze(path, data):
    if not path.exists():
        harness.save(path, data)
    elif harness.load(path) != data:
        raise ValueError(f"Refusing to replace {path}")


def rubric():
    return (DOC / "rubric.md").read_text(encoding="utf-8")


def settings():
    return {
        "rubric": digest(rubric()),
        "choices": LABELS,
        "terra": TERRA,
        "effort": "high",
        "hydrogen": "gemini-4-hydrogen",
        "exporter": sha256_file(Path(__file__)),
    }


def sheet(path, rows):
    if path.exists():
        if table(path) != rows:
            raise ValueError(f"Refusing to replace {path}")
    else:
        tmp = path.with_suffix(".tmp")
        write(tmp, rows)
        tmp.replace(path)


def export(base, rows):
    out = base / "assessment"
    blind = out / "blind"
    blind.mkdir(parents=True, exist_ok=True)
    freeze(out / "settings.json", settings())
    ids = [r["name"] for r in rows]
    order = out / "order.json"
    if not order.exists():
        secrets.SystemRandom().shuffle(ids)
        freeze(order, ids)
    order = harness.load(order)
    if sorted(order) != sorted(ids):
        raise ValueError("Incomplete assignment permutation")
    names = {r["name"]: r for r in rows}
    packets = {}
    for i, name in enumerate(order, 1):
        row, case = names[name], f"{i:03d}"
        with Campaign(name, root=base / "jobs") as c:
            job, _ = pressure_validation.audit(base, row, c)
            data = None
            if job["status"] == "completed":
                data = {"objective": row["metric"]}
                for field, cid in zip(
                    SOURCES,
                    (
                        row["seed"],
                        job["final_candidate_id"],
                        job["ablation_candidate_id"],
                    ),
                    strict=True,
                ):
                    if cid:
                        obj = c.archive.get_candidate(cid)["files"]["model.py"]
                        data[field] = clean_source(
                            c.archive.get_bytes(obj).decode("utf-8")
                        )
                    else:
                        data[field] = None
            freeze(blind / (case + ".json"), data)
            packets[case] = digest(data)
    freeze(out / "packets.json", packets)
    freeze(out / "key.lock.json", {"order": digest(order), "packets": digest(packets)})
    sheet(
        blind / "template.tsv",
        [{"case": k, **dict.fromkeys(FIELDS[1:], "")} for k in packets],
    )
    print("Exported", len(packets), "blinded cases", flush=True)


def inputs(base):
    out = base / "assessment"
    if harness.load(out / "settings.json") != settings():
        raise ValueError("Review specification changed")
    hashes = harness.load(out / "packets.json")
    if digest(hashes) != harness.load(out / "key.lock.json")["packets"]:
        raise ValueError("Packet index changed")
    if list(hashes) != [f"{i:03d}" for i in range(1, 73)]:
        raise ValueError("Need all 72 assignments")
    packets = {k: harness.load(out / "blind" / (k + ".json")) for k in hashes}
    if {k: digest(v) for k, v in packets.items()} != hashes:
        raise ValueError("Packet changed")
    return packets


def check(rows, packets):
    if [r.get("case") for r in rows] != list(packets):
        raise ValueError("Use template order and three-digit IDs")
    for row in rows:
        k = row["case"]
        if tuple(row) != FIELDS or any(
            not s or not s.strip() or any(c in s for c in "\r\n\t")
            for s in row.values()
        ):
            raise ValueError("Missing or malformed field at " + k)
        if packets[k] is None:
            if set(row.values()) != {k, "missing"}:
                raise ValueError("Expected missing fields at " + k)
            continue
        if any(row[field] not in options for field, options in LABELS.items()):
            raise ValueError("Invalid category at " + k)
        if (
            row["family"] == "none"
            and row["operation"] == "rule"
            or row["family"] != "none"
            and row["operation"] in ("scale", "unchanged")
            or row["operation"] == "uncertain"
            and row["family"] not in ("none", "other")
        ):
            raise ValueError("Inconsistent family and operation at " + k)


def lock(base, reviewer, ratings=DOC):
    if reviewer not in RATERS:
        raise ValueError("Unknown rater")
    path = ratings / (reviewer + ".tsv")
    packets = inputs(base)
    rows = table(path)
    check(rows, packets)
    freeze(
        base / "assessment" / (reviewer + ".lock.json"),
        {
            "sheet": sha256_file(path),
            "packets": digest(packets),
            "settings": digest(settings()),
        },
    )
    print("Locked", reviewer, len(rows), sha256_file(path), flush=True)
    return rows


def classify(base, ratings=DOC):
    from openai import OpenAI

    packets = inputs(base)
    client = OpenAI(max_retries=4, timeout=300)
    cache = base / "assessment" / "terra"
    cache.mkdir(exist_ok=True)
    instructions = (
        rubric() + "\nReturn only the requested fields. Do not include a case number."
    )
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": list(FIELDS[1:]),
        "properties": {
            field: {
                "type": "string",
                **({"enum": LABELS[field]} if field in LABELS else {}),
            }
            for field in FIELDS[1:]
        },
    }
    keys = {k: digest([settings(), data]) for k, data in packets.items()}
    unique = {keys[k]: data for k, data in packets.items()}

    def one(key):
        data = unique[key]
        if data is None:
            return dict.fromkeys(FIELDS[1:], "missing")
        path = cache / (key + ".json")
        if not path.exists():
            response = client.responses.create(
                model=TERRA,
                reasoning={"effort": "high"},
                store=False,
                max_output_tokens=8000,
                instructions=instructions,
                input=json.dumps(data),
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "pressure",
                        "strict": True,
                        "schema": schema,
                    }
                },
            )
            if (
                response.status != "completed"
                or response.model != TERRA
                or not response.usage
            ):
                raise ValueError("Incomplete or unexpected model response")
            grade = {
                k: " ".join(v.split())
                for k, v in json.loads(response.output_text).items()
            }
            freeze(
                path,
                {
                    "key": key,
                    "grade": grade,
                    "response": response.id,
                    "usage": response.usage.model_dump(mode="json"),
                },
            )
        record = harness.load(path)
        if record["key"] != key:
            raise ValueError("Wrong cached response")
        grade = {k: record["grade"][k] for k in FIELDS[1:]}
        check([{"case": "001", **grade}], {"001": data})
        return grade

    ordered = sorted(unique, key=lambda k: unique[k] is None)
    grades = {ordered[0]: one(ordered[0])}
    print("First review verified", flush=True)
    with ThreadPoolExecutor(5) as pool:
        grades.update(zip(ordered[1:], pool.map(one, ordered[1:]), strict=True))
    rows = [{"case": k, **grades[key]} for k, key in keys.items()]
    check(rows, packets)
    sheet(ratings / "terra.tsv", rows)
    lock(base, "terra", ratings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "classify", "lock"))
    parser.add_argument("study")
    parser.add_argument("--rater", choices=RATERS, default="hydrogen")
    args = parser.parse_args()
    base = folder(args.study)
    if args.action == "export":
        with FileLock(str(base) + ".lock", timeout=0):
            export(base, pressure_study.verify(base))
    elif args.action == "classify":
        with FileLock(str(base) + ".terra.lock", timeout=0):
            classify(base)
    else:
        lock(base, args.rater)


if __name__ == "__main__":
    main()
