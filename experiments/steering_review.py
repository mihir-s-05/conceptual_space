"""Masked, independent views of the initial proposal, program and possible analogy."""

import argparse
import json
import random
import re
import secrets
from concurrent.futures import ThreadPoolExecutor

from filelock import FileLock

from cspace.agents.replay import digest, folder
from cspace.hashing import sha256_file
from experiments import blocked, depth_selection, steering
from experiments import mechanism_catalog as catalog
from experiments import replication_review as review
from experiments.inheritance import load, records

VIEWS = ("sketch", "program", "source")
STRUCTURAL = (*steering.OPERATIONS, "mixed", "other", "nonstructural", "uncertain")
SOURCE = ("mapped", "example", "internal", "weak", "none", "uncertain")
FIELDS = ("label", "restoration", "mechanism", "evidence")
CUES = re.compile(
    r"\b(?:worked examples?|example [12AB]|lesson|vignette|demonstration|parcel|depot|"
    r"journal|proofread\w*|theat(?:re|er)|stage manager|cover sheet|van driver|manifest|"
    r"checksum|standby cue|analogy (?:above|provided)|provided examples?)\b",
    re.IGNORECASE,
)


def cleaned(text):
    return (
        " ".join(
            part
            for part in re.split(r"(?<=[.!?])\s+|\n", text)
            if not CUES.search(part)
        )
        or "[redacted]"
    )


def views(parent, sketch, packet):
    data = dict.fromkeys(VIEWS)
    if sketch:
        data["sketch"] = {
            "starting_code": parent,
            "change": cleaned(sketch["change"]),
            "assumption": cleaned(sketch["assumption"]),
        }
        data["source"] = {
            "change": sketch["change"],
            "attribution": sketch["notebook"][5],
        }
    if packet["status"] == "completed":
        if not sketch or packet["parent"] != parent:
            raise ValueError("Missing sketch or mismatched program")
        data["program"] = {"starting_code": parent, "main_diff": review.diff(packet)}
    return data


def settings(kind):
    intro, sections = (
        (steering.DOC / "rubric.md")
        .read_text(encoding="utf8")
        .split("## Structural view")
    )
    structural, source = sections.split("## Source view")
    rules = (
        intro
        + f"\nJudge this {kind} only. "
        + (source if kind == "source" else structural)
    )
    choices = {
        "label": list(SOURCE if kind == "source" else STRUCTURAL),
        "restoration": ["na"] if kind == "source" else ["yes", "no", "uncertain"],
    }
    return {"model": review.MODEL, "effort": "high", "rules": rules, "choices": choices}


def export(base):
    rows = blocked.verify(base, steering)
    state = blocked.status(base)
    if state["planned"] or state["running"]:
        raise ValueError("Incomplete generation")
    depth_selection.export(base)
    parents = load(base / "parents.json")
    keys = load(base / "key.json")
    jobs = {row["name"]: job for row, job in records(base)}
    if len(keys) != len(rows) or {v["name"] for v in keys.values()} != set(jobs):
        raise ValueError("Incomplete job mapping")
    packets = {}
    for key, entry in keys.items():
        raw = load(base / "masked" / f"{key}.json")
        if digest(raw) != entry["packet"]:
            raise ValueError("Changed submission")
        packets[key] = views(
            parents[entry["branch"]]["code"], jobs[entry["name"]]["sketch"], raw
        )
    out = base / "assessment"
    out.mkdir(exist_ok=True)
    seed = out / "seed.txt"
    if not seed.exists():
        seed.write_text(secrets.token_hex(32), encoding="ascii")
    rng = random.Random(seed.read_text(encoding="ascii"))
    links = {key: {} for key in keys}
    for kind in VIEWS:
        path = out / kind
        path.mkdir(exist_ok=True)
        order = sorted(keys)
        rng.shuffle(order)
        for i, key in enumerate(order, 1):
            case = f"{i:03}"
            review.freeze(path / f"{case}.json", packets[key][kind])
            links[key][kind] = case
    review.freeze(out / "link.json", links)
    review.freeze(out / "settings.json", {k: settings(k) for k in VIEWS})
    print(len(links), "attempts audited and masked", flush=True)
    return {
        kind: dict(sorted((links[k][kind], v[kind]) for k, v in packets.items()))
        for kind in VIEWS
    }


def request(client, config, data):
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": list(FIELDS),
        "properties": {
            k: {
                "type": "string",
                **({"enum": config["choices"][k]} if k in config["choices"] else {}),
            }
            for k in FIELDS
        },
    }
    result = client.responses.create(
        model=config["model"],
        reasoning={"effort": config["effort"]},
        store=False,
        max_output_tokens=5000,
        instructions=config["rules"],
        input=json.dumps(data, ensure_ascii=False),
        text={
            "format": {
                "type": "json_schema",
                "name": "operation",
                "strict": True,
                "schema": schema,
            }
        },
    )
    if (
        result.model != config["model"]
        or result.status != "completed"
        or not result.usage
    ):
        raise ValueError("Incomplete review or changed snapshot")
    raw = json.loads(result.output_text)
    return {
        "rating": {k: " ".join(raw[k].split()) for k in FIELDS},
        "response": result.id,
        "usage": result.usage.model_dump(mode="json"),
    }


def automatic(kind, data):
    if data is None:
        return dict.fromkeys(FIELDS, "missing")
    if kind == "source" and re.fullmatch(
        r"\s*(?:6[.):]?\s*)?['\"]?none['\"]?\.?\s*", data["attribution"], re.IGNORECASE
    ):
        return {
            "label": "none",
            "restoration": "na",
            "mechanism": "none",
            "evidence": "Explicit none.",
        }
    return None


def validate(config, row):
    if (
        set(row) != set(FIELDS)
        or any(not v.strip() or re.search(r"[\r\n\t]", v) for v in row.values())
        or any(row[k] not in values for k, values in config["choices"].items())
    ):
        raise ValueError("Invalid masked grade")


def grade(out, kind, packets, client):
    config = settings(kind)
    cache = out / "cache" / kind
    cache.mkdir(parents=True, exist_ok=True)
    ids = {case: digest([config, data]) for case, data in packets.items()}
    unique = {key: packets[case] for case, key in ids.items()}

    def one(key):
        data = unique[key]
        path = cache / f"{key}.json"
        fixed = automatic(kind, data)
        if fixed is not None:
            return key, fixed
        if not path.exists():
            response = request(client, config, data)
            validate(config, response["rating"])
            review.freeze(path, {"key": key, **response})
        record = load(path)
        if record["key"] != key:
            raise ValueError("Wrong cache key")
        validate(config, record["rating"])
        return key, record["rating"]

    first = next(
        (
            k
            for k, v in unique.items()
            if automatic(kind, v) is None and not (cache / f"{k}.json").exists()
        ),
        None,
    )
    grades = dict([one(first)]) if first else {}
    with ThreadPoolExecutor(6) as pool:
        grades.update(pool.map(one, [k for k in unique if k != first]))
    return [dict(case=c, **grades[k]) for c, k in ids.items()]


def locks(base, inputs, classify=False):
    out = base / "assessment"
    client = None
    sheets = {}
    for kind, packets in inputs.items():
        path = steering.DOC / f"terra-{kind}.tsv"
        lock = out / f"{kind}.lock.json"
        if not lock.exists():
            if not classify:
                raise ValueError("Missing lock for " + kind)
            if client is None:
                from openai import OpenAI

                client = OpenAI(max_retries=4, timeout=240)
            rows = grade(out, kind, packets, client)
            if path.exists() and catalog.table(path) != rows:
                raise ValueError("Conflicting ratings " + kind)
            catalog.write(path, rows)
        rows = catalog.table(path)
        review.freeze(
            lock,
            {
                "sheet": sha256_file(path),
                "inputs": digest(packets),
                "settings": digest(settings(kind)),
            },
        )
        if [r["case"] for r in rows] != list(packets):
            raise ValueError("Changed order")
        sheets[kind] = {r["case"]: r for r in rows}
        print("Locked", kind, len(rows), flush=True)
    return sheets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("export", "classify", "report"))
    parser.add_argument("study")
    args = parser.parse_args()
    base = folder(args.study)
    with FileLock(str(base) + ".lock", timeout=0):
        inputs = export(base)
        if args.action != "export":
            sheets = locks(base, inputs, classify=args.action == "classify")
            if args.action == "report":
                from experiments.steering_analysis import report

                report(base, sheets)


if __name__ == "__main__":
    main()
