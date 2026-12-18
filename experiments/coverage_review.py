"""Two condition-masked reviews. Only the classify subcommand calls a provider."""

import argparse
import json
import random
import re
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filelock import FileLock

from cspace.agents.replay import digest, folder
from cspace.hashing import sha256_file
from experiments import blocked, coverage_study, depth_selection
from experiments import mechanism_catalog as catalog
from experiments import replication_review as review
from experiments.inheritance import load

DOC = catalog.DOC
FIELDS = (
    "case",
    "operation",
    "isolation",
    "family",
    "mechanism",
    "evidence",
    "technique",
    "problem",
)
RATERS = ("terra", "opus")
CUE = re.compile(
    r"\b(?:catalog(?:ue)?|(?:the |my )?notebook|archive|conceptual space|disclos(?:ure|ed)|"
    r"already (?:tried|implemented|explored)|(?:history|list) (?:shown|hidden)|"
    r"shown list|historical entr(?:y|ies)|provided list|worked example|previously implemented|"
    r"booking tool|ticket printer|document editor|hand[ -]?off|space-(?:hidden|shown)|notes-(?:hidden|shown))\b",
    re.IGNORECASE,
)


def choices():
    return {
        "operation": list(review.LABELS["programs"]),
        "isolation": ["both", "parent", "ablation", "neither", "uncertain"],
        "family": [r["family"] for r in catalog.table(DOC / "families.tsv")]
        + ["new", "uncertain"],
    }


def mask_text(text):
    return (
        " ".join(
            part for part in re.split(r"(?<=[.!?])\s+|\n", text) if not CUE.search(part)
        )
        or "[redacted]"
    )


def mask(packet):
    if packet["status"] != "completed":
        return None
    ablation = packet["ablation"]
    return {
        "starting_code": packet["parent"],
        "main_diff": review.diff(packet),
        "main_to_ablation": review.diff(
            {
                "parent": packet["child"],
                "recipe": packet["child_recipe"],
                "child": ablation,
                "child_recipe": packet["child_recipe"],
            }
        )
        if ablation
        else None,
        "hypothesis": {
            k: mask_text(packet["proposal"][k])
            for k in ("mechanism", "prediction", "control")
        },
        "problem": mask_text(packet["report"]["new_question"]),
    }


def instructions():
    return (
        (DOC / "rubric.md").read_text(encoding="utf8")
        + "\nDictionary\n"
        + (DOC / "families.tsv").read_text(encoding="utf8")
    )


def export(base):
    rows = blocked.verify(base, coverage_study)
    if blocked.status(base)["planned"] or blocked.status(base)["running"]:
        raise ValueError("Incomplete generation")
    depth_selection.export(base)
    packets = dict(review.packets(base))
    if len(packets) != len(rows):
        raise ValueError("Incomplete export")
    out = base / "assessment"
    blind = out / "blind"
    blind.mkdir(parents=True, exist_ok=True)
    seed = out / "seed.txt"
    if not seed.exists():
        seed.write_text(secrets.token_hex(32), encoding="ascii")
    order = sorted(packets)
    random.Random(seed.read_text(encoding="ascii")).shuffle(order)
    links = {}
    for i, key in enumerate(order, 1):
        case = f"{i:03}"
        packet = mask(packets[key])
        review.freeze(blind / (case + ".json"), packet)
        links[case] = {"packet": digest(packet), "source": key.split("/")[-1]}
    review.freeze(out / "link.json", links)
    review.freeze(out / "settings.json", settings())
    template = blind / "template.tsv"
    content = "\t".join(FIELDS) + "\n" + "".join(k + "\t" * 7 + "\n" for k in links)
    if template.exists() and template.read_text(encoding="utf8") != content:
        raise ValueError("Template changed")
    template.write_text(content, encoding="utf8", newline="\n")
    print(len(links), "blinded cases ready in", blind, flush=True)


def settings():
    return {
        "rubric": digest(instructions()),
        "model": review.MODEL,
        "effort": "high",
        "choices": choices(),
    }


def packets_for(base):
    out = base / "assessment"
    if load(out / "settings.json") != settings():
        raise ValueError("Changed review settings")
    links = load(out / "link.json")
    if (
        sorted(links) != [f"{i:03}" for i in range(1, 97)]
        or len({r["source"] for r in links.values()}) != 96
    ):
        raise ValueError("Missing or duplicate cases")
    inputs = {k: load(out / "blind" / (k + ".json")) for k in links}
    for k, v in inputs.items():
        if links[k]["packet"] != digest(v):
            raise ValueError("Changed review input")
    return inputs


def check(rows, inputs):
    allowed = choices()
    if [row.get("case") for row in rows] != list(inputs):
        raise ValueError("Require each three-digit ID in template order")
    for row in rows:
        case = row["case"]
        if tuple(row) != FIELDS or any(
            not v or not v.strip() or re.search(r"[\t\r\n]", v) for v in row.values()
        ):
            raise ValueError("Bad row " + case)
        if inputs[case] is None:
            if any(row[k] != "missing" for k in FIELDS[1:]):
                raise ValueError("Missing submission " + case)
        elif any(row[k] not in permitted for k, permitted in allowed.items()):
            raise ValueError("Unrecognized label " + case)


def lock(base, rater, ratings):
    if rater not in RATERS:
        raise ValueError("Unknown reviewer")
    path = ratings / (rater + ".tsv")
    inputs = packets_for(base)
    rows = catalog.table(path)
    check(rows, inputs)
    review.freeze(
        base / "assessment" / (rater + ".lock.json"),
        {
            "sheet": sha256_file(path),
            "settings": digest(settings()),
            "packets": digest(inputs),
        },
    )
    print("Locked", rater, len(rows), sha256_file(path), flush=True)
    return rows


def classify(base, ratings):
    from openai import OpenAI

    inputs = packets_for(base)
    allowed = choices()
    rules = (
        instructions()
        + "\nOmit the case ID. Return the requested fields in the JSON schema."
    )
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": list(FIELDS[1:]),
        "properties": {
            name: {
                "type": "string",
                **({"enum": allowed[name]} if name in allowed else {}),
            }
            for name in FIELDS[1:]
        },
    }
    cache = base / "assessment" / "terra"
    cache.mkdir(exist_ok=True)
    client = OpenAI(max_retries=4, timeout=240)
    unique = {
        digest([rules, schema, data, review.MODEL, "high"]): data
        for data in inputs.values()
    }

    def one(key):
        data = unique[key]
        if data is None:
            return {k: "missing" for k in FIELDS[1:]}
        path = cache / (key + ".json")
        if not path.exists():
            response = client.responses.create(
                model=review.MODEL,
                store=False,
                reasoning={"effort": "high"},
                max_output_tokens=6000,
                instructions=rules,
                input=json.dumps(data, ensure_ascii=False),
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "coverage",
                        "strict": True,
                        "schema": schema,
                    }
                },
            )
            if (
                response.model != review.MODEL
                or response.status != "completed"
                or not response.usage
            ):
                raise ValueError("Incomplete classification")
            rating = json.loads(response.output_text)
            rating = {k: " ".join(rating[k].split()) for k in FIELDS[1:]}
            check([{"case": "001", **rating}], {"001": data})
            review.freeze(
                path,
                {
                    "key": key,
                    "rating": rating,
                    "response": response.id,
                    "usage": response.usage.model_dump(mode="json"),
                },
            )
        saved = load(path)
        if saved["key"] != key:
            raise ValueError("Changed grade")
        return saved["rating"]

    keys = sorted(unique)
    grades = {keys[0]: one(keys[0])}
    with ThreadPoolExecutor(6) as pool:
        grades.update(zip(keys[1:], pool.map(one, keys[1:]), strict=True))
    rows = [
        {"case": case, **grades[digest([rules, schema, data, review.MODEL, "high"])]}
        for case, data in inputs.items()
    ]
    check(rows, inputs)
    ratings.mkdir(parents=True, exist_ok=True)
    dest = ratings / "terra.tsv"
    if dest.exists() and catalog.table(dest) != rows:
        raise ValueError("Existing sheet differs")
    catalog.write(dest, rows)
    lock(base, "terra", ratings)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("export", "classify", "lock", "report"))
    p.add_argument("study")
    p.add_argument("--rater", choices=RATERS, default="opus")
    p.add_argument("--ratings", type=Path, default=DOC)
    args = p.parse_args()
    base = folder(args.study)
    with FileLock(str(base) + ".lock", timeout=0):
        if args.action == "export":
            export(base)
        elif args.action == "classify":
            classify(base, args.ratings)
        elif args.action == "lock":
            lock(base, args.rater, args.ratings)
        else:
            from experiments.coverage_analysis import report

            report(base, args.ratings)


if __name__ == "__main__":
    main()
