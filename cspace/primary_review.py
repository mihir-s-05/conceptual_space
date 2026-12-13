"""Compare the three independent conditions after a wave, without running models."""

import json
import os
from contextlib import ExitStack
from pathlib import Path

from .agents.campaign import Campaign
from .agents.protocol import CONDITIONS
from .hashing import implementation_hash
from .reporting import MATCH_KEYS, STUDIES_DIR
from .review import _literal, review_wave


def _check_wave(camps, wave):
    versions, models, tools = set(), set(), set()
    requests = {}
    ref = camps["ordinary"]
    for arm, camp in camps.items():
        if camp.config["condition"] != arm or not camp.config["independent"]:
            raise ValueError(f"{camp.name} must be an independent {arm} campaign")
        if not 1 <= wave < int(camp._meta_get("next_wave", "1")):
            raise ValueError(f"select a completed wave for {camp.name}")
        for k in (*MATCH_KEYS, "device", "model_source"):
            if camp.config.get(k) != ref.config.get(k):
                raise ValueError(f"{camp.name} and {ref.name} differ in {k}")
        if camp.seed_id != ref.seed_id:
            raise ValueError("starting decoders differ")
        jobs = camp.jobs(wave)
        if len(jobs) != 4 or any(j["status"] == "planned" for j in jobs):
            raise ValueError(f"{camp.name} has an incomplete wave")
        for job in jobs:
            models.update(job.get("response_models") or [])
            if not job.get("tool_schema") or not job.get("transcript"):
                raise ValueError(f"missing initial request evidence for {camp.name}/{job['plan']['id']}")
            tools.add(job["tool_schema"])
            versions.update(d["evaluator_version"] for d in job.get("draft_checks", []) if d.get("evaluator_version"))
            messages = json.loads(camp.archive.get_bytes(job["transcript"]))[:2]
            if requests.setdefault(arm, messages) != messages:
                raise ValueError(f"initial messages changed within {camp.name}")
            for eid in job["experiments"].values():
                exp = camp.archive.get_experiment(eid)
                if exp and exp.get("evaluator_version"):
                    versions.add(exp["evaluator_version"])
    if len(versions) > 1 or len(models) > 1:
        raise ValueError("different evaluator versions or response models across jobs")
    ordinary, transform, formalized = (requests[arm] for arm in CONDITIONS)
    instruction = "\n" + camps["transform"].config["transform_instruction"]
    system = transform[0]["content"]
    register = camps["formalized"].formulation_of(camps["formalized"].seed_id)[1]
    if (len(tools) != 1 or ordinary[1] != transform[1] or transform[0] != formalized[0]
            or system.count(instruction) != 1 or system.replace(instruction, "") != ordinary[0]["content"]
            or formalized[1]["content"] != transform[1]["content"] + "\n\n" + register):
        raise ValueError("unmatched initial prompts or tool schemas")


def review_conditions(study, names, wave, campaigns_root=None, out_root=None, *, blind=False, finalize=False):
    """Collect all proposals, including failures. Only a reviewer can judge equivalent mechanisms."""
    out = Path(out_root or STUDIES_DIR) / study / f"wave-{wave:03d}"
    rows = []
    with ExitStack() as stack:
        camps = {arm: stack.enter_context(Campaign(names[arm], root=campaigns_root)) for arm in CONDITIONS}
        _check_wave(camps, wave)
        out.mkdir(parents=True, exist_ok=True)
        if blind or finalize:
            from .assessment import assess_wave

            return assess_wave(camps, wave, out, finalize=finalize)
        for arm, camp in camps.items():
            packet = review_wave(camp, wave)
            cases = json.loads((packet / "synthesis.json").read_text(encoding="utf-8"))["cases"]
            for case, job in zip(cases, camp.jobs(wave), strict=True):
                candidate = camp.archive.get_candidate(case["candidate"]) if case["candidate"] else None
                notes = Path(os.path.relpath(packet / (case["job"] + ".json"), out)).as_posix()
                rows.append(dict(condition=arm, campaign=camp.name, job=case["job"], status=case["status"],
                                 harness=camp.config.get("harness", "native"),
                                 harness_version=camp.config.get("harness_version"),
                                 workflow=camp.config.get("workflow", "direct"),
                                 draft_checks=len(job.get("draft_checks", [])),
                                 candidate=case["candidate"], review=notes, mechanism=case["mechanism"],
                                 proposal=job["proposal"], temporal_class=case["temporal_class"],
                                 implementation_hash=implementation_hash(candidate) if candidate else None,
                                 ordinary_control_match=case["ordinary_control_match"],
                                 transform_control_match=case["transform_control_match"],
                                 transformation=case["assessment"].get("transformation"),
                                 fidelity=case["assessment"].get("fidelity")))
    lines = [f"# Mechanism comparison for wave {wave}", "",
             "Compare transform with formalized for the effect of supplying the rules. Compare ordinary with "
             "transform for the effect of the instruction. Count all jobs, including missing proposals.", "",
             "Inspect the code in each linked review folder. Matching code and training settings are leads only. "
             "Record equivalent mechanisms and the supporting job IDs in the individual assessments.", ""]
    for arm in CONDITIONS:
        lines += [f"## {arm}", ""]
        for row in (r for r in rows if r["condition"] == arm):
            matches = [f"{r['condition']}/{r['job']}" for r in rows if r["condition"] != arm
                       and r["implementation_hash"] and r["implementation_hash"] == row["implementation_hash"]]
            row["same_implementation"] = matches
            folder = Path(row["review"]).parent.as_posix()
            lines += [f"### [{row['job']}](<{row['review']}>)", "",
                      f"[Code and notes](<{folder}/README.md#{row['job']}>) · "
                      f"[Literature leads](<{folder}/literature.md#{row['job']}>) · "
                      f"[Synthesis](<{folder}/synthesis.md>)", "",
                      _literal(row["mechanism"] or "No proposal"), ""]
            if matches:
                lines += ["Same source and recipe in " + ", ".join(matches), ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return out
