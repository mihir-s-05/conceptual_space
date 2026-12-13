"""Matched policy replay from an existing no-discussion evolution study."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from ..evaluator.version import evaluator_version
from ..hashing import bundle_hash, canonical_json, sha256_bytes
from ..paths import ARCHIVE_DIR
from .campaign import Campaign, JobPlan, JobRecord
from .evolution import group_names
from .worker import Worker

ARMS = ("cumulative", "open")


def digest(value):
    return sha256_bytes(canonical_json(value))


def folder(name):
    group_names(name)  # use the same path restrictions as evolution
    return ARCHIVE_DIR / "studies" / name


def _inputs(camp, sid):
    snap = camp.get_snapshot(sid)
    if sid != "snap_" + digest(snap)[:12] or snap["wave"] != 2:
        raise ValueError("Invalid second-wave snapshot")
    expected = {f"{g}/j001_{i}" for g in [camp.name, *camp.config["history_peers"]] for i in range(4)}
    if set(snap["history"]) != expected or any(e["wave"] != 1 for e in snap["history"].values()):
        raise ValueError("Expected the complete first wave only")
    entries = snap["entries"]
    if len(entries) != 5 or entries[0]["candidate_id"] != camp.seed_id:
        raise ValueError("Expected the seed and four parents")
    for i, e in enumerate(entries[1:]):
        ref = f"{camp.name}/j001_{i}"
        if (
            not e.get("candidate_id")
            or e["status"] != "completed"
            or e["wave"] != 1
            or e["job_id"] != f"j001_{i}"
            or snap["history"][ref]["candidate_id"] != e["candidate_id"]
        ):
            raise ValueError(f"Missing checked parent {ref}")
    control = camp.archive.get_experiment(camp._meta_get("control_experiment_id"))
    if (
        control["status"] != "checked"
        or control["evaluator_version"] != evaluator_version()
        or control["task_hash"] != camp.task.task_hash
        or control["candidate_id"] != camp.seed_id
    ):
        raise ValueError("Incompatible seed control")
    candidates = [camp.archive.get_candidate(e["candidate_id"]) for e in entries]
    blobs = {h for e in snap["history"].values() for h in (e["transcript"], e["artifact"]) if h}
    for c in candidates:
        if bundle_hash(c["files"]) != c["bundle_hash"]:
            raise ValueError("Inconsistent parent bundle")
        blobs.update(c["files"].values())
    return snap, candidates, control, sorted(blobs)


def _copy(src, dest, sid, arm, created, *, formalization=False, lineage=False):
    snap, candidates, control, blobs = _inputs(src, sid)
    cfg = dict(src.config, replay_wave=2, open_revision=arm == "open", created=created)
    if lineage:
        cfg.pop("replay_wave")
        cfg.update(lineage_arm=arm, engineering_schedule="lineage_study")
    if formalization:
        for key in ("evolution_root", "history_peers", "root_rule", "history_group_filter", "open_revision"):
            cfg.pop(key, None)
        cfg.update(formalization_arm=arm, independent=True, condition="transform",
                   engineering_schedule="matched", source_group=src.config["evolution_root"])
    path = dest / arm / src.name
    path.mkdir(parents=True)
    (path / "campaign.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with Campaign(src.name, root=path.parent) as dst:

        def copy_row(table, column, key):
            row = src.db.execute(f"SELECT * FROM {table} WHERE {column} = ?", (key,)).fetchone()
            if row is None:
                raise ValueError(f"Missing {table} record {key}")
            dst.db.execute(f"INSERT OR IGNORE INTO {table} VALUES ({','.join('?' for _ in row)})", tuple(row))

        for h in blobs:
            dst.archive.put_bytes(src.archive.get_bytes(h))
        with dst.db:
            dst._meta_set("config_hash", digest(cfg))
            dst._meta_set("next_wave", 2)
            dst._meta_set("seed_id", src.seed_id)
            dst._meta_set("control_experiment_id", control["id"])
            copy_row("snapshots", "id", sid)
            for c, entry in zip(candidates, snap["entries"], strict=True):
                copy_row("bundles", "hash", c["bundle_hash"])
                copy_row("candidates", "id", c["id"])
                if entry["space_id"]:
                    copy_row("spaces", "id", entry["space_id"])
                # Rebuild metadata from the frozen entry. Never copy later expansion or revision state.
                dst.record_candidate(
                    c["id"],
                    entry.get("job_id"),
                    entry["wave"],
                    c["origin_id"],
                    entry["change_type"],
                    entry["space_id"],
                    entry["register"],
                )
            copy_row("experiments", "id", control["id"])
            dst.record_smoke(src.seed_id, control)
            if lineage:
                # Only import generation one. Later snapshots are built normally from
                # these jobs and the new descendants in this isolated archive.
                for job in src.jobs(1):
                    entry = snap["history"][src.name + "/" + job["plan"]["id"]]
                    if (job["final_candidate_id"] != entry["candidate_id"]
                            or job["transcript"] != entry["transcript"]):
                        raise ValueError("First generation differs from its frozen snapshot")
                    copy_row("jobs", "id", job["plan"]["id"])
                    copy_row("snapshots", "id", job["plan"]["evidence_snapshot_id"])
                    for key in ("trajectory", "tool_schema"):
                        if job.get(key):
                            dst.archive.put_bytes(src.archive.get_bytes(job[key]))
                    for draft in job.get("draft_checks", []):
                        for h in [draft["result"], *draft["files"].values()]:
                            dst.archive.put_bytes(src.archive.get_bytes(h))
                    for cid, eid in job["experiments"].items():
                        if cid != entry["candidate_id"]:
                            other = src.archive.get_candidate(cid)
                            for h in other["files"].values():
                                dst.archive.put_bytes(src.archive.get_bytes(h))
                            copy_row("bundles", "hash", other["bundle_hash"])
                            copy_row("candidates", "id", cid)
                        copy_row("experiments", "id", eid)
                return
        for i, c in enumerate(candidates[1:]):
            plan = JobPlan(
                f"j002_{i}",
                2,
                i,
                "challenge",
                dst._new_origin(2, i),
                c["id"],
                sid,
                role="transformation",
                note="matched first-wave parent",
            )
            dst.save_job(JobRecord(plan=asdict(plan)))


def _pairs(dest, source):
    pairs = []
    for root, group in group_names(source).items():
        rows = []
        for arm in ARMS:
            with Campaign(group, root=dest / arm) as camp:
                cfg = dict(camp.config)
                if cfg.pop("open_revision") != (arm == "open") or cfg["communication"]:
                    raise ValueError("Unexpected policy or discussion setting")
                jobs = camp.jobs()
                if len(jobs) != 4 or len({j["plan"]["evidence_snapshot_id"] for j in jobs}) != 1:
                    raise ValueError("Expected four jobs with one common snapshot")
                sid = jobs[0]["plan"]["evidence_snapshot_id"]
                snap, candidates, control, blobs = _inputs(camp, sid)
                for h in blobs:
                    camp.archive.get_bytes(h)  # verifies content hashes, including peer artifacts
                shared = digest([cfg, snap, candidates, control])
                for i, job in enumerate(jobs):
                    plan = JobPlan(**job["plan"])
                    parent = candidates[i + 1]
                    if (plan.slot, plan.id, plan.wave, plan.research_parent_id, plan.role) != (
                        i,
                        f"j002_{i}",
                        2,
                        parent["id"],
                        "transformation",
                    ):
                        raise ValueError("Invalid replay plan")
                    worker = Worker(camp, None, plan)
                    messages, tools = worker.initial_request()
                    worker.cfg = dict(cfg, open_revision=False)
                    common, common_tools = worker.initial_request()
                    if tools != common_tools:
                        raise ValueError("Policy changed available tools")
                    row = {
                        "root": root,
                        "group": group,
                        "job": plan.id,
                        "parent": parent["id"],
                        "bundle": parent["bundle_hash"],
                        "snapshot": sid,
                        "snapshot_hash": digest(snap),
                        "inputs": shared,
                        "plan": digest(job["plan"]),
                        "tools": digest(tools),
                        "cumulative": digest(common),
                    }
                    if arm == "cumulative":
                        if row["cumulative"] != digest(messages):
                            raise ValueError("Cumulative prompt mismatch")
                        rows.append(row)
                    else:
                        if rows[i] != row or row["cumulative"] == digest(messages):
                            raise ValueError("Expected matched inputs and distinct policy instructions")
                        rows[i]["open"] = digest(messages)
        pairs.extend(rows)
    return pairs


def prepare(dest, source, *, root=None):
    dest = Path(dest)
    groups = group_names(source)
    dest.mkdir(parents=True, exist_ok=False)
    created = datetime.now(UTC).isoformat()
    for key, group in groups.items():
        with Campaign(group, root=root) as src:
            cfg = src.config
            if (
                not src.engineering
                or cfg.get("evolution_root") != key
                or cfg["communication"]
                or cfg.get("open_revision")
                or cfg.get("question_index")
                or cfg["history_peers"] != sorted(set(groups.values()) - {group})
            ):
                raise ValueError("Source must be a linked, no-discussion, cumulative engineering study")
            ids = {j["plan"]["evidence_snapshot_id"] for j in src.jobs(2)}
            if len(ids) != 1:
                raise ValueError("Source needs a frozen second wave")
            for arm in ARMS:
                _copy(src, dest, next(iter(ids)), arm, created)
    manifest = {
        "source": source,
        "created": created,
        "evaluator": evaluator_version(),
        "pairs": _pairs(dest, source),
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify(dest):
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    source = manifest["source"]
    if manifest["evaluator"] != evaluator_version() or manifest["pairs"] != _pairs(dest, source):
        raise ValueError("Replay inputs changed since preparation")
    return source


def run(dest, factory, log=print):
    source = verify(dest)

    def run_group(group, arm):
        with Campaign(group, root=dest / arm) as camp:
            if int(camp._meta_get("next_wave")) == 2:
                cfg = camp.config
                llm = factory(cfg.get("model_snapshot") or cfg["model"], cfg["reasoning_effort"], config=cfg)
                camp.run(1, llm, log=lambda msg: log(f"[{arm}/{group}] {msg}"))

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [
            pool.submit(run_group, group, arm) for group in group_names(source).values() for arm in ARMS
        ]
        for future in futures:
            future.result()


def review(dest):
    """Export shuffled cases and a separate answer key. No model calls or code execution."""
    source = verify(dest)
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    pairs = {(p["group"], p["job"]): p for p in manifest["pairs"]}
    cases = dest / "cases"
    cases.mkdir(exist_ok=True)
    key = {}
    for group in group_names(source).values():
        for arm in ARMS:
            with Campaign(group, root=dest / arm) as camp:
                for job in camp.jobs():
                    jid = job["plan"]["id"]
                    pair = pairs[group, jid]
                    case = digest([manifest["created"], arm, group, jid])[:10]
                    if case in key:
                        raise ValueError("Duplicate case ID")
                    messages = (
                        json.loads(camp.archive.get_bytes(job["transcript"])) if job["transcript"] else []
                    )
                    tools = (
                        json.loads(camp.archive.get_bytes(job["tool_schema"]))
                        if job.get("tool_schema")
                        else None
                    )
                    if messages and (digest(messages[:2]) != pair[arm] or digest(tools) != pair["tools"]):
                        raise ValueError(f"Archived request mismatch in {arm}/{group}/{jid}")
                    key[case] = {
                        "arm": arm,
                        "group": group,
                        "job": jid,
                        "parent": pair["parent"],
                        "candidate": job["final_candidate_id"],
                        "status": job["status"],
                        "request_verified": bool(messages),
                        "models": job.get("response_models"),
                        "usage": job.get("usage"),
                        "checks": len(job["draft_checks"]),
                        "root_action": (job["proposal"] or {}).get("root_action"),
                        "observations": job.get("summary"),
                    }

                    def design(cid):
                        if not cid:
                            return None
                        candidate = camp.archive.get_candidate(cid)
                        code = camp.archive.get_bytes(candidate["files"]["model.py"]).decode()
                        return {"model": code, "register": camp.formulation_of(cid)[1]}

                    proposal = dict(job["proposal"] or {})
                    for field in ("root_action", "sketch_review"):
                        proposal.pop(field, None)
                    data = {
                        "status": job["status"],
                        "parent": design(pair["parent"]),
                        "sketch": job.get("sketch"),
                        "proposal": proposal,
                        "submission": design(job["final_candidate_id"]),
                    }
                    (cases / f"{case}.json").write_text(
                        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
    (dest / "key.json").write_text(json.dumps(key, indent=2, sort_keys=True), encoding="utf-8")
    return key
