"""Readable transcript exports and on-demand, wave-frozen research history."""

import json
import re
from urllib.parse import quote

from .space_ops import render_dag


def configure_history(name, cfg):
    peers = cfg.pop("history_peers")
    if cfg["independent"]:
        if peers:
            raise ValueError("Independent campaigns cannot share history")
        return
    if peers is None:
        peers = []
    if not isinstance(peers, list) or any(
        not isinstance(p, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", p) for p in peers
    ):
        raise ValueError("history_peers must be a list of campaign names")
    if name in peers or len(peers) != len(set(peers)):
        raise ValueError("List each other campaign once in history_peers")
    cfg["history_peers"] = sorted(peers)


def _peer_candidate(source, job, ref):
    cid = job["final_candidate_id"]
    candidate = source.archive.get_candidate(cid)
    files = {name: source.archive.get_bytes(h).decode("utf-8") for name, h in candidate["files"].items()}
    space, register = source.formulation_of(cid)
    result = dict(candidate_id=ref, group=source.name, files=files, proposal=job["proposal"],
                  observations=job["summary"], reflection=job["reflection"],
                  formulation=render_dag(space) if space else register)
    if source.config.get("lineage_arm"):
        result["research_record"] = job.get("space_report")
    return result


def question_card(job):
    """Keep explicit questions separate from searchable material for legacy jobs."""
    proposal = job.get("proposal") or {}
    sketch = job.get("sketch") or {}
    explicit = (job.get("reflection") or {}).get("next_question") or proposal.get("open_question")
    if not (explicit or proposal or sketch):
        return None
    return dict(question=explicit, revisits=proposal.get("revisit_question"),
                initial_assumption=sketch.get("assumption"), uncertainty=sketch.get("uncertainty"),
                sketch_motivation=sketch.get("motivation"), commitment=proposal.get("commitment"),
                mechanism=proposal.get("mechanism"), proposed_test=proposal.get("test") or sketch.get("test"))


def freeze_history(camp, wave):
    """A snapshot owns its contents even if another group's archive later changes."""
    from .campaign import Campaign

    history = {}
    peers = camp.config["history_peers"]

    def collect(source):
        for job in source.jobs():
            plan = job["plan"]
            if plan["wave"] >= wave or job["status"] == "planned":
                continue
            digest = job.get("transcript")
            cid = job["final_candidate_id"]
            artifact = None
            if source is not camp:
                if digest:
                    camp.archive.put_bytes(source.archive.get_bytes(digest))
                if cid:
                    cid = f"{source.name}/{cid}"
                    payload = _peer_candidate(source, job, cid)
                    artifact = camp.archive.put_bytes(json.dumps(payload).encode())
            ref = f"{source.name}/{plan['id']}"
            history[ref] = dict(group=source.name, wave=plan["wave"], mode=plan["mode"],
                                status=job["status"], candidate_id=cid, parent=plan["research_parent_id"],
                                change=(job.get("proposal") or {}).get("change", "")[:240],
                                transcript=digest, artifact=artifact)
            if plan.get("role"):
                history[ref]["role"] = plan["role"]
            if camp.config.get("question_index"):
                history[ref]["question_card"] = question_card(job)
            if camp.config.get("history_group_filter") == "name_or_rule" and source.config.get("root_rule"):
                history[ref]["rule_id"] = source.config["root_rule"]["key"]

    collect(camp)
    for name in peers:
        with Campaign(name, root=camp.dir.parent) as peer:
            expected = sorted(({camp.name, *peers}) - {name})
            if (peer.config.get("history_peers") != expected or peer.config.get("independent")
                    or peer.config.get("task_hash") != camp.config["task_hash"]
                    or peer.engineering != camp.engineering):
                raise ValueError(f"History groups must agree on membership, task and evaluation mode: {name}")
            if int(peer._meta_get("next_wave")) < wave:
                raise ValueError(f"Finish wave {wave - 1} of {name} before sharing wave {wave} history")
            collect(peer)
    return history


def transcript_text(messages):
    """Keep both assistant text and tool calls, including multiline code arguments."""
    lines = []
    for i, message in enumerate(messages, 1):
        lines.append(f"--- {i}  {message['role']}  {message.get('tool_call_id', '')}".rstrip())
        if message.get("content"):
            lines.append(message["content"])
        for call in message.get("tool_calls") or []:
            fn = call["function"]
            lines.append(f"{fn['name']}  {call['id']}")
            try:
                args = json.loads(fn["arguments"])
            except ValueError:
                args = fn["arguments"]
            if isinstance(args, dict):
                for key, value in args.items():
                    lines.append(f"  {key} = " + (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)))
            else:
                lines.append(str(args))
        lines.append("")
    return "\n".join(lines)


def export_transcripts(camp):
    """Materialize public messages for people. Workers never open the editable copies."""
    root = camp.dir / "transcripts"
    root.mkdir(exist_ok=True)
    lines = [f"# Research transcripts for {camp.name}", "",
             "Text files show the conversation and tool arguments. JSON preserves the original messages.",
             "Only finished jobs are listed. Failed jobs can contain partial conversations.", "",
             "| Wave | Job | Mode | Status | Parent | Candidate | Transcript |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    count = 0
    for j in camp.jobs():
        if j["status"] == "planned":
            continue
        p = j["plan"]
        jid = p["id"]
        if not re.fullmatch(r"j[0-9]+_[0-9]+", jid):
            raise ValueError(f"Invalid archived job ID {jid!r}")
        links = "Unavailable"
        if j.get("transcript"):
            raw = camp.archive.get_bytes(j["transcript"])
            (root / f"{jid}.json").write_bytes(raw)
            (root / f"{jid}.txt").write_text(transcript_text(json.loads(raw)), encoding="utf-8", newline="\n")
            links = f"[Text]({jid}.txt) · [JSON]({jid}.json)"
            count += 1
        lines.append(f"| {p['wave']} | {jid} | {p.get('role') or p['mode']} | {j['status']} | "
                     f"{p.get('research_parent_id') or '—'} | {j.get('final_candidate_id') or '—'} | {links} |")
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return count


def export_all(root):
    from .campaign import Campaign

    lines = ["# Research transcripts", "", "Each campaign has its own archive. Select a job for text or JSON.", ""]
    total = 0
    for path in sorted(root.glob("*/campaign.json")):
        with Campaign(path.parent.name, root=root) as camp:
            count = export_transcripts(camp)
            lines.append(f"- [{camp.name}]({quote(camp.name)}/transcripts/README.md) · {count} transcripts")
            total += count
    (root / "transcripts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return total
