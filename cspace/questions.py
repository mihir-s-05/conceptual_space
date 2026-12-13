"""Offline evidence about questions, prior exposure and follow-up across waves."""

import json
import os
from pathlib import Path

from .agents.campaign import Campaign
from .agents.evolution import group_names
from .agents.history import question_card
from .agents.replay import ARMS, folder, verify


def _timing(camp, job):
    """Turn of the accepted sketch and commitment. Ignore malformed and rejected drafts."""
    if not job.get("transcript"):
        return {}
    messages = json.loads(camp.archive.get_bytes(job["transcript"]))
    timing = {}
    turn = 0
    pending = {}
    expected = {"publish_sketch": job.get("sketch"), "record_hypothesis": job.get("proposal")}
    for message in messages:
        if message["role"] == "tool":
            name = pending.pop(message.get("tool_call_id"), None)
            if name and not message["content"].lstrip().startswith("ERROR:"):
                timing.setdefault(name, turn)
        if message["role"] != "assistant":
            continue
        turn += 1
        pending.clear()
        for call in message.get("tool_calls") or []:
            fn = call["function"]
            name = fn["name"]
            if not expected.get(name):
                continue
            try:
                args = json.loads(fn["arguments"])
            except (TypeError, ValueError):
                continue
            if args == expected[name]:
                pending[call["id"]] = name
    return timing


def records(camp, dest, arm=None):
    for job in camp.jobs():
        plan = job["plan"]
        jid = plan["id"]
        parent = plan["research_parent_id"]
        timing = _timing(camp, job)
        reads = []
        for event in job.get("retrievals", []):
            if event["tool"] not in ("read_candidate", "read_transcript", "search_questions", "list_history"):
                continue
            # Tool results cannot have informed another call in the same assistant message.
            reads.append(
                dict(
                    event,
                    before_sketch=(
                        event["turn"] < timing["publish_sketch"] if "publish_sketch" in timing else None
                    ),
                    before_commit=(
                        event["turn"] < timing["record_hypothesis"] if "record_hypothesis" in timing else None
                    ),
                )
            )
        snapshot = camp.get_snapshot(plan["evidence_snapshot_id"])
        transcript = camp.dir / "transcripts" / f"{jid}.txt"
        yield {
            "ref": f"{camp.name}/{jid}",
            "arm": arm,
            "wave": plan["wave"],
            "role": plan.get("role"),
            "parent": parent,
            "candidate": job["final_candidate_id"],
            "status": job["status"],
            "engineering_only": camp.engineering,
            "card": question_card(job),
            "timing": timing,
            "snapshot": plan["evidence_snapshot_id"],
            "history_count": len(snapshot.get("history", {})),
            "reads": reads,
            "transcript_digest": job.get("transcript"),
            "transcript": Path(os.path.relpath(transcript, dest)).as_posix()
            if transcript.is_file()
            else None,
        }


def export(name, kind="campaign", *, root=None, dest=None):
    dest = Path(dest or folder(name))
    group_names(name)
    if kind == "revision":
        groups = group_names(verify(dest))
        targets = [(arm, group, dest / arm) for arm in ARMS for group in groups.values()]
    elif kind == "linked":
        targets = [(None, group, root) for group in group_names(name).values()]
    elif kind == "campaign":
        targets = [(None, name, root)]
    else:
        raise ValueError("Unknown question source")
    rows = []
    for arm, group, base in targets:
        with Campaign(group, root=base) as camp:
            rows.extend(records(camp, dest, arm))
    dest.mkdir(exist_ok=True, parents=True)
    rows.sort(key=lambda r: (r["arm"] or "", r["wave"], r["ref"]))
    lines = [
        "# Research questions and evidence",
        "",
        (
            "These are the workers’ own questions, early concerns and proposed tests. "
            "A retrieval establishes exposure to the returned material only. "
            "A completed engineering job supplies no evidence of a scientific resolution."
        ),
        "",
    ]
    for row in rows:
        card = row["card"] or {}
        label = " / ".join(filter(None, [row["arm"], row["ref"]]))
        link = f"[{label}]({row['transcript']})" if row["transcript"] else label
        lines.extend(
            [
                f"## {link}",
                "",
                (
                    f"Wave {row['wave']} · {row['status']} · "
                    f"Parent `{row['parent'] or 'none'}` · Candidate `{row['candidate'] or 'none'}`"
                ),
                "",
            ]
        )
        for field, title in (
            ("question", "Explicit question"),
            ("revisits", "Cited earlier problem"),
            ("initial_assumption", "Initial assumption"),
            ("uncertainty", "Early concern"),
            ("mechanism", "Proposed mechanism"),
            ("proposed_test", "Proposed test"),
        ):
            if card.get(field):
                lines.extend([f"**{title}**", "", card[field], ""])
        for event in row["reads"]:
            target = event.get("target") or ", ".join(event.get("refs", [])) or "no matches"
            lines.append(f"- Turn {event['turn']} · {event['tool']} · {target}")
        lines.append("")
    (dest / "questions.md").write_text("\n".join(lines), encoding="utf-8")
    (dest / "questions.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest / "questions.md"
