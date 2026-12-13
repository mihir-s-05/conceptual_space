"""Offline evidence index for a synchronized set of evolution groups."""

import json
import os
from collections import Counter
from html import escape
from pathlib import Path

from .agents.campaign import Campaign
from .agents.discussion import export_discussion
from .agents.evolution import group_names
from .agents.history import export_transcripts
from .hashing import implementation_hash
from .reporting import CampaignReport, STUDIES_DIR
from .review import review_wave


def _case(camp, job):
    p = job["plan"]
    proposal = job["proposal"] or {}
    cid = job["final_candidate_id"]
    candidate = camp.archive.get_candidate(cid) if cid else None
    access = job["retrievals"]
    reads = [r["target"] for r in access if r["tool"] == "read_candidate"]
    received = sorted({tuple(ref) for r in access for ref in r.get("messages", [])
                       if ref[0] != p["slot"] + 1})
    return dict(group=camp.config["evolution_root"], campaign=camp.name, wave=p["wave"],
                worker=p["slot"] + 1, role=p["role"], job=p["id"], status=job["status"],
                parent=p["research_parent_id"], candidate=cid, ablation=job["ablation_candidate_id"],
                implementation=implementation_hash(candidate) if candidate else None,
                sketch=job["sketch"], proposal=job["proposal"], change_type=job["change_type"],
                sent=job["messages"], delivered_to_worker=received,
                opened_sketches=any(r["tool"] == "list_group_sketches" for r in access),
                candidate_reads=reads, peer_candidate_reads=[ref for ref in reads if "/" in ref],
                transcripts_read=sorted({r["target"] for r in access if r["tool"] == "read_transcript"}),
                transfers=proposal.get("transfers", []), retrievals=access, usage=job["usage"],
                check_statuses=[d["status"] for d in job["draft_checks"]],
                root_action=proposal.get("root_action"), error=job["error"])


def write_study(name, *, root=None, out_root=None):
    groups = group_names(name)
    out = (out_root or STUDIES_DIR) / name
    out.mkdir(exist_ok=True, parents=True)
    rows, settings = [], {}
    lines = [f"# {name} · evolution evidence", "",
             "CPU checks test implementation feasibility. Scores and training outcomes are unavailable. "
             "Worker descriptions of influence and rule changes require independent verification.", ""]
    for key, group in groups.items():
        with Campaign(group, root=root) as camp:
            if camp.config.get("evolution_root") != key:
                raise ValueError(f"Unexpected group {group}")
            settings[key] = dict(root=camp.config["root_rule"], communication=camp.config["communication"],
                                 open_revision=camp.config.get("open_revision", False),
                                 seed=camp.seed_id, model=camp.config["model_snapshot"] or camp.config["model"])
            last = int(camp._meta_get("next_wave")) - 1
            if not last:
                continue
            export_transcripts(camp)
            CampaignReport(camp).write()
            url = Path(os.path.relpath(camp.dir, out)).as_posix()
            lines.extend([f"## {key.capitalize()}", "", settings[key]["root"]["replacement"], "",
                          "Open revision for inherited transformation jobs: "
                          + ("enabled" if settings[key]["open_revision"] else "disabled"), "",
                          f"[Transcripts]({url}/transcripts/README.md) · [CPU report]({url}/report/summary.md)", ""])
            for wave in range(1, last + 1):
                export_discussion(camp, wave)
                review_wave(camp, wave)
                label = f"wave-{wave:03d}"
                lines.extend([f"### Wave {wave}", "",
                              f"[Discussion and individual decisions]({url}/discussions/{label}.md) · "
                              f"[Candidate review]({url}/reviews/{label}/README.md)", ""])
                for job in camp.jobs(wave):
                    row = _case(camp, job)
                    rows.append(row)
                    p = row["proposal"] or {}
                    links = [f"[transcript]({url}/transcripts/{row['job']}.txt)"]
                    for field in ("candidate", "ablation"):
                        if row[field]:
                            links.append(f"[{field}]({url}/reviews/{label}/{row[field]}.model.py.txt)")
                    lines.extend([f"**{row['worker']}. {row['role'].capitalize()}** · {row['status']} · "
                                  + " · ".join(links), "",
                                  "<p>" + escape(p.get("change") or "No committed proposal") + "</p>", ""])
    metrics = dict(jobs=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
                   sketches=sum(bool(r["sketch"]) for r in rows),
                   opened_sketches=sum(r["opened_sketches"] for r in rows),
                   messages=sum(len(r["sent"]) for r in rows),
                   recipients=sum(bool(r["delivered_to_worker"]) for r in rows),
                   peer_candidate_readers=sum(bool(r["peer_candidate_reads"]) for r in rows),
                   transcript_readers=sum(bool(r["transcripts_read"]) for r in rows),
                   declared_transfer_jobs=sum(bool(r["transfers"]) for r in rows),
                   ablations=sum(bool(r["ablation"]) for r in rows),
                   checks=dict(Counter(status for r in rows for status in r["check_statuses"])),
                   usage={k: sum(r["usage"].get(k, 0) for r in rows) for k in
                          ("calls", "prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")})
    (out / "evidence.json").write_text(json.dumps(dict(groups=settings, totals=metrics, jobs=rows),
                                                 indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "index.md").write_text("\n".join(lines), encoding="utf-8")
    return out
