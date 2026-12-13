"""Post-wave evidence for a human reviewer. Review notes never enter agent snapshots."""

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import unified_diff
from html import escape

from .agents.protocol import CONDITIONS
from .box import load_space
from .hashing import canonical_json, implementation_hash, sha256_bytes
from .paths import BOX_DIR
from .review_literature import assessment_template, literature_leads, synthesize


def _formulation_delta(before, after):
    old, old_text = before
    new, new_text = after
    if old_text or new_text:
        return {"register_diff": list(unified_diff((old_text or "").splitlines(), (new_text or "").splitlines(),
                                                   lineterm=""))}
    a = {n["id"]: n for n in (old or {}).get("nodes", [])}
    b = {n["id"]: n for n in (new or {}).get("nodes", [])}
    return {k: {"before": a.get(k), "after": b.get(k)} for k in sorted(a.keys() | b.keys())
            if a.get(k) != b.get(k)}


def _key(cand):
    if cand and cand.get("files", {}).get("model.py"):
        return implementation_hash(cand)


def _case(camp, job, seen):
    plan = job["plan"]
    attempts = job.get("candidates") or []
    cid = job.get("final_candidate_id") or (attempts[-1] if attempts else None)
    cand = (camp.archive.get_candidate(cid) if cid else None) or {}
    pid = cand.get("research_parent_id", plan.get("research_parent_id"))
    prop = cand.get("proposal") or job.get("proposal") or {}
    key = _key(cand)
    experiments = job.get("experiments") or {}
    exp = (camp.archive.get_experiment(experiments[cid]) or {}) if cid in experiments else {}
    history = []
    for attempt in attempts:
        record = camp.archive.get_candidate(attempt) or {}
        created = record.get("created")
        history.append(dict(candidate=attempt, code_base=record.get("code_base_id"),
                            submitted_at=datetime.fromtimestamp(created, timezone.utc).isoformat() if created else None,
                            proposal=record.get("proposal"), experiment=experiments.get(attempt),
                            smoke_status=(camp.meta(attempt) or {}).get("smoke_status")))
    row = dict(job=plan["id"], status=job.get("status"), candidate=cid, attempts=attempts,
               final_candidate_id=job.get("final_candidate_id"), attempt_history=history,
               workflow=camp.config.get("workflow", "direct"), draft_checks=job.get("draft_checks", []),
               error=job.get("error"), proposal=prop, research_parent=pid, code_base=cand.get("code_base_id"),
               retrieved_donors=cand.get("donor_ids") or [], declared_transfers=prop.get("transfers", []),
               history_access=[r for r in job.get("retrievals", [])
                               if r["tool"] in ("list_history", "read_transcript", "read_candidate")],
               evolution_role=plan.get("role"), sketch=job.get("sketch"), messages=job.get("messages", []),
               discussion_access=[r for r in job.get("retrievals", [])
                                  if r["tool"] in ("list_group_sketches", "finish_round", "read_messages", "read_discussion")],
               implementation_hash=key, same_source_and_config=list(seen[key]) if key else [],
               engineering_passed=(exp.get("checks") or {}).get("passed"), profile=exp.get("profile"),
               evaluation_status=exp.get("status"), results=job.get("summary"),
               ablation=job.get("ablation_candidate_id"), condition=camp.config.get("condition"),
               harness=camp.config.get("harness", "native"), harness_version=camp.config.get("harness_version"),
               trajectory=job.get("trajectory"),
               model_metadata={k: camp.config.get(k) for k in
                               ("model", "model_snapshot", "reasoning_effort", "reasoning_context",
                                "max_output_tokens", "compact_threshold", "knowledge_cutoff",
                                "snapshot_release", "model_source")},
               response_models=job.get("response_models") or [], proposal_at=job.get("proposal_at"),
               started=job.get("started"), finished=job.get("finished"), code_available=False, missing_files=[])
    meta = camp.meta(cid) if cid else None
    if meta and row["condition"] not in CONDITIONS:
        initial = (camp.get_space(meta.get("space_id")), meta.get("register_text"))
        parent = camp.formulation_of(pid) if pid else (None, None)
        row.update(from_parent=_formulation_delta(parent, initial),
                   after_results=_formulation_delta(initial, camp.formulation_of(cid)))
    if key:
        seen[key].append(cid)
    return row


def _export_code(camp, case, out, lines):
    for draft in case["draft_checks"]:
        stem = f"{case['job']}.check-{draft['check']}"
        for name, digest in draft["files"].items():
            if name not in ("model.py", "train_config.json"):
                continue
            path = out / f"{stem}.{name}.txt"
            try:
                data = camp.archive.get_bytes(digest)
            except (FileNotFoundError, RuntimeError):
                case["missing_files"].append(path.name)
                continue
            path.write_bytes(data)
            lines.append(f"- [{draft['target']} draft {draft['check']} {name}]({path.name})")
        path = out / f"{stem}.result.json"
        try:
            data = camp.archive.get_bytes(draft["result"])
        except (FileNotFoundError, RuntimeError):
            case["missing_files"].append(path.name)
        else:
            path.write_bytes(data)
            draft["result_file"] = path.name
    for cid in dict.fromkeys([case["candidate"], *case["attempts"], case["code_base"],
                              case["research_parent"], case["ablation"], *case["retrieved_donors"]]):
        if not cid:
            continue
        files = (camp.archive.get_candidate(cid) or {}).get("files", {})
        for filename in ("model.py", "train_config.json"):
            if filename != "model.py" and not files.get(filename):
                continue
            path = out / f"{cid}.{filename}.txt"
            try:
                data = camp.archive.get_bytes(files[filename]) if files.get(filename) else None
            except (FileNotFoundError, RuntimeError):
                data = None
            if data is None:
                case["missing_files"].append(path.name)
                lines.append(f"- Missing or unreadable {path.name}")
                continue
            path.write_bytes(data)
            if cid == case["candidate"] and filename == "model.py":
                case["code_available"] = True
            lines.append(f"- [{cid} {filename}]({path.name})")


def _assessment(path, candidate):
    if not path.exists():
        with path.open("x", encoding="utf-8") as f:
            json.dump(assessment_template(candidate), f, indent=2)
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")), None
    except ValueError as exc:
        return {}, f"Cannot read {path.name}: {exc}"


def _literal(value):
    # Prevent embedded Markdown links/images in free-form proposal and reviewer text.
    return "<pre>" + escape(str(value)) + "</pre>"


def _report(wave, rows, counts):
    lines = [f"# Wave {wave} synthesis", "",
             "Dates compare the earliest recorded exact equivalent with configured model dates and the "
             "UTC proposal day. They establish neither training exposure nor originality. "
             "Unknown exposure remains open. Controls are independent comparisons.", "",
             f"{len(rows)} jobs. " + ", ".join(f"{k} = {v}" for k, v in counts.items()), ""]
    for row in rows:
        notes = row["assessment"]
        earliest = row["earliest_equivalent"]
        lines += [f"## [{row['job']}]({row['job']}.json) — {row['temporal_class']}", "",
                  _literal(row["mechanism"] or "No mechanism recorded"), "",
                  f"Job {row['status']} · code available {row['code_available']} · "
                  f"engineering passed {row['engineering_passed']} · evaluation {row['evaluation_status']}", ""]
        if earliest:
            lines += ["Earliest documented exact equivalent", "",
                      _literal(f"{earliest['public_date']} {earliest['title']} ({earliest['kind']}) {earliest['url']}"),
                      "", ", ".join(f"{k} {v}" for k, v in row["relations"].items()), ""]
        lines += [f"Exposure {row['exposure']} · dossier {row['present_in_dossier']} · "
                  f"earlier work supplied {row['prior_campaign_exposure']}", "",
                  f"Prior campaign match {row['prior_campaign_match']} · ordinary match {row['ordinary_control_match']} · "
                  f"transform match {row['transform_control_match']}", ""]
        details = {k: notes.get(k) for k in ("reviewer", "search_status", "search_date", "search_notes",
                   "transformation", "excluded_by_parent", "code_evidence", "fidelity",
                   "mechanism_evidence", "prediction_result", "utility", "differences",
                   "dossier_evidence", "prior_campaign_evidence", "ordinary_control_evidence",
                   "transform_control_evidence")}
        details.update(row["model_metadata"], condition=row["condition"], proposal_at=row["proposal_at"],
                       response_models=", ".join(row["response_models"]))
        lines += [_literal("\n".join(f"{k.replace('_', ' ').capitalize()}   {v}"
                                     for k, v in details.items() if v is not None)), ""]
        if row["results"]:
            lines += ["Recorded observations", "", _literal(json.dumps(row["results"], indent=2)), ""]
        if isinstance(notes.get("sources"), list):
            for source in notes["sources"]:
                if isinstance(source, dict):
                    lines += [_literal(f"{source.get('match')} · {source.get('public_date')} · "
                                       f"{source.get('title')} ({source.get('kind')})\n{source.get('url')}\n"
                                       f"Mechanism   {source.get('mechanism')}\n"
                                       f"Differences   {source.get('differences')}"), ""]
        for message in row["errors"] + row["warnings"]:
            lines += [_literal(message), ""]
    return "\n".join(lines)


def review_wave(camp, wave=None):
    """Regenerate evidence and synthesis, preserving the reviewer's assessment."""
    last = int(camp._meta_get("next_wave", "1")) - 1
    wave = last if wave is None else wave
    if not 1 <= wave <= last:
        raise ValueError("select a completed wave")
    out = camp.dir / "reviews" / f"wave-{wave:03d}"
    out.mkdir(parents=True, exist_ok=True)
    seen = defaultdict(list)
    prior = [camp.seed_id] + [j.get("final_candidate_id") for j in camp.jobs() if j["plan"]["wave"] < wave]
    for cid in prior:
        if cid and (key := _key(camp.archive.get_candidate(cid))):
            seen[key].append(cid)
    cases = [_case(camp, job, seen) for job in camp.jobs(wave)]
    dossier = load_space(BOX_DIR / "lm_state_compute_v1.json")
    leads = [f"# Wave {wave} literature leads", "",
             "These are keyword matches against the review dossier. Verify the cited algorithms, "
             "dates and earlier work before entering any equivalence judgment.", ""]
    lines = [f"# Wave {wave} review", "",
             "Review code before opening outcomes in [synthesis](synthesis.md) or evidence.json. "
             "Record judgments in each job file and rerun review. Search links send the displayed query "
             "only when opened. Keep confidential terms offline. No match leaves originality unresolved.", "",
             "After reviewing code, open the [local literature leads](literature.md).", ""]
    if not cases:
        lines.append("No jobs recorded for this completed wave.")
    rows = []
    for case in cases:
        jid = case["job"]
        prop = case["proposal"]
        lines += [f"## {jid}", "", f"[Review]({jid}.json)", "",
                  _literal(prop.get("change") or "No change recorded"), "",
                  _literal(prop.get("mechanism") or "No mechanism recorded"), "",
                  _literal(prop.get("prediction") or "No prediction recorded"), ""]
        _export_code(camp, case, out, lines)
        if not case["code_available"]:
            lines += ["", "No reviewable candidate code. See evidence.json for job details."]
        notes, error = _assessment(out / f"{jid}.json", case["candidate"])
        row = synthesize(case, notes, error)
        row.update(harness=case["harness"], harness_version=case["harness_version"], trajectory=case["trajectory"],
                   workflow=case["workflow"], draft_checks=case["draft_checks"])
        row["literature_leads"] = literature_leads(dossier, row["queries"])
        leads += [f"## [{jid}]({jid}.json)", "", _literal(row["mechanism"] or "No proposal"), ""]
        for hit in row["literature_leads"]:
            leads += [f"**{hit['node']}** matches " + ", ".join(hit["terms"]), "", hit["statement"], ""]
            for source in hit["sources"]:
                arxiv = re.match(r"arXiv:(\d{4}\.\d{4,5}(?:v\d+)?)", source)
                leads.append(f"- [{source}](https://arxiv.org/abs/{arxiv[1]})" if arxiv else f"- {source}")
            leads.append("")
        rows.append(row)
        for query in row["queries"]:
            lines += ["", _literal(query["query"]), "",
                      f"[arXiv]({query['arxiv']}) · [Scholar]({query['scholar']}) · [GitHub]({query['github']})"]
        lines.append("")
    counts = Counter(row["temporal_class"] for row in rows)
    synthesis = dict(wave=wave, jobs=len(rows), temporal_counts=counts, cases=rows,
                     review_dossier_hash=sha256_bytes(canonical_json(dossier)))
    for name, data in (("evidence.json", cases), ("synthesis.json", synthesis)):
        (out / name).write_text(json.dumps(data, indent=2), encoding="utf-8")
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "literature.md").write_text("\n".join(leads), encoding="utf-8")
    (out / "synthesis.md").write_text(_report(wave, rows, counts), encoding="utf-8")
    return out
