"""Post-wave evidence for a human reviewer. Review notes never enter agent snapshots."""

import json
from collections import defaultdict
from difflib import unified_diff
from urllib.parse import quote_plus

from .hashing import implementation_hash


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


def _case(camp, job, seen):
    cid = job["final_candidate_id"]
    row = dict(job=job["plan"]["id"], status=job["status"], candidate=cid, attempts=job["candidates"],
               error=job.get("error"))
    if not cid:
        return row
    cand = camp.archive.get_candidate(cid)
    pid = cand["research_parent_id"]
    meta = camp.meta(cid)
    initial = (camp.get_space(meta["space_id"]), meta["register_text"])
    parent = camp.formulation_of(pid) if pid else (None, None)
    prop = cand["proposal"] or {}
    key = implementation_hash(cand)
    exp = camp.archive.get_experiment(job["experiments"].get(cid)) or {}
    row.update(proposal=prop, research_parent=pid, code_base=cand["code_base_id"],
               retrieved_donors=cand["donor_ids"], declared_transfers=prop.get("transfers", []),
               from_parent=_formulation_delta(parent, initial),
               after_results=_formulation_delta(initial, camp.formulation_of(cid)),
               implementation_hash=key, same_source_and_config=list(seen[key]),
               engineering_passed=(exp.get("checks") or {}).get("passed"), profile=exp.get("profile"),
               evaluation_status=exp.get("status"), results=job["summary"], ablation=job["ablation_candidate_id"])
    seen[key].append(cid)
    return row


def review_wave(camp, wave=None):
    """Regenerate evidence, preserving the reviewer's independent assessment."""
    last = int(camp._meta_get("next_wave", "1")) - 1
    wave = last if wave is None else wave
    if not 1 <= wave <= last:
        raise ValueError("select a completed wave")
    out = camp.dir / "reviews" / f"wave-{wave:03d}"
    out.mkdir(parents=True, exist_ok=True)
    seen = defaultdict(list)
    seed = camp.archive.get_candidate(camp.seed_id)
    seen[implementation_hash(seed)].append(camp.seed_id)
    for job in camp.jobs():
        cid = job["final_candidate_id"]
        if job["plan"]["wave"] < wave and cid:
            seen[implementation_hash(camp.archive.get_candidate(cid))].append(cid)
    cases = [_case(camp, job, seen) for job in camp.jobs(wave)]
    (out / "evidence.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    lines = [f"# Wave {wave} review", "",
             "Check the implementation against the parent before reading outcomes. Record judgments in each job's "
             "review file. Search for the mechanism and its aliases, then compare the nearest paper's actual method. "
             "A search with no match leaves historical novelty unresolved.", ""]
    for case in cases:
        jid = case["job"]
        lines += [f"## {jid}", ""]
        if not case["candidate"]:
            lines += ["No implementation to review. See the job error in evidence.json.", ""]
            continue
        prop = case["proposal"]
        query = quote_plus(prop["mechanism"][:180])
        lines += [prop["change"], "", prop["prediction"], "",
                  f"[Search arXiv](https://arxiv.org/search/?query={query}&searchtype=all) · "
                  f"[Review]({jid}.json)", ""]
        for cid in dict.fromkeys([case["candidate"], case["research_parent"], case["ablation"],
                                  *case["retrieved_donors"]]):
            if cid:
                cand = camp.archive.get_candidate(cid)
                for filename in ("model.py", "train_config.json"):
                    if filename in cand["files"]:
                        path = out / f"{cid}.{filename}.txt"
                        path.write_bytes(camp.archive.get_bytes(cand["files"][filename]))
                        lines.append(f"- [{cid} {filename}]({path.name})")
        lines.append("")
        notes = out / f"{jid}.json"
        if not notes.exists():
            fields = dict(candidate=case["candidate"], reviewer=None, excluded_by_parent=None,
                          transformation=None, code_evidence=None, fidelity=None, mechanism_evidence=None,
                          utility=None, present_in_dossier=None, prior_campaign_match=None,
                          search_date=None, searches=[], closest_papers=[], differences=None,
                          historical_novelty="unassessed")
            notes.write_text(json.dumps(fields, indent=2), encoding="utf-8")
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return out
