"""Offline interpretation of human mechanism comparisons. Never imported by agents."""

import re
from collections import Counter
from datetime import date, datetime, timezone
from math import log
from urllib.parse import quote_plus, urlsplit


def _words(text):
    return set(re.findall(r"[a-z][a-z0-9]{2,}", text.lower())) - {
        "the", "and", "its", "that", "for", "with", "from", "this", "use", "using", "can", "each",
        "are", "into", "more", "than", "model", "models", "language", "per", "all", "arxiv",
    }


def literature_leads(dossier, queries, limit=3):
    """Rank local entries by shared terms, downweighting common words. No equivalence inference."""
    terms = _words(" ".join(q["query"] for q in queries))
    if not terms:
        return []
    entries = [(node, _words(" ".join([node["statement"], *node["sources"]])))
               for node in dossier["nodes"] if node["sources"]]
    frequency = Counter(w for _, words in entries for w in words)
    hits = []
    for node, words in entries:
        overlap = terms & words
        if not overlap:
            continue
        score = sum(log((1 + len(entries)) / (1 + frequency[w])) for w in sorted(overlap))
        hits.append((score, node["id"], dict(node=node["id"], terms=sorted(overlap),
                                             statement=node["statement"], sources=node["sources"])))
    return [hit for _, _, hit in sorted(hits, reverse=True)[:limit]]


def assessment_template(candidate):
    return dict(candidate=candidate, reviewer=None, excluded_by_parent=None,
                transformation=None, code_evidence=None, fidelity=None, mechanism_evidence=None,
                prediction_result=None, utility=None, mechanism=None, aliases=[],
                present_in_dossier=None, dossier_evidence=None, prior_campaign_match=None,
                prior_campaign_evidence=None, prior_campaign_exposure=None,
                ordinary_control_match=None, ordinary_control_evidence=None,
                transform_control_match=None, transform_control_evidence=None,
                search_status="unassessed", search_date=None, searches=[], search_notes=None, sources=[],
                closest_papers=[], differences=None, historical_novelty="unassessed")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _url(value):
    if not _text(value) or any(c.isspace() for c in value):
        return False
    try:
        url = urlsplit(value)
        return url.scheme in ("http", "https") and bool(url.hostname)
    except ValueError:
        return False


def _day(value, field, errors):
    if value is None:
        return None
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return parsed
    except (ValueError, TypeError):
        pass
    errors.append(f"{field} must be YYYY-MM-DD or null")
    return None


def _proposal_day(value, errors):
    if value is None:
        return None
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo:
            return stamp.astimezone(timezone.utc).date()
    except (ValueError, TypeError, OverflowError):
        pass
    errors.append("proposal_at needs a timestamp with timezone")
    return None


def _terms(notes, key, errors):
    values = notes.get(key, [])
    if not isinstance(values, list) or not all(map(_text, values)):
        errors.append(f"{key} must be a list of nonempty strings")
        return []
    return values


def _queries(terms):
    for term in dict.fromkeys(t.strip() for t in terms if _text(t)):
        q = quote_plus(term)
        yield dict(query=term, arxiv=f"https://arxiv.org/search/?query={q}&searchtype=all",
                   scholar=f"https://scholar.google.com/scholar?q={q}",
                   github=f"https://github.com/search?type=repositories&q={q}")


def _sources(notes, searched, errors):
    sources = notes.get("sources", [])
    if not isinstance(sources, list):
        errors.append("sources must be a list")
        return []
    for i, source in enumerate(sources):
        label = f"sources[{i}]"
        if not isinstance(source, dict):
            errors.append(f"{label} must be an object")
            continue
        for field in ("kind", "title", "mechanism", "differences"):
            if not _text(source.get(field)):
                errors.append(f"{label}.{field} is required")
        if not _url(source.get("url")):
            errors.append(f"{label}.url needs an HTTP(S) source")
        if source.get("match") not in ("exact", "partial", "different"):
            errors.append(f"{label}.match must be exact, partial or different")
        public = _day(source.get("public_date"), f"{label}.public_date", errors)
        if public and searched and public > searched:
            errors.append(f"{label} became public after search_date")
    return sources


def _relation(day, boundary):
    if not day or not boundary:
        return "unknown"
    return "before" if day < boundary else "after" if day > boundary else "same_day"


def _classification(relations):
    proposal = relations["proposal"]
    if proposal == "after":
        return "after_proposal"
    if proposal != "before":
        return "proposal_same_day" if proposal == "same_day" else "proposal_time_unknown"
    if relations["knowledge_cutoff"] in ("before", "same_day"):
        return "by_cutoff"
    if relations["snapshot_release"] == "after":
        return "after_release_before_proposal"
    if relations["knowledge_cutoff"] == "after":
        return "after_cutoff_before_proposal"
    return "before_proposal"


def synthesize(case, notes, read_error=None):
    """Compare public calendar dates. Human claims never set the computed class."""
    errors = [read_error] if read_error else []
    warnings = []
    if not isinstance(notes, dict):
        errors.append("assessment must be a JSON object")
        notes = {}
    if notes.get("candidate") != case["candidate"]:
        errors.append("assessment candidate does not match this job")
        notes = {}
    proposal = case["proposal"] or {}
    mechanism = notes.get("mechanism") or proposal.get("mechanism")
    if notes.get("mechanism") is not None and not _text(notes["mechanism"]):
        errors.append("mechanism must be nonempty text or null")
    aliases = _terms(notes, "aliases", errors)
    searches = _terms(notes, "searches", errors)
    queries = list(_queries([mechanism, *aliases, *searches]))
    status = notes.get("search_status", "unassessed")
    if status not in ("unassessed", "in_progress", "complete"):
        errors.append("invalid search_status")
    searched = _day(notes.get("search_date"), "search_date", errors)
    sources = _sources(notes, searched, errors)
    if status == "complete":
        if not (_text(notes.get("reviewer")) and _text(mechanism) and searched and searches):
            errors.append("complete search requires reviewer, mechanism, search_date and searches")
        if notes.get("closest_papers") and not sources:
            errors.append("compare legacy closest_papers in sources before completing")
    if notes.get("fidelity") not in (None, "full", "partial", "absent", "uncertain", "missing_code"):
        warnings.append("unrecognized fidelity")
    if notes.get("prediction_result") not in (None, "supported", "contradicted", "inconclusive"):
        warnings.append("unrecognized prediction_result")
    if not case["code_available"] and notes.get("fidelity") in ("partial", "full"):
        warnings.append("cannot verify fidelity without archived code")
    exposure = {}
    for field, evidence in (("present_in_dossier", "dossier_evidence"),
                            ("prior_campaign_match", "prior_campaign_evidence"),
                            ("prior_campaign_exposure", "prior_campaign_evidence"),
                            ("ordinary_control_match", "ordinary_control_evidence"),
                            ("transform_control_match", "transform_control_evidence")):
        value = notes.get(field)
        if value is not None and (type(value) is not bool or not _text(notes.get(evidence))):
            warnings.append(f"{field} needs a boolean and {evidence}")
            value = None
        exposure[field] = value
    known = [exposure["present_in_dossier"], exposure["prior_campaign_exposure"]]
    context = "reported" if True in known else "unknown" if None in known else "none_reported"

    model = case["model_metadata"]
    cutoff = _day(model["knowledge_cutoff"], "knowledge_cutoff", errors)
    release = _day(model["snapshot_release"], "snapshot_release", errors)
    proposed = _proposal_day(case["proposal_at"], errors)
    if cutoff and release and cutoff > release:
        errors.append("knowledge_cutoff follows snapshot_release")
    if proposed and any(d and d > proposed for d in (cutoff, release)):
        errors.append("model date follows proposal")
    if proposed and searched and searched < proposed:
        errors.append("search_date precedes proposal")
    snapshot = model["model_snapshot"]
    if not snapshot or not case["response_models"] or not _url(model["model_source"]):
        warnings.append("model provenance incomplete, model comparisons withheld")
        cutoff = release = None
    if snapshot and any(r != snapshot for r in case["response_models"]):
        warnings.append("returned model differs from configured snapshot; model comparisons withheld")
        cutoff = release = None
    if not proposed:
        warnings.append("proposal time unknown; job times are context only")

    exact = [s for s in sources if isinstance(s, dict) and s.get("match") == "exact"]
    earliest = None
    if not proposal:
        label = "no_proposal"
    elif errors:
        label = "invalid"
    elif status != "complete":
        label = status
    elif not exact:
        label = ("partial_only" if any(s["match"] == "partial" for s in sources)
                 else "no_equivalent_found")
    elif any(s.get("public_date") is None for s in exact):
        label = "equivalent_date_unknown"
    else:
        earliest = min(exact, key=lambda s: s["public_date"])
        label = None
    day = date.fromisoformat(earliest["public_date"]) if earliest else None
    relations = {key: _relation(day, boundary) for key, boundary in
                 (("knowledge_cutoff", cutoff), ("snapshot_release", release), ("proposal", proposed))}
    return dict(job=case["job"], candidate=case["candidate"], status=case["status"],
                code_available=case["code_available"], engineering_passed=case["engineering_passed"],
                evaluation_status=case["evaluation_status"], results=case["results"],
                condition=case["condition"], model_metadata=model, response_models=case["response_models"],
                proposal_at=case["proposal_at"], assessment=notes, mechanism=mechanism, queries=queries,
                search_status=status, earliest_equivalent=earliest, relations=relations,
                temporal_class=label or _classification(relations), exposure=context, **exposure,
                errors=errors, warnings=warnings)
