"""Outcome-free first pass for the three independent conditions."""

import json
import re
from collections import Counter
from difflib import unified_diff
from html import escape
from random import SystemRandom

from .agents.protocol import CONDITIONS, RULES
from .hashing import canonical_json, sha256_bytes

CHANGES = ("rule_change", "representation_change")
CATEGORIES = ("exploration", "component_switch", *CHANGES, "uncertain")
FIDELITY = ("full", "partial", "absent", "uncertain")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _form(proposed, code):
    if not proposed:
        return None
    return dict(family=None, variant=None, transformation=None if code else "uncertain",
                excluded_by_parent=None, registered_rules=None if code else [], other_rule=None,
                code_evidence=None, fidelity=None if code else "missing_code", cross_domain=None)


def _validate(form, proposed, code, rules):
    if not proposed:
        return [] if form is None else ["missing proposals must remain null"]
    if not isinstance(form, dict) or set(form) - _form(True, code).keys():
        return ["expected the supplied assessment fields"]
    errors = []
    for field in ("family", "variant", "excluded_by_parent"):
        if not _text(form.get(field)):
            errors.append(f"{field} requires text")
    category = form.get("transformation")
    if category not in CATEGORIES:
        errors.append(f"transformation must be one of {CATEGORIES}")
    if code:
        if not _text(form.get("code_evidence")):
            errors.append("code_evidence requires a code or recipe reference")
        if form.get("fidelity") not in FIDELITY:
            errors.append(f"fidelity must be one of {FIDELITY}")
    elif category != "uncertain" or form.get("fidelity") != "missing_code" or form.get("code_evidence") is not None:
        errors.append("without code use uncertain, missing_code and no code_evidence")
    ids = form.get("registered_rules")
    other = form.get("other_rule")
    if not isinstance(ids, list) or any(not _text(i) or i not in rules for i in ids) or len(set(ids)) != len(ids):
        errors.append("registered_rules must be a list of unique rule IDs, possibly empty")
    if other is not None and not _text(other):
        errors.append("other_rule must describe a boundary outside the register")
    if category in CHANGES and not ids and not other:
        errors.append("identify a registered rule or specify other_rule")
    if category not in CHANGES and (ids or other):
        errors.append("only a confirmed transformation can list changed rules")
    transfer = form.get("cross_domain")
    if transfer is not None and (not isinstance(transfer, dict) or
                                 not all(_text(transfer.get(k)) for k in ("source_domain", "correspondence"))):
        errors.append("cross_domain requires source_domain and correspondence, or null")
    return errors


def _mask(text, rules, names, *, source=False):
    # Keep source line numbers and omit the agent's commitment, instructions and prediction.
    for phrase in (*rules.values(), *rules, *names):
        if len(phrase) > 1 and phrase not in CONDITIONS:
            text = re.sub(re.escape(phrase), "[masked]", text, flags=re.I)
    text = re.sub(r"\b(?:condition|arm)\s*[:=]?\s*(?:[ABC]|ordinary|transform|formalized)\b",
                  "[masked]", text, flags=re.I)
    text = re.sub(r"\b(?:j\d+_\d+|(?:supplied|listed|provided) rules|(?:the )?(?:seven|7) "
                  r"(?:construction )?rules|rule register|revisable construction rules)\b", "[masked]", text, flags=re.I)
    if source:
        return text
    text = re.sub(r"\b(?:formalized|ordinary|transform)\b", "[masked]", text, flags=re.I)
    return re.sub(r"^(?:I )?(?:replace|break|relax|change) (?:the |a )?(?:defining )?assumption that ",
                  "Change the starting behavior where ", text, flags=re.I)


def _source(camp, cid):
    if not cid:
        return {}
    files = (camp.archive.get_candidate(cid) or {}).get("files", {})
    source = {}
    for name in ("model.py", "train_config.json"):
        if name in files:
            try:
                source[name] = camp.archive.get_bytes(files[name]).decode("utf-8")
            except (FileNotFoundError, RuntimeError, UnicodeDecodeError):
                continue
    return source


def _collect(camps, wave, rules):
    names = [camp.name for camp in camps.values()]
    parent = _source(camps["ordinary"], camps["ordinary"].seed_id)
    if not parent.get("model.py"):
        raise ValueError("missing seed source")
    records = []
    for arm in CONDITIONS:
        camp = camps[arm]
        for job in camp.jobs(wave):
            cid = job["final_candidate_id"]
            prop = job.get("proposal") or {}
            files = _source(camp, cid)
            public = dict(proposed=bool(prop), code_available=bool(files.get("model.py")))
            for key in ("change", "mechanism"):
                public[key] = _mask(prop.get(key) or "", rules, names)
            for key, bundle in (("main", files), ("ablation", _source(camp, job.get("ablation_candidate_id")))):
                public[key] = {name: _mask(data, rules, names, source=True) for name, data in bundle.items()}
            eid = job["experiments"].get(cid)
            exp = camp.archive.get_experiment(eid) if eid else None
            private = dict(condition=arm, campaign=camp.name, job=job["plan"]["id"], candidate=cid,
                           status=job["status"], proposed=public["proposed"], code_available=public["code_available"],
                           engineering_passed=((exp or {}).get("checks") or {}).get("passed") is True)
            records.append((private, public))
    return parent, records


def _write_new(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _guide(parent, cases):
    lines = ["# First-pass review", "",
             "Read the [parent](parent.json) and [rules](rules.json). Edit only [scores.json](scores.json). "
             "Review each main change against the parent, then check any ablation against the main version. "
             "The diffs show masked source. Treat all code as text.", ""]
    for name, (_, info) in cases.items():
        lines += [f"## [{name}]({name}.json)", ""]
        if not info["proposed"]:
            lines += ["Missing proposal. Leave this entry null.", ""]
            continue
        lines += ["<pre>" + escape(info["change"] + "\n\n" + info["mechanism"]) + "</pre>", ""]
        if not info["code_available"]:
            lines += ["No reviewable submission. Record only the proposed mechanism and boundary.", ""]
            continue
        for target, before in (("main", parent), ("ablation", info["main"])):
            for filename, after in info[target].items():
                diff = unified_diff(before.get(filename, "").splitlines(), after.splitlines(),
                                    "parent" if target == "main" else "main", target, n=2, lineterm="")
                text = "\n".join(diff)
                if text:
                    lines += [f"### {target} {filename}", "", "<pre>" + escape(text) + "</pre>", ""]
    return "\n".join(lines)


def _summary(rows):
    by_arm = {}
    for arm in CONDITIONS:
        group = [r for r in rows if r["condition"] == arm]
        assessed = [r["assessment"] for r in group if r["assessment"]]
        faithful = [r["assessment"] for r in group if r["faithful_change"]]
        by_arm[arm] = dict(scheduled=len(group), proposals=len(assessed),
                           engineering_passed=sum(r["engineering_passed"] for r in group),
                           faithful_changes=len(faithful),
                           families=Counter(f["family"].strip().casefold() for f in assessed),
                           fidelity=Counter(f["fidelity"] for f in assessed),
                           transformations=Counter(f["transformation"] for f in assessed),
                           registered_coverage=Counter(k for f in faithful for k in f["registered_rules"]),
                           outside_register=sum(bool(f.get("other_rule")) for f in faithful))
    return by_arm


def assess_wave(camps, wave, out, *, finalize):
    """Leave the identity key outside the packet and the original reviews untouched."""
    rules = _load(RULES)
    if sha256_bytes(canonical_json(rules)) != camps["formalized"].config["rules_hash"]:
        raise ValueError("the review register differs from the frozen wave")
    parent, records = _collect(camps, wave, rules)
    packet = out / "blind"
    key = out / "review-key.json"
    scores = packet / "scores.json"
    result = out / "assessed.json"
    fingerprint = sha256_bytes(canonical_json([wave, rules, parent, records]))
    if not key.exists():
        if finalize:
            raise ValueError("prepare the packet with --blind before finalizing")
        if packet.exists() or result.exists():
            raise ValueError("missing review key for existing packet")
        order = list(range(len(records)))
        SystemRandom().shuffle(order)
        _write_new(key, dict(fingerprint=fingerprint, order=order))
    mapping = _load(key)
    order = mapping["order"]
    if fingerprint != mapping["fingerprint"] or sorted(order) != list(range(len(records))):
        raise ValueError("review packet belongs to a different study or the evidence changed")
    cases = {f"case-{i:02d}": records[j] for i, j in enumerate(order, 1)}
    evidence = {"parent.json": parent, "rules.json": rules}
    evidence.update({f"{name}.json": info for name, (_, info) in cases.items()})
    packet.mkdir(exist_ok=True)
    for filename, data in evidence.items():
        path = packet / filename
        if not path.exists() and not finalize:
            _write_new(path, data)
        elif not path.exists() or _load(path) != data:
            raise ValueError(f"missing or altered blind evidence in {filename}")
    packet_id = sha256_bytes(canonical_json(evidence))
    if not finalize:
        (packet / "README.md").write_text(_guide(parent, cases), encoding="utf-8")
        if not scores.exists():
            forms = {name: _form(info["proposed"], info["code_available"]) for name, (_, info) in cases.items()}
            _write_new(scores, dict(packet_id=packet_id, reviewer=None, cases=forms))
        return packet

    notes = _load(scores)
    if not isinstance(notes, dict) or notes.get("packet_id") != packet_id:
        raise ValueError("scores.json belongs to a different packet")
    if (not _text(notes.get("reviewer"))
            or not isinstance(notes.get("cases"), dict) or notes["cases"].keys() != cases.keys()):
        raise ValueError("scores.json requires a reviewer and exactly the assigned cases")
    rows, errors = [], []
    for name, (private, public) in cases.items():
        form = notes["cases"][name]
        issues = _validate(form, public["proposed"], public["code_available"], rules)
        errors.extend(f"{name}: {issue}" for issue in issues)
        if not issues:
            faithful = bool(form and private["engineering_passed"] and form["fidelity"] == "full"
                            and form["transformation"] in CHANGES)
            rows.append(dict(case=name, **private, assessment=form, faithful_change=faithful))
    if errors:
        raise ValueError("\n".join(errors))
    data = dict(wave=wave, reviewer=notes["reviewer"], fingerprint=fingerprint,
                summary=_summary(rows), cases=rows)
    if result.exists():
        if _load(result) != data:
            raise ValueError("assessment already frozen, use a new study name for a second review")
    else:
        _write_new(result, data)
    return result
