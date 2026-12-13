"""Parallel engineering groups. Only completed waves cross group boundaries."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .protocol import RULES

ROOTS = {
    "depth": ("c.fixed_depth", "Different positions may receive different amounts of computation "
              "depending on the input or intermediate state."),
    "memory": ("c.kv_memory", "Access to earlier information need not preserve separate addressability "
               "of every position's keys and values throughout the prefix."),
    "sharing": ("c.unshared", "Transformations at different depths may reuse the same learned parameters."),
}

ROLES = {
    "development": "Develop a promising realization of the group's changed assumption. Improve it within "
                   "the inherited space without needing another rule change.",
    "transformation": "Realize the group's change and challenge a further defining rule. Explain the "
                      "interaction and why the additional change is useful.",
    "revisitation": "Look through your group's history, including failures and neglected alternatives. "
                    "Reconsider a specific earlier direction using what is now known. The assigned parent "
                    "is a starting implementation. Cite the job you revisit. With no history yet, investigate "
                    "a plausible objection or overlooked interpretation of the group's change.",
    "alternative": "Develop an independent alternative within the group's changed space. Consider a simpler "
                   "realization. After any discussion, use your judgment about gaps, complementary tests or "
                   "a useful cross-group comparison. You can keep your idea. No merger or artificial novelty required.",
}


def configure_evolution(cfg):
    root = cfg.pop("evolution_root")
    communication = cfg.pop("communication")
    open_revision = cfg.pop("open_revision")
    question_index = cfg.pop("question_index")
    if type(question_index) is not bool or (question_index and root is None):
        raise ValueError("question_index requires a boolean setting and an evolution root when enabled")
    if question_index:
        cfg["question_index"] = True
    if type(open_revision) is not bool or (open_revision and root is None):
        raise ValueError("open_revision requires a boolean setting and an evolution root when enabled")
    if root is None:
        if communication:
            raise ValueError("Communication requires an evolution root")
        return
    if (root not in ROOTS or cfg["condition"] != "group" or cfg["independent"]
            or cfg["workflow"] != "autonomous" or cfg["harness"] != "mini"
            or cfg["evaluation_mode"] != "engineering"):
        raise ValueError("Evolution requires a known root and shared mini group in engineering mode")
    if type(communication) is not bool or (communication and cfg["parallel_jobs"] != 4):
        raise ValueError("Use a boolean communication flag and four concurrent jobs for discussion")
    rules = json.loads(RULES.read_text(encoding="utf-8"))
    key, replacement = ROOTS[root]
    original = rules[key]
    rules[key] = replacement
    cfg.update(evolution_root=root, communication=communication, engineering_schedule="evolution",
               history_group_filter="name_or_rule",
               root_rule=dict(key=key, original=original, replacement=replacement, register=rules))
    if open_revision:
        cfg["open_revision"] = True


def open_revision(worker):
    return (worker.cfg.get("open_revision", False) and worker.plan.role == "transformation"
            and worker.plan.research_parent_id != worker.c.seed_id)


def assignment(worker):
    root = worker.cfg["root_rule"]
    role = worker.plan.role
    priority = ROLES[role]
    baseline = worker.plan.research_parent_id == worker.c.seed_id
    if baseline:
        target = "Start from the seed code. Implement a genuine instance of this change. Target space:\n"
        target += "\n".join(f"- {k}: {v}" for k, v in root["register"].items())
    elif open_revision(worker):
        priority = ("Reconsider a defining assumption of the inherited design. You may replace, remove, "
                    "narrow, relax, combine or restore a rule, or challenge another one. Choose the most "
                    "informative change. The number of rules changed carries no reward.")
        target = ("The group origin describes this branch's history. You may depart from it. Explain what "
                  "the parent required and what becomes possible or unnecessary. Distinguish a change in "
                  "the rule from a change in its implementation.")
    else:
        target = ("Develop the inherited branch. Keep its actual revisions in mind. If you further revise or "
                  "deliberately restore the original rule, explain your reason.")
    return (f"Worker {worker.plan.slot + 1} / {role}. {priority}\n"
            f"GROUP ORIGIN {root['key']}\nOriginal: {root['original']}\nReplacement: {root['replacement']}\n"
            f"{target}\nYour target is a design space, not a claim about the parent code. Supply a complete "
            "register_revision describing the actual submitted design, including all retained rules. "
            "Any role can revisit earlier work or consult other groups via list_history. "
            "There is no obligation to borrow. Distinguish peer suggestions from earlier candidate transfers.")


def group_names(name):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name):
        raise ValueError("Use a study name without path separators")
    return {root: f"{name}-{root}" for root in ROOTS}


def initialize(name, *, communication=False, root=None, **settings):
    from .campaign import CAMPAIGNS_DIR, Campaign

    groups = group_names(name)
    for field, value in (("condition", "group"), ("evaluation_mode", "engineering"), ("independent", False)):
        if settings.pop(field, value) != value:
            raise ValueError(f"Evolution requires {field}={value}")
    if settings.keys() & {"evolution_root", "history_peers"}:
        raise ValueError("The evolution study assigns each group's root and history peers")
    if any((Path(root or CAMPAIGNS_DIR) / group).exists() for group in groups.values()):
        raise FileExistsError("Choose a fresh study name or resume with evolve run")
    for key, group in groups.items():
        with Campaign.create(group, root=root, condition="group", evaluation_mode="engineering",
                             evolution_root=key, communication=communication,
                             history_peers=[g for g in groups.values() if g != group], **settings):
            pass
    return groups


def run_through(name, through, llm, *, root=None, log=print):
    """Run to an absolute wave number, including safe catch-up after an interrupted group."""
    from .campaign import Campaign

    if through < 1:
        raise ValueError("through must be positive")
    groups = group_names(name)
    pending = {}
    common = None
    for key, group in groups.items():
        with Campaign(group, root=root) as camp:
            cfg = camp.config
            if (cfg.get("evolution_root") != key
                    or cfg["history_peers"] != sorted(g for g in groups.values() if g != group)):
                raise ValueError(f"Invalid group membership for {group}")
            shared = {k: v for k, v in cfg.items()
                      if k not in ("root_rule", "evolution_root", "history_peers", "created")}
            if common is not None and shared != common:
                raise ValueError("Evolution groups have different campaign settings")
            common = shared
            pending[group] = int(camp._meta_get("next_wave"))

    def run_one(group):
        with Campaign(group, root=root) as camp:
            camp.run(1, llm, lambda msg: log(f"[{group}] {msg}"))

    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        for wave in range(min(pending.values()), through + 1):
            active = [g for g in groups.values() if pending[g] <= wave]
            list(pool.map(run_one, active))
            for group in active:
                with Campaign(group, root=root) as camp:
                    if not any(j["status"] == "completed" for j in camp.jobs(wave)):
                        raise RuntimeError(f"No completed submissions in {group} wave {wave}. Inspect errors.")
            log(f"All groups finished wave {wave}")
