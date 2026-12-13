"""One matched generation with isolated parent code and four representations."""

import ast
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from ..evaluator.version import evaluator_version
from ..hashing import implementation_hash, sha256_file
from ..paths import ROOT
from . import prompts, replay
from .campaign import Campaign, JobPlan
from .evolution import group_names
from .worker import Worker

ARMS = ("N", "R", "P", "S")
CATALOG = ROOT / "experiments/formalization-parents.json"
PROTOCOL = ROOT / "docs/formalization/protocol.md"


def clean_source(source):
    """Remove comments and docstrings without ever importing the supplied model."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and ast.get_docstring(node, clean=False) is not None
        ):
            node.body = node.body[1:] or [ast.Pass()]
    cleaned = ast.unparse(tree) + "\n"
    if ast.dump(ast.parse(cleaned)) != ast.dump(tree):
        raise ValueError("Code normalization changed the parsed program")
    return cleaned


def validate_job(camp, plan):
    cfg = camp.config
    if (
        cfg["formalization_arm"] not in ARMS
        or cfg["condition"] != "transform"
        or not cfg["independent"]
        or cfg.get("evolution_root")
        or cfg.get("history_peers")
        or cfg.get("communication")
        or cfg.get("question_index")
        or cfg["workflow"] != "autonomous"
        or cfg["harness"] != "mini"
        or not camp.engineering
        or cfg["device"] != "cpu"
        or cfg.get("replay_wave") != 2
        or plan.wave != 2
        or plan.mode != "challenge"
        or plan.role != "transformation"
        or plan.slot not in range(4)
    ):
        raise ValueError("Expected an isolated formalization job")
    snap = camp.get_snapshot(plan.evidence_snapshot_id)
    entry = snap["entries"][plan.slot + 1]
    if (
        snap["wave"] != 2
        or entry["wave"] != 1
        or entry["candidate_id"] != plan.research_parent_id
        or plan.research_parent_id == camp.seed_id
    ):
        raise ValueError("Unexpected formalization parent")


def analysis_instruction(arm):
    common = (
        "Before choosing a modification, use record_analysis exactly once. "
        "Write seven short observations, one per item. Do not propose solutions in this step. "
    )
    task = (
        "Formulate the conceptual space of the starting architecture yourself. "
        "State seven distinct defining assumptions that constrain its possible designs. "
        "Separate revisable architectural rules from task requirements or implementation details."
        if arm == "S"
        else "Assess experimental uncertainties in studying this model. "
        "State seven distinct considerations affecting how confidently you could interpret a result."
    )
    return common + task + " Commit your hypothesis in a later reply."


def parent_brief(worker):
    candidate = worker.c.archive.get_candidate(worker.plan.research_parent_id)
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    item = catalog["parents"][implementation_hash(candidate)]
    if item["parent"] != worker.cfg["source_group"] + str(worker.plan.slot + 1):
        raise ValueError("Catalog does not describe this parent")
    register = None
    if worker.screen in ("R", "P"):
        lines = item["rules"] if worker.screen == "R" else catalog["details"]
        if len(lines) != 7 or len(set(lines)) != 7:
            raise ValueError("Expected seven distinct statements")
        register = "Starting model observations\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(lines, 1))
    return prompts.seed_brief(
        worker.workspace.base, json.dumps(worker.workspace.base_recipe, sort_keys=True), register
    )


def _requests(dest, source):
    rows = []
    for group in group_names(source).values():
        matched = {}
        for arm in ARMS:
            with Campaign(group, root=dest / arm) as camp:
                cfg = dict(camp.config)
                if cfg.pop("formalization_arm") != arm:
                    raise ValueError("Wrong treatment")
                jobs = camp.jobs()
                if len(jobs) != 4:
                    raise ValueError("Unexpected job count")
                for slot, job in enumerate(jobs):
                    plan = JobPlan(**job["plan"])
                    if plan.id != f"j002_{slot}" or slot != plan.slot:
                        raise ValueError("Unexpected scheduler slot")
                    worker = Worker(camp, None, plan)
                    messages, tools = worker.initial_request()
                    parent = camp.archive.get_candidate(plan.research_parent_id)
                    if not parent or not worker.workspace.base:
                        raise ValueError("Missing parent")
                    # Reconstruct an arm-free request and verify every shared input.
                    worker.screen = "N"
                    control, schemas = worker.initial_request()
                    if schemas != tools or (arm != "S" and messages[0] != control[0]):
                        raise ValueError("Different tools or instruction")
                    if arm in ("S", "N") and messages[1] != control[1]:
                        raise ValueError("Unexpected supplied list")
                    if arm in ("R", "P") and not messages[1]["content"].startswith(
                        control[1]["content"] + "\n\nStarting model observations\n"
                    ):
                        raise ValueError("Unexpected parent content")
                    shared = replay.digest([cfg, job["plan"], parent["files"], control, schemas])
                    if matched.setdefault(slot, shared) != shared:
                        raise ValueError("Unequal parent or budget")
                    rows.append(
                        {
                            "arm": arm,
                            "group": group,
                            "job": plan.id,
                            "parent": parent["id"],
                            "implementation": implementation_hash(parent),
                            "common": shared,
                            "messages": replay.digest(messages),
                            "tools": replay.digest(tools),
                        }
                    )
    return rows


def _fingerprints():
    package = ROOT / "cspace"
    files = [*sorted(package.rglob("*.py")), PROTOCOL]
    return {
        **{p.relative_to(ROOT).as_posix(): sha256_file(p) for p in files},
        "experiments/formalization-parents.json": sha256_file(CATALOG),
    }


def prepare(dest, source, *, root=None):
    groups = group_names(source)
    dest.mkdir(parents=True, exist_ok=False)
    created = datetime.now(UTC).isoformat()
    for group in groups.values():
        with Campaign(group, root=root) as src:
            if (
                src.config.get("communication")
                or src.config.get("question_index")
                or not src.engineering
                or src.config.get("open_revision")
                or src.config.get("formalization_arm")
            ):
                raise ValueError("Unexpected source study")
            ids = {j["plan"]["evidence_snapshot_id"] for j in src.jobs(2)}
            if len(ids) != 1:
                raise ValueError("Expected a single archived second-wave snapshot")
            for arm in ARMS:
                replay._copy(src, dest, next(iter(ids)), arm, created, formalization=True)
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    manifest = {
        "source": source,
        "created": created,
        "commit": rev.stdout.strip() or None,
        "files": _fingerprints(),
        "evaluator": evaluator_version(),
        "jobs": _requests(dest, source),
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify(dest, *, before_run=False):
    data = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    if (
        data["evaluator"] != evaluator_version()
        or data["jobs"] != _requests(dest, data["source"])
        or (before_run and data["files"] != _fingerprints())
    ):
        raise ValueError("Changed pilot inputs or generation code")
    return data


def run(dest, factory, log=print):
    study = verify(dest, before_run=True)

    def run_group(group, arm):
        with Campaign(group, root=dest / arm) as camp:
            if int(camp._meta_get("next_wave")) != 2:
                return
            cfg = camp.config
            model = factory(cfg.get("model_snapshot") or cfg["model"], cfg["reasoning_effort"], config=cfg)
            camp.run(1, model, log=lambda msg: log(f"[{arm}/{group}] {msg}"))

    # Keep all four conditions for a group in the same launch batch.
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(run_group, group, arm)
            for group in group_names(study["source"]).values()
            for arm in ARMS
        ]
        for future in futures:
            future.result()
