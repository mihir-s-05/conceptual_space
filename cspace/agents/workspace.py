"""Private, job-local drafting tools. Only a frozen submission can expose task results."""

import json
import tempfile
from datetime import UTC, datetime

from ..evaluator.train import resolve_recipe

TARGET = {"type": "string", "enum": ["main", "ablation"], "description": "Defaults to main."}
POSITIVE = {"type": "integer", "minimum": 1}
TEXT = {"type": "string", "minLength": 1}


def _args(required=(), **properties):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


class Workspace:
    def __init__(self, worker):
        self.w = worker
        self.job = worker.job
        self.archive = worker.c.archive
        self.base_name = "seed" if worker.seed_only else "parent"
        parent = worker.plan.research_parent_id
        files = self.archive.get_candidate(parent)["files"] if parent else {}
        # Clean reconstructions have no implicit source or recipe.
        self.base = None
        if "model.py" in files:
            self.base = self.archive.get_bytes(files["model.py"]).decode("utf-8").replace("\r\n", "\n")
            if worker.cfg.get("formalization_arm") or worker.lineage:
                from .formalization import clean_source
                self.base = clean_source(self.base)
        self.base_recipe = (
            json.loads(self.archive.get_bytes(files["train_config.json"])) if "train_config.json" in files else {}
        )
        self.recipe = self.base_recipe
        self.source = {}
        self.versions = []
        self.base_profile = None
        kind = "independent" if worker.cfg.get("independent") else "group"
        self.ablation_notes = f"Ablation control for {kind} job {worker.plan.id}."
        self.handlers = {}

    def tools(self, submit, reflect):
        tools = []

        def expose(name, description, schema, method):
            self.handlers[name] = method
            tools.append(
                {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}
            )

        fields = submit["properties"]
        hypothesis = {k: {**spec, "pattern": r"\S"} if spec["type"] == "string" else spec
                      for k, spec in fields["proposal"]["properties"].items()}
        hypothesis["change"]["description"] = "What you plan to change."
        if self.w.cfg.get("formalization_arm") or self.w.lineage:
            expose("record_analysis", "Freeze the seven initial observations requested in the instructions.",
                   _args(["items"], items={"type": "array", "minItems": 7, "maxItems": 7,
                                           "uniqueItems": True, "items": {**TEXT, "pattern": r"\S", "maxLength": 500}}),
                   self.record_analysis)
        targets = ["main", "ablation"]
        if self.base is not None:
            targets.insert(0, self.base_name)
        expose(
            "inspect_model",
            "Read source and recipe. Optional inclusive line range, numbered from 1. Defaults to main.",
            _args(target={"type": "string", "enum": targets}, start=POSITIVE, end=POSITIVE),
            self.inspect,
        )
        expose(
            "record_hypothesis",
            "Commit one testable proposal before drafting. It cannot be changed.",
            _args(fields["proposal"]["required"], **hypothesis),
            self.commit,
        )
        expose(
            "write_model",
            "Replace model.py. Optional main train_config replaces recipe overrides for both models.",
            _args(["model_py"], target=TARGET, model_py=TEXT, train_config=fields["train_config"]),
            self.write,
        )
        expose(
            "edit_model",
            (f"Replace one unique exact string. First edit starts from the {self.base_name} for main, or main for ablation."
             if self.base is not None else "Replace one unique exact string. Use write_model to create main first."),
            _args(["find", "replace"], target=TARGET, find=TEXT, replace={"type": "string"}),
            self.write,
        )
        expose(
            "run_checks",
            "Run isolated CPU engineering checks on one draft. No task metrics. Returns a check number.",
            _args(target=TARGET),
            self.check,
        )
        expose(
            "profile_model",
            "Inspect a passing draft's synthetic step, parameters and module trace."
            + (f" Use target {self.base_name} for the read-only starting costs before forecasting. "
               "This does not spend a draft check." if self.base is not None else ""),
            _args(target={"type": "string", "enum": targets, "description": "Defaults to main."}),
            self.profile,
        )
        expose(
            "restore_draft",
            "Restore a previous check by number, including its shared training recipe.",
            _args(["check"], check=POSITIVE),
            self.restore,
        )
        metadata = {key: fields[key] for key in ("change_type", "register_revision", "space_patch", "new_formulation")
                    if key in fields}
        required = [key for key in submit["required"] if key in metadata]
        if self.w.plan.mode == "reconstruction":
            required.append("new_formulation" if self.w.cond == "dag" else "register_revision")
        if "register_revision" in metadata:
            metadata["register_revision"] = {**metadata["register_revision"], "pattern": r"\S"}
            reflect["properties"]["register_revision"]["pattern"] = r"\S"
        expose(
            "submit_experiment",
            "Freeze the passing main draft. Set include_ablation=true for a checked matched control.",
            _args(required, include_ablation={"type": "boolean"}, **metadata),
            self.submit,
        )
        if not self.w.c.engineering:
            expose(
                "inspect_results",
                "After submission, inspect training trace, costs, checkpoints and probes for one model.",
                _args(target=TARGET),
                self.results,
            )
            expose(
                "record_reflection",
                "After submission, interpret the evidence and end the job.",
                reflect,
                self.w._reflect,
            )
        return tools

    def budget_message(self):
        left = self.w.cfg["max_turns"] - self.w.turn
        return f"Turns left: {left}. CPU checks left: {self.remaining}. Phase: {self.w.phase}."

    @property
    def remaining(self):
        return self.w.cfg["max_checks"] - len(self.job.draft_checks)

    def inspect(self, args):
        target = args.get("target", "main")
        source = self.base if target == self.base_name else self.source.get(target)
        if source is None:
            if target == "ablation":
                return "ERROR: no ablation yet."
            if self.base is None:
                return "ERROR: no main draft yet. Reconstruction starts empty. Use write_model."
            source = self.base
        lines = source.splitlines()
        start, end = args.get("start", 1), min(args.get("end", len(lines)), len(lines))
        if start > end:
            return f"ERROR: invalid line range for {len(lines)} lines."
        recipe = self.base_recipe if target == self.base_name else self.recipe
        return json.dumps(
            {
                "lines": len(lines),
                "train_config": recipe,
                "start": start,
                "passing": bool(self.checked(target)),
                "source": "\n".join(lines[start - 1 : end]),
            }
        )

    def record_analysis(self, args):
        if self.job.initial_analysis or self.job.proposal:
            return "ERROR: initial analysis already locked."
        self.job.initial_analysis = {"turn": self.w.turn, "items": args["items"]}
        self.w.c.save_job(self.job)
        if self.w.lineage:
            from .lineage import reveal
            return reveal(self.w)
        return "Analysis locked. You can commit your hypothesis on a later turn."

    def commit(self, args):
        if self.w.cfg.get("formalization_arm") and (
                not self.job.initial_analysis or self.job.initial_analysis["turn"] >= self.w.turn):
            return "ERROR: record_analysis must succeed on a previous turn."
        if self.job.proposal:
            return "ERROR: hypothesis already locked."
        if error := self.w._transfer_error(args):
            return error
        self.job.proposal = args
        self.job.proposal_at = datetime.now(UTC).isoformat()
        self.w.c.save_job(self.job)
        return "Hypothesis locked. Build your main draft with write_model or edit_model."

    def write(self, args):
        target = args.get("target", "main")
        if target == "ablation" and "train_config" in args:
            return "ERROR: the ablation shares the main recipe."
        if "model_py" in args:
            source = args["model_py"].replace("\r\n", "\n")
        else:
            base = self.source.get(target, self.base if target == "main" else self.source.get("main"))
            find = args["find"].replace("\r\n", "\n")
            if base is None or base.count(find) != 1:
                return "ERROR: find must occur exactly once. Inspect the source or use write_model."
            source = base.replace(find, args["replace"].replace("\r\n", "\n"), 1)
        if not source.strip():
            return "ERROR: empty source."
        if "train_config" in args:
            self.recipe = resolve_recipe(args["train_config"])
        self.source[target] = source
        return f"Saved {target} ({len(source.splitlines())} lines). Check the current version before submission."

    def restore(self, args):
        if args["check"] > len(self.versions):
            return "ERROR: unknown check number."
        target, source, self.recipe, result = self.versions[args["check"] - 1]
        self.source[target] = source
        return f"Restored {target} and shared recipe. Check status: {result['status']}."

    def checked(self, target):
        for name, source, recipe, result in reversed(self.versions):
            if (
                name == target
                and source == self.source.get(target)
                and recipe == self.recipe
                and result["status"] == "checked"
            ):
                return result
        return None

    def check(self, args):
        target = args.get("target", "main")
        if target not in self.source:
            return f"ERROR: write a {target} draft first."
        if self.checked(target):
            return "Already passed. Use profile_model or submit_experiment."
        if not self.remaining:
            return "ERROR: no checks left. Restore a passing version or submit a checked main alone."
        notes = self.w._notes({"proposal": self.job.proposal}) if target == "main" else self.ablation_notes
        with tempfile.TemporaryDirectory(prefix="cspace_draft_") as tmp:
            bundle = self.w._write_bundle(tmp, self.source[target], self.recipe, notes)
            digest, files = self.archive.put_bundle(bundle)
            try:
                result = self.w.c.check_draft(bundle)
                if result.get("bundle_hash") not in (None, digest):
                    raise ValueError("draft hash mismatch")
                if result["status"] == "checked" and (
                    result.get("checkpoints")
                    or result.get("device") != "cpu"
                    or not (result.get("checks") or {}).get("passed")
                ):
                    raise ValueError("expected CPU engineering checks only")
                result["bundle_hash"] = digest
            except Exception as exc:  # noqa: BLE001 - a failed executor request still consumes a check
                result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        number = len(self.versions) + 1
        self.versions.append((target, self.source[target], self.recipe, result))
        self.job.draft_checks.append(
            {
                "check": number,
                "turn": self.w.turn,
                "target": target,
                "bundle_hash": digest,
                "files": files,
                "status": result["status"],
                "evaluator_version": result.get("evaluator_version"),
                "result": self.archive.put_bytes(json.dumps(result).encode("utf-8")),
            }
        )
        self.w.c.save_job(self.job)
        feedback = {k: result.get(k) for k in ("status", "checks", "error", "params")}
        feedback.update(check=number, target=target, step_flops=(result.get("profile") or {}).get("step_flops"))
        if "resource" in (result.get("profile") or {}):
            feedback["resource"] = result["profile"]["resource"]
        if result.get("log_tail") and result["status"] != "checked":
            feedback["log_tail"] = result["log_tail"][-2000:]
        if not self.remaining and not any(
            t == "main" and r["status"] == "checked" for t, _, _, r in self.versions
        ):
            self.job.status = "implementation_failure"
            self.job.error = "CPU check budget exhausted without a passing main draft"
            self.w.finished = True
        return json.dumps(feedback)

    def _starting_profile(self):
        """Use only matched CPU evidence. Never expose prior experiments, notes or a restorable draft."""
        from ..evaluator.version import check_lock, evaluator_version
        from ..hashing import bundle_hash, bundle_manifest

        check_lock()
        version = evaluator_version()
        pid = self.w.plan.research_parent_id
        candidate = self.archive.get_candidate(pid)

        def matched(result):
            return (result.get("status") == "checked" and result.get("device") == "cpu"
                    and result.get("evaluator_version") == version
                    and result.get("task_hash") == self.w.c.task.task_hash
                    and result.get("seeds") == self.w.cfg["seeds"]
                    and result.get("profile") and result.get("params")
                    and not result.get("checkpoints") and (result.get("checks") or {}).get("passed"))

        result = next((r for r in self.archive.list_experiments(pid)
                       if r.get("bundle_hash") == candidate["bundle_hash"] and matched(r)), None)
        if result is None:
            with tempfile.TemporaryDirectory(prefix="cspace_parent_") as tmp:
                bundle = self.w._write_bundle(tmp, self.base, self.base_recipe, None)
                expected = bundle_hash(bundle_manifest(bundle))
                result = self.w.c.check_draft(bundle)
            if result.get("bundle_hash") != expected or not matched(result):
                return "ERROR: no verified CPU profile available for this starting model."
        profile = result["profile"]
        return json.dumps({"params": result["params"], "profile": {
            k: profile[k] for k in ("batch", "length", "step_flops", "sample_flops", "step_work", "resource")
            if k in profile
        }})

    def profile(self, args):
        target = args.get("target", "main")
        if self.base is not None and target == self.base_name:
            if self.base_profile is None:
                self.base_profile = self._starting_profile()
            return self.base_profile
        result = self.checked(target)
        if not result:
            return "ERROR: run_checks must pass for this version first."
        return json.dumps({k: result.get(k) for k in ("params", "profile", "recipe")})

    def submit(self, args):
        if not self.checked("main"):
            return "ERROR: run_checks must pass on the current main draft."
        submission = {k: v for k, v in args.items() if k != "include_ablation"}
        submission.update(proposal=self.job.proposal, model_py=self.source["main"], train_config=self.recipe)
        if args.get("include_ablation"):
            if not self.checked("ablation"):
                return "ERROR: run_checks must pass on the ablation with the current recipe."
            submission["ablation_model_py"] = self.source["ablation"]
        return self.w._submit(submission)

    def results(self, args):
        cid = self.job.ablation_candidate_id if args.get("target") == "ablation" else self.job.final_candidate_id
        if cid not in self.job.experiments:
            return "ERROR: no such experiment."
        result = self.archive.get_experiment(self.job.experiments[cid])
        return json.dumps(
            {k: result.get(k) for k in ("status", "error", "costs", "loss_trace", "checkpoints", "probes")}
        )

    def run(self, name, args):
        if name == "profile_model" and self.base is not None and args.get("target") == self.base_name:
            if self.w.phase != "propose":
                return "ERROR: experiment frozen."
            return self.profile(args)
        if name in ("record_reflection", "inspect_results"):
            if self.w.phase != "reflect":
                return "ERROR: submit_experiment first."
        elif name not in ("inspect_model", "record_analysis"):
            if self.w.phase != "propose":
                return "ERROR: experiment frozen. Inspect results or record_reflection."
            if name != "record_hypothesis" and not self.job.proposal:
                return "ERROR: record_hypothesis first."
        return self.handlers[name](args)
