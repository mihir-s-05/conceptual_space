"""Campaign state and the fixed scheduler.

Each campaign has its own archive directory (separate archives per condition),
seeded with the starting decoder and a baseline control run at the smoke budget.

Primary conditions run four independent jobs against the same seed. Only the
optional shared scheduler uses the following wave allocation:
  slot 0  continuation of the oldest eligible queued follow-up, else a fallback
          challenge of the development incumbent
  slot 1  challenge from the development incumbent
  slot 2  challenge from the valid archived state expanded least recently (ties by id)
  slot 3  reconstruction from a clean harness
In shared engineering mode, two slots extend recent branches and one rotates
through checked parents without a performance score.
Origins: each challenge/reconstruction dispatch gets a new origin with a fixed
continuation allowance; continuations keep their origin and consume allowance.
"""

import json
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..archive import Archive
from ..hashing import canonical_json, sha256_bytes
from ..paths import ARCHIVE_DIR, BOX_DIR, SEEDS_DIR
from ..results import by_frac, first_line
from ..task import open_task, record_task
from .history import configure_history, export_transcripts, freeze_history
from .evolution import ROLES, configure_evolution
from .protocol import CONDITIONS, DEFAULT_MODEL, GROUP_CONDITIONS, configure_harness, configure_model, configure_register
from .space_ops import render_flat, space_id

CAMPAIGNS_DIR = ARCHIVE_DIR / "campaigns"
DEFAULT_BOX = BOX_DIR / "lm_state_compute_v1.json"

DEFAULT_CONFIG = dict(
    evaluation_mode="smoke",
    independent=False,
    history_peers=None,             # explicitly linked campaigns with the same task and evaluation mode
    evolution_root=None,
    communication=False,
    open_revision=False,
    question_index=False,
    condition="formalized",
    harness=None,
    model=DEFAULT_MODEL,
    model_snapshot=None,             # actual API target if pinned
    knowledge_cutoff=None,
    snapshot_release=None,
    model_source=None,
    reasoning_effort=None,           # e.g. "low" | "medium" | "high" for reasoning models
    box=None,                        # literature-assisted dag/flat only
    task=None,                       # task directory; default: the only one under data/
    horizon_flops=5.5e15,            # schedule horizon (about 20 tokens/param for the 6M baseline)
    smoke_fracs=[0.05, 0.1],         # smoke checkpoints (fractions of the horizon)
    eval_tokens=1 << 19,
    seeds={"init": 0, "data": 0},
    max_turns=50,                    # LLM calls per job
    workflow=None,                   # autonomous for primary and group, legacy dossier defaults in protocol
    max_checks=5,                    # CPU draft runs shared by main and ablation
    max_repairs=2,                   # direct workflow only
    continuation_allowance=2,
    eval_time_limit_s=1800.0,
    max_params=60_000_000,
    device="auto",                   # "auto" | "cuda" | "cpu"
    cuda_graph=True,
    throttle=0.0,                    # fraction of wall-clock the GPU idles between steps (0 = off)
    temp_limit_c=None,               # pause training when the GPU reaches this temperature
    prices=None,                     # optional USD per 1M tokens: {"input", "cached_input", "output"}
    executor={"kind": "local", "slots": 1},  # where evaluations run (cspace.executor); slots = concurrent runs
    parallel_jobs=1,                 # jobs of one wave run concurrently (they share a frozen snapshot)
)

_SQL = """
CREATE TABLE IF NOT EXISTS campaign_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS spaces (id TEXT PRIMARY KEY, json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS candidate_meta (
    candidate_id TEXT PRIMARY KEY, job_id TEXT, creation_wave INTEGER NOT NULL,
    last_expanded_wave INTEGER NOT NULL, origin_id TEXT, change_type TEXT,
    space_id TEXT, register_text TEXT, space_id_post TEXT, register_post TEXT,
    smoke_experiment_id TEXT, smoke_status TEXT, smoke_loss REAL);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, wave INTEGER NOT NULL, slot INTEGER NOT NULL, mode TEXT NOT NULL,
    status TEXT NOT NULL, record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS origins (id TEXT PRIMARY KEY, allowance INTEGER NOT NULL, created_wave INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS followups (
    id INTEGER PRIMARY KEY AUTOINCREMENT, origin_id TEXT NOT NULL, candidate_id TEXT NOT NULL,
    job_id TEXT NOT NULL, created_wave INTEGER NOT NULL, dispatched_wave INTEGER, followup TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS snapshots (id TEXT PRIMARY KEY, wave INTEGER NOT NULL, json TEXT NOT NULL);
"""


@dataclass
class JobPlan:
    id: str
    wave: int
    slot: int
    mode: str                      # continuation | challenge | reconstruction
    origin_id: str
    research_parent_id: str | None
    evidence_snapshot_id: str
    followup_id: int | None = None
    followup: dict | None = None
    note: str = ""
    role: str | None = None


@dataclass
class JobRecord:
    plan: dict
    status: str = "planned"        # planned | completed | implementation_failure | agent_failure
    candidates: list = field(default_factory=list)   # every submitted candidate id, in order
    final_candidate_id: str | None = None
    ablation_candidate_id: str | None = None
    experiments: dict = field(default_factory=dict)  # candidate id -> experiment id
    proposal: dict | None = None
    sketch: dict | None = None
    initial_analysis: dict | None = None
    messages: list = field(default_factory=list)
    proposal_at: str | None = None
    draft_checks: list = field(default_factory=list)
    response_models: list = field(default_factory=list)
    change_type: str | None = None
    summary: dict | None = None    # observations shown to the agent
    reflection: dict | None = None
    retrievals: list = field(default_factory=list)   # [{"turn", "tool", "target"}]
    space_report: dict | None = None
    usage: dict = field(default_factory=dict)
    transcript: str | None = None  # archive object hash of the full message history
    trajectory: str | None = None  # upstream mini-SWE-agent trajectory, when used
    tool_schema: str | None = None  # archive object hash of the accompanying tool definitions
    error: str | None = None
    started: float | None = None
    finished: float | None = None


class Campaign:
    def __init__(self, name: str, root=None):
        self.name = name
        self.dir = Path(root or CAMPAIGNS_DIR) / name
        if not (self.dir / "campaign.json").is_file():
            raise FileNotFoundError(f"campaign {name!r} not found in {self.dir.parent}; run `campaign init` first")
        self.config = json.loads((self.dir / "campaign.json").read_text(encoding="utf-8"))
        config_hash = sha256_bytes(canonical_json(self.config))
        self.task = open_task(self.config)
        self.archive = Archive(self.dir / "archive")
        self.db = self.archive.db
        self.db.executescript(_SQL)
        if self._meta_get("config_hash", config_hash) != config_hash:
            self.close()
            raise ValueError("campaign settings changed after creation. Restore campaign.json or create a new campaign")

    @property
    def engineering(self):
        return self.config.get("evaluation_mode") == "engineering"

    # ---- creation ----------------------------------------------------------
    @classmethod
    def create(cls, name, root=None, **overrides):
        from ..frozen import apply_overrides
        from ..task import default_task_dir

        cfg = apply_overrides(DEFAULT_CONFIG, overrides)
        # Preserve older commands that select a dossier with --box alone.
        if cfg["box"] and not overrides.get("condition"):
            cfg["condition"] = "dag"
        if cfg["condition"] not in (*CONDITIONS, *GROUP_CONDITIONS):
            raise ValueError(f"unknown campaign condition {cfg['condition']!r}")
        if cfg["condition"] in CONDITIONS and overrides.get("independent") is False:
            raise ValueError("the primary conditions are independent. Use condition group for shared research")
        if cfg["condition"] == "group" and overrides.get("parallel_jobs") is None:
            cfg["parallel_jobs"] = 4
        configure_harness(cfg)
        configure_model(cfg)
        if cfg["evaluation_mode"] not in ("smoke", "engineering"):
            raise ValueError("evaluation_mode must be smoke or engineering")
        if cfg["evaluation_mode"] == "engineering":
            cfg["device"] = "cpu"
            if (cfg["condition"] in ("dag", "flat") and cfg["workflow"] == "direct"
                    and overrides.get("independent") is None):
                cfg["independent"] = True  # historical engineering campaigns
        record_task(cfg, cfg["task"] or default_task_dir())
        d = Path(root or CAMPAIGNS_DIR) / name
        if (d / "campaign.json").exists():
            raise FileExistsError(f"campaign {name!r} already exists")
        box = None
        if cfg["condition"] in (*CONDITIONS, "group"):
            register = configure_register(cfg)
        else:
            from ..box import load_space, validate_space

            path = Path(cfg["box"] or DEFAULT_BOX)
            box = load_space(path)
            validate_space(box)
            cfg["box"] = "boxes/" + DEFAULT_BOX.name if path == DEFAULT_BOX else str(path)
            cfg["box_hash"] = sha256_bytes(canonical_json(box))
            register = render_flat(box) if cfg["condition"] == "flat" else None
        if cfg["evaluation_mode"] == "engineering" and not cfg["independent"]:
            cfg["engineering_schedule"] = "lineage"
        configure_history(name, cfg)
        configure_evolution(cfg)
        cfg["created"] = datetime.now(timezone.utc).isoformat()
        d.mkdir(parents=True, exist_ok=True)
        (d / "campaign.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        camp = cls(name, root)
        seed, _ = camp.archive.add_candidate(SEEDS_DIR / "baseline_decoder", action_mode="seed",
                                             notes="Starting formulation: Llama-style decoder.")
        sid = camp.put_space(box) if box is not None else None
        with camp.db:
            camp.db.execute("INSERT OR IGNORE INTO candidate_meta (candidate_id, job_id, creation_wave, "
                            "last_expanded_wave, origin_id, change_type, space_id, register_text) "
                            "VALUES (?, NULL, 0, 0, NULL, 'seed', ?, ?)",
                            (seed["id"], sid if cfg["condition"] == "dag" else None, register))
            camp._meta_set("seed_id", seed["id"])
            if sid:
                camp._meta_set("reference_space_id", sid)
            if not sid or cfg["workflow"] == "autonomous" or "history_peers" in cfg:
                camp._meta_set("config_hash", sha256_bytes(canonical_json(cfg)))
            camp._meta_set("next_wave", "1")
        return camp

    def close(self):
        self.archive.close()

    def primary_request(self):
        """Inspect a primary request without scheduling a job or evaluating the seed."""
        from .worker import Worker

        if self.config["condition"] not in CONDITIONS:
            raise ValueError("only independent primary conditions have a fixed initial request")
        plan = JobPlan("inspection", 1, 0, "challenge", "inspection", self.seed_id, "")
        messages, tools = Worker(self, None, plan).initial_request()
        return {"messages": messages, "tools": tools}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- small helpers -----------------------------------------------------
    def _meta_get(self, key, default=None):
        row = self.db.execute("SELECT value FROM campaign_meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def _meta_set(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO campaign_meta VALUES (?, ?)", (key, str(value)))

    @property
    def seed_id(self):
        return self._meta_get("seed_id")

    @property
    def budget(self):
        return dict(horizon_flops=self.config["horizon_flops"], checkpoint_fracs=list(self.config["smoke_fracs"]),
                    eval_tokens=self.config["eval_tokens"])

    def put_space(self, space) -> str:
        sid = space_id(space)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO spaces VALUES (?, ?)", (sid, json.dumps(space)))
        return sid

    def get_space(self, sid):
        if sid is None:
            return None
        row = self.db.execute("SELECT json FROM spaces WHERE id = ?", (sid,)).fetchone()
        return json.loads(row["json"]) if row else None

    def meta(self, cid):
        row = self.db.execute("SELECT * FROM candidate_meta WHERE candidate_id = ?", (cid,)).fetchone()
        return dict(row) if row else None

    def formulation_of(self, cid):
        """(space or None, register text or None) a child of `cid` inherits (post-reflection if revised)."""
        m = self.meta(cid) or {}
        sid = m.get("space_id_post") or m.get("space_id")
        reg = m.get("register_post") or m.get("register_text")
        return self.get_space(sid), reg

    def log_usage(self, usage: dict, job_id: str):
        prices = self.config.get("prices")
        meta = {"model": usage.get("model"), "reasoning_tokens": usage.get("reasoning_tokens", 0)}
        if usage.get("finish_reason") == "compaction":
            meta["operation"] = "compaction"
        cached = usage.get("cached_tokens", 0)
        self.archive.log_cost("inference", usage["prompt_tokens"] - cached, "input_tokens", job_id, meta)
        self.archive.log_cost("inference", cached, "cached_input_tokens", job_id, meta)
        self.archive.log_cost("inference", usage["completion_tokens"], "output_tokens", job_id, meta)
        if usage.get("seconds"):
            self.archive.log_cost("inference", usage["seconds"], "latency_seconds", job_id, meta)
        if prices:
            usd = ((usage["prompt_tokens"] - cached) * prices["input"] + cached * prices.get("cached_input", prices["input"])
                   + usage["completion_tokens"] * prices["output"]) / 1e6
            self.archive.log_cost("inference", usd, "usd", job_id, meta)

    # ---- evaluation --------------------------------------------------------
    @property
    def executor(self):
        from ..executor import get_executor

        return get_executor(self.config.get("executor"))

    def evaluate(self, candidate_id, purpose, log=print):
        from ..executor import build_request

        cand = self.archive.get_candidate(candidate_id)
        with tempfile.TemporaryDirectory(prefix="cspace_bundle_") as tmp:
            bundle = self.archive.materialize(cand["bundle_hash"], tmp)
            result = self.executor.run(build_request(bundle, self.config["task"], self.config, self.budget,
                                                     self.config["seeds"]))
        record = self.archive.add_experiment(result, candidate_id, purpose=purpose)
        log(f"    {candidate_id}: {record['status']}"
            + (f", dev loss {record['checkpoints'][-1]['dev_loss']:.4f}" if record.get("checkpoints") else "")
            + (f" ({first_line(record.get('error'))})" if record.get("error") else ""))
        return record

    def check_draft(self, bundle):
        """Use the same isolated executor, without creating a candidate or training on the task."""
        from ..executor import build_request

        settings = dict(self.config, device="cpu", evaluation_mode="engineering")
        request = build_request(bundle, settings["task"], settings, self.budget, settings["seeds"])
        return self.executor.run(request)

    def control(self, log=print):
        """Seed baseline at the campaign's smoke budget and seeds (run once, then cached)."""
        from ..evaluator.version import evaluator_version

        eid = self._meta_get("control_experiment_id")
        if eid:
            cached = self.archive.get_experiment(eid)
            expected = "checked" if self.engineering else "ok"
            if (cached.get("evaluator_version") == evaluator_version() and cached.get("status") == expected
                    and cached.get("task_hash") == self.task.task_hash):
                return cached
            log(f"baseline control {eid} was measured by evaluator {cached.get('evaluator_version')}, "
                f"current is {evaluator_version()}; re-running it")
        log("running baseline control ...")
        record = self.evaluate(self.seed_id, "control", log=log)
        if record["status"] != ("checked" if self.engineering else "ok"):
            raise RuntimeError(f"baseline control failed: {record.get('error')}")
        self.record_smoke(self.seed_id, record)
        with self.db:
            self._meta_set("control_experiment_id", record["id"])
        return record

    def summarize(self, record, ablation=None):
        """Observation summary of a smoke experiment relative to the control."""
        # A CPU-only submission has no loss to compare. Summarizing it should
        # not launch an extra full-length check of the seed.
        control = {"checkpoints": []} if self.engineering else self.control()
        base = {f: c["dev_loss"] for f, c in by_frac(control).items()}

        def one(r):
            out = {"candidate_id": r["candidate_id"], "status": r["status"]}
            if r.get("profile"):
                out["synthetic_profile"] = {k: r["profile"][k] for k in ("batch", "length", "step_flops", "step_work", "sample_flops", "resource")
                                            if k in r["profile"]}
            if r.get("error"):
                out["error"] = r["error"].splitlines()[0][:300]
            if r.get("params"):
                out["params_total"], out["params_nonembedding"] = r["params"]["total"], r["params"]["nonembedding"]
            costs = r.get("costs") or {}
            if costs.get("flops_history"):
                out["gflops_per_train_step"] = round(costs["flops_history"][0][1] / 1e9, 2)
                out["fwd_mflops_per_token"] = round(costs["fwd_flops_per_token"] / 1e6, 2)
            out["checkpoints"] = [
                {"frac": c["frac"], "step": c["step"], "tokens": c["tokens"], "dev_loss": round(c["dev_loss"], 4),
                 "baseline_dev_loss": round(base.get(round(c["frac"], 6), float("nan")), 4),
                 "delta_vs_baseline": round(c["dev_loss"] - base.get(round(c["frac"], 6), float("nan")), 4)}
                for c in r.get("checkpoints") or []]
            unused = ((r.get("checks") or {}).get("checks") or {}).get("unused_parameters")
            if unused and unused.get("passed") is False:
                out["warning"] = (f"{unused['value']} tensors had no observed nonzero gradient. "
                                  f"Check conditional paths and stale parameters. {unused.get('detail', '')}")
            return out

        summary = one(record)
        summary["baseline_steps_at_checkpoints"] = [c["step"] for c in control["checkpoints"]]
        if record.get("probes") and "copy" in record["probes"]:
            summary["probes"] = record["probes"]
            summary["baseline_probes"] = control.get("probes")
        if ablation is not None:
            summary["ablation"] = one(ablation)
        return summary

    # ---- snapshot and bulletin ---------------------------------------------
    def jobs(self, wave=None):
        q = "SELECT record FROM jobs" + (" WHERE wave = ?" if wave is not None else "") + " ORDER BY wave, slot"
        rows = self.db.execute(q, (wave,) if wave is not None else ()).fetchall()
        return [json.loads(r["record"]) for r in rows]

    def build_snapshot(self, wave) -> tuple:
        history = None
        cutoff = wave
        if "history_peers" in self.config:
            # Even an inspection of a future wave must exclude unfinished waves.
            cutoff = min(wave, int(self._meta_get("next_wave")))
            history = freeze_history(self, cutoff)
        control = self.control()
        entries = [{"candidate_id": self.seed_id, "wave": 0, "mode": "seed", "parent": None, "status": control["status"],
                    "observations": self.summarize(control), "change_type": "seed",
                    "interpretation": "Starting formulation (baseline control)."}]
        for job in ([] if self.config.get("independent") else self.jobs()):
            if job["status"] == "planned" or job["plan"]["wave"] >= cutoff:
                continue
            entries.append({
                "candidate_id": job["final_candidate_id"], "job_id": job["plan"]["id"], "wave": job["plan"]["wave"],
                "mode": job["plan"]["mode"], "parent": job["plan"]["research_parent_id"], "status": job["status"],
                "observations": job["summary"],
                "change_type": job["change_type"],
                "proposal": job["proposal"],
                "interpretation": (job["reflection"] or {}).get("interpretation"),
                "evidence_class": (job["reflection"] or {}).get("evidence_class"),
                "next_question": (job["reflection"] or {}).get("next_question"),
            })
            if self.config.get("lineage_arm"):
                entries[-1]["research_record"] = job.get("space_report")
        if self.config.get("workflow") == "autonomous" and self.config["condition"] in GROUP_CONDITIONS:
            # Bundles are immutable, but the formulation can be revised in reflection.
            # Freeze the exact revision inherited by both children and donor readers.
            for entry in entries:
                if entry["candidate_id"]:
                    meta = self.meta(entry["candidate_id"])
                    entry["space_id"] = meta["space_id_post"] or meta["space_id"]
                    entry["register"] = meta["register_post"] or meta["register_text"]
        snap = {"wave": wave, "entries": entries}
        if history is not None:
            snap["history"] = history
        sid = "snap_" + sha256_bytes(canonical_json(snap))[:12]
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO snapshots VALUES (?, ?, ?)", (sid, wave, json.dumps(snap)))
        return sid, snap

    def get_snapshot(self, sid):
        row = self.db.execute("SELECT json FROM snapshots WHERE id = ?", (sid,)).fetchone()
        return json.loads(row["json"])

    @staticmethod
    def render_bulletin(snap, observations_only=False) -> str:
        lines = []
        for e in snap["entries"]:
            obs = e.get("observations") or {}
            cks = obs.get("checkpoints") or []
            nums = ", ".join(f"@{c['frac']:g}: {c['dev_loss']:.4f} (delta {c['delta_vs_baseline']:+.4f})" for c in cks)
            head = f"- {e['candidate_id']} [wave {e['wave']}, {e['mode']}, parent {e['parent']}] status {e['status']}"
            if obs.get("params_total"):
                head += f", {obs['params_total'] / 1e6:.2f}M params, {obs.get('gflops_per_train_step', '?')} GFLOP/step"
            lines.append(head + (f"; dev loss {nums}" if nums else ""))
            if obs.get("error"):
                lines.append(f"    error: {obs['error'][:200]}")
            if obs.get("ablation", {}).get("checkpoints"):
                ab = obs["ablation"]["checkpoints"][-1]
                lines.append(f"    ablation {obs['ablation']['candidate_id']}: final {ab['dev_loss']:.4f} "
                             f"(delta {ab['delta_vs_baseline']:+.4f})")
            if not observations_only:
                if e.get("proposal"):
                    lines.append(f"    change ({e.get('change_type')}): {e['proposal'].get('change', '')[:300]}")
                if e.get("interpretation"):
                    lines.append(f"    interpretation [{e.get('evidence_class')}]: {e['interpretation'][:400]}")
                if e.get("next_question"):
                    lines.append(f"    open question: {e['next_question'][:200]}")
        return "\n".join(lines) if lines else "(no results yet)"

    # ---- scheduler ---------------------------------------------------------
    def valid_states(self):
        rows = self.db.execute("SELECT cm.* FROM candidate_meta cm JOIN candidates c ON c.id = cm.candidate_id "
                               "WHERE cm.smoke_status = 'ok' AND c.action_mode != 'control'").fetchall()
        return [dict(r) for r in rows]

    def incumbent(self):
        states = self.valid_states()
        return min(states, key=lambda s: (s["smoke_loss"], s["candidate_id"]))["candidate_id"]

    def _new_origin(self, wave, slot):
        oid = f"o{wave:03d}_{slot}"
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO origins VALUES (?, ?, ?)",
                            (oid, int(self.config["continuation_allowance"]), wave))
        return oid

    def _expand(self, cid, wave):
        with self.db:
            self.db.execute("UPDATE candidate_meta SET last_expanded_wave = ? WHERE candidate_id = ?", (wave, cid))

    def _checked_parents(self, snapshot):
        """Extend two previous-wave branches and reserve one slot for breadth."""
        checked = [e for e in snapshot["entries"]
                   if e["wave"] and e["candidate_id"] and e["status"] == "completed"
                   and (e.get("observations") or {}).get("status") == "checked"]
        # Snapshot order (wave, slot) makes slot 0 the first choice even in parallel.
        rotation = sorted((e["candidate_id"] for e in checked),
                          key=lambda cid: self.meta(cid)["last_expanded_wave"])
        recent = []
        if self.config.get("engineering_schedule") in ("lineage", "evolution"):
            recent = [e["candidate_id"] for e in checked if e["wave"] == snapshot["wave"] - 1][:2]
        # Preserve the old rotation for existing campaigns. Fall back to it if
        # either recent branch failed, reusing a parent only after all are used.
        order = recent + [cid for cid in rotation if cid not in recent]
        return ((order or [self.seed_id]) * 3)[:3]

    def plan_wave(self, wave) -> list:
        existing = self.jobs(wave)
        if existing:
            return [JobPlan(**j["plan"]) for j in existing]
        if self.config.get("replay_wave"):
            raise ValueError("Matched replays only run their frozen plans")
        if "history_peers" in self.config and wave > int(self._meta_get("next_wave")):
            raise ValueError(f"Finish wave {wave - 1} of {self.name} before planning wave {wave}")
        snap_id, snapshot = self.build_snapshot(wave)
        if self.config.get("lineage_arm"):
            from .lineage import plan_generation
            plans = plan_generation(self, wave, snap_id, snapshot)
        elif self.config.get("evolution_root"):
            primary, second, revisit = self._checked_parents(snapshot)
            plans = []
            for slot, (role, parent) in enumerate(zip(ROLES, [primary, second, revisit, primary], strict=True)):
                plans.append(JobPlan(f"j{wave:03d}_{slot}", wave, slot, "challenge", self._new_origin(wave, slot),
                                     parent, snap_id, role=role, note="checked parent, no performance ranking"))
                self._expand(parent, wave)
        elif self.config.get("independent"):
            plans = [JobPlan(f"j{wave:03d}_{slot}", wave, slot, "challenge", self._new_origin(wave, slot),
                             self.seed_id, snap_id, note="independent baseline challenge") for slot in range(4)]
        else:
            if self.engineering:
                parents = self._checked_parents(snapshot)
                plans = []
                for slot, parent in enumerate(parents):
                    plans.append(JobPlan(f"j{wave:03d}_{slot}", wave, slot, "challenge", self._new_origin(wave, slot),
                                         parent, snap_id, note="checked parent, no performance ranking"))
                    self._expand(parent, wave)
            else:
                plans = self._smoke_plans(wave, snap_id)
            plans.append(JobPlan(f"j{wave:03d}_3", wave, 3, "reconstruction", self._new_origin(wave, 3), None,
                                 snap_id, note="clean harness"))

        for plan in plans:
            self.save_job(JobRecord(plan=asdict(plan)))
        return plans

    def _smoke_plans(self, wave, snap_id):
        incumbent = self.incumbent()
        plans = []

        # slot 0: continuation or fallback challenge
        fu = self.db.execute(
            "SELECT f.* FROM followups f JOIN origins o ON o.id = f.origin_id "
            "WHERE f.dispatched_wave IS NULL AND o.allowance > 0 ORDER BY f.id LIMIT 1").fetchone()
        if fu:
            with self.db:
                self.db.execute("UPDATE followups SET dispatched_wave = ? WHERE id = ?", (wave, fu["id"]))
                self.db.execute("UPDATE origins SET allowance = allowance - 1 WHERE id = ?", (fu["origin_id"],))
            plans.append(JobPlan(f"j{wave:03d}_0", wave, 0, "continuation", fu["origin_id"], fu["candidate_id"],
                                 snap_id, fu["id"], json.loads(fu["followup"]), "queued follow-up"))
            self._expand(fu["candidate_id"], wave)
        else:
            plans.append(JobPlan(f"j{wave:03d}_0", wave, 0, "challenge", self._new_origin(wave, 0), incumbent,
                                 snap_id, note="fallback challenge of incumbent"))
            self._expand(incumbent, wave)

        # slot 1: challenge from the incumbent
        plans.append(JobPlan(f"j{wave:03d}_1", wave, 1, "challenge", self._new_origin(wave, 1), incumbent,
                             snap_id, note="incumbent"))
        self._expand(incumbent, wave)

        # slot 2: challenge from the least recently expanded valid state
        states = self.valid_states()
        pick = min(states, key=lambda s: (s["last_expanded_wave"], s["candidate_id"]))["candidate_id"]
        plans.append(JobPlan(f"j{wave:03d}_2", wave, 2, "challenge", self._new_origin(wave, 2), pick,
                             snap_id, note="least-recent expansion"))
        self._expand(pick, wave)

        return plans

    def save_job(self, job: JobRecord):
        p = job.plan
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?, ?)",
                            (p["id"], p["wave"], p["slot"], p["mode"], job.status, json.dumps(asdict(job))))

    def record_candidate(self, cid, job_id, wave, origin_id, change_type, space_sid, register_text):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO candidate_meta (candidate_id, job_id, creation_wave, "
                            "last_expanded_wave, origin_id, change_type, space_id, register_text) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (cid, job_id, wave, wave, origin_id, change_type, space_sid, register_text))

    def record_smoke(self, cid, record):
        loss = record["checkpoints"][-1]["dev_loss"] if record["status"] == "ok" and record["checkpoints"] else None
        with self.db:
            self.db.execute("UPDATE candidate_meta SET smoke_experiment_id = ?, smoke_status = ?, smoke_loss = ? "
                            "WHERE candidate_id = ?", (record["id"], record["status"], loss, cid))

    def record_revision(self, cid, space_sid=None, register_text=None):
        with self.db:
            self.db.execute("UPDATE candidate_meta SET space_id_post = COALESCE(?, space_id_post), "
                            "register_post = COALESCE(?, register_post) WHERE candidate_id = ?",
                            (space_sid, register_text, cid))

    def enqueue_followup(self, origin_id, candidate_id, job_id, wave, followup) -> bool:
        row = self.db.execute("SELECT allowance FROM origins WHERE id = ?", (origin_id,)).fetchone()
        if row is None or row["allowance"] <= 0:
            return False
        with self.db:
            self.db.execute("INSERT INTO followups (origin_id, candidate_id, job_id, created_wave, followup) "
                            "VALUES (?, ?, ?, ?, ?)", (origin_id, candidate_id, job_id, wave, json.dumps(followup)))
        return True

    # ---- driver ------------------------------------------------------------
    @staticmethod
    def _run_job(worker_cls, camp, llm, plan, log, board=None):
        log(f"  job {plan.id} ({plan.role or plan.mode}, parent {plan.research_parent_id}, origin {plan.origin_id})")
        worker = worker_cls(camp, llm, plan, log=log)
        worker.board = board
        job = worker.run()
        camp.save_job(job)
        log(f"  job {plan.id}: {job.status}"
            + (f", candidate {job.final_candidate_id}" if job.final_candidate_id else "")
            + (f", evidence {job.reflection.get('evidence_class')}" if job.reflection else ""))

    def run(self, waves: int, llm, log=print):
        from .worker import Worker

        if self.config.get("harness") == "mini":
            from .mini import check_version
            check_version(self.config)
        self.control(log=log)
        start = int(self._meta_get("next_wave", "1"))
        for wave in range(start, start + waves):
            plans = self.plan_wave(wave)
            log(f"=== wave {wave}: " + ", ".join(f"{p.mode}<-{p.research_parent_id}" for p in plans))
            # An interrupted autonomous job may have spent its checks or already launched
            # training. Preserve its committed hypothesis and never grant a fresh budget.
            existing = self.jobs(wave)
            for job in existing:
                if self.config.get("workflow") == "autonomous" and job["status"] == "planned" and (
                        job["proposal"] or job.get("sketch") or job.get("initial_analysis")
                        or ((self.config.get("evolution_root") or self.config.get("formalization_arm")) and job["started"])):
                    reason = "after hypothesis commitment" if job["proposal"] else "during independent sketch or discussion"
                    job.update(status="agent_failure", error="interrupted " + reason)
                    self.save_job(JobRecord(**job))
            done = {j["plan"]["id"] for j in existing if j["status"] != "planned"}
            todo = [p for p in plans if p.id not in done]
            parallel = max(1, int(self.config.get("parallel_jobs", 1)))
            if parallel == 1:
                for plan in todo:
                    self._run_job(Worker, self, llm, plan, log)
            else:
                # each thread gets its own connection; jobs of a wave read the same frozen snapshot
                from concurrent.futures import ThreadPoolExecutor
                from .discussion import Board

                board = Board(p.slot for p in todo) if self.config.get("communication") else None

                def one(plan):
                    try:
                        with Campaign(self.name, root=self.dir.parent) as camp:
                            self._run_job(Worker, camp, llm, plan, lambda m, j=plan.id: log(f"[{j}] {m.strip()}"), board)
                    finally:
                        if board:
                            board.leave(plan.slot)

                with ThreadPoolExecutor(max_workers=parallel) as pool:
                    for f in [pool.submit(one, p) for p in todo]:
                        f.result()
            with self.db:
                self._meta_set("next_wave", wave + 1)
            export_transcripts(self)
            if self.config.get("evolution_root"):
                from .discussion import export_discussion
                export_discussion(self, wave)
