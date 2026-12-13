"""Persistent research archive.

objects/      content-addressed blobs (sha256), immutable
archive.sqlite  index of bundles, candidates, experiments, and cost ledgers

The candidate bundle hash includes notes and provenance. Calibration separately
deduplicates exact source and recipe matches. Failed and incomplete experiments
are stored like successful ones.
"""

import json
import os
import sqlite3
import time
import uuid
from functools import lru_cache
from pathlib import Path
from threading import Lock

import jsonschema

from ..hashing import bundle_hash, bundle_manifest, canonical_json, sha256_bytes
from ..paths import ARCHIVE_DIR, SCHEMA_DIR

LEDGERS = ("inference", "train_compute", "eval_compute", "review")
_publish_lock = Lock()

_SQL = """
CREATE TABLE IF NOT EXISTS bundles (hash TEXT PRIMARY KEY, manifest TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS candidates (
    id TEXT PRIMARY KEY, bundle_hash TEXT NOT NULL REFERENCES bundles(hash),
    action_mode TEXT NOT NULL, created REAL NOT NULL, record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(id),
    split TEXT NOT NULL, status TEXT NOT NULL, evaluator_version TEXT,
    created REAL NOT NULL, record TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS experiments_by_candidate ON experiments(candidate_id);
CREATE TABLE IF NOT EXISTS ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, ledger TEXT NOT NULL,
    amount REAL NOT NULL, unit TEXT NOT NULL, ref TEXT, meta TEXT);
"""


class RecordInvalid(ValueError):
    pass


@lru_cache(maxsize=None)
def _validator(name):
    schema = json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


def validate(name: str, record: dict):
    errors = sorted(_validator(name).iter_errors(record), key=lambda e: list(e.path))
    if errors:
        msgs = [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors[:5]]
        raise RecordInvalid(f"invalid {name} record: " + "; ".join(msgs))


class Archive:
    def __init__(self, root=None):
        self.root = Path(root or ARCHIVE_DIR)
        self.objects = self.root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        # timeout + WAL: parallel jobs open their own connections to the same archive
        self.db = sqlite3.connect(self.root / "archive.sqlite", timeout=120)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(_SQL)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- blobs -------------------------------------------------------------
    def _obj_path(self, h: str) -> Path:
        return self.objects / h[:2] / h

    def put_bytes(self, data: bytes) -> str:
        h = sha256_bytes(data)
        path = self._obj_path(h)
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            tmp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
            try:
                tmp.write_bytes(data)
                # Each worker has its own Archive. Only one thread should publish
                # the shared schema, even if all workers staged it concurrently.
                with _publish_lock:
                    if path.is_file():
                        self.get_bytes(h)  # verifies the winning content hash
                        return h
                    try:
                        os.replace(tmp, path)
                    except PermissionError:
                        # A separate process may have published and opened it on Windows.
                        if not path.is_file() or self.get_bytes(h) != data:
                            raise
            finally:
                tmp.unlink(missing_ok=True)
        return h

    def get_bytes(self, h: str) -> bytes:
        data = self._obj_path(h).read_bytes()
        if sha256_bytes(data) != h:
            raise RuntimeError(f"object {h} is corrupted")
        return data

    # ---- bundles -----------------------------------------------------------
    def put_bundle(self, bundle_dir):
        bundle_dir = Path(bundle_dir)
        manifest = bundle_manifest(bundle_dir)
        for name, h in manifest.items():
            if self.put_bytes((bundle_dir / name).read_bytes()) != h:
                raise RuntimeError(f"{name} changed while archiving")
        bh = bundle_hash(manifest)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO bundles VALUES (?, ?, ?)",
                            (bh, canonical_json(manifest).decode(), time.time()))
        return bh, manifest

    def materialize(self, bundle_hash_: str, dest) -> Path:
        row = self.db.execute("SELECT manifest FROM bundles WHERE hash = ?", (bundle_hash_,)).fetchone()
        if row is None:
            raise KeyError(f"unknown bundle {bundle_hash_}")
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for name, h in json.loads(row["manifest"]).items():
            (dest / name).write_bytes(self.get_bytes(h))
        return dest

    # ---- candidates --------------------------------------------------------
    def add_candidate(self, bundle_dir, action_mode, research_parent_id=None, code_base_id=None,
                      donor_ids=(), origin_id=None, evidence_snapshot_id=None, proposal=None, notes=""):
        """Archive a bundle as a candidate. Returns (record, created)."""
        bh, manifest = self.put_bundle(bundle_dir)
        cid = "c_" + bh[:16]
        existing = self.get_candidate(cid)
        if existing is not None:
            return existing, False
        record = dict(id=cid, bundle_hash=bh, files=manifest, created=time.time(), action_mode=action_mode,
                      research_parent_id=research_parent_id, code_base_id=code_base_id,
                      donor_ids=list(donor_ids), origin_id=origin_id,
                      evidence_snapshot_id=evidence_snapshot_id, proposal=proposal, notes=notes)
        validate("candidate", record)
        for ref in [research_parent_id, code_base_id, *donor_ids]:
            if ref is not None and self.get_candidate(ref) is None:
                raise RecordInvalid(f"referenced candidate {ref} does not exist")
        with self.db:
            self.db.execute("INSERT INTO candidates VALUES (?, ?, ?, ?, ?)",
                            (cid, bh, action_mode, record["created"], json.dumps(record)))
        return record, True

    def get_candidate(self, cid):
        row = self.db.execute("SELECT record FROM candidates WHERE id = ?", (cid,)).fetchone()
        return json.loads(row["record"]) if row else None

    def list_candidates(self):
        rows = self.db.execute("SELECT record FROM candidates ORDER BY created").fetchall()
        return [json.loads(r["record"]) for r in rows]

    # ---- experiments -------------------------------------------------------
    def add_experiment(self, result: dict, candidate_id: str, replay_of=None, purpose="") -> dict:
        candidate = self.get_candidate(candidate_id)
        if candidate is None:
            raise RecordInvalid(f"unknown candidate {candidate_id}")
        if result.get("bundle_hash") not in (None, candidate["bundle_hash"]):
            raise RecordInvalid("experiment bundle hash does not match the candidate")
        record = {**result, "id": "e_" + uuid.uuid4().hex[:12], "candidate_id": candidate_id,
                  "replay_of": replay_of, "purpose": purpose}
        record.setdefault("bundle_hash", candidate["bundle_hash"])
        for key, default in (("checkpoints", []), ("costs", {}), ("budget", None), ("seeds", {"init": 0, "data": 0}),
                             ("evaluator_version", None), ("task_hash", None), ("split", "dev")):
            record.setdefault(key, default)
        validate("experiment", record)
        with self.db:
            self.db.execute("INSERT INTO experiments VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (record["id"], candidate_id, record["split"], record["status"],
                             record["evaluator_version"], time.time(), json.dumps(record)))
        costs = record.get("costs") or {}
        if costs.get("train_flops"):
            self.log_cost("train_compute", costs["train_flops"], "flops", record["id"])
        if costs.get("train_seconds"):
            self.log_cost("train_compute", costs["train_seconds"], "device_seconds", record["id"],
                          {"device": record.get("device")})
        if costs.get("eval_seconds"):
            self.log_cost("eval_compute", costs["eval_seconds"], "device_seconds", record["id"])
        return record

    def get_experiment(self, eid):
        row = self.db.execute("SELECT record FROM experiments WHERE id = ?", (eid,)).fetchone()
        return json.loads(row["record"]) if row else None

    def list_experiments(self, candidate_id=None):
        if candidate_id:
            rows = self.db.execute("SELECT record FROM experiments WHERE candidate_id = ? ORDER BY created",
                                   (candidate_id,)).fetchall()
        else:
            rows = self.db.execute("SELECT record FROM experiments ORDER BY created").fetchall()
        return [json.loads(r["record"]) for r in rows]

    # ---- ledgers -----------------------------------------------------------
    def log_cost(self, ledger: str, amount: float, unit: str, ref=None, meta=None):
        if ledger not in LEDGERS:
            raise ValueError(f"unknown ledger {ledger!r}; expected one of {LEDGERS}")
        with self.db:
            self.db.execute("INSERT INTO ledger (ts, ledger, amount, unit, ref, meta) VALUES (?, ?, ?, ?, ?, ?)",
                            (time.time(), ledger, float(amount), unit, ref, json.dumps(meta) if meta else None))

    def ledger_summary(self):
        rows = self.db.execute("SELECT ledger, unit, SUM(amount) AS total, COUNT(*) AS n FROM ledger "
                               "GROUP BY ledger, unit ORDER BY ledger, unit").fetchall()
        return [dict(r) for r in rows]
