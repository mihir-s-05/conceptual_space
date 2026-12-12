"""Frozen task definition: corpus splits, tokenizer, context length, batch size.

A task directory contains task.json plus the token files it references. The
task hash covers task.json except its preparation timestamp, including every file hash. Any change
to data, tokenizer, or resource rules produces a different task_hash in records.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from .hashing import canonical_json, sha256_bytes, sha256_file

SPLITS = ("train", "dev", "confirm")


@dataclass(frozen=True)
class Task:
    root: Path
    spec: dict

    @property
    def corpus(self) -> str:
        return self.spec["corpus"]

    @property
    def vocab_size(self) -> int:
        return int(self.spec["vocab_size"])

    @property
    def eot_id(self) -> int:
        return int(self.spec["eot_id"])

    @property
    def context_length(self) -> int:
        return int(self.spec["context_length"])

    @property
    def batch_size(self) -> int:
        return int(self.spec["batch_size"])

    @property
    def task_hash(self) -> str:
        return sha256_bytes(canonical_json({k: v for k, v in self.spec.items() if k != "prepared_at"}))

    def split_path(self, split: str) -> Path:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        return self.root / self.spec["files"][split]["path"]

    def verify(self) -> list:
        """Return a list of files whose contents no longer match task.json."""
        bad = []
        entries = dict(self.spec["files"])
        if "tokenizer" in self.spec:
            entries["tokenizer"] = self.spec["tokenizer"]
        for name, entry in entries.items():
            path = self.root / entry["path"]
            if not path.is_file() or sha256_file(path) != entry["sha256"]:
                bad.append(name)
        return bad


def load_task(task_dir) -> Task:
    root = Path(task_dir)
    spec = json.loads((root / "task.json").read_text(encoding="utf-8"))
    return Task(root=root, spec=spec)


def record_task(settings, task_dir):
    """Persist tasks under the experiment home relative to that home."""
    from .paths import HOME

    task = load_task(Path(task_dir).resolve())
    relative = task.root.is_relative_to(HOME)
    settings.update(task=(task.root.relative_to(HOME) if relative else task.root).as_posix(),
                    task_hash=task.task_hash, task_relative_to_home=relative)


def open_task(settings):
    """Resolve a stored task for execution. Legacy settings lack the content hash."""
    from .paths import HOME

    path = Path(settings["task"])
    task = load_task(HOME / path if settings.get("task_relative_to_home") else path)
    if settings.get("task_hash", task.task_hash) != task.task_hash:
        raise ValueError("task manifest changed since experiment creation")
    settings["task"] = str(task.root)
    return task


def default_task_dir() -> Path:
    """The only prepared task under data/ (raises if there are none or several)."""
    from .paths import DATA_DIR

    tasks = sorted(p.parent for p in DATA_DIR.glob("*/task.json")) if DATA_DIR.exists() else []
    if len(tasks) != 1:
        raise ValueError(f"specify a task directory (found {len(tasks)} under {DATA_DIR})")
    return tasks[0]
