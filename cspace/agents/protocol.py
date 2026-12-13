"""The primary experiment uses a small register separate from the research dossier."""

import json
from datetime import date

from ..hashing import canonical_json, sha256_bytes
from ..paths import BOX_DIR

CONDITIONS = ("ordinary", "transform", "formalized")
GROUP_CONDITIONS = ("group", "dag", "flat")
HARNESSES = ("mini", "native")
MINI_VERSION = "2.4.6"
TRANSFORM_INSTRUCTION = (
    "Identify a defining assumption of the starting model and replace it in your implementation."
)
RULES = BOX_DIR / "decoder_rules_v1.json"
TERRA = "gpt-6.1-terra"
DEFAULT_MODEL = TERRA
DEFAULT_SNAPSHOT = TERRA  # The only published snapshot ID has no date suffix.
TERRA_EFFORT = "high"
TERRA_MAX_OUTPUT = 128_000
TERRA_STANDARD_INPUT = 272_000
TERRA_COMPACT_AT = 256_000
TERRA_CONTEXT = "all_turns"
_MODELS = {
    TERRA: (DEFAULT_SNAPSHOT, "2026-06-01", "2026-10-26"),
    "gpt-5.4-mini": ("gpt-5.4-mini-2026-03-17", "2025-08-31", "2026-03-17"),
}


def model_effort(model, effort):
    if model == TERRA and effort is None:
        return TERRA_EFFORT
    return effort


def configure_harness(cfg):
    # Keep the original dossier commands reproducible. Requesting mini or
    # autonomous drafting opts those campaigns into the new pair of defaults.
    modern = cfg["condition"] in (*CONDITIONS, "group")
    if cfg["harness"] is None:
        cfg["harness"] = "mini" if modern or cfg["workflow"] == "autonomous" else "native"
    if cfg["harness"] not in HARNESSES:
        raise ValueError(f"unknown harness {cfg['harness']!r}")
    if cfg["harness"] == "mini":
        cfg["harness_version"] = MINI_VERSION
    if cfg["workflow"] is None:
        cfg["workflow"] = "autonomous" if modern or cfg["harness"] == "mini" else "direct"
    if cfg["workflow"] not in ("direct", "autonomous"):
        raise ValueError("workflow must be direct or autonomous")
    for field in ("max_turns", "max_checks"):
        if type(cfg[field]) is not int or cfg[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")


def configure_model(cfg):
    """Resolve the request once. Never apply one model's dates to an unknown model."""
    for alias, (snapshot, cutoff, release) in _MODELS.items():
        if cfg["model"] not in (alias, snapshot):
            continue
        known = {
            "model_snapshot": snapshot,
            "knowledge_cutoff": cutoff,
            "snapshot_release": release,
            "model_source": f"https://developers.openai.com/api/docs/models/{alias}",
        }
        for key, value in known.items():
            if cfg[key] is not None and cfg[key] != value:
                raise ValueError(f"{key} conflicts with the documented {snapshot} settings")
            cfg[key] = value
        break
    target = cfg["model_snapshot"] or cfg["model"]
    cfg["reasoning_effort"] = model_effort(target, cfg["reasoning_effort"])
    if target == TERRA:
        cfg.update(
            max_output_tokens=TERRA_MAX_OUTPUT, reasoning_context=TERRA_CONTEXT, compact_threshold=TERRA_COMPACT_AT
        )
    for key in ("model", "model_snapshot", "model_source"):
        value = cfg[key]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"expected a nonempty string for {key}")
    for key in ("knowledge_cutoff", "snapshot_release"):
        value = cfg[key]
        if value is not None:
            try:
                if date.fromisoformat(value).isoformat() != value:
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a valid YYYY-MM-DD date") from None
    if cfg["snapshot_release"] and not cfg["model_snapshot"]:
        raise ValueError("snapshot_release requires a model_snapshot")
    if cfg["knowledge_cutoff"] and cfg["snapshot_release"] and cfg["knowledge_cutoff"] > cfg["snapshot_release"]:
        raise ValueError("knowledge_cutoff cannot follow snapshot_release")


def configure_register(cfg):
    """The group and independent C start with the same small decoder register."""
    if cfg["box"] is not None:
        raise ValueError("a literature box can only be supplied to dag or flat campaigns")
    if cfg["condition"] in CONDITIONS:
        cfg["independent"] = True
    cfg["box_hash"] = None
    if cfg["condition"] in ("transform", "formalized"):
        cfg["transform_instruction"] = TRANSFORM_INSTRUCTION
    if cfg["condition"] not in ("formalized", "group"):
        return None
    rules = json.loads(RULES.read_text(encoding="utf-8"))
    cfg["rules_hash"] = sha256_bytes(canonical_json(rules))
    cfg["rules_file"] = RULES.name
    return "Revisable construction rules of the starting decoder\n" + "\n".join(
        f"- {statement}" for statement in rules.values()
    )
