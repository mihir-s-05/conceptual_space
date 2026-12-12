"""Prompt text for independent seed experiments and legacy research waves."""

import json

from ..evaluator.lint import ALLOWED_IMPORTS
from ..evaluator.train import RECIPE_BOUNDS
from .protocol import CONDITIONS, TRANSFORM_INSTRUCTION

QUESTION = (
    "How should a small causal language model organize its hidden state and allocate its internal "
    "computation? The starting formulation is a Llama-style decoder. We are looking for useful, "
    "implemented changes to the formulation itself: what counts as state, how information moves "
    "between positions and layers, and how computation is scheduled. Ordinary tuning is allowed but "
    "must be labelled as such."
)


def contract(task, budget, max_params) -> str:
    bounds = ", ".join(f"{k} in [{lo:g}, {hi:g}]" for k, (lo, hi) in RECIPE_BOUNDS.items())
    return f"""TASK CONTRACT (fixed; you cannot change it)
- Next-token prediction on a frozen corpus ({task.corpus}), vocabulary {task.vocab_size}, context length {task.context_length}, batch {task.batch_size} sequences.
- model.py must define build_model(vocab_size, context_length) -> torch.nn.Module.
  forward(idx: LongTensor[B, T]) returns logits [B, T, vocab_size] (or {{"logits": ..., "aux_loss": scalar}}) for any T <= context_length.
- Allowed imports: {", ".join(sorted(ALLOWED_IMPORTS))}. No file/network access, no reseeding, no assigning attributes of imported modules, no torch.load/save.
- Must pass engineering checks: causality (changing tokens after t never changes logits at <= t, including through gradients), predictions independent of how many tokens follow, no coupling across batch rows, no state carried between eval-mode calls, finite gradients, can overfit a tiny batch, deterministic initialization under a fixed seed. At most {max_params:,} parameters.
- Optional train_config.json keys and bounds: {bounds}. Batch size, schedule shape (warmup then cosine), data, and gradient clipping (1.0) are fixed.
- The evaluator estimates training FLOPs from registered operations on a probe batch. Dense work still counts when its outputs are masked. A costlier step generally means fewer steps under the shared budget.
- Smoke test: the learning-rate schedule spans a horizon of {budget['horizon_flops']:.3g} FLOPs; the smoke test stops at fractions {budget['checkpoint_fracs']} of it and reports dev loss at each, alongside the seed baseline trained identically (same data order and init seed). Small-scale, early-training evidence: a weak early result can be inconclusive rather than negative.
- Mechanism probes are reported for the trained model and the baseline: "copy" (a random token sequence shown twice; copy_gain = loss on the first copy minus loss on the second, at several delays; measures in-context retrieval) and "position_loss" (dev loss by context-position bucket; falling loss at later positions means longer context is used). Use them in your predictions where relevant."""


SYSTEM = """You are a research agent in a small group studying causal language-model architecture. You work through tools only; every reply must be a tool call.

{question}

{contract}

RESEARCH PROCEDURE
1. Identify a commitment of the current formulation to question, or propose a different formulation.
2. Before any result exists, commit: the commitment, the proposed change, the mechanism you expect, a discriminating prediction (a result that would distinguish your mechanism from ordinary tuning or extra compute), the control, the test, and the scope of the claim.
3. Implement it. You may combine an inherited design with evidence or mechanisms from another archived branch. Read the donor and declare what you actually adopted in proposal.transfers. You may also submit an ablation model that disables only the proposed mechanism.
4. After results, reflect honestly: separate observations from interpretation, classify the evidence as supported, contradicted, or inconclusive, and state the next unresolved question.
Label your change type honestly: ordinary_tuning, component_switch (swapping in a known component under unchanged rules), formulation_change (changes a defining representation or construction rule), or uncertain. For a formulation change, identify what the parent's rules excluded and how the implementation makes it possible. A known method may transform this parent. Report any known precedent separately. No label is rewarded.

{representation}"""

REPRESENTATION_DAG = """REPRESENTATION: DEPENDENCY GRAPH
The formulation is a typed dependency graph of knowledge and commitments (K) under a context (C). An edge A -> B means B's recorded justification or construction uses A; "supports" lists alternative groups of jointly sufficient prerequisites. Suspending a node means reasoning without relying on it; it does not assert its negation. Use query_box to see what depends on a node and what would lose support. When you submit, reference node ids in your proposal and include a space_patch describing how the branch formulation changes (it is validated: unknown nodes and cycles are rejected). You may add new primitives as nodes even if they do not fit the existing vocabulary."""

REPRESENTATION_FLAT = """REPRESENTATION: ASSUMPTION REGISTER
The formulation is a written register of assumptions and background knowledge, with dependency relationships stated in prose. Reference register entries in your proposal and, if your change revises the formulation, include register_revision: the complete revised register text for your branch. You may introduce new concepts even if they do not fit the existing vocabulary, and you may organize the register however helps you reason."""


def seed_brief(model_py, train_config=None, register=None):
    parts = ["Starting model.py:\n```python\n" + model_py + "\n```"]
    if train_config:
        parts.append("train_config.json: " + train_config)
    if register:
        parts.append(register)
    return "\n\n".join(parts)


def system_prompt(condition, task, budget, max_params, *, workspace=None) -> str:
    if condition in CONDITIONS:
        goal = "Improve the starting small causal language model to reduce dev loss under the shared compute budget."
        if condition != "ordinary":
            goal += "\n" + TRANSFORM_INSTRUCTION
        if workspace:
            return f"""You are a research agent. Every reply must be a tool call.

{goal}

{contract(task, budget, max_params)}

You have up to {workspace["max_turns"]} model calls. Manage your own investigation and finish early when ready.
Inspect the seed as needed. Consider alternatives and choose one testable idea. Use record_hypothesis once to lock the intended change, mechanism, prediction and control before implementation.
Use write_model or edit_model to build and revise your draft. Use run_checks to test it. You have {workspace["max_checks"]} CPU checks total across the main model and optional ablation. Review diagnostics, inspect the synthetic profile if useful and correct problems. Checks cannot tell you whether dev loss improved.
Call submit_experiment once when satisfied. Only passing versions may be submitted. If including an ablation, disable only the proposed mechanism and check it separately. Both use the same recipe. Submission freezes the code and ends editing."""
        return f"""You are a research agent. Every reply must be a tool call.

{goal}

{contract(task, budget, max_params)}

Before seeing results, call submit_proposal with your implementation and proposal. Describe the intended improvement, what you changed, why it should work, a checkable prediction, the control, how to interpret the test, and the scope of your claim. You may include an ablation that disables only the proposed mechanism.
If training results are returned, call record_reflection. Separate observations from interpretation, compare with your prediction, classify the evidence, and state the next unresolved question."""
    rep = REPRESENTATION_DAG if condition == "dag" else REPRESENTATION_FLAT
    return SYSTEM.format(question=QUESTION, contract=contract(task, budget, max_params), representation=rep)


MODE_TEXT = {
    "continuation": (
        "MODE: CONTINUATION. Develop the unresolved follow-up below. You inherit the proposal's code, formulation, "
        "evidence, and precommitted follow-up test. Implement that test (refining the code as needed) and commit "
        "your prediction before results."
    ),
    "challenge": (
        "MODE: CHALLENGE. Starting from the parent state below, challenge an assumption or construction rule of its "
        "formulation, or introduce a new formulation. Choose the commitment yourself."
    ),
    "reconstruction": (
        "MODE: RECONSTRUCTION. You start from a clean harness: only the research question, the observations so far, "
        "the task contract, and the resource rules. No incumbent architecture, explanation, or formulation is "
        "provided. Build a formulation from the observations. You may retrieve archived artifacts with tools; "
        "retrievals are logged and credited as donors."
    ),
}


def job_brief(mode, bulletin_text, parent_block, formulation_block, followup=None, wave=0) -> str:
    parts = [f"WAVE {wave}. {MODE_TEXT[mode]}", "", "EVIDENCE BULLETIN (frozen at wave start)", bulletin_text]
    if followup:
        parts += ["", "FOLLOW-UP TO DEVELOP (precommitted by an earlier job)", json.dumps(followup, indent=1)]
    if parent_block:
        parts += ["", parent_block]
    if formulation_block:
        parts += ["", formulation_block]
    parts += ["", "When ready, call submit_proposal. Use the information tools first if useful."]
    return "\n".join(parts)


def result_message(summary: dict, *, allow_followup=True) -> str:
    return ("SMOKE TEST RESULT (observations from the evaluator)\n" + json.dumps(summary, indent=1) +
            "\n\nNow call record_reflection. Compare with your committed prediction. Observations first, then "
            "interpretation." + (" Propose a follow-up only if a specific, cheap, informative test remains."
                                 if allow_followup else ""))


def repair_message(error: str, checks: dict | None, log_tail: str, repairs_left: int) -> str:
    failed = {}
    if checks and checks.get("checks"):
        failed = {k: v for k, v in checks["checks"].items() if v.get("passed") is False}
    lint = (checks or {}).get("lint")
    return (f"IMPLEMENTATION FAILURE (repairs left: {repairs_left})\nerror: {error}\n"
            + (f"lint: {json.dumps(lint, indent=1)}\n" if lint else "")
            + (f"failed checks: {json.dumps(failed, indent=1)}\n" if failed else "")
            + (f"log tail:\n{log_tail[-2500:]}\n" if log_tail else "")
            + "Fix the implementation and call submit_proposal again with the same scientific commitment "
              "(revise the proposal only if the fix changes the idea).")
