"""Preflight the four resource tasks on trusted, untrained controls. No agent calls or corpus reads."""

import argparse
import json
import math
import tempfile
from pathlib import Path
from textwrap import indent

import torch

from cspace.evaluator.candidate import load_candidate_module
from cspace.evaluator.lint import lint_source
from cspace.evaluator.metrics import ACCOUNTING, count_params, engineering_profile
from cspace.evaluator.resources import STREAMS, decode_profile, resource_report
from cspace.hashing import sha256_bytes
from cspace.paths import SEEDS_DIR

SEED = SEEDS_DIR / "baseline_decoder" / "model.py"
TASKS = {
    "parameters": ("Fit a decoder in a limited parameter store.", "two_cores", 0.50),
    "step_flops": ("Reduce work per training step.", "narrow", 0.70),
    "stream_bytes": ("Limit retained state while continuing one sequence.", "reproject", 0.60),
    "fork_bytes": ("Keep a prefix and four independent continuations live together.", "segments", 0.50),
}

# Assemble a standalone agent-visible seed without the witness implementations.
CHUNK = """
def forward_chunk(self, idx, state):
    old = state or ()
    offset = {offset}
    end = offset + idx.shape[1]
    pos = torch.arange(end, device=idx.device)
    mask = pos[None, :] <= pos[offset:, None]
    x = self.emb(idx)
    new = []
    for i, block in enumerate(self.blocks):
        a = block.attn
        z = block.norm1(x)
        q, k, v = a.qkv(z).view(1, idx.shape[1], 3, a.n_heads, a.head_dim).permute(2, 0, 3, 1, 4)
        q = apply_rope(a.q_norm(q), self.cos[offset:end], self.sin[offset:end])
        k = apply_rope(a.k_norm(k), self.cos[offset:end], self.sin[offset:end])
{update}
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + a.proj(y.transpose(1, 2).reshape_as(x))
        x = x + block.mlp(block.norm2(x))
    return F.linear(self.norm(x), self.emb.weight), tuple(new)
"""

UPDATES = {
    "reference": (
        "old[0][0].size(2) if old else 0",
        """if old:
    k = torch.cat([old[i][0], k], dim=2)
    v = torch.cat([old[i][1], v], dim=2)
new.append((k.clone(), v.clone()))""",
    ),
    "segments": (
        "sum(pair[0].size(2) for pair in old[0]) if old else 0",
        """parts = (old[i] if old else ()) + ((k.clone(), v.clone()),)
new.append(parts)
k = torch.cat([part[0] for part in parts], dim=2)
v = torch.cat([part[1] for part in parts], dim=2)""",
    ),
    "reproject": (
        "old[0].size(1) if old else 0",
        """if old:
    kv = F.linear(old[i], a.qkv.weight[z.size(-1):])
    pk, pv = kv.view(1, offset, 2, a.n_heads, a.head_dim).permute(2, 0, 3, 1, 4)
    pk = apply_rope(a.k_norm(pk), self.cos[:offset], self.sin[:offset])
    k = torch.cat([pk, k], dim=2)
    v = torch.cat([pv, v], dim=2)
new.append(torch.cat([old[i], z], dim=1) if old else z.clone())""",
    ),
}


def source(metric, witness=False):
    """Witnesses are evaluator-only feasibility controls, never included in task prompts."""
    _, control, _ = TASKS[metric]
    code = SEED.read_text(encoding="utf-8")
    if metric in STREAMS:
        offset, update = UPDATES[control if witness else "reference"]
        method = CHUNK.format(offset=offset, update=indent(update, " " * 8))
        code = code.replace("\ndef build_model(", indent(method, " " * 4) + "\n\ndef build_model(")
    elif witness and control == "narrow":
        code = code.replace("CONFIG = dict(d_model=256,", "CONFIG = dict(d_model=192,")
    elif witness and control == "two_cores":
        code = code.replace("    return Decoder(vocab_size, context_length, **CONFIG)", """    m = Decoder(vocab_size, context_length, **CONFIG)
    m.blocks = nn.ModuleList([m.blocks[i % 2] for i in range(len(m.blocks))])
    return m""")
    return code


def preflight(metric, vocab=4096, length=512):
    goal, control, ratio = TASKS[metric]
    results = {}
    for witness in (False, True):
        code = source(metric, witness)
        if lint_source(code):
            raise ValueError("Invalid control source")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.py"
            path.write_text(code, encoding="utf-8")
            torch.manual_seed(0)
            model = load_candidate_module(path).build_model(vocab, length)
        params = count_params(model)
        profile = engineering_profile(model, vocab, length)
        if not witness:
            if metric in STREAMS:
                trace = decode_profile(model, vocab, length, STREAMS[metric])
                value = trace["peak_retained_bytes"]
                extra = {"decode_flops_limit": math.ceil(2 * trace["decode_flops"])}
            else:
                value = params["total"] if metric == "parameters" else profile["step_flops"]
                extra = {}
            target = dict(metric=metric, length=length, vocab_size=vocab, convention=ACCOUNTING, **extra)
            levels = {k: dict(target, limit=math.floor(value * v))
                      for k, v in (("relaxed", 1.10), ("tight", ratio))}
        record = resource_report(levels["tight"], params, profile, model, vocab)
        if record["met"] != witness or (not witness and record["value"] > levels["relaxed"]["limit"]):
            raise ValueError(f"Control failed to bracket the targets for {metric}")
        results[control if witness else "reference"] = dict(
            sha256=sha256_bytes(code.encode()), parameters=params["total"], step_flops=profile["step_flops"],
            value=record["value"], trace=record.get("trace"),
        )
    return dict(goal=goal, levels=levels, controls=results)


def brief(target):
    """Keep the two instructions identical except for the numeric target."""
    metric = target["metric"]
    units = {
        "parameters": "distinct parameter elements, including embeddings",
        "step_flops": "estimated training FLOPs per batch-one step (mean of three synthetic sequences)",
        "stream_bytes": "bytes of retained incremental state for one continuation",
        "fork_bytes": "bytes of retained incremental state for a live prefix and four continuations",
    }
    text = (
        f"{TASKS[metric][0]} Keep the causal next-token interface, vocabulary and context length. "
        f"Aim for the best expected predictive quality within {target['limit']} {units[metric]}. "
        "Report any trade-offs and an isolating comparison. You may check and submit an over-target "
        "design. Record how far it misses. Checks use synthetic inputs and do not measure quality."
    )
    if metric in STREAMS:
        text += (
            "\nImplement forward_chunk(idx, state) returning (logits, new_state) for batch one. "
            "Start with None. Keep all request state in immutable tuples of dense CPU tensors or None. "
            "Each new logit must match your own full forward within absolute and relative tolerance 0.0001. "
            "An unrelated request may intervene. After 384 tokens each continuation adds 1 then 127 tokens. "
            "Count unique backing bytes of all live states after each call. "
            f"Also target at most {target['decode_flops_limit']} estimated forward FLOPs for the trace."
        )
    return text + "\n"


def prepare(directory, tasks):
    """Export separate agent workspaces without witness code, hidden targets or data."""
    directory.mkdir(parents=True, exist_ok=False)
    for metric, task in tasks.items():
        for level, target in task["levels"].items():
            folder = directory / metric / level
            (folder / "bundle").mkdir(parents=True)
            (folder / "task").mkdir()
            spec = dict(corpus="synthetic", files={}, batch_size=1, eot_id=0,
                        vocab_size=target["vocab_size"], context_length=target["length"],
                        engineering_only=True, resource_target=target)
            files = {
                "task/task.json": json.dumps(spec, indent=2) + "\n",
                "bundle/model.py": source(metric),
                "bundle/train_config.json": SEED.with_name("train_config.json").read_text(encoding="utf-8"),
                "brief.txt": brief(target),
            }
            for name, body in files.items():
                (folder / name).write_text(body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prepare", type=Path, help="new directory for separate engineering-only packs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = {"torch": str(torch.__version__), "tasks": {k: preflight(k) for k in TASKS}}
    report = json.dumps(data, indent=2) + "\n"
    if args.prepare:
        prepare(args.prepare, data["tasks"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8", newline="\n")
    else:
        print(report, end="")
