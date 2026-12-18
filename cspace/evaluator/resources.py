"""Opt-in CPU measurements for paired resource targets. A miss is an observation."""

import math

import torch

from .candidate import CandidateError, split_output
from .metrics import ACCOUNTING, _counting_kernel, count_work

STREAMS = {"stream_bytes": 1, "fork_bytes": 4}


def _tensors(state):
    if isinstance(state, torch.Tensor):
        if state.layout != torch.strided or state.device.type != "cpu":
            raise CandidateError("Use dense CPU tensors for incremental state")
        yield state
    elif isinstance(state, tuple):
        for item in state:
            yield from _tensors(item)
    elif state is not None:
        raise CandidateError("State must consist of tensors, tuples and None")


def retained_bytes(states):
    """Charge backing storage once across live branches, including unused tails of views."""
    storage = {}
    for state in states:
        for t in _tensors(state):
            s = t.untyped_storage()
            storage[s.data_ptr()] = s.nbytes()
    return sum(storage.values())


@torch.no_grad()
def decode_profile(model, vocab_size, length, branches, *, prefix_chunks=None, suffix_chunks=None,
                   input_seed=2000003):
    """Compare a partitioned prefill and independent continuations with the full forward."""
    if length < 8 or branches not in STREAMS.values() or not callable(getattr(model, "forward_chunk", None)):
        raise CandidateError("Incremental tasks require forward_chunk(idx, state) and at least eight positions")
    if prefix_chunks is None:
        prefix_chunks = [length * 3 // 4]
    cut = sum(prefix_chunks)
    if suffix_chunks is None:
        suffix_chunks = [1, length - cut - 1]
    if (not prefix_chunks or not suffix_chunks or cut + sum(suffix_chunks) != length
            or any(type(n) is not int or n <= 0 for n in (*prefix_chunks, *suffix_chunks))):
        raise ValueError("Invalid decode partition")
    gen = torch.Generator().manual_seed(input_seed)
    seq = torch.randint(vocab_size, (branches, length), generator=gen)
    seq[:, :cut] = seq[0, :cut].clone()
    was_training = model.training
    model.eval()
    work, peak, error = 0, 0, 0.0
    fixed = {k: (t, t._version) for k, t in [*model.named_parameters(), *model.named_buffers()]}

    def advance(chunk, state, expected):
        nonlocal work, error
        versions = [(t, t._version) for t in _tensors(state)]
        with count_work() as measured:
            logits, new = model.forward_chunk(chunk.clone(), state)
        if any(t._version != old for t, old in versions):
            raise CandidateError("Incremental decoding mutated its input state")
        current = dict([*model.named_parameters(), *model.named_buffers()])
        if current.keys() != fixed.keys() or any(
            current[k] is not t or t._version != v for k, (t, v) in fixed.items()
        ):
            raise CandidateError("Incremental decoding changed parameters or buffers")
        if not isinstance(logits, torch.Tensor) or logits.shape != expected.shape:
            raise CandidateError("Chunk logits must match the full decoder at each new position")
        if not torch.allclose(logits.float(), expected.float(), atol=1e-4, rtol=1e-4):
            raise CandidateError("Chunk logits disagree with full-context logits")
        error = max(error, (logits.float() - expected.float()).abs().max().item())
        work += measured["total_flops"]
        return new

    try:
        with _counting_kernel():
            expected, _ = split_output(model(seq))
            if expected.shape != (branches, length, vocab_size) or not torch.isfinite(expected).all():
                raise CandidateError("Invalid full-context reference for incremental decoding")
            prefix, start = None, 0
            for n in prefix_chunks:
                end = start + n
                prefix = advance(seq[:1, start:end], prefix, expected[:1, start:end])
                peak = max(peak, retained_bytes([prefix]))
                start = end
            # Interrupt the stream with an unrelated request. Its work and state are
            # outside the measured trace. The continuation must depend on its own state.
            other = torch.randint(vocab_size, (1, cut), generator=gen)
            model.forward_chunk(other, None)
            completed = []
            for i in range(branches):
                state, start = prefix, cut
                for n in suffix_chunks:
                    end = start + n
                    state = advance(seq[i:i+1, start:end], state, expected[i:i+1, start:end])
                    # The fork service keeps the original prefix available for another request.
                    live = [*completed, state] + ([prefix] if branches > 1 else [])
                    peak = max(peak, retained_bytes(live))
                    start = end
                completed.append(state)
    finally:
        model.train(was_training)
    result = dict(branches=branches, prefix=cut, suffix_chunks=list(suffix_chunks),
                  peak_retained_bytes=peak, decode_flops=work, max_logit_error=error)
    if len(prefix_chunks) > 1:
        result["prefix_chunks"] = list(prefix_chunks)
    return result


def budget_checks(target, params, step_flops):
    """Additional soft limits. A valid detour may miss one or more limits."""
    values = {"parameters": params, "step_flops": step_flops}
    result = {}
    for name, (low, high) in target.get("bounds", {}).items():
        if name not in values or not (0 <= low <= high and math.isfinite(high)):
            raise ValueError("Invalid secondary budget")
        result[name] = {"min": low, "max": high, "value": values[name], "met": low <= values[name] <= high}
    return result


def resource_report(target, params, profile, model, vocab_size):
    """Separate engineering validity from target attainment and quantify the overshoot."""
    metric, limit = target["metric"], target["limit"]
    if (target["convention"] != ACCOUNTING or not math.isfinite(limit) or limit <= 0
            or target["length"] != profile["length"] or target["vocab_size"] != vocab_size):
        raise ValueError("Mismatched resource target or invalid limit")
    report = dict(metric=metric, limit=limit)
    if metric == "parameters":
        value = params["total"]
    elif metric == "step_flops":
        value = profile["step_flops"]
    elif metric in STREAMS:
        trace = decode_profile(model, vocab_size, profile["length"], STREAMS[metric],
                               **target.get("decode_partition", {}))
        report["trace"] = trace
        value = trace["peak_retained_bytes"]
        ceiling = target["decode_flops_limit"]
        if not math.isfinite(ceiling) or ceiling <= 0:
            raise ValueError("Missing or invalid decode work ceiling")
        report.update(decode_flops_limit=ceiling, work_met=trace["decode_flops"] <= ceiling)
    else:
        raise ValueError(f"Unknown resource metric {metric}")
    secondary = budget_checks(target, params["total"], profile["step_flops"])
    if secondary:
        report["secondary"] = secondary
    met = value <= limit and report.get("work_met", True) and all(c["met"] for c in secondary.values())
    report.update(value=value, ratio=value / limit, met=met)
    return report
