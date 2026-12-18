"""Sampled model work. See docs/compute.md for the budget and its exclusions."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from math import prod

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode

from .candidate import forward_loss, split_output

ACCOUNTING = "cspace-flops-v3"
PROBE_BATCHES = 3
aten = torch.ops.aten


def _conv_backward(grad_output, inputs, weights, bias_sizes, stride, padding, dilation, transposed,
                   output_padding, groups, output_mask, *, out_shape):
    """Each requested input/weight gradient traverses the same connections as forward.

    Weight shape already has the per-group channel dimension. Torch 2.5's
    weight-gradient formula reconstructs a dense convolution and loses that fact.
    As in the forward formula, count padded taps and omit bias.
    """
    grid = inputs if transposed else grad_output
    one_pass = 2 * grid[0] * prod(grid[2:]) * prod(weights)
    return one_pass * (int(output_mask[0]) + int(output_mask[1]))


_ARITHMETIC = {
    aten.add, aten.add_, aten.sub, aten.sub_, aten.mul, aten.mul_, aten.div, aten.div_,
    aten.neg, aten.pow, aten.rsqrt, aten.sqrt, aten.exp, aten.log, aten.reciprocal,
}
_COMPARISON = {aten.eq, aten.ne, aten.lt, aten.le, aten.gt, aten.ge}
_LOGICAL = {aten.bitwise_and, aten.bitwise_or, aten.bitwise_not, aten.logical_and, aten.logical_or, aten.logical_not}
_SOFTMAX = {aten._softmax, aten._safe_softmax, aten._softmax_backward_data,
            aten._log_softmax, aten._log_softmax_backward_data}
_ACTIVATIONS = {
    aten.sigmoid: 4, aten.sigmoid_: 4, aten.sigmoid_backward: 3,
    aten.tanh: 1, aten.tanh_: 1, aten.tanh_backward: 3,
    aten.silu: 5, aten.silu_: 5, aten.silu_backward: 9,
}


def _index_writes(dest, indices):
    # Boolean indexing has a data-dependent output size. Counting it would force a GPU sync.
    tensors = [x for x in indices if x is not None]
    if any(x.dtype in (torch.bool, torch.uint8) for x in tensors):
        return None
    shape = torch.broadcast_shapes(*(x.shape for x in tensors))
    return prod(shape) * prod(s for i, s in enumerate(dest.shape) if i >= len(indices) or indices[i] is None)


class _OtherWork(TorchDispatchMode):
    """Count by tensor metadata only. Never materialize a mask or read back a CUDA scalar."""

    def __init__(self, registered):
        super().__init__()
        self.registered = registered
        self.flops = Counter()
        self.elements = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        op = func.overloadpacket
        if op in self.registered or not isinstance(out, torch.Tensor):
            return out
        n = out.numel()
        if op in _COMPARISON:
            self.elements["comparisons"] += n
        elif op in _LOGICAL and out.dtype == torch.bool:
            self.elements["boolean"] += n
        elif op == aten.gather:
            self.elements["gather_reads"] += n
        elif op == aten.embedding:
            self.elements["embedding_reads"] += n
        elif op in (aten.index_add, aten.index_add_):
            updates = args[3].numel()
            self.elements["index_updates"] += updates
            if out.is_floating_point():
                self.flops["index_add"] += updates * (1 + ((kwargs or {}).get("alpha", 1) != 1))
        elif op in (aten.index_put, aten.index_put_):
            updates = _index_writes(args[0], args[1])
            if updates is None:
                self.elements["unmeasured_masked_writes"] += 1
            else:
                self.elements["index_updates"] += updates
                if out.is_floating_point() and (args[3] if len(args) > 3 else (kwargs or {}).get("accumulate", False)):
                    self.flops["index_add"] += updates
        elif op in (aten.scatter_add, aten.scatter_add_):
            # scatter_add visits the index tensor, not the entire destination vocabulary.
            updates = args[2].numel()
            self.elements["scatter_updates"] += updates
            if out.is_floating_point():
                self.flops["scatter_add"] += updates
        elif out.is_floating_point():
            if op in _ARITHMETIC:
                self.flops["pointwise"] += n
            elif op in _ACTIVATIONS:
                self.flops["activation"] += n * _ACTIVATIONS[op]
            elif op in (aten.sum, aten.mean):
                self.flops["reduction"] += max(0, args[0].numel() - n) + (n if op == aten.mean else 0)
            elif op in _SOFTMAX and n:
                dim = args[2] if op in (aten._softmax_backward_data, aten._log_softmax_backward_data) else args[1]
                rows = n // out.shape[dim] if out.ndim else 1
                self.flops["softmax"] += 4 * n - (0 if op == aten._log_softmax else rows)
        return out


@contextmanager
def count_work():
    """Use a per-probe mapping. Do not mutate torch's process-wide registry."""
    counter = FlopCounterMode(display=False, custom_mapping={aten.convolution_backward: _conv_backward})
    other = _OtherWork(counter.flop_registry)
    report = {"convention": ACCOUNTING}
    with counter, other:
        yield report
    registered = counter.get_total_flops()
    report.update(total_flops=registered + sum(other.flops.values()), registered_flops=registered,
                  additional_flops=dict(other.flops), element_counts=dict(other.elements))


def count_params(model: nn.Module) -> dict:
    seen = set()
    total = embedding = 0
    for module in model.modules():
        for p in module.parameters(recurse=False):
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
            if isinstance(module, nn.Embedding):
                embedding += p.numel()
    return {"total": total, "embedding": embedding, "nonembedding": total - embedding}


def _counting_kernel():
    """Count attention under the math SDPA kernel on every device. Fused kernels have
    device-specific (or missing) FLOP formulas: the CPU flash kernel is not counted at all,
    which made CPU budgets about 30% larger than GPU budgets. The math kernel decomposes
    into matmuls that are counted identically everywhere."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel(SDPBackend.MATH)


def measure_step_work(model, x, y, autocast_ctx) -> dict:
    """FLOPs of one forward+backward pass on (x, y). Leaves every .grad untouched, so it can run
    mid-training (and alongside a CUDA graph that owns the gradient buffers)."""
    params = [p for p in model.parameters() if p.requires_grad]
    with count_work() as report:
        with _counting_kernel(), autocast_ctx():
            total, _ = forward_loss(model, x, y)
        torch.autograd.grad(total, params, allow_unused=True)
    return report


def measure_step_flops(model, x, y, autocast_ctx) -> int:
    return measure_step_work(model, x, y, autocast_ctx)["total_flops"]


def mean_work(samples):
    """Average all components, including implicit zeroes on batches that skipped an operation."""
    if not samples or any(s["total_flops"] <= 0 for s in samples):
        raise ValueError("Expected positive measured work on every probe batch")
    if any(s.get("convention") != samples[0].get("convention") for s in samples):
        raise ValueError("Mixed work conventions")
    if all(s == samples[0] for s in samples):
        return samples[0].copy()
    result = {"convention": samples[0]["convention"]}
    for key in ("total_flops", "registered_flops"):
        result[key] = sum(s[key] for s in samples) / len(samples)
    for key in ("additional_flops", "element_counts"):
        names = sorted({name for s in samples for name in s[key]})
        result[key] = {name: sum(s[key].get(name, 0) for s in samples) / len(samples) for name in names}
    return result


def engineering_profile(model, vocab_size, length, *, input_seed=1_000_003):
    """Trace the first step and measure three reproducible batch-one inputs, shared across models."""
    gen = torch.Generator().manual_seed(input_seed)
    sequences = torch.randint(vocab_size, (PROBE_BATCHES, length + 1), generator=gen).split(1)
    calls = {}
    handles = []

    def trace(name):
        def record(module, inputs):
            row = calls.setdefault(name, {"type": type(module).__name__, "calls": 0, "input_shapes": []})
            row["calls"] += 1
            shapes = [list(x.shape) for x in inputs if isinstance(x, torch.Tensor)]
            if shapes not in row["input_shapes"] and len(row["input_shapes"]) < 4:
                row["input_shapes"].append(shapes)
        return record

    try:
        for name, module in model.named_modules():
            handles.append(module.register_forward_pre_hook(trace(name or "<root>")))
        seq = sequences[0]
        samples = [measure_step_work(model.train(), seq[:, :-1], seq[:, 1:], nullcontext)]
    finally:
        for handle in handles:
            handle.remove()
    for seq in sequences[1:]:
        samples.append(measure_step_work(model, seq[:, :-1], seq[:, 1:], nullcontext))
    work = mean_work(samples)
    return dict(batch=1, length=length, step_flops=work["total_flops"], step_work=work,
                sample_flops=[s["total_flops"] for s in samples], modules=calls)


@torch.no_grad()
def measure_forward_flops(model, x, autocast_ctx) -> int:
    was_training = model.training
    model.eval()
    try:
        with count_work() as report:
            with _counting_kernel(), autocast_ctx():
                split_output(model(x))
    finally:
        model.train(was_training)
    return report["total_flops"]
