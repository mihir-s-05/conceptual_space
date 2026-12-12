"""Sampled model work. See docs/compute.md for the budget and its exclusions."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from math import prod

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode

from .candidate import forward_loss, split_output

ACCOUNTING = "cspace-flops-v2"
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
        elif op in (aten.scatter_add, aten.scatter_add_):
            # scatter_add visits the index tensor, not the entire destination vocabulary.
            updates = args[2].numel()
            self.elements["scatter_updates"] += updates
            if out.is_floating_point():
                self.flops["scatter_add"] += updates
        elif out.is_floating_point():
            if op in _ARITHMETIC:
                self.flops["pointwise"] += n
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


def engineering_profile(model, vocab_size, length):
    """Trace a synthetic step. Repeated module calls need not imply token-level skipping."""
    seq = torch.randint(vocab_size, (1, length + 1))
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
        work = measure_step_work(model.train(), seq[:, :-1], seq[:, 1:], nullcontext)
    finally:
        for handle in handles:
            handle.remove()
    return dict(batch=1, length=length, step_flops=work["total_flops"], step_work=work, modules=calls)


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
