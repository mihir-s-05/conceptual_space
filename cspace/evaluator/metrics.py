"""Parameter and FLOP accounting.

FLOPs are measured by executing the model under torch's FlopCounterMode, so
recurrent or adaptive computation is counted as actually executed. Only ops
with registered FLOP formulas (matmuls, attention, convolutions) are counted;
elementwise work is ignored, as in standard 6ND-style accounting.
"""

from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from .candidate import forward_loss, split_output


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


def measure_step_flops(model, x, y, autocast_ctx) -> int:
    """FLOPs of one forward+backward pass on (x, y). Leaves every .grad untouched, so it can run
    mid-training (and alongside a CUDA graph that owns the gradient buffers)."""
    params = [p for p in model.parameters() if p.requires_grad]
    with FlopCounterMode(display=False) as counter:
        with _counting_kernel(), autocast_ctx():
            total, _ = forward_loss(model, x, y)
        torch.autograd.grad(total, params, allow_unused=True)
    return int(counter.get_total_flops())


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
        flops = measure_step_flops(model.train(), seq[:, :-1], seq[:, 1:], nullcontext)
    finally:
        for handle in handles:
            handle.remove()
    return dict(batch=1, length=length, step_flops=flops, modules=calls)


@torch.no_grad()
def measure_forward_flops(model, x, autocast_ctx) -> int:
    was_training = model.training
    model.eval()
    try:
        with FlopCounterMode(display=False) as counter:
            with _counting_kernel(), autocast_ctx():
                split_output(model(x))
    finally:
        model.train(was_training)
    return int(counter.get_total_flops())
