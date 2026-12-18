"""Analytical checks for the same work measurements used by training and profiling."""

from contextlib import nullcontext
from math import prod

import pytest
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from cspace.evaluator import train
from cspace.evaluator.candidate import load_candidate_module
from cspace.evaluator.metrics import (
    ACCOUNTING,
    count_work,
    engineering_profile,
    measure_forward_flops,
    measure_step_flops,
    measure_step_work,
    mean_work,
)
from cspace.task import load_task


@pytest.mark.parametrize("dimensions,groups,transposed", [
    (1, 1, False), (1, 2, False), (1, 4, False), (1, 4, True),
    (2, 2, False), (2, 2, True), (3, 4, False), (3, 4, True),
])
@pytest.mark.parametrize("dx,dw", [(True, True), (True, False), (False, True), (False, False)])
def test_grouped_convolution_counts_only_requested_gradients(dimensions, groups, transposed, dx, dw):
    # Includes depthwise multiplier two, non-unit stride, dilation and internal padding.
    op = getattr(F, f"conv{'_transpose' if transposed else ''}{dimensions}d")
    x = torch.randn((2, 4) + (7,) * dimensions, requires_grad=dx)
    channels = (4, 8 // groups) if transposed else (8, 4 // groups)
    w = torch.randn(channels + (3,) * dimensions, requires_grad=dw)
    with count_work() as work:
        y = op(x, w, stride=2, padding=1, dilation=2, groups=groups)
        if dx or dw:
            torch.autograd.grad(y, [v for v in (x, w) if v.requires_grad], torch.ones_like(y))
    sites = prod((x if transposed else y).shape[2:])
    one = 2 * 2 * sites * 4 * (8 // groups) * 3**dimensions
    assert work["registered_flops"] == work["total_flops"] == one * (1 + dx + dw)


def test_pilot_qkv_convolution_and_registry_isolation():
    x = torch.randn(1, 768, 515, requires_grad=True)
    w = torch.randn(768, 1, 4, requires_grad=True)
    original = FlopCounterMode(display=False).flop_registry[torch.ops.aten.convolution_backward]
    with count_work() as work:
        out = F.conv1d(x, w, groups=768)
        torch.autograd.grad(out, (x, w), torch.ones_like(out))
    assert work["total_flops"] == 9_437_184
    assert FlopCounterMode(display=False).flop_registry[torch.ops.aten.convolution_backward] is original


def test_cache_work_uses_index_size_and_separates_integer_operations():
    tokens = torch.tensor([[4, 2, 4, 3]])
    logits = torch.zeros(1, 4, 11)
    values = torch.randn(1, 4, 4, requires_grad=True)
    with count_work() as work:
        same = tokens[:, None, :] == tokens[:, :, None]
        mask = same & (tokens[:, None, :] > 0)
        idx = tokens[:, None, :].expand_as(values)
        y = logits.scatter_add_(2, idx, values * mask)
        torch.autograd.grad(y, values, torch.ones_like(y))
    assert work["additional_flops"] == {"scatter_add": 16, "pointwise": 32}
    assert work["total_flops"] == 48
    assert work["element_counts"] == {
        "scatter_updates": 16, "comparisons": 20, "boolean": 16, "gather_reads": 16,
    }
    with count_work() as integer_only:
        (tokens + 1).sum()
        torch.zeros_like(tokens).scatter_add_(1, tokens % 4, tokens)
    assert integer_only["total_flops"] == 0


def test_softmax_and_lag_arithmetic_in_both_directions():
    x = torch.rand(2, 4, 7, requires_grad=True)
    scale = torch.randn(7, requires_grad=True)
    with count_work() as work:
        y = x * scale + x
        out = y.softmax(-1)
        torch.autograd.grad(out, (x, scale), torch.ones_like(out))
    assert work["additional_flops"]["softmax"] == 2 * (4 * x.numel() - 8)
    assert work["additional_flops"]["pointwise"] == 5 * x.numel()
    assert work["additional_flops"]["reduction"] == x.numel() - scale.numel()
    assert work["total_flops"] == sum(work["additional_flops"].values())


def test_same_accounting_in_synthetic_profile_and_training_probe():
    class Filter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(16, 16)
            self.conv = torch.nn.Conv1d(16, 16, 4, groups=16, bias=False)

        def forward(self, x):
            return self.conv(F.pad(self.table(x).transpose(1, 2), (3, 0))).transpose(1, 2)

    model = Filter()
    x = torch.randint(16, (1, 20))
    model.conv.weight.grad = torch.ones_like(model.conv.weight)
    profile = engineering_profile(model, 16, 20)
    work = measure_step_work(model, x, x, nullcontext)
    assert profile["step_work"] == work
    assert work["registered_flops"] == 3 * 2 * 20 * 16 * 4
    assert work["convention"] == ACCOUNTING
    assert profile["step_flops"] == measure_step_flops(model, x, x, nullcontext)
    assert measure_forward_flops(model, x, nullcontext) == 2 * 20 * 16 * 4
    assert model.training and model.table.weight.grad is None and (model.conv.weight.grad == 1).all()
    model.conv.weight.requires_grad_(False)
    assert measure_step_work(model, x, x, nullcontext)["registered_flops"] == 2 * 2 * 20 * 16 * 4


def test_cheaper_steps_cannot_trigger_early_checkpoint(tiny_baseline, tiny_task, monkeypatch):
    task = load_task(tiny_task)
    model = load_candidate_module(tiny_baseline / "model.py").build_model(task.vocab_size, task.context_length)
    samples = iter([100] * 3 + [50] * 6)
    monkeypatch.setattr(train, "measure_step_work", lambda *args: {"total_flops": next(samples)})
    result = train.train_candidate(model, task, train.DEFAULT_RECIPE, train.Budget(400, (0.75, 1.0), 512),
                                   {"data": 0}, "cpu", remeasure_every=2, cuda_graph=False, log=lambda _: None)
    assert [(c["step"], c["flops"]) for c in result["checkpoints"]] == [(4, 300), (6, 400)]
    assert result["costs"]["flops_history"] == [[0, 100], [2, 50], [4, 50]]
    assert result["costs"]["train_flops"] == 400


def test_activation_work_and_indexing():
    x = torch.randn(3, 4, requires_grad=True)
    for fn, unit in [(torch.tanh, 4), (torch.sigmoid, 7), (F.silu, 14)]:
        with count_work() as work:
            y = fn(x)
            torch.autograd.grad(y, x, torch.ones_like(y))
        assert work["additional_flops"]["activation"] == unit * 12
    index = torch.tensor([1, 1, 0])
    dest = torch.zeros(4, 4)
    with count_work() as work:
        dest.index_add_(0, index, x.detach(), alpha=2)
        dest.index_put_((index,), x.detach(), accumulate=True)
        dest.index_put_((index,), torch.tensor(1.0))
        F.embedding(index, dest)
    assert work["element_counts"] == {"index_updates": 36, "embedding_reads": 12}
    assert work["additional_flops"]["index_add"] == 36


def test_work_panel_averages_omitted_paths():
    base = dict(convention=ACCOUNTING, total_flops=10, registered_flops=10, additional_flops={}, element_counts={})
    panel = mean_work([base, base, dict(base, total_flops=22, additional_flops={"a": 12}, element_counts={"b": 3})])
    assert panel == dict(base, total_flops=14, additional_flops={"a": 4}, element_counts={"b": 1})
    with pytest.raises(ValueError, match="positive"):
        mean_work([base, dict(base, total_flops=0)])


def test_training_samples_distinct_fixed_batches(tiny_baseline, tiny_task, monkeypatch):
    task = load_task(tiny_task)
    model = load_candidate_module(tiny_baseline / "model.py").build_model(task.vocab_size, task.context_length)
    batches = []

    def sample(model, x, y, ctx):
        batches.append(x.clone())
        n = (90, 100, 110)[(len(batches) - 1) % 3]
        return dict(convention=ACCOUNTING, total_flops=n, registered_flops=n, additional_flops={}, element_counts={})

    monkeypatch.setattr(train, "measure_step_work", sample)
    result = train.train_candidate(model, task, train.DEFAULT_RECIPE, train.Budget(200, (1.0,), 512),
                                   {"data": 0}, "cpu", remeasure_every=1, cuda_graph=False, log=lambda _: None)
    assert len(batches) == 6 and len({x.numpy().tobytes() for x in batches}) == 3
    assert all(torch.equal(a, b) for a, b in zip(batches[:3], batches[3:]))
    assert result["costs"]["flops_history"] == [[0, 100], [1, 100]]
    assert result["costs"]["work_history"][1][1]["sample_flops"] == [90, 100, 110]
    assert not result["costs"]["cuda_graph"]["requested"]
