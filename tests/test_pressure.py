"""Resource targets are soft. Bad incremental semantics are a contract error."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from cspace.evaluator.candidate import CandidateError
from cspace.evaluator.evaluate import evaluate_bundle
from cspace.evaluator.metrics import ACCOUNTING
from cspace.evaluator.probes import position_loss
from cspace.evaluator.resources import decode_profile, retained_bytes
from experiments import pressure, retrospective


def test_published_cases():
    result = retrospective.audit()
    counts = result["coverage"]
    for key, a, b in [("rule_change", 41, 33), ("restored", 18, 9),
                      ("controlled", 21, 22), ("disputed_direction", 2, 2), ("new_to_project", 0, 0)]:
        assert (counts[key]["space"], counts[key]["notes"]) == (a, b)
    assert (counts["rule_change"]["space_only"], counts["rule_change"]["notes_only"]) == (10, 2)
    assert sum(n in (0, 12) for r in result["steering"].values() for n in r.values()) == 18


def test_require_pairs():
    rows = retrospective.table(retrospective.DOC / "cases.tsv")
    with pytest.raises(ValueError, match="Duplicate"):
        retrospective.contrasts(rows + rows[:1])
    with pytest.raises(ValueError, match="Unmatched"):
        retrospective.contrasts(rows[:-1])


def test_retention_charges_backing_storage_and_counts_shared_pages_once():
    page = torch.empty(128, dtype=torch.float32)
    assert retained_bytes([(page[:1],), (page, page[2:]), page.clone()]) == 1024
    with pytest.raises(CandidateError):
        retained_bytes([{"non_tensor": 2}])


class Echo(torch.nn.Module):
    def forward(self, x):
        return F.one_hot(x, 8).float()

    def forward_chunk(self, x, state):
        return self(x), x.clone()


def test_branch_mutation_and_wrong_answer():
    class Mutates(Echo):
        def forward_chunk(self, x, state):
            if state is not None:
                state.add_(1)
            return super().forward_chunk(x, state)

    class Wrong(Echo):
        def forward_chunk(self, x, state):
            return self(x) + int(state is not None), x

    for model, why in [(Mutates(), "mutated"), (Wrong(), "disagree")]:
        with pytest.raises(CandidateError, match=why):
            decode_profile(model, 8, 32, 4)
        assert model.training


def test_context_reset_scores_the_same_targets():
    x = torch.arange(16).reshape(1, 16) % 8
    stream = SimpleNamespace(T=16, eval_batches=lambda *_: [(x, x)])
    _, pair = position_loss(Echo(), stream, 1, 16, "cpu", nullcontext, nullcontext, reset_window=4)
    assert pair["tokens"] == 4 and abs(pair["reset_minus_full"]) < 1e-6

    class First(Echo):
        def forward(self, x):
            return super().forward(x[:, :1].expand_as(x))

    stream.eval_batches = lambda *_: [(x, torch.zeros_like(x))]
    _, pair = position_loss(First(), stream, 1, 16, "cpu", nullcontext, nullcontext, reset_window=4)
    assert pair["reset_minus_full"] == pytest.approx(1)


def test_interleaving_catches_request_state_hidden_in_model():
    class Stale(Echo):
        def forward(self, x):
            return super().forward(x[:, :1].expand_as(x))

        def forward_chunk(self, x, state):
            if state is None:
                self.cache = x[:, :1]
            return self(self.cache.expand_as(x)), ()

    with pytest.raises(CandidateError, match="disagree"):
        decode_profile(Stale(), 8, 32, 1)


def test_pack_isolation_and_no_training(tmp_path):
    dest = tmp_path / "packs"
    metric = "fork_bytes"
    entry = pressure.preflight(metric)
    pressure.prepare(dest, {metric: entry})
    with pytest.raises(FileExistsError):
        pressure.prepare(dest, {metric: entry})
    tight, relaxed = [dest / metric / level for level in ("tight", "relaxed")]
    for file in ("bundle/model.py", "bundle/train_config.json"):
        assert (tight / file).read_bytes() == (relaxed / file).read_bytes()
    assert "parts =" not in (tight / "bundle/model.py").read_text()
    def normalized(folder):
        return (folder / "brief.txt").read_text().replace(str(entry["levels"][folder.name]["limit"]), "X")
    assert normalized(tight) == normalized(relaxed)
    result = evaluate_bundle(tight / "bundle", tight / "task", enforce_lock=False, device="cpu")
    assert result["status"] == "refused"


def test_checked_over_target_and_missing_decoder(tiny_baseline, tiny_task):
    manifest = tiny_task / "task.json"
    spec = json.loads(manifest.read_text())
    for metric in ("parameters", "stream_bytes"):
        spec["resource_target"] = dict(metric=metric, limit=1, convention=ACCOUNTING, length=32, vocab_size=64)
        manifest.write_text(json.dumps(spec))
        result = evaluate_bundle(tiny_baseline, tiny_task, device="cpu", engineering_only=True,
                                 budget={"horizon_flops": 1e9}, enforce_lock=False)
        if metric == "parameters":
            assert result["status"] == "checked"
            assert result["profile"]["resource"]["met"] is False
        else:
            assert result["status"] == "invalid" and "forward_chunk" in result["error"]


@pytest.mark.parametrize("metric", pressure.TASKS)
def test_task_brackets(metric):
    pair = pressure.preflight(metric, vocab=64, length=32)
    primary, witness = pair["controls"].values()
    assert witness["value"] <= pair["levels"]["tight"]["limit"] < primary["value"]
    assert primary["value"] <= pair["levels"]["relaxed"]["limit"]
    if metric in ("stream_bytes", "fork_bytes"):
        assert witness["trace"]["max_logit_error"] < 1e-4
