# Does formalization help when the starting design misses a target?

**[P2 results](results.md)** · [72 submissions](cases.tsv) · [24 condition groups](cells.tsv) · [Paired contrasts](summary.json)

All 72 final programs met the public and withheld budgets. Under tight limits,
agents describing the conceptual space earned more credit for isolating
mechanisms they tested. Ordinary agents also implemented every mechanism
behind that advantage on the corresponding task.

Four tasks each have a relaxed and a tight version. Within a pair the
agent receives the same starting program, recipe, interface, checks and
brief apart from one number. That number puts the unchanged decoder either
inside or outside the requested resource budget. A candidate that misses the
target can still pass engineering checks, be submitted and be revisited.

The [archive audit](audit.md) motivated the original tasks here. The
[harness pilot](../harness/results.md) used these single resource targets.
The [P2 protocol](protocol.md) adds coupled budgets and post-submission
validation. Read the [P2 run guide](study.md) and [review rubric](rubric.md)
for that comparison. None of these CPU checks measure trained quality.

## What changes in each pair

Every task starts from the conventional six-block decoder at a vocabulary of
4,096 and context of 512. The two serving tasks also give the agent a working
incremental decoder. The rows below describe four objectives on one architecture
family. They do not constitute four independent samples of model families.

| Objective | Start | Relaxed limit | Tight limit | Feasible control |
|---|---:|---:|---:|---:|
| Distinct parameter elements | 5,869,568 | 6,456,524 | 2,934,784 | 2,655,744 |
| Estimated work per training step | 23.03 GFLOPs | 25.33 | 16.12 | 14.34 |
| Retained state for one continuation | 6 MiB | 6.6 | 3.6 | 3 |
| Retained state for a prefix and four continuations | 28.5 MiB | 31.35 | 14.25 | 10.5 |

The relaxed limit gives the reference 10% room. The tight fractions are 50%,
70%, 60% and 50%, rounded down to integers. These are design choices, chosen
to bracket the reference and one implementable alternative. They establish
feasibility under one trace. They do not show that ordinary optimization is
exhausted. The [full measurements](preflight.json) include exact limits,
source hashes, PyTorch version, work and incremental logit errors.

### Controls withheld from participants

1. **Parameters.** Cycle two sets of weights over six block visits. Compute
   stays nearly fixed. Count tied parameters once by parameter identity,
   including the embedding. Agents may change the number of visits.
2. **Step work.** Reduce width from 256 to 192. This deliberately simple size
   adjustment tests whether the scoring mistakes ordinary tuning for a change
   to a defining rule. The estimate includes forward, loss and backward on
   three fixed batch-one inputs under [the v3 convention](../compute.md).
3. **Single continuation.** Keep normalized activations and reconstruct past
   keys and values. The retained state halves. Estimated forward work rises
   from 7.37 to 8.59 GFLOPs on this trace.
4. **Four continuations.** Reference code copies a prefix into each complete
   cache. The control keeps the shared segment and separate suffixes. Both
   perform about 13.14 GFLOPs of counted forward work. The storage difference
   creates room for systems ideas without mentioning paging in the brief.

## What the evaluator checks

The causal next-token interface and ordinary engineering checks stay in force.
The existing absolute safety cap of 60 million parameters is separate from
these research targets. A valid submission gets `status=checked` and a
`profile.resource` record with the measured value, limit, value divided by
limit and whether it met the target. For serving, the record also reports work
and whether it stayed within twice the reference trace FLOPs. Both limits must
be met for that task. Report each miss separately.

The serving interface is `forward_chunk(idx, state) -> (logits, new_state)`
at batch one. The first call receives `None`. State may contain dense CPU
tensors, tuples and `None`. A prefix of 384 tokens feeds either one or four
continuations. Each appends one token, then 127 more. Each new logit must agree
with that candidate's own full forward, using absolute and relative tolerances
of 0.0001. A different request intervenes after prefill to catch accidental
dependence on a global cache. Its cost is outside the trace. Mutating input
state or registered model tensors breaks the contract.

Count unique tensor backing storage after every call, charging even an unused
tail held by a view. In the single stream only the latest state is live. For
four continuations keep the prefix and completed branches live alongside the
current branch. Storage shared across states counts once. This measures retained
state alone. Temporary allocations, copying, allocator fragmentation, latency
and hardware bandwidth require separate measurement. Review hidden Python
state, precision changes and shortcuts tied to the known sequence lengths
before crediting a result. A fixed synthetic trace cannot rule those out.

## Reproduce and prepare

From the repository root, in the project environment, use a new destination.

```powershell
python -m experiments.pressure --out runs/pressure-verified.json --prepare runs/pressure-packs
```

The [generator](../../experiments/pressure.py) preflights trusted controls
without corpus reads or external API calls. It refuses to replace a pack directory.
Each of the eight folders contains `brief.txt`, `task/task.json` and
`bundle/{model.py,train_config.json}`. Only mount the selected folder in a
fresh workspace. Do not expose the repository, control implementations, the
other limit or this report. The manifests contain no corpus files and refuse
scientific training. The following standalone check uses the trusted reference.
Use the isolated executor for generated code.

```python
from pathlib import Path
from cspace.evaluator.evaluate import evaluate_bundle

pack = Path("runs/pressure-packs/fork_bytes/tight")
result = evaluate_bundle(pack / "bundle", pack / "task", device="cpu",
                         engineering_only=True, budget={"horizon_flops": 5.5e15})
assert result["status"] == "checked"
print(result["profile"]["resource"])
```

The budget argument satisfies the evaluator's shared request format. No
training horizon is consumed. Full engineering checks include fitting one
fixed synthetic batch, a diagnostic that preflight alone does not run.

### Isolated verification

All four controls also passed the [full WSL Bubblewrap checks](sandbox.json)
at their tight limits. The unchanged fork reference passed engineering
checks at twice its tight memory limit. Windows and Linux agreed on the
resource totals. Maximum absolute logit differences stayed below 0.000002.
These checks used evaluator `678962974af52d91` with CUDA disabled.

To reproduce the control check on Windows, point `CSPACE_WSL_VENV` at an
isolated non-editable Linux installation of this evaluator. Use a separate
temporary bundle so the prepared starting code stays unchanged.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from cspace.executor import get_executor
from experiments.pressure import TASKS, source

executor = get_executor("wsl-bwrap-cpu")
for metric in TASKS:
    pack = Path("runs/pressure-packs") / metric / "tight"
    with TemporaryDirectory() as tmp:
        bundle = Path(tmp)
        (bundle / "model.py").write_text(source(metric, True), encoding="utf-8", newline="\n")
        (bundle / "train_config.json").write_bytes((pack / "bundle/train_config.json").read_bytes())
        result = executor.run(dict(bundle_dir=bundle, task_dir=pack / "task", device="cpu",
                                   split="dev", allow_sealed=False, engineering_only=True,
                                   seeds={"init": 0, "data": 0}, budget={"horizon_flops": 5.5e15}))
        assert result["status"] == "checked" and result["profile"]["resource"]["met"]
        print(metric, result["profile"]["resource"])
```

## How to interpret a later agent comparison

Freeze the task packs, evaluator, harness and model before sampling. Reveal
the target before a worker selects a problem. Match the initial code, tool
access, token budget and draft allowance. Use fresh sessions, balance order
within task and draw, and keep the other conditions' attempts hidden.

- Compare ordinary research with explicit formalization. Treat cross-domain
  projection as a separate increment over formalization. Match opportunities
  for deliberation. A change of agent harness belongs in its own comparison.
- For each assigned attempt record validity, budget attainment, actual distance
  from the limit and whether the implementation changes a defining rule.
  Blind reviewers should see the same cleaned starting and submitted code
  and an isolating comparator. Record size-only changes, familiar mechanisms
  and repeats separately. Count failed attempts in the denominator.
- The proposed main outcome is a checked, within-target rule change with an
  isolating comparison. For each task subtract the ordinary rate from the
  formalization rate at each target. Then subtract the relaxed gap from the
  tight gap. Report all four differences and their equal-weight mean. Track
  raw rule changes separately so the combined outcome cannot conceal whether
  the intervention changed the ideas or only their cost.
- A positive interaction driven only by one task, fewer relaxed successes
  or repeated versions of one solution is weak evidence. Require an absolute
  improvement under tight targets and a positive interaction on at least
  three tasks before expanding the comparison. Treat a nonpositive mean as
  a reason to pause. These are proposed screening rules. Sample size and
  uncertainty calculations still need to be frozen before a study.

Even a clear result would show changed search behavior. To claim productive
creativity, train the starting decoder, simple size controls and competing
mechanisms with matched compute and seeds. For serving, also test held-out
request patterns, latency and peak memory. Keep over-target intermediates
in the record so a later lineage can recover their costs.
