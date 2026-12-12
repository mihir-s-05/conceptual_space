# Running evaluations on cloud GPUs or a cluster

## First run on a lab workstation

If the full checkout can run on the workstation, use the existing local executor.
Install the lab's CUDA-compatible PyTorch first in a separate Python 3.12 environment.
Run `python -m pip install -e ".[dev]"` there. The uv lock selects CPU PyTorch for
verification, so keep it separate from the CUDA environment. Record the actual packages,
driver, GPU type and commit before comparing runs. Verify CUDA and run CPU tests first.

```sh
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
python -m pytest -q
python -m cspace verify-task --task data/tinystories
python -m cspace campaign init smoke-a --condition ordinary --config experiments/smoke.json --task data/tinystories
python -m cspace campaign init smoke-b --condition transform --config experiments/smoke.json --task data/tinystories
python -m cspace campaign init smoke-c --condition formalized --config experiments/smoke.json --task data/tinystories
```

The profile starts four independent jobs per wave and serializes evaluations.
It does not reserve hardware. Only launch a campaign after checking its API budget.
To reuse already submitted proposals, transfer the completed campaign directory
and frozen task, then create a cohort with `--source` instead of generating new designs.
Set `CSPACE_HOME` to the parent of `archive/` and `data/` before invoking Python.
Tasks below this root are relocatable. Explicit external paths and legacy archives
may still name their original machine. Copy SQLite archives only while idle.

## Resuming a single development evaluation

```sh
python -m cspace evaluate --bundle cspace/seeds/baseline_decoder --device cuda --task data/tinystories --state-path runs/baseline.pt --save-every 200 --horizon-flops 5.5e15 --checkpoints 0.05,0.1,1
```

After interruption repeat the same command with `--resume`. A fresh run refuses
to overwrite an existing state file. The trainer writes atomically at the interval,
evaluation checkpoints and graceful timeouts. An abrupt stop can lose work since the
last save. Resume checks model, recipe, budget, seeds, task, evaluator and runtime.
Only load trusted local state. Packed requests and sealed evaluations cannot use this
feature. Per-process peak memory and pacing describe the current invocation. Elapsed
training and evaluation time include earlier saved work, so avoid summing the two
attempts as independent measurements. Verify CUDA replay on the lab machine.

## Remote executor option

Everything that trains a model goes through `cspace.executor`. To use remote GPUs,
write one `Executor` subclass that moves a packed request to the remote machine and
brings the result back. The rest is already in place:

- `parallel_jobs` runs a wave's jobs at the same time, and `executor.slots` sets how
  many evaluations run at once.
- The calibration cohort and confirmations run their members concurrently.
- Each result records the executor, a hashed hostname, the torch and CUDA versions, and
  the GPU name.
- `LoopbackExecutor` already runs the whole remote path locally (pack, unpack, find the
  task by hash, isolated run), and a test checks that its results are bitwise identical
  to local runs.

The agent loop, the archive and `OPENAI_API_KEY` stay on your machine. The remote side
receives only model bundles (a few KB each) and needs no keys.

## What the remote machine needs

1. This repository, at the same commit. Results carry the evaluator version, and
   `freeze-evaluator` locks it.
2. The same Python dependencies (`pip install -e .`).
3. Copy the exact prepared task directory, including tokenizer, manifest and token files.
   Run `python -m cspace verify-task` at both ends. Task identity includes the declared
   file hashes and settings, excluding preparation time. Older archive hashes that
   included the timestamp may differ. Keep old runs separate from new comparisons.

The remote entry point is either of:

```
python -m cspace.executor run-packed packed.json result.json --task-root data/
```

```python
from cspace.executor import execute_packed
result = execute_packed(packed, task_root="data/")
```

## Writing the backend (the one piece left)

```python
# cspace/executors_cloud.py  (sketch, not yet written or tested)
from cspace.executor import Executor, pack_request, register_executor

@register_executor
class ModalExecutor(Executor):
    kind = "modal"

    def _execute(self, request, timeout_s):
        packed = pack_request(request)
        # e.g. a Modal function with gpu="L4" whose image has the repo and data/ baked in:
        #     return remote_fn.remote(packed)   # remote_fn calls execute_packed(packed, "/root/data")
        # or for SLURM: write packed.json over ssh/scp, sbatch a script that runs
        # `python -m cspace.executor run-packed ...`, poll squeue, fetch result.json.
        raise NotImplementedError
```

Import the module before creating campaigns (for example from `cspace/cli.py`). Then:

```
python -m cspace campaign init pilot-dag --condition dag --executor modal --slots 4 --parallel-jobs 4
python -m cspace cohort init calib1 --source pilot-dag --executor modal --slots 8
python -m cspace evaluate --candidate <id> --executor modal ...
```

`run()` must return the evaluator's result dict. On a transport failure, return
`{"status": "error", "error": "...", "started": t, "finished": t}`; don't raise. The job
then reports an infrastructure error instead of crashing the wave.

## Before a study on remote hardware

1. Use the loopback first: `python -m cspace evaluate --candidate <seed> --executor loopback`.
2. Run the baseline twice on the remote GPU type, then `replay --tolerance 0`. Remote
   runs must be bitwise reproducible, as local runs are.
3. Use one GPU type for every arm and pair of a study. FLOP budgets don't depend on
   the device, but losses can differ slightly between GPU models. The `device` field
   of each result records which GPU ran it.
4. Freeze the evaluator (`python -m cspace freeze-evaluator`) and commit before
   launching campaigns.
5. Set the cost caps. The ledgers record training device-seconds next to FLOPs.
