# Transformational creativity research harness

Does spelling out the rules of a conceptual space help a research agent change
those rules? Agents identify a computation the starting decoder excludes, implement
it, and commit to a test. Reviewers assess the code, prior work and experimental
outcome separately. See the [research plan](SPEC.md), [61-node audit](boxes/AUDIT.md)
and [worked pilot review](docs/pilot_review.md).

## How it works

![Pipeline: agents question an assumption from the box, smoke-test the changed model, and add it to an archive that grows into a tree of models; each wave branches from that tree, and the archive feeds Stages A and B](docs/pipeline.svg)

The figure shows the shared-archive schedule. Each of four workers conducts a complete
research episode. Later waves inherit a frozen view of earlier results. The independent
schedule starts every job from the same seed and keeps the archive private to the
evaluator. Rebuild the diagram with XeLaTeX, PyMuPDF and `python docs/build_figure.py`.

## Setup

Use a fresh environment with Python 3.12 and uv. The locked environment uses CPU PyTorch.

```sh
uv sync --locked --extra dev --python 3.12
uv run --locked --extra dev python -m pytest -q
```

Activate that environment for the commands below. Alternatively, install with
`python -m pip install -e ".[dev]"` in an existing environment. See [GPU setup](CLOUD.md)
for CUDA. Tests use synthetic data and scripted agents. The live `campaign run` command
uses `OPENAI_API_KEY` and incurs inference costs even in CPU mode.

## Before GPU access

```sh
python -m cspace prepare-data --corpus tinystories  # only if the task is absent
python -m cspace verify-task --task data/tinystories
python -m cspace campaign init ideas --config experiments/engineering.json --task data/tinystories
python -m cspace campaign run ideas --waves 1
python -m cspace campaign report ideas
python -m cspace campaign review ideas --wave 1
```

Engineering mode runs independent CPU jobs. It checks validity, tiny synthetic batch
overfit, parameter counts and a synthetic forward/backward trace. Successful candidates
receive `checked`, with no scientific training, dev score, ranking or reflection on
unobserved results. The [review guide](docs/review.md) explains how to use the exported
evidence. To train the frozen proposals later, run `cohort init calib1 --source ideas`
and `cohort run calib1` through the same CLI on the training machine.

New campaigns use [box v1](boxes/lm_state_compute_v1.json). To reproduce the old
formulation, pass `--box boxes/lm_state_compute_v0.json`. Existing archives retain their
original snapshots. JSON campaign settings accept explicit CLI overrides.

## Scientific runs

```
python -m cspace campaign init pilot-dag --condition dag     # shared schedule, or add --independent
python -m cspace campaign run pilot-dag --waves 4            # resumable
python -m cspace campaign report pilot-dag

python -m cspace cohort init calib1 --source pilot-dag       # Stage A: smoke vs long runs
python -m cspace cohort run calib1

python -m cspace study compare s1 --pair dagA:flatA          # optional representation ablation
python -m cspace confirm init rep1 --campaign pilot-dag --seeds 1,2,3
python -m cspace confirm run rep1
```

Run `python -m cspace <command> --help` for the options.

## Layout

| Path | What it does |
| --- | --- |
| `boxes/` | The box: a dependency graph of the field's assumptions, with sources |
| `cspace/agents/` | Research loop: waves, jobs, worker tools, formulation edits |
| `cspace/evaluator/` | Lint, engineering checks, FLOP-budgeted training, probes |
| `cspace/calibration.py` | Stage A calibration cohort |
| `cspace/reporting.py` | Campaign reports, case cards, DAG-vs-flat comparison |
| `cspace/confirm.py` | Seed replication and sealed confirmation |
| `cspace/executor.py` | Where evaluations run (local now; cloud backends plug in, see [CLOUD.md](CLOUD.md)) |
| `cspace/seeds/` | Baseline decoder and known control architectures |
| `data/`, `archive/` | Generated data and results (git-ignored) |

## Key rules

- **Candidates** supply a `model.py` exposing `build_model(vocab_size, context_length)`.
  They may import only torch and a few standard modules, and they must pass causality
  and determinism checks before training. Run untrusted candidates on isolated workers.
  Lint and a subprocess timeout alone do not provide a sandbox.
- **Budgets** use sampled estimates of registered training FLOPs with a common attention
  counting convention. Input-dependent work and unregistered operations can be missed.
  Smoke tests stop early on the same learning-rate schedule as the full run.
- **Sealed data:** the confirm split is used only through `confirm` with `--split confirm`.
  Agents never see long-run or confirmation results.
- **GPU safety:** use `--throttle 0.5` to halve sustained load, and `--temp-limit 80` to pause
  training when the GPU gets hot. Neither changes results.
