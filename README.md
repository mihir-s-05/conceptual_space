# Transformational creativity research harness

Does spelling out the rules of a conceptual space help a research agent change
those rules? Every worker receives the same task, decoder code, training recipe and tools.

| Condition | Instruction | Extra information |
| --- | --- | --- |
| A · `ordinary` | Improve dev loss within budget | None |
| B · `transform` | Also identify and replace a defining assumption | None |
| C · `formalized` | Same instruction as B | [Seven revisable rules](boxes/decoder_rules_v1.json) |

**B versus C** measures what the supplied rules add. A versus B isolates the
instruction. Reviewers assess transformation, implementation, prior work and
experimental outcomes separately. Start with the [three levels](SPEC.md#three-levels)
and [worked pilot review](docs/pilot_review.md). The [61-node audit](boxes/AUDIT.md)
documents the earlier literature dossier.

## Optional shared campaigns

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
python -m cspace campaign init pilot-a --condition ordinary --config experiments/engineering.json --task data/tinystories
python -m cspace campaign init pilot-b --condition transform --config experiments/engineering.json --task data/tinystories
python -m cspace campaign init pilot-c --condition formalized --config experiments/engineering.json --task data/tinystories
python -m cspace campaign prompt pilot-c  # inspect the messages and tools offline
```

Initialization archives the seed locally. Use `campaign prompt NAME --json` for
a machine-readable view of the worker messages and tools before API formatting. The following three runs each start four
independent jobs and spend API credits. Each job can make up to 50 model calls.

```sh
python -m cspace campaign run pilot-a --waves 1
python -m cspace campaign run pilot-b --waves 1
python -m cspace campaign run pilot-c --waves 1
python -m cspace study review pilot --ordinary pilot-a --transform pilot-b --formalized pilot-c --wave 1
```

Engineering mode runs independent CPU jobs. It checks validity, tiny synthetic batch
overfit, parameter counts and a synthetic forward/backward trace. Successful candidates
receive `checked`, with no scientific training, dev score, ranking or reflection on
unobserved results. The [review guide](docs/review.md) explains how to use the exported
evidence. Open `archive/studies/pilot/wave-001/README.md` for all three arms.
For one completed campaign use `python -m cspace campaign review pilot-c --wave 1`.
Rerun review after editing the job assessments. It preserves notes and refreshes
the evidence, local literature matches, dates and comparison without model calls.

## Research agent baseline

New `ordinary`, `transform` and `formalized` campaigns use
[mini-SWE-agent 2.4.6](https://pypi.org/project/mini-swe-agent/2.4.6/) by default.
Each job gets a fresh upstream `DefaultAgent`. The [adapters](cspace/agents/mini.py)
connect it to our prompts, model client and [private workspace](cspace/agents/workspace.py).
The agent chooses its next action within two limits. Each job gets up to **50
model turns** and **5 CPU draft checks** by default. A job can finish early.

1. `inspect_model` reads the seed or a private draft. `record_hypothesis` locks
   a single proposal, prediction and control before any draft can run.
2. `write_model` replaces the source. `edit_model` makes a unique text
   replacement. `run_checks` tests one revision with the configured executor on
   CPU. The optional ablation shares the recipe and check budget. `profile_model`
   reads the synthetic trace for a passing draft. `restore_draft` recovers an
   earlier checked version. Reading or restoring a version costs no extra checks.
3. `submit_experiment` freezes a passing main draft and an optional checked
   ablation. Engineering mode reuses the CPU result and ends. Smoke mode runs
   the frozen experiment. The agent can then use `inspect_results` and finishes
   with `record_reflection`. Seeing a training result closes editing for that job.

There is no Bash tool, file browser or access to other jobs. The evaluator
executes Python during draft checks as well as final evaluation. Run both on
isolated workers. The local subprocess alone is insufficient for untrusted code.

Set `--max-turns` and `--max-checks` at initialization. Use `--workflow direct
--max-turns 16` for the earlier submission procedure. The choice of loop
(`--harness mini` or `--harness native`) is independent of the workflow.
Existing campaigns retain their frozen settings. The `dag` and `flat` experiments
use the native loop and direct submissions. Check settings with `campaign status`.
Matched studies require the same loop, workflow and budgets in all three arms.

After a run, inspect the conversation with `python -m cspace campaign job pilot-c j001_0 --transcript`.
Use `--trajectory` instead to export mini's JSON with the action history,
turn limit, version and exit status. Use the campaign ledger for token usage
and costs. Mini's own dollar counter is disabled.

The default condition is `formalized`. [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra)
runs at high reasoning effort through the OpenAI SDK's Responses API. Both
harnesses share the same client. The default `llm-ping` uses the same model
and endpoint. Use `--effort` to override the effort.

### Terra context and cost

New Terra campaigns allow **128,000 output tokens per turn**, including reasoning
and tool arguments. They set `reasoning.context` to `all_turns` and replay the
encrypted reasoning items in memory within each job. Each worker starts with
an independent history. The archived transcript and mini trajectory exclude
encrypted state. Restarting an interrupted job starts a new conversation.

The client [counts input tokens](https://developers.openai.com/api/reference/resources/responses/subresources/input_tokens/methods/count/)
before generating, including the tools and replayed history. At **256,000**
input tokens it calls [OpenAI's standalone compaction endpoint](https://developers.openai.com/api/docs/guides/compaction#standalone-compact-endpoint)
and uses the entire returned window. If a reply jumps over [Terra's 272,000-token
pricing threshold](https://developers.openai.com/api/docs/models/gpt-6.1-terra),
the client compacts the preceding window and appends the latest reply and tool
results together. It counts again before generating. An oversized first input,
a failed compaction or a result still over 272,000 stops the job with an error.

Compaction consumes tokens. Job totals include them, and `usage.compactions`
records the individual passes. The 50-turn limit counts agent generations only.
These settings are frozen at initialization. Older Terra campaigns without
these fields keep their original 32,000-token cap, provider-default reasoning
context and uncompacted history.

For a different model, set `--model`,
`--model-snapshot`, `--knowledge-cutoff`, `--snapshot-release` and `--model-source`
at initialization. Missing provenance stays unknown. Primary settings are checked
against the archived configuration when reopened. Create a fresh campaign to change them.

Only `dag` and `flat` supply the [research dossier](boxes/lm_state_compute_v1.json)
and support shared waves. Passing `--box` alone still selects `dag`. Earlier
archives retain their original snapshots. Explicit CLI flags override JSON settings.

## Scientific runs

```
python -m cspace campaign init pilot-dag --condition dag     # optional shared schedule
python -m cspace campaign run pilot-dag --waves 4            # resumable
python -m cspace campaign report pilot-dag

python -m cspace cohort init calib1 --source pilot-c         # smoke vs long runs for frozen proposals
python -m cspace cohort run calib1

python -m cspace study compare s1 --pair dagA:flatA          # optional representation ablation
python -m cspace confirm init rep1 --campaign pilot-dag --seeds 1,2,3
python -m cspace confirm run rep1
```

Run `python -m cspace <command> --help` for the options.

## Layout

| Path | What it does |
| --- | --- |
| `boxes/` | Seven decoder rules and the separate, source-based research dossier |
| `cspace/agents/` | Research loop: waves, jobs, worker tools, formulation edits |
| `cspace/evaluator/` | Lint, engineering checks, FLOP-budgeted training, probes |
| `cspace/calibration.py` | Stage A calibration cohort |
| `cspace/reporting.py` | Campaign reports, case cards, DAG-vs-flat comparison |
| `cspace/review.py`, `cspace/primary_review.py` | Post-wave literature review and matched primary conditions |
| `cspace/confirm.py` | Seed replication and sealed confirmation |
| `cspace/executor.py` | Where evaluations run (local now; cloud backends plug in, see [CLOUD.md](CLOUD.md)) |
| `cspace/seeds/` | Baseline decoder and known control architectures |
| `data/`, `archive/` | Generated data and results (git-ignored) |

## Key rules

- **Candidates** supply a `model.py` exposing `build_model(vocab_size, context_length)`.
  They may import only torch and a few standard modules, and they must pass causality
  and determinism checks before training. Run untrusted candidates on isolated workers.
  Lint and a subprocess timeout alone do not provide a sandbox.
- **Budgets** use [sampled training FLOPs](docs/compute.md) with group-aware convolution
  gradients and selected pointwise, reduction, softmax and scatter arithmetic.
  Comparisons and indexed memory operations are reported separately. Input-dependent
  work can be missed. Smoke tests stop early on the full learning-rate schedule.
- **Sealed data:** the confirm split is used only through `confirm` with `--split confirm`.
  Agents never see long-run or confirmation results.
- **GPU safety:** use `--throttle 0.5` to halve sustained load, and `--temp-limit 80` to pause
  training when the GPU gets hot. Neither changes results.
