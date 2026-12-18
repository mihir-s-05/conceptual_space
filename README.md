# Transformational creativity research harness

Does spelling out the rules of a conceptual space help a research agent change
those rules? In the independent pilot every worker receives the same task, decoder code, training recipe and tools.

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

The [matched formalization study](docs/formalization/README.md) tests what the
representation contributes on 12 different starting models. Four independent
workers per parent get no list, implementation details, parent-specific rules
or an instruction to write their own rules. Reviewers see only code and recipes.
In the [48-job results](docs/formalization/results.md), all four conditions
changed a rule on every parent. Most changes restored a rule from the seed.

The [conditional depth pilot](docs/depth/results.md) followed four starting models
for three generations. The [three-condition replication](docs/replication/README.md)
compares writing assumptions, recording code facts and listing experimental
uncertainties on nine starting programs. It separates structural changes in code
from whether the proposal addressed the inherited question.

The [handoff study](docs/handoff/README.md) separates access to a comparison
implementation from information about its resource costs. The [paired evolution
study](docs/persistence/README.md) uses those results to set common evidence for
two types of persistent research records across three generations.

The [mechanism catalog](docs/coverage/catalog.md) tracks which changes recur across
earlier runs. The [coverage study](docs/coverage/README.md) compares two worked
lessons on designing a research record and independently varies whether agents
see a list of previously implemented approaches.

The [example steering study](docs/steering/README.md) holds history back and varies
what the worked examples demonstrate. It scores the first idea and the checked
program separately to see whether a demonstrated operation carries through.

The [retrospective audit](docs/pressure/audit.md) separates changing a rule from
restoring a familiar design. The [paired resource tasks](docs/pressure/README.md)
test the same starting decoder under relaxed and tight targets. The
[72-job comparison](docs/pressure/results.md) found that several familiar
mechanisms earned different scores depending on which control the agent supplied.

The [harness pilot](docs/harness/README.md) compares the restricted mini-SWE-agent
workflow with the stock Pi CLI, native shell tools and a local evaluator MCP
server on eight paired tasks. It has a dedicated runner and isolated workspaces.

The [P3 selection study](docs/selection/README.md) asks agents to propose and
rank four alternatives before assigning one at random. This separates the
range of ideas from what agents prefer and what they can implement within budget.
The [P3 results](docs/selection/results.md) show little change in the range of
ideas with formalization. All 11 completed fourth choices passed the engineering
checks, and one more session failed before producing a menu.

## Optional shared campaigns

The [five-generation study](docs/lineage.md) adds a private first reading of
the parent, followed by comparison with the inherited register and research
history. Read [what changed across the 12 branches](docs/lineage/results.md),
[compare the mechanisms with prior work](docs/lineage/precedents.md) or
[reproduce the analysis](docs/lineage-review.md).

![Pipeline: agents question an assumption from the box, smoke-test the changed model, and add it to an archive that grows into a tree of models; each wave branches from that tree, and the archive feeds Stages A and B](docs/pipeline.svg)

The `group` condition starts with the same seven rules as C. Each wave consists of
four fresh mini-SWE-agent workers. Each worker conducts a complete research
episode with private drafts. All four see the same frozen archive of earlier waves.
The campaign carries the group's knowledge forward through code, revised rules,
observations and recorded questions. A/B/C remain independent seed experiments.
Rebuild the diagram with XeLaTeX, PyMuPDF and `python docs/build_figure.py`.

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
python -m cspace study review pilot --ordinary pilot-a --transform pilot-b --formalized pilot-c --wave 1 --blind
```

Engineering mode runs CPU checks for validity, tiny synthetic batch
overfit at full context, parameter counts and three synthetic work measurements. Successful candidates
receive `checked`, with no scientific training, dev score, ranking or reflection on
unobserved results. The [review guide](docs/review.md) explains how to use the exported
evidence. For the [first pass](docs/assessment.md), review only
`archive/studies/pilot/wave-001/blind/` and edit its `scores.json`. Replace
`--blind` with `--finalize` to validate the scores and reveal the conditions in
`assessed.json`. Omit both flags for the original unblinded comparison and
optional follow-up assessments in `archive/studies/pilot/wave-001/README.md`.
For one completed campaign use `python -m cspace campaign review pilot-c --wave 1`.
Rerun review after editing the job assessments. It preserves notes and refreshes
the evidence, local literature matches, dates and comparison without model calls.

### Four-worker group on CPU

Initialize a fresh archive. Running two waves spends inference credits for up to
eight jobs. The second wave is the first opportunity to observe inheritance.

```sh
python -m cspace campaign init group-cpu --condition group --evaluation-mode engineering --task data/tinystories
python -m cspace campaign status group-cpu
python -m cspace campaign run group-cpu --waves 2
python -m cspace campaign review group-cpu --wave 2
python -m cspace campaign job group-cpu j002_0 --transcript
```

Three workers start from the seed in wave one. In later CPU waves workers one
and two extend the first two checked main submissions from the previous wave
in slot order. This lets the first worker's lineage continue across waves.
Worker three revisits the least recently expanded remaining branch. If recent
branches failed, fill their slots from that same rotation. The scheduler
reuses a parent only when necessary and uses the seed if none passed. Worker four always
reconstructs from observations with an empty workspace. It must write its own
model and formulation. Explicit retrieval of earlier work is available and logged.

In smoke mode the first slot takes a queued follow-up or challenges the
lowest-loss candidate. The second challenges that candidate, the third expands
a less recently explored branch, and the fourth reconstructs. Any worker may
combine branches. Use `read_candidate` before declaring a donor in
`record_hypothesis.transfers`. The archive distinguishes reads from claimed reuse.
Submit the change type and any revised rules with `submit_experiment`.

`group` defaults to four concurrent jobs, with one evaluator slot. Setting
`--parallel-jobs 1` runs the same assignments serially. For a seed-only control
using the group prompt and tools, add `--independent`. If reusing a pilot JSON
preset, specify `--condition group --shared --parallel-jobs 4` to override its
independent schedule and concurrency.

### Browsing and sharing research history

Run `python -m cspace campaign transcripts --all` to rebuild the local
index at `archive/campaigns/transcripts.md`, or replace `--all` with a
campaign name to export just that campaign. Each completed wave also refreshes
its own campaign's `transcripts/README.md`. Each saved conversation has a
readable text file and the original JSON messages, including prompts, tool
calls and results. These files exclude private reasoning. A manual export
includes finished jobs from partially completed waves and any saved failures.

All four workers in a new shared campaign can look up earlier jobs, including
failures, with `list_history` and page through a conversation with
`read_transcript`. To give workers the same access to another group's history,
link the campaigns at initialization.

```sh
python -m cspace campaign init alpha --condition group --evaluation-mode engineering --task data/tinystories --history-peer beta
python -m cspace campaign init beta --condition group --evaluation-mode engineering --task data/tinystories --history-peer alpha
```

Initialize every group before running any of them. Each group must name all
other members with repeated `--history-peer` flags and use the same task and
evaluation mode. Run one wave per group before advancing any group to the
next wave. The groups can run that wave in parallel. Scheduling and parent
selection stay local to each group.

Workers receive local context at startup. Other groups' results appear only
on request, from a frozen copy of earlier waves. Editing a text export cannot
change that copy. Use the candidate ID returned by `list_history` (for example,
`beta/c_…`) with `read_candidate` before claiming a transfer. The review
records accesses separately from declared transfers. Independent campaigns
stay isolated, and existing campaigns retain their original tools.

### Parallel evolution with optional discussion

Each study creates three linked groups that start from the same decoder code.
Each group receives a different replacement for one of the seven rules. The
depth group can vary computation by position, the memory group can relax
individual addressability across the prefix, and the sharing group can reuse
parameters across depths. The group gets a design constraint and chooses its
own implementation. Earlier campaigns keep their original schedules.

```sh
python -m cspace evolve init solo --task data/tinystories
python -m cspace evolve init talk --task data/tinystories --communication
python -m cspace evolve run solo --through 2
python -m cspace evolve run talk --through 2
python -m cspace evolve review solo
python -m cspace evolve review talk
```

Only the run commands spend inference credits. Each run above schedules
24 jobs. The two runs may execute concurrently. Each study links only
its own groups. `--through` specifies an inclusive wave number, so repeating
the command after success is a no-op. A completed group waits for the other
groups before starting its next wave. Each worker has the same turn and CPU
check limits whether communication is enabled or disabled. The control still
has archive access, inheritance, and independent preliminary sketches.

1. **Development** develops a realization of the group's changed rule.
2. **Transformation** investigates an additional rule change.
3. **Revisitation** reconsiders historical directions. In wave one it
   investigates an objection or overlooked alternative.
4. **Alternative development** starts from the same parent as development.
   It can keep its original idea, simplify, or respond to a gap in the group.

For a new study, add `--open-revision` to `evolve init` to let the transformation
worker remove, replace, narrow, relax, combine or restore inherited rules.
The worker may still challenge an additional rule. Seed assignments and the
other three roles stay unchanged. The option is recorded in the campaign
and review. Existing studies retain their original prompts. See the
[90-proposal literature review](docs/literature/README.md) and
[analysis of problem discovery](docs/literature/problems.md) for motivation
and the limits of comparing separately sampled first waves.

The [matched revision study](docs/revision/README.md) compares both policies
on the same 12 archived parents. Use [revision init, verify, run and review](docs/revision-protocol.md)
to repeat the design with an existing no-discussion study.

For new groups, `evolve init NAME --question-index` gives every role an
on-demand search of earlier questions and sketch concerns. Workers can
optionally record an unresolved question or cite an earlier one without
borrowing code. Use `python -m cspace questions NAME --kind linked` for the
offline record. See the [question histories and retrieval audit](docs/revision/questions.md).

Every job calls `publish_sketch` before `record_hypothesis`. With communication
enabled, workers can request the other sketches once every active worker
has sketched. Each worker can send up to four messages of 2,000 characters
each across two rounds. Addressed messages are visible to the whole group.
`finish_round` delivers a batch of messages. A worker can skip the remaining
rounds by committing. That closes its access to live discussion. Implementation,
checks and results stay private until the next wave. The default run without
`--communication` exposes no peer discussion tools.

`evolve review` builds the study index at `archive/studies/NAME/index.md`,
an evidence file with per-job usage and access logs, and links to the group
discussions, sketches, final proposals, code, and transcripts. Reviews are
offline. Treat reported influence as a claim to inspect. Separate runs sample
fresh sketches and do not replay identical model states.

For the Windows sandbox used in our engineering pilots, add
`--config experiments/evolution-wsl.json` to each init command. This requires
Ubuntu on WSL, Bubblewrap at `/usr/bin/bwrap`, and `CSPACE_WSL_VENV` set to
an absolute WSL virtual environment path containing a non-editable install
of the same project and CPU dependencies. Use a system Python under `/usr`
for that environment. The sandbox mounts the environment, Linux system files
and the task manifest read-only, with a private temporary directory and no
network. The executor checks evaluator version equality. Without this preset
the CLI uses the repository's local subprocess executor.

## Research agent baseline

New `ordinary`, `transform`, `formalized` and `group` campaigns use
[mini-SWE-agent 2.4.6](https://pypi.org/project/mini-swe-agent/2.4.6/) by default.
Each job gets a fresh upstream `DefaultAgent`. The [adapters](cspace/agents/mini.py)
connect it to our prompts, model client and [private workspace](cspace/agents/workspace.py).
The agent chooses its next action within two limits. Each job gets up to **50
model turns** and **5 CPU draft checks** by default. A job can finish early.

1. `inspect_model` reads the assigned starting model or a private draft.
   `profile_model` on `seed` or `parent` gives starting costs without using a
   draft check, including before the proposal. `record_hypothesis` locks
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

There is no Bash tool, file browser or access to other workers' private drafts. The evaluator
executes Python during draft checks as well as final evaluation. Run both on
isolated workers. The local subprocess alone is insufficient for untrusted code.

Set `--max-turns` and `--max-checks` at initialization. Use `--workflow direct
--max-turns 16` for the earlier submission procedure. The choice of loop
(`--harness mini` or `--harness native`) is independent of the workflow.
Existing campaigns retain their frozen settings. For `dag` and `flat`, select
`--harness mini` for autonomous drafting. Omitting both options preserves their
native loop and direct submissions. Check settings with `campaign status`.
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

Only `dag` and `flat` supply the [research dossier](boxes/lm_state_compute_v1.json).
Passing `--box` alone still selects `dag`. Earlier
archives retain their original snapshots. Explicit CLI flags override JSON settings.

## Scientific runs

```
python -m cspace campaign init pilot-dag --condition dag --harness mini --parallel-jobs 4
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
