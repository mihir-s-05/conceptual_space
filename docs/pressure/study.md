# P1.6 and P2 run guide

The [completed P2 analysis](results.md) covers all 72 assignments, the two
independent reviews and 276 distinct withheld checks.

The [protocol](protocol.md) and [rubric](rubric.md) specify the research question and the scoring rule. This run uses Pi for every attempt. Existing campaigns keep their configured harnesses. The [earlier pilot](../harness/results.md) used a different evaluator and remains separate.

## What changed after the pilot

The [Pi adapter](../../cspace/agents/pi.py) saves partial trajectories during a session. The [runner](../../experiments/harness.py) preserves a submitted job if the session stops during shutdown. A start marker prevents any second attempt. If a job stops before submission, the recovery path records the failure and keeps its evidence. Only unstarted assignments receive new model calls.

Every block contains one Ordinary, one Space and one Projection assignment with matched inputs. The adapter restricts the first request to recording six observations. The tools for investigation become available after that step. All three conditions receive permission to change rules. The [condition prompts](../../experiments/pressure_study.py) vary the six observations. The later hypothesis and final revision are separate records.

The [task builder](../../experiments/pressure_tasks.py) sets a second budget so that shrinking a model or trading unlimited training work for a smaller cache is harder. An over-budget candidate can still be checked and submitted. Two post-submission checks use additional initializations and different synthetic inputs. The serving checks also vary chunk boundaries. No scores from these checks reach the agents.

All four trusted implementations passed the tight public check and both withheld checks. These are feasibility checks on CPU. They establish neither trained quality nor wall-clock savings. The [control records](controls.json) include the exact values and task hashes.

| Tight objective | Feasible implementation | Public measurement | Other budget |
|---|---|---:|---:|
| Parameter count | Reuse two blocks across six visits | 2,655,744 | 23.03 GFLOPs per step |
| Estimated training step work | Narrow residual stream with a projected input embedding and separate output weights | 14.57 GFLOPs | 5,090,304 parameters |
| State for one stream | Reconstruct keys and values from stored activations | 3 MiB | 23.03 GFLOPs per step |
| State for four branches | Share immutable prefix segments | 10.5 MiB | 23.03 GFLOPs per step |

## Runtime and receipts

Use the [pinned Pi and Node setup](../harness/README.md#reproducing-the-setup). Install this evaluator into a separate, non-editable Python 3.12 environment in Ubuntu WSL. For example, from the project root in WSL with the locked dependencies cached, run the following.

```bash
runtime=$(mktemp -d "$HOME/.cspace-p2.XXXXXX")
UV_PROJECT_ENVIRONMENT="$runtime/.venv" uv sync --frozen --offline --python /usr/bin/python3.12 --no-editable
printf '%s\n' "$runtime/.venv"
```

Set `CSPACE_WSL_VENV` in the Windows host to the printed Linux path. Keep the provider key on the host. The local PowerShell helper `runs/p2-env.ps1` selects the study installation on the original workstation. The study directory lives in `archive/studies`. Private task packs, transcripts, provider receipts and the assignment key stay there.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$study = "pressure-20261216"
$py = ".venv/Scripts/python.exe"
& $py -m experiments.pressure_study status $study
```

For the original setup, `experiments.pressure_tasks DESTINATION` built the controls in a separate location. The study's `prepare` command checked the control receipts, created private campaigns and froze the 72 assignments. The manifest digest is `ad3a656c80c12afe8b291e9b806787cbd32428e14dab8eda711be6dd5d7f9abd`. Do not prepare the same study again.

The study's `verify` command checks the manifest and paired inputs when no writer holds the study lock. The paid `run` command starts with one triplet and then batches of up to six. Inspect a stopped batch before resuming. Once the original process is gone and the cause is understood, the same command resumes only unstarted work. Preserve all markers and receipts.

```powershell
& $py -m experiments.pressure_study verify $study
& $py -m experiments.pressure_study run $study
```

## Masking, validation and review

After all 72 assignments settle and generation exits, export once. The [exporter](../../experiments/pressure_review.py) checks the receipts and shuffles full programs. It strips comments and docstrings, and excludes conditions, prompts, scores and histories. A missing submission produces a null packet. Keep the order file private until both reviews and family grouping are locked.

```powershell
& $py -m experiments.pressure_review export $study
```

The next two stages may run concurrently. [Validation](../../experiments/pressure_validation.py) uses the isolated CPU executor to test the frozen programs and any submitted comparisons. It reuses a measurement only for the same bundle and task hash. The paid classifier uses GPT-6.1 Terra high via Responses and reuses grades for identical packets. Both commands retain completed cache entries across interruptions.

```powershell
& $py -m experiments.pressure_validation $study
& $py -m experiments.pressure_review classify $study
```

Separately, give a fresh Gemini 4 Hydrogen reviewer only the rubric and the numbered JSON files and template under `assessment/blind`. Request a UTF-8 tab-separated sheet in template order at `docs/pressure/hydrogen.tsv`. Reviewers read code without executing it. Terra locks its own sheet automatically. Verify the independent sheet and group any unlisted families before revealing outcomes.

```powershell
& $py -m experiments.pressure_review lock $study --rater hydrogen
& $py -m experiments.pressure_analysis $study --group-only
```

If either reviewer used `other`, the second command writes `assessment/clusters-template.tsv` and stops. Fill the rows in order using only the masked programs and locked ratings. Use the same lowercase `other_...` identifier for the same mechanism across cases, with a short code-based reason. Save as `docs/pressure/clusters.tsv` and repeat the grouping command. Preserve the original reviewer sheets. A disagreement between `other` and a listed family remains a disagreement.

## Analysis

After validation and both reviews finish, run the [offline analysis](../../experiments/pressure_analysis.py).

```powershell
& $py -m experiments.pressure_analysis $study
```

- `cases.tsv` retains all assignments. `met` is the public result, `valid` requires three successful engineering checks and `all_met` adds every budget on every check. `primary_only` ignores the other budgets. An optional comparison must pass engineering, even if it exceeds the budgets. The rubric permits a direct seed comparison.
- `cells.tsv` reports 24 groups of three. `qualified` counts attempts while `joint` counts distinct jointly supported mechanism families. The single-reviewer columns and `union` show sensitivity to disagreements. The union can include two alternative labels for one submission. `no_floor` removes only lower bounds, preserving all ceilings.
- `summary.json` reports agreement, usage, failures and equally weighted task contrasts. A gain concentrated in one family calls for checking for a repeated default. Read the actual code for padding, precision changes, control quality and use of the proposed analogy before interpreting the screen.

All resource figures describe the engineering probes. Assessing whether these designs improve prediction requires a separate training comparison.
