# P3 • Idea generation, preference and implementation

[Results](results.md) · [Cases](cases.tsv) · [Summary](summary.json) · [Protocol](protocol.md) · [Blind rubric](rubric.md) · [Study runner](../../experiments/selection_study.py) · [Review](../../experiments/selection_review.py) · [Analysis](../../experiments/selection_analysis.py)

In [P2](../pressure/results.md) ordinary agents and agents describing a conceptual space often built the same designs. In P3 each lists four alternatives, ranks them, then receives one at random to implement. Both members of each pair implement the same rank in their own menus. That lets us examine how frequently a lower-ranked option works even when the agent prefers a familiar solution.

The study has 48 Pi sessions and 192 proposal slots. All four tight resource tasks share the earlier CPU evaluator. Engineering checks cannot measure predictive quality. The protocol fixes the decision before the review. Space must add at least half a distinct family outside the task defaults per menu and increase the fraction of sessions that implement a valid alternative outside those defaults.

## Run record

The private study directory is `archive/studies/selection-20261217`. The prepared assignment manifest has digest `95b43c85f111d3155cdf9ac997d82628394e23b9f7b718a78649ee214dc03f51`. The 12 feasibility receipts match the task and evaluator hashes. Each pair shares the starting bundle, task, user brief, tool schema and plan. The P2 archive and generation files remain unchanged.

Generation paused after 14 attempts. Thirteen submitted. One worker used the full 128,000 output tokens on its first response, then the host reported an invalid-argument I/O error. No tool event, menu, hypothesis or draft was saved for that attempt. The receipt does not establish the cause of the I/O error. All 14 receipts passed the audit. The runner resumed with the 34 untouched assignments under the same manifest. The missing menu contributes four null idea slots and a null implementation. Keep its session in the primary denominators. Check separately whether dropping its entire matched pair changes the interpretation.

Use the [P2 environment](../pressure/study.md#runtime-and-receipts). On the original workstation the following PowerShell setup selects the pinned WSL installation. Use the status command for aggregate counts during generation.

```powershell
. ./runs/p2-env.ps1
$env:GIT_CONFIG_COUNT = '1'
$env:GIT_CONFIG_KEY_0 = 'safe.directory'
$env:GIT_CONFIG_VALUE_0 = 'D:/conceptual_space'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$study = 'selection-20261217'
$py = (Resolve-Path '.venv/Scripts/python.exe').Path
$base = (Resolve-Path "archive/studies/$study").Path
& $py -m experiments.selection_study status $study
```

The original command runs generation and, on success, exports the blind packets. The first pair gates the remaining batches of up to six sessions. The runner records a start marker before each session. If an interruption occurs, check for a live wrapper and runner before taking any action. Inspect any reported error. After the previous process exits, `experiments.selection_study verify` checks the frozen inputs. The same `run` command keeps submitted work, records incomplete starts as failures and attempts only never-started assignments. Preserve every marker and receipt. Generation incurs model usage. Repeating preparation would create a different study.

```powershell
& $py -m experiments.selection_study verify $study
& $py -u -m experiments.selection_study run $study
if ($LASTEXITCODE -eq 0) { & $py -u -m experiments.selection_review export $study }
```

## Independent checks and scoring

Once all assignments settle and export succeeds, run withheld validation and the Terra classifier. They may run concurrently. Both reuse completed cache entries, including after an interruption. The classifier uses GPT-6.1 Terra high and scores the ideas before the code.

```powershell
& $py -u -m experiments.selection_study validate $study
& $py -u -m experiments.selection_review classify $study
```

Give the independent Gemini 4 Hydrogen high reviewer only the rubric and the two templates and numbered packets 001–048 under `assessment/blind/ideas` and `assessment/blind/code`. Complete `docs/selection/hydrogen-ideas.tsv` before reading code, then complete `docs/selection/hydrogen-code.tsv`. Follow both headers exactly. Code letters and idea letters use independent permutations. The model should never execute the supplied code. Keep ratings, private keys, outcome data, submission histories and study conditions hidden from the other reviewer.

```powershell
& $py -m experiments.selection_review lock $study
& $py -m experiments.selection_analysis $study --group-only
```

The first command checks the independent sheets. Terra locks its own sheets. The second checks all four locks and writes `assessment/adjudication-template.tsv` if there are disputes. Resolve these fields using only masked evidence and locked reviews. Keep the original columns and fill resolution and evidence in `docs/selection/adjudication.tsv`. Use the rubric labels and stable lowercase `other_...` identifiers for concrete unlisted families. Reuse each identifier for equivalent mechanisms across cases. Rerun the grouping command to lock the decisions before accessing the order key. Original ratings stay intact.

## Blind review record

Both [Terra](terra-ideas.tsv) and [Hydrogen](hydrogen-ideas.tsv) rated 188 populated proposal slots. They assigned the same family to 163. The 25 disagreements and eight additional unlisted ideas required a decision. The [Terra code sheet](terra-code.tsv) and [Hydrogen code sheet](hydrogen-code.tsv) agree on 159 of 188 proposal-to-code matches and on 182 when distinguishing full implementation from all other answers. The four judgments for one program are related. Only one of them concerns its randomized assignment. Both reviewers agreed on comparison quality and integrity for all 47 submissions.

The [62 masked decisions](adjudication.tsv) were locked before revealing assignments. For six step-work ideas the classification follows the source of the compute savings. Removing or narrowing blocks earns no structural family when a separate output matrix merely restores parameter count. The single-reviewer analyses preserve the alternative interpretation. The rubric allows multiple implementations to match within a single packet. For example, program 030 both projects through a learned cache bottleneck and shares immutable segments across continuations.

The grouping command now uses a separate adjudication file lock so the coordinator can resolve masked fields while the withheld checks run. The final analysis requires both file locks.

## Reconciliation

After both reviews, masked adjudication and all withheld checks are locked, run the offline analysis.

```powershell
& $py -m experiments.selection_analysis $study
```

The analysis reconstructs both packet sets and verifies their digests, the submitted checks and the withheld ledger. The case IDs in `cases.tsv` refer to code packets. The numbered family columns follow preference order, with 1 the first choice. The assigned rank selects one of those columns. A match requires actual implementation of the assigned idea. Valid realization additionally requires passing every budget and check, with clear integrity. The final yield additionally requires a family outside that task's defaults. Comparison quality is reported separately.

The summary includes task counts, reviewer agreement, Space minus Ordinary paired differences and descriptive intervals from 10,000 resamples of paired draws within task. It reports the resolved result, single-reviewer readings, strict agreement and broader default lists. The strict view treats unlisted or disputed fields as uncertain. In a single-reviewer view a grouped unlisted idea uses its stable identifier where available and otherwise remains in a single other category.

The private `evidence` folder indexes each submission's anticipated risk, reported problem, revisions, draft hashes and scratch events by code packet ID. Inspect those events and actual code before calling a problem observed or solved. Keep source, raw proposals, traces, task packs and review keys in the private archive.
