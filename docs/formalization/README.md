# Matched formalization study

Start with the [results and paired examples](results.md) or [read the agents' self-written descriptions](self-formulations.md).

The [prospective protocol](protocol.md) defines the treatments, hypotheses, failure criteria and outcomes. The [blind rubric](blind-rubric.md) gives reviewers the implementation test. The [catalog](../../experiments/formalization-parents.json) maps the 12 exact parent implementations to the supplied rules. Keep the catalog away from reviewers until both sheets are locked.

## Recalculate the results offline

Run from the repository root in the project environment. This path only needs the released ledger and rating sheets. It verifies that each parent has four different conditions with matching implementation and common request hashes. It cannot independently authenticate the original conversations.

```sh
python -m experiments.formalization_review --ledger docs/formalization/cases.tsv docs/formalization/astra.tsv docs/formalization/opus.tsv
```

Each ledger row corresponds to one randomized case. Use the implementation hash to find its readable parent name in the catalog. The common hash includes the job plan, parent files, tool schemas, configuration without the treatment and reconstructed neutral request. The packet hash covers both source programs and recipes. The first two rating files determine binary agreement and Cohen's kappa. For every sheet, the script computes outcomes independently. A paired contrast A−B counts which parents succeeded only in A and only in B, then subtracts the latter from the former. A missing count means zero. Divide by 12 for a rate difference. Mechanism families are reviewer-defined and include all completed implementations.

Join [direction.tsv](direction.tsv) and [intent.tsv](intent.tsv) to [cases.tsv](cases.tsv) on the three-digit case ID. The first adds a post hoc classification using Astra's frozen families, a normalized program-and-recipe digest and an exact seed flag. The second records the main intended change and one supporting item from the initial analysis where available. The item in S states a restriction the child changes. In N, P and R it is enough for an uncertainty to mention the relevant architectural feature. The intent column records a human-readable comparison of the committed operation with the source by the first model reviewer.

## Rebuild the review from the private archive

The original run is `archive/studies/formalization-20261212`. These commands require its private campaign databases and objects. The first checks the configuration and inputs. The second reconstructs blinded packets and the answer key from the same archived shuffle seed. It checks the recorded request and schema, accepted analysis and hypothesis turns, submitted sources against checked drafts, evaluator version and CPU results. Preserve the seed. A different shuffle invalidates existing case numbers.

```sh
python -m cspace formalization verify formalization-20261212
python -m experiments.formalization_review formalization-20261212
```

Give each independent reviewer only the rubric and the `blind/` directory. The two-column source comparison lives in each JSON packet, with the corresponding unified diff alongside. Text identifiers in source can reveal a mechanism even after comment removal. The masking target is treatment assignment. Withhold `key.json`, historical cases, model analyses, controls, outcomes and other ratings. Save each completed sheet before comparing them. Once unlocked, regenerate the paired report and public ledger with this command.

```sh
python -m experiments.formalization_review formalization-20261212 docs/formalization/astra.tsv docs/formalization/opus.tsv --export docs/formalization/cases.tsv
```

The private `outcomes.json` includes rating file digests. The ledger omits transcripts, model reasoning, hypotheses and the shuffle seed. The [test](../../tests/test_formalization.py) exercises the full workflow with 48 scripted workers and synthetic parents.

For this pilot only, `python -m experiments.formalization_returns` prints the exploratory direction file from the archived blind packets, the original baseline and the locked Astra sheet. It uses parsed Python with comments and docstrings removed. Source equality after normalization does not detect every functional equivalence. Each packet digest must agree with the corresponding ledger row.

## Repeat generation

Use the generation revision `a772991`, the locked dependencies, the same task data and the original three `independent-20261212` campaign archives. The prior protocol commit was `b54f1e8`. The generation manifest saves creation time, Git revision, source digests and per-job request digests. Preparation rejects unrelated parents and copies the original snapshots into new archives. The model sees its assigned program and recipe through restricted tools. The model never gets the copied database as a filesystem. Use a **fresh study name** for a replication.

```sh
python -m cspace formalization init replication --source independent-20261212
python -m cspace formalization verify replication
python -m cspace formalization run replication
```

Only the last command spends inference credits. It starts up to 32 jobs at once. Configure the Responses credentials and [Windows WSL sandbox](../../README.md) first. Generation fingerprints include every Python file under `cspace`, the protocol and the catalog. Install the matching evaluator in the Linux sandbox. This pilot used the following common settings.

| Setting | Value |
|---|---|
| Inference | GPT-6.1 Terra, high effort, OpenAI Responses, mini-SWE-agent 2.4.6 |
| Budget per job | 50 turns including planning, up to 5 CPU checks, 128,000 output token ceiling per turn, 256,000 input token compaction threshold |
| Parent task | TinyStories, task hash `31063a4a457c60a2af106a60914726592b9ec09fce6a34cf1e28896155f1cb4d` |
| Sandbox | Three WSL Bubblewrap CPU slots, evaluator `4a023f18eff3c8eb`, no training |
| Prohibited inputs | Parent research notes, feedback from other jobs, root assignments, earlier controls, discussion, archive lookup |

Provider responses and wall-clock scheduling can vary. A replication samples new implementations. To review them, switch back to a revision containing the review script with the same request and evaluator code. Use fresh reviewers and sheets.

The private backups contain both Git bundles and archived state. Restore each bundle to a fresh checkout, then restore `state.zip` at its root. Compare the SHA-256 digests in the accompanying manifest before using the backup. SQLite snapshots were taken through the SQLite backup API. Keep transcripts and task data private.
