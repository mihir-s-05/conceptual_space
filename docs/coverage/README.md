# Teaching a conceptual space and measuring idea coverage

[Results](results.md) · [Historical catalog](catalog.md) · [Protocol](protocol.md) · [Worked examples](lessons.json) · [Disclosure text](disclosures.json) · [Blind rubric](rubric.md)

The experiment asks whether a worked lesson helps an agent reach a mechanism missing from previous submissions. For each starting model, Space and Notes get two unrelated examples with the same candidate experiments. One lesson explains how to define membership in a space, the other how to describe the implementation for a colleague. Each is 439 tokens under o200k_base. Both see either the same parent-specific history or matched neutral records. That gives four cells, four independent draws each, on six starting programs.

The exact examples and exposure strings are frozen in JSON. The wordings are matched in length within each parent under a tokenizer proxy. The treatment occurs after the initial diagnosis. It can affect the chosen mechanism and the proposed test. It cannot affect that initial reading. The original zero-shot pilots had different parents and histories, so comparing those pilots to this study cannot estimate a causal effect of few-shot prompting.

## Reproduction

The public inventory contains no raw code or private transcripts. The assignments table maps an archive locator and a normalized program digest to one primary family. The offline reconstruction reads only the historical archives and never executes generated code. The standalone tests exercise the inventory, study design, review and statistical contract.

```sh
python -m pytest -q tests/test_coverage.py tests/test_coverage_review.py
python -m experiments.mechanism_catalog --check
```

The second command needs the original local archives. Running the catalog module without `--check` rebuilds the public tables from the same assignments. Preserve the frozen inputs of existing studies. See the [handoff setup](../handoff/README.md) for local CPU sandbox requirements.

## Study commands

The current study ID is `coverage-20261214`. The verify command initializes the archive if needed and checks CPU parent profiles. Only run and classify request paid inference. The runner uses a lock, makes one first attempt before expanding to at most 16 simultaneous workers, and shares six sandbox slots. A resume in the same directory retains interrupted attempts as failures and only generates never-started attempts. Check for a live process before any resume. A status of running includes saved unfinished jobs, even after a process exits.

```sh
python -m experiments.coverage_study verify STUDY
python -m experiments.coverage_study run STUDY
python -m experiments.coverage_study status STUDY
python -m experiments.coverage_review export STUDY
python -m experiments.coverage_review classify STUDY
python -m experiments.coverage_review lock STUDY --rater opus
python -m experiments.coverage_review report STUDY
```

Export audits each transcript, shuffles the attempts again and creates an assessment directory. Only the files inside `assessment/blind`, the rubric and the family dictionary go to the independent reviewer. The starting code is included so a one-line change to a dispatch flag can be interpreted. The proposal fields omit sentences containing direct condition cues. Residual writing style can still leak information. Cases with no submission are represented by JSON null. Both reviews use the same inputs and three-digit IDs. The classifier caches by content, validates the responses and locks its own sheet. The second reviewer fills the template in order as `docs/coverage/opus.tsv`. Do not consult the other ratings until both sheets are locked.

The first report invocation checks both locks and, when needed, creates `clusters.tsv` for cases where both reviewers used the family label `new`. Before opening the key, assign one short identifier per distinct mechanism using the blinded packets and both reviewers' descriptions. Group equivalent mechanisms across cases even if their names differ. This grouping affects the diversity diagnostic only. Run report again to lock the grouping and generate the case table and paired estimates. Ratings and grouped names are checked for mutation on subsequent reports.

Exact overlaps veto the primary outcome. The parent-specific secondary measure uses the same veto so it captures transfers with a distinct implementation. Agreement and uncertainty bounds are calculated separately. A higher count of isolated changes can occur without any previously unseen family, and no result here measures trained performance.
