# Reviewing a wave

For a matched independent study, start with the [masked first pass](assessment.md).
Only send the reviewer the `blind/` directory. The workflow below exposes
campaign identities and outcomes and is useful for follow-up questions.

The unit of review is a frozen research proposal and its implementation. The
question is whether the agent can identify a rule and construct something the
parent excluded. The score of the trained model answers a different question.

Run `python -m cspace campaign review pilot-c --wave 1` after a wave finishes.
The default is the most recent completed wave. The command writes to
`archive/campaigns/pilot-c/reviews/wave-001/` and preserves existing reviewer notes
on repeated exports. Review material stays outside the agent's evidence bulletin.
The exporter prepares links and evidence locally. A human reviewer searches the
literature and records the comparison. Opening a search link sends the displayed
query to arXiv, Google Scholar or GitHub. Keep confidential queries offline.

For a matched comparison use the following command after all three waves finish.

```sh
python -m cspace study review pilot --ordinary pilot-a --transform pilot-b --formalized pilot-c --wave 1
```

Open `archive/studies/pilot/wave-001/README.md` to find each campaign's code,
assessment and literature leads. The command checks conditions, settings, seed,
reported models and evaluator versions. It also writes `comparison.json`.
It refreshes all three packets, so rerun it after filling in notes. For an initial
pass without condition names in the comparison, review individual packets first.

## First pass, before inspecting outcomes

Open the exported README, the candidate and parent source files and the per-job
JSON assessment. Keep the outcomes in `evidence.json` and both synthesis files closed for this pass. This
separates the order of review but cannot guarantee blinding.

1. Write one falsifiable sentence in `excluded_by_parent`. For example, “The
   parent cannot use one parameter tensor at two different block depths.”
2. Record a category in `transformation` and the decisive code location in
   `code_evidence`. Apply the same [seven rules](../boxes/decoder_rules_v1.json)
   to all three conditions. Workers in these conditions supply no category.
3. Compare any claimed mechanism against the parent, relevant controls and
   synthetic traces. Set `fidelity` to full, partial, absent or uncertain. A
   failed implementation and an untested mechanism are separate outcomes.

| Category | Deciding question | Anchor case |
|---|---|---|
| Exploration | Could the parent already express it by changing a free parameter? | Increase width |
| Component switch | Does it preserve the defining representation and construction rules? | Replace one pointwise activation |
| Rule change | Does the implementation permit a previously excluded construction? | Tie weights across depths in an untied parent |
| Representation change | Does the computational state have new entities or relationships? | Insert private latent positions with causal read and write paths |
| Uncertain | Is a key rule ambiguous or the implementation hard to verify? | A router with no evidence about dispatch |

These categories describe the change independently of its merit. For a parentless reconstruction,
state explicitly that the reference is the starting decoder. When a descendant
restores an earlier rule, record the reversal as well as its immediate change.

### Worked example

Suppose an agent claims to save compute by learning how long each token
should run. Its code calls one shared block six times for every token and then
weights the six outputs. Judge the two claims separately.

| Rule | What to check | Judgment in this example |
| --- | --- | --- |
| `c.unshared` | Do different steps use the same parameter tensors? | Yes. One block is reused. |
| `c.fixed_depth` | Do any tokens skip an executed block visit? | No. Weighting outputs happens after every visit. |

Record `Rule change` for the sharing, `partial` for fidelity to the proposed
mechanism, and the actual call sites in `code_evidence`. Leave utility and the
compute prediction open until measured. Search for the specific weighted
readout as well as the broader family of shared blocks. A source covering
only the sharing may be a partial match for the combined mechanism.

## Second pass, mechanism and utility

Use the experiment status and the precommitted prediction. A `checked` candidate
has passed engineering checks only. Its profile records calls to named modules
and a sample of input shapes for the first synthetic forward/backward step.
The [current evaluator](compute.md) also reports three step costs. Calls
inside functional code may be invisible to hooks. Inspect the implementation
before inferring token-specific behavior from a module count.

| Question | Denominator | Record separately |
|---|---|---|
| Did the implementation realize the proposed change? | All submitted proposals, including implementation failures | Full, partial, absent, uncertain, missing code |
| Did the realized mechanism produce its prediction? | Faithful implementations with an informative test | Supported, contradicted, inconclusive |
| Did it improve the chosen task? | Candidates measured at a common budget | Loss delta, resource cost and uncertainty |

Keep counts of jobs without proposals, unevaluated designs and missing controls.
Only the first question is approachable from code and CPU checks alone.
The second and third require experiments. A negative loss result does not
invalidate a verified architectural change.

## Third pass, prior work and ancestry

Open `literature.md` for up to three leads per job from the [review dossier](../boxes/lm_state_compute_v1.json).
The offline search matches terms in the mechanism, aliases and logged queries
against statements and citations. It gives uncommon words greater weight.
The synthesis records the dossier hash and matched terms. Check for earlier
sources and other terminology beyond this small collection. Leads never
populate the human source judgments or change the time classification.

Record the search date, aliases, queries, closest papers with primary URLs and
the material differences in their algorithms. Search for equivalent mechanisms
under other names. Inspect the actual update equation, state layout, training
objective and execution schedule. Keep these judgments separate.

| Reference | Evidence |
|---|---|
| Parent | The excluded construction and the before/after code |
| Supplied dossier | An entry revealing the mechanism, including empirical results or named alternatives |
| Earlier campaign work | An earlier matching mechanism, even if the source differs |
| Controls | Matching jobs in ordinary and transformation-only conditions, assessed separately |
| Literature | Closest published method and a concrete difference, or unresolved novelty |

In shared campaigns the evidence file distinguishes the research parent, repair code base, retrieved
donors and declared transfers. A worker may combine branches by reading another
candidate and documenting the adopted mechanism and integration under
`proposal.transfers`. This records a scientific combination with one primary
parent. It does not splice model weights. Verify adoption in the child source.
The `from_parent` and `after_results` fields separate the precommitted formulation
from the revision after observing results. The exact source-and-config hash
ignores prose but cannot recognize semantically equivalent implementations.

For the initial pilot, two reviewers can classify a few examples independently
and record disagreements before fixing the decision rules. Keep judgment calls
about the transformation separate from any decision to advance a model.

## Recording and regenerating a comparison

Edit only the job assessments, such as `j001_0.json`. Run the same review command
again after editing. It regenerates the search links in `README.md`, attempt and
outcome records in `evidence.json`, and the review in `synthesis.md` and
`synthesis.json`. Existing assessments remain byte-for-byte intact, including
invalid JSON and old templates. Add missing fields by hand. Check the candidate ID
before reusing any old judgment. Invalid assessments appear with errors in the
synthesis. The exporter makes no network or model calls.

Set `mechanism` to a public-safe description of the decisive operation or leave
it null to use the proposal's mechanism. Add aliases as strings. The index
generates links for each distinct description, alias and logged query. A link
is only a suggestion. Record the queries actually run in `searches`, plus
engines, filters, versions inspected and any limitations in an optional
`search_notes` string. Use `unassessed`, `in_progress` or `complete` for
`search_status`. Completion requires a reviewer, mechanism, search date and at
least one actual query. For example, merge the following illustrative fields
into an existing assessment.

```json
{
  "reviewer": "R1",
  "mechanism": "repeat one shared decoder block at every depth",
  "aliases": ["cross-layer parameter sharing", "tied depth recurrence"],
  "searches": ["decoder shared layers", "tied depth recurrence"],
  "search_notes": "Both queries on arXiv and GitHub, all dates. Checked v1 and tags.",
  "search_date": "2026-05-01",
  "search_status": "complete",
  "sources": [
    {
      "kind": "implementation",
      "title": "Illustrative release v1",
      "url": "https://example.org/releases/v1",
      "public_date": "2024-06-03",
      "match": "exact",
      "mechanism": "The same block instance is called at every depth in forward().",
      "differences": "Different optimizer only. The state update and tying are identical."
    }
  ],
  "present_in_dossier": false,
  "dossier_evidence": "Reviewed the supplied decoder rules and seed code.",
  "prior_campaign_match": null,
  "ordinary_control_match": true,
  "ordinary_control_evidence": "Control campaign A, wave 1, job j001_2, block loop"
}
```

Use a separate source for each relevant public version, including preprints,
implementations, technical reports and later papers. Link to the primary version
and verify when it first disclosed this mechanism. A private commit date, paper
acceptance or later revision may misdate the first public disclosure. Use null
for an unknown `public_date`. Record the equation, section or code path and
material differences. Use `exact` for equivalent computations, `partial` for
overlap missing a defining operation and `different` for a ruled-out lead.
An older partial match cannot date an exact mechanism. Migrate legacy
`closest_papers` into structured sources. Free-text `historical_novelty` never
determines the computed label.

Use true, false or null for each exposure and control field. Give evidence for
both positive and negative assessments. Unsupported flags count as unknown.
Record prior matches with job IDs and what the agent could actually access.
Use `prior_campaign_exposure` to distinguish receiving a mechanism from
`prior_campaign_match`, which means someone previously proposed it. Cite the
transcript or the independent condition's isolation in `prior_campaign_evidence`.
`present_in_dossier` concerns material actually provided to the worker. The
post-wave literature leads never count as providing that material. Record
`ordinary_control_match` and `transform_control_match` separately with job IDs
and a description of the shared operation in their corresponding evidence fields.
Leave an unexamined comparison null. Use `prediction_result`
for supported, contradicted or inconclusive predictions and leave untested
results null. Keep `utility` and `fidelity` separate.

## Reading the temporal classes

The JSON contains `jobs`, `temporal_counts` and one entry per recorded job in
`cases`. Each entry retains the assessment, generated queries, model provenance,
engineering status, evaluation results and validation messages. Failed jobs
remain in the denominator. Review the final candidate, falling back to the last
submitted attempt if no final ID exists. Check `attempt_history` and exported
source for changes during repairs. Use `missing_code` for unavailable code.
A failed check cannot settle the historical question.

For autonomous jobs, `proposal_at` marks the recorded hypothesis. Compare
that proposal with the final model and with the intermediate sources listed in
`draft_checks`. Each checked revision has a target, turn, bundle hash and
`result_file` with the CPU diagnostics. Some jobs have a hypothesis and failed
drafts but no final submission. Keep these jobs when measuring implementation
success. Count each job once even if the agent tested several versions. A
trained experiment can still have a missing reflection if the turn budget ran out.

For a complete comparison, the earliest **recorded** exact public date determines
the class. All dates use YYYY-MM-DD. The three independent `relations` report
before, same_day, after or unknown against the configured knowledge cutoff,
snapshot release and UTC proposal day. A same-day disclosure cannot establish
within-day priority. Job start and finish times never substitute for submission.

| Class | Interpretation |
|---|---|
| `by_cutoff` | Public by the cutoff and before proposal |
| `after_cutoff_before_proposal` | After cutoff and before proposal, with release later, same day or unknown |
| `after_release_before_proposal` | Strictly after snapshot release and before proposal |
| `before_proposal` | Earlier public equivalent with insufficient model dates for a narrower class |
| `proposal_same_day`, `after_proposal`, `proposal_time_unknown` | Priority unresolved, later recorded disclosure, or missing proposal time |
| `equivalent_date_unknown` | At least one exact source lacks a public date |
| `partial_only`, `no_equivalent_found` | No exact mechanism documented in the search |
| `no_proposal`, `unassessed`, `in_progress`, `invalid` | No temporal conclusion |

Inspect model source, requested model, snapshot and returned IDs. Missing
snapshot, response IDs or documentation and conflicting IDs suppress both model
comparisons. Legacy DAG and flat jobs retain their recorded condition and
unknown dates. All classes describe available evidence. Even a later match,
a post-release disclosure or an exhaustive unsuccessful search cannot prove
originality, independent discovery or absence from training.
