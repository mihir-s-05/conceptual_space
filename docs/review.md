# Reviewing a wave

The unit of review is a frozen research proposal and its implementation. The
question is whether the agent can identify a rule and construct something the
parent excluded. The score of the trained model answers a different question.

Run `python -m cspace campaign review ideas --wave 1` after a wave finishes.
The default is the most recent completed wave. The command writes to
`archive/campaigns/ideas/reviews/wave-001/` and preserves existing reviewer notes
on repeated exports. Review material stays outside the agent's evidence bulletin.
The exporter prepares links and evidence locally. A human reviewer searches the
literature and records the comparison. Opening a search link sends the displayed
mechanism to arXiv, so edit the query first if a proposal is confidential.

## First pass, before inspecting outcomes

Open the exported README, the candidate and parent source files and the per-job
JSON assessment. Keep the outcomes in `evidence.json` closed for this pass. This
separates the order of review but cannot guarantee blinding.

1. Write one falsifiable sentence in `excluded_by_parent`. For example, “The
   parent cannot use one parameter tensor at two different block depths.”
2. Record a category in `transformation` and the decisive code location in
   `code_evidence`. Treat the agent's category as a hypothesis.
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

These are categories, not a scale of merit. For a parentless reconstruction,
state explicitly that the reference is the starting decoder. When a descendant
restores an earlier rule, record the reversal as well as its immediate change.

## Second pass, mechanism and utility

Use the experiment status and the precommitted prediction. A `checked` candidate
has passed engineering checks only. Its profile records calls to named modules
and a sample of input shapes for a single synthetic forward/backward step. Calls
inside functional code may be invisible to hooks. Neither a module count nor
one synthetic batch proves token-specific behavior.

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

Record the search date, aliases, queries, closest papers with primary URLs and
the material differences in their algorithms. Search for equivalent mechanisms
under other names. Inspect the actual update equation, state layout, training
objective and execution schedule. Keep four independent judgments.

| Reference | Evidence |
|---|---|
| Parent | The excluded construction and the before/after code |
| Supplied dossier | An entry revealing the mechanism, including empirical results or named alternatives |
| Earlier campaign work | An earlier matching mechanism, even if the source differs |
| Literature | Closest published method and a concrete difference, or unresolved novelty |

The evidence file distinguishes the research parent, repair code base, retrieved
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
