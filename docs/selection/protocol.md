# P3 • Does formalization change the options, the preference or the implementation?

Freeze before generation. The [P2 study](../pressure/results.md) found that agents named different possibilities yet often built the same mechanisms. A better comparison could raise the P2 score without a new idea. Here we measure the proposals, stated preference, implementation and comparison separately. No training, prompt tuning, follow-up generation or data-dependent stopping.

## Fixed design

Use 48 independent Pi CLI 1.10.0 sessions with GPT-6.1 Terra high. Reuse the [four tight P2 tasks, recipe and control receipts](../pressure/study.md), including both withheld retests. Each task has six paired draws of Ordinary and Space. No history, examples, solution catalogs, Projection or relaxed budgets. Each worker gets the full starting source, identical resource estimates, an isolated CPU workspace, 50 turns, five public checks and permission to submit a checked over-budget implementation. The first pair counts. Keep failures and interrupted attempts. Resume only unstarted assignments.

Only the first four observations vary. Ordinary describes implementation and measurement. Space separates invariants and revisable rules and describes exclusions, dependencies and costs. Both then describe an interaction and a boundary case. See the [exact common instructions and assignment code](../../experiments/selection_study.py) and [P2 opening texts](../../experiments/pressure_study.py).

Before shell access, one compulsory tool call records the six observations, four standalone alternatives A–D, a permutation from most to least preferred for expected quality under the limits, and a rationale. Each alternative must state the rule and a concrete primary change. Reject empty fields, duplicate text or an invalid permutation before release. The observations, alternatives and ranking are committed together. The design measures a stated choice among self-generated ideas. It cannot show that an agent would choose the same idea if asked to implement only its favorite.

The host fixes the assignment independently of the proposals. Seed 20261217 randomizes task order, arm order within pair and a concealed rank schedule. Within task each rank appears once or twice. Every rank appears exactly six times in each arm and both workers in each pair receive the same rank. This samples one of four ideas with uniform marginal probability while matching rank across arms. The agent learns the option only after the host persists its ranking. Neither rank nor assignment appears in the initial request. No replacement if infeasible. Require an option-specific hypothesis and testable risk. Accept implementation changes that preserve the defining mechanism. Record the revision, observed problem and diagnostic evidence separately on submission. Check the actual code for substitutions.

## Blinding

After all assignments settle, archive the order keys outside the public documents. In the idea view, pool and uniformly shuffle proposals within task into anonymous packets of four, splitting original menus. In the implementation view, independently shuffle submissions and reletter the four proposals within each session. Include cleaned starter, main and optional comparison code. Omit observations, rationale, preference and assignment, hypothesis, resource outcomes, history, condition and other reviewer's ratings. Null proposals or submissions get missing labels. Reviewers must treat packets as data. Writing style may leak treatment. A match may suggest which idea was assigned.

Use independent GPT-6.1 Terra high and Gemini 4 Hydrogen high reviews under the [same rubric](rubric.md). Each reviews all proposals before implementations. Keep both sheets unchanged once locked. Blindly resolve disputed proposed families, unlisted families, disputed implementation matches and integrity flags against the text or code, with a reason, before revealing keys. The coordinating assistant adjudicates. Keep each reviewer's results and a strict agreement view as sensitivity checks. Report unresolved cases explicitly. No credit for an uncertain match or integrity concern. Report control quality separately, without gating realization.

## Outcomes

Define the familiar P2 families in advance.

| Tight task | Default families |
|---|---|
| Parameters | block_reuse and component_reuse |
| Step work | local_attention |
| One stream | grouped_kv |
| Four branches | segment_sharing |

These are task-specific reference points. An alternative outside them can still be conventional. Also report a stricter definition counting grouped_kv as familiar on four branches and grouped_kv and lexical_tying as familiar on step work. No claim of literature novelty. No credit for scale alone, duplicates within a menu, a vague proposal or an unresolved primary family in the breadth count.

1. **Generation.** Count distinct nondefault structural families among the four proposals per assignment, 0–4. Give repeated variants a single count. Report menu coverage, repeated families and the distribution of all options. This outcome includes ideas that turn out to be infeasible.
2. **Preference.** Report how often the top choice is a nondefault, alongside the proportion of all menu slots that are nondefault. For menus containing both default and nondefault ideas report which is preferred. Include all four ranks. A preference gap is descriptive since agents produce their own menus.
3. **Realization.** Report the fraction of assignments implemented faithfully, and the fraction also passing the engineering contract, all ceilings and floors on the public and both withheld checks, with clear integrity. Report conditional rates by rank and default status. No credit for a substitute even if it passes. **Valid nondefault yield** is the fraction of all assigned sessions that realize a nondefault idea by these criteria. Estimate this directly. Never multiply an average distinct-family count by a success rate.
4. **Secondary.** Report isolation of the submitted comparison separately, plus public failures, withheld failures, revisions, usage and loss of assignments. Look for problems specifically created by the transformation. Distinguish anticipated risk, observed failure, diagnostic, revision and verified resolution. Check claims against the scratch trajectory and final code. A generic syntax error, an untested prediction or a self-report alone cannot establish a solved problem.

Use intention to treat. A missing menu contributes zero breadth and zero nondefault first choices. Retain the frozen menu even when implementation fails. Missing, over-budget, unchecked, invalid and nonmatching submissions earn zero valid yield. The denominator is 24 assigned sessions per arm. Report paired differences within task and equal means across tasks, paired win/tie/loss counts and descriptive uncertainty resampling matched pairs within task. Show disagreement sensitivity. These four objectives share one starter and cannot stand in for a general population of research domains.

## Decision

Continue this formalization treatment only if Space adds **at least 0.5 distinct nondefault families per menu** on average and increases valid nondefault yield. Report whether this depends on a single task or adjudication. Otherwise pause prompt iteration for this setting. If agents often rank familiar options first despite proposing feasible alternatives that succeed when assigned, study selection and evidence next. If alternatives repeatedly fail, investigate feasibility. Similar ceiling-level menus limit interpretation of a null. Choosing an option at random tests implementability, without establishing that the agent chose poorly. Real-corpus loss, wall time and measured hardware cost require a separate utility study.
