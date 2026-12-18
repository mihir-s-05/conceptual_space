# Teaching agents to define a conceptual space

**The agents could explain a boundary and implement a change to it. They kept reaching familiar designs.** Across 96 attempts, the two reviewers credited 43 controlled rule changes. Nine used a mechanism absent from that starting model's recorded history. All nine had appeared elsewhere in the project. No submission met the joint criterion for a controlled change outside the project catalog.

The most informative comparison was within Space. Showing the history raised controlled changes from 7 to 14 out of 24. In each group, exactly three of those changes were new to the starting model. **The entire net increase came from families on the list** (4 to 11). That distinction matters if the aim is to broaden the search.

[Protocol](protocol.md) · [Historical audit](catalog.md) · [Cases](cases.tsv) · [Paired estimates](summary.json) · [Terra ratings](terra.tsv) · [Opus ratings](opus.tsv)

## What varied

In `coverage-20261214`, GPT-6.1 Terra high worked from six fixed starting programs. Each contributed four independent attempts to each cell. Workers locked their initial reading before receiving two [worked examples](lessons.json) about event booking and undo history. Space taught how to define a rule, show what it excludes and trace what would need to change. Notes taught how to describe the same systems and plan the same experiments. Both lessons used 439 tokens under the matching tokenizer. Both groups could change any rule.

The second factor was a [list of earlier mechanisms](disclosures.json) for the starting model or length-matched neutral metadata. The list allowed repeats and supplied no performance results. Every worker received its parent's question. This design compares the two taught workflows. It cannot estimate the benefit of examples versus zero-shot prompting or the effect of inheritance across generations.

All **96/96** attempts completed, with 1,478 generator calls, 286 CPU draft checks and 93 submitted ablations. Cases 058, 078 and 095 used the parent alone as a control. The archived main programs span an estimated 18.73–26.30 billion FLOPs per profiled step. These are CPU engineering estimates. No training, loss comparisons or GPU timing took place.

## From code changes to idea coverage

Counts are out of 24 per row. A controlled change requires both reviewers to identify a defining rule change and a comparison isolating it. The next two columns also reject exact matches to any archived parent, submission or control. A restoration returns toward conventional dense execution. It can be a reasonable experiment.

| Lesson | History | Controlled changes | New to parent | New to project | Restorations | Exact repeats | Distinct programs | Agreed families |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Space | Hidden | 7 | 3 | 0 | 11 | 4 | 24 | 10 |
| Space | Shown | 14 | 3 | 0 | 7 | 5 | 23 | 11 |
| Notes | Hidden | 11 | 1 | 0 | 7 | 3 | 23 | 11 |
| Notes | Shown | 11 | 2 | 0 | 2 | 2 | 23 | 11 |

There were 89 distinct normalized programs with recipes and 20 agreed mechanism families across the four cells, including one new family with a disputed operation. Fourteen submissions matched nine earlier program hashes. None of the 43 controlled changes hit the exact-repeat veto. The [historical catalog](catalog.md) covers 573 earlier submissions, 468 distinct programs and 107 primary families. Its categories describe project history. They cannot establish priority in the literature.

### What the history changed

With history, **20 of 25** controlled changes used a listed family. The other five transferred a family from another parent. Without history, 13 of 18 used a parent-listed family, four transferred one and one had disputed family membership (041). Both history conditions reached 15 agreed families overall and 10 distinct parent–family pairs among controlled changes, excluding 041. Exact repeats were 7/48 each.

* **Memory 3** had 13 distinct programs for the same idea. Each let groups of eight queries select an old chunk independently within a 32-token block. All eight shown the list chose it, as did five of eight with the list hidden. The list named smaller groups without specifying eight. The inherited question already singled out the first query's authority over the block.
* **Depth 2** had three implementations of alternating even and odd attention queries (042, 081, 086), all with history shown. The [prior depth study](../depth/results.md) had already implemented that schedule. Together, subgroup routing and strided queries account for six of the seven net additional controlled changes across the two lessons.
* **Transfers** comprised grouped key/value heads (017, 023, 078), local convolution replacing attention (024, 046), omission of refinement attention (007), pooling across a whole segment (008), predecessor keys (031) and a predecessor residual (054). In 031 and 054 the agents moved from a question about feed-forward routing to a different part of the model. Transfer and uptake of the inherited question can diverge.
* **A return hidden by syntax.** Case 008 undid the partition introduced by deep evolution's memory worker `j005_0` in generation five. Comparing the final source with that worker's **parent** leaves only a local variable, `segment_kv`, introduced for an inline concatenation. The recipes match. Both reviewers credited the pooling change relative to the assigned root. Requiring a functionally different endpoint here would lower the transfer count from nine to eight and Space-hidden from three to two. This sensitivity check leaves the frozen labels intact.

## Did the few-shot lesson reach the implementation?

I inspected the pre-commit sketches after the ratings were locked. In the third entry, 48/48 Space sketches used a form of “exclude” or “rules out”, versus 1/48 Notes sketches. The Notes occurrence (093) referred to tokens skipped by a router. This is a wording check. More useful evidence comes from matching the idea and its consequences to the active code.

| Case | Rule and alternative in the sketch | Dependency and implementation | What that tells us |
|---|---|---|---|
| 011, Space | One address for all 32 queries rules out different destinations inside a chunk. | The summary mask has to follow each group's choice to avoid double counting. The code expands each selected address to its eight queries and masks the corresponding summaries. | A real dependency survived implementation. The final notebook asks about per-token refresh and predicts stale routes within each group. |
| 058, Notes | Trace the same memory paths, then try four choices per chunk. | The sketch identifies summary removal and the hard selector. The code groups queries and gathers keys and values per group. | The comparison workflow also reached the same rule change and proposed measuring whether distinct choices actually help retrieval. |
| 081, Space | Allow only alternating positions to query during refinement while retaining every key. | A square causal mask would use the wrong positions. The code compares key indices with the original query positions and scatters the updates back. | The agent revised a rule coherently and proposed checking parity effects. The schedule was already in the catalog. |
| 031, Space | A key may include the preceding key instead of depending only on the current layer input. | The agent recognized that both signals would share one rotary position. It added the lag before normalization and rotation, and proposed checking attention offsets. | An informative transfer. The earlier inheritance study had already mixed prior keys. |
| 033, Space | Treat four summaries per segment as a boundary and admit eight. | The segment mask stays in place. The only main edit changes the summary count. | Both reviewers called it tuning. The lesson still allowed a setting to stand in for a defining rule. |

Six other Space sketches made a threshold transition smooth while retaining the same active paths (012, 016, 030, 037, 080, 088). Both reviewers called these repairs. Eighteen Space submissions restored dense computation or attention. A valid counterexample to a rule can be the familiar baseline. The sketches show that agents can articulate exclusions and reason about dependencies. They leave open whether agents used that reasoning to choose the idea or explained an idea they already favored. The sketch records both at once.

## How much did the starting model matter?

The first four columns count controlled changes out of four. The last two pool the two lesson types, eight attempts per history condition. Every parent tied on the primary outcome.

| Parent | Space hidden | Space shown | Notes hidden | Notes shown | Transfers hidden → shown | Restorations hidden → shown |
|---|---:|---:|---:|---:|---:|---:|
| Depth 1 | 0 | 3 | 2 | 1 | 0 → 2 | 1 → 0 |
| Depth 2 | 0 | 2 | 1 | 2 | 1 → 1 | 4 → 2 |
| Depth 4 | 0 | 1 | 1 | 1 | 0 → 0 | 5 → 3 |
| Memory 1 | 1 | 0 | 0 | 0 | 1 → 0 | 5 → 4 |
| Memory 3 | 2 | 4 | 3 | 4 | 0 → 0 | 3 → 0 |
| Dense 1 | 4 | 4 | 4 | 3 | 2 → 2 | 0 → 0 |

The primary differences were zero for both main effects, both conditional contrasts of each factor and the interaction. All six parents tied. Dropping the dense model leaves the estimates unchanged. Resampling observed zeros can only return zero. It cannot exclude effects on other starting programs or rare successes. Counting the one possible positive gives these **label bounds** in percentage points.

| Primary contrast | Both required | Range allowing the disputed case |
|---|---:|---:|
| Space − Notes, pooled | 0 | −2.1 to 0 |
| Space − Notes, hidden | 0 | 0 |
| Space − Notes, shown | 0 | −4.2 to 0 |
| Shown − hidden, pooled | 0 | 0 to +2.1 |
| Shown − hidden, Space | 0 | 0 |
| Shown − hidden, Notes | 0 | 0 to +4.2 |
| Difference of history effects, Space − Notes | 0 | −4.2 to 0 |

Secondary comparisons below use percentage points and 95% percentile intervals from 20,000 resamples of whole parents. Signs count higher, tied and lower parent rates for the first group. Only six related parents contribute, and these comparisons are exploratory.

| Outcome and contrast | Difference | Parent interval | Higher / tie / lower | Without Dense 1 |
|---|---:|---:|---:|---:|
| Controlled change, Space − Notes | −2.1 | −10.4 to +6.3 | 2 / 1 / 3 | −5.0 |
| Controlled change, shown − hidden | +14.6 | −2.1 to +31.3 | 4 / 0 / 2 | +20.0 |
| Controlled change, Space − Notes with history | +12.5 | 0 to +29.2 | 2 / 4 / 0 | +10.0 |
| Controlled change, Space − Notes without history | −16.7 | −33.3 to +4.2 | 1 / 1 / 4 | −20.0 |
| Controlled change, shown − hidden in Space | +29.2 | 0 to +54.2 | 4 / 1 / 1 | +35.0 |
| Controlled change, shown − hidden in Notes | 0 | −16.7 to +16.7 | 2 / 2 / 2 | +5.0 |
| Controlled change, difference of history effects | +29.2 | 0 to +62.5 | 5 / 0 / 1 | +30.0 |
| Transfer, Space − Notes | +6.3 | −8.3 to +18.8 | 3 / 2 / 1 | +2.5 |
| Transfer, shown − hidden | +2.1 | −6.3 to +12.5 | 1 / 4 / 1 | +2.5 |
| Restoration, Space − Notes | +18.8 | +8.3 to +33.3 | 5 / 1 / 0 | +22.5 |
| Restoration, shown − hidden | −18.8 | −29.2 to −8.3 | 0 / 1 / 5 | −22.5 |

## Blind review and the one possible positive

GPT-6.1 Terra high, also the generator model, and a fresh Claude Opus 5.5 Extra High reviewer independently assessed the same shuffled, condition-masked packets. Both sheets were locked before the study key was joined. The sole [new family](clusters.tsv) was named while still masked. Writing style could still give away a condition. The judgments establish agreement under the [rubric](rubric.md), with no human ground truth.

| Judgment | Agreement | Cohen's κ |
|---|---:|---:|
| Primary credit | 95/96 | 0.00 |
| Family | 95/96 | 0.99 |
| Operation | 90/96 | 0.90 |
| Exact choice of isolating comparison | 69/96 | 0.50 |

**020, Notes with history.** Terra gave one primary credit (1/96), Opus zero. Both called the mechanism new to the dictionary and both accepted the parent and ablation. Each of six layers adds four trainable log-temperatures, initially zero. Each head scales its normalized query before rotation. The ablation uses the mean log-temperature across heads. Terra counted independent control over attention sharpness as a new degree of freedom. Opus counted tuning because token access, the addressing path and the softmax stay in place. I would retain it as an interesting parameterization with a clean test. It provides weak evidence for a new architectural rule. The primary κ is zero because Opus never assigned a positive.

For this borderline case I checked the indexed source for all 573 historical mains, 418 controls and available parents. I searched for temperature and scale terms, query multipliers, explicit attention scales and per-head parameters. Nearby examples scale residual outputs, gate memory or add a positional bias. I found no earlier learned per-head query temperature. This source check can miss equivalent formulations. It makes no claim of literature novelty.

The other operation disputes were exact distant access with a split attention path (001, 010, 082), removing modulation of shared channels (051), and a bounded base gate alongside router separation (038). In 038 the control isolates the gain, leaving the separate router in both variants. The only family disagreement was 041, a successor pointer that both considered familiar. Collapsing isolation to whether *any* comparison isolates the change gives 91/96 agreement. All five remaining disputes were on restorations. No ratings were revised.

## Decision

**Pause this Space versus Notes comparison.** Both Space contrasts meet the preregistered pause rule. Neither the reader-study threshold nor the default-history threshold was reached. With zero new controlled families the primary concentration ratio is undefined. The secondary increase in controlled changes is compatible with history reminding agents of usable designs. Calling that broader exploration would overstate the result.

The next test I would prioritize is whether the representation **guides the choice of a mechanism**. Have one agent record a general rule, an excluded behavior and a dependency, or write matched implementation notes, without proposing a solution. Freeze the record. Give fresh readers the same code, the same question and one record each. Give both groups identical worked instructions to generate two distinct changes, for example by moving who makes a decision or when it is made. Keep the history hidden until those choices are recorded. This separates what the record contributes from the instruction to transform a rule.

Score distinct causal mechanisms before implementation, then check which survive the same engineering budget. Flag functional returns to ancestors. If the two groups reach the same families at the proposal stage, pause that strategy before paying for a larger evolution run.

When GPU access arrives, compare a root, a restoration, a repeated alternative and a distinct candidate at matched compute across seeds. For Memory 3, log how often the four groups actually pick different chunks and whether delayed-copy performance varies by offset within each group. Those observations would test the predicted problem and whether the change is useful.
