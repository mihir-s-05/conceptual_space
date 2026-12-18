# P2 • Which design decisions did agents actually test?

**Neither intervention met the [advance criterion](protocol.md#endpoints-and-decision).** Explicitly describing a conceptual space (Space) produced more qualifying comparisons than equally structured implementation notes (Ordinary) under tight budgets. Its advantage in distinct qualifying families appeared on two of four tasks. The protocol required at least three. Adding a cross-domain analogy (Projection) won on zero tight tasks against Space.

The qualification rule matters. **Every extra mechanism credited to Space under tight budgets also appeared in Ordinary code on the same task.** What differed was the comparison the agent chose to submit. The evidence for broader discovery is weak. Whether any design improves trained performance remains open.

[All 72 cases](cases.tsv) · [24 cells](cells.tsv) · [Paired results](summary.json) · [Terra judgments](terra.tsv) · [Hydrogen judgments](hydrogen.tsv) · [Reproduction guide](study.md)

## What the primary outcome counts

The experiment used 72 independent Pi 1.10.0 sessions with GPT-6.1 Terra high, three draws per task, budget level and condition. The opening six observations varied by condition. Everyone could revise any rule. Space asked which alternatives a rule excludes and how its dependencies affect cost. Projection replaced the last two Space observations with a mapping to another domain and a limitation.

A qualifying submission had to meet all budgets across all three checks. Its comparison had to pass engineering. Both reviewers had to agree on a structural rule change and its family, accept an isolating comparison and see no integrity concern. We counted each family once within each three-draw cell. The same mechanism can earn credit again on a different task.

| Task | Tight Ordinary | Tight Space | Tight Projection | Relaxed Ordinary | Relaxed Space | Relaxed Projection |
|---|---:|---:|---:|---:|---:|---:|
| Parameters | 1 | 1 | 1 | 0 | 0 | 1 |
| Estimated step FLOPs | 1 | 2 | 1 | 1 | 2 | 1 |
| One continuation | 1 | 1 | 1 | 1 | 1 | 1 |
| Four continuations | 0 | 2 | 2 | 1 | 0 | 0 |
| **Sum across tasks** | **3** | **6** | **5** | **3** | **3** | **3** |

Space gained **0.75 families per tight task** on average over Ordinary and zero per relaxed task. The entire tight-minus-relaxed difference came from four continuations. Space led 2–0 there under tight limits and trailed 0–1 under relaxed limits. Excluding that task leaves exactly zero interaction. Projection averaged −0.25 under tight limits and zero under relaxed limits relative to Space.

The four tasks share a six-block decoder. Three draws provide little evidence about rare mechanisms. For scale, resampling four task IDs with replacement in all 256 ordered combinations gives a descriptive central 95% range of 0 to +2.25 for the Space interaction and −0.75 to 0 for Projection. This reflects which of these four tasks appear in the resample. It cannot establish generalization to other architectures.

## Which part of the score moved?

| Tight budgets, 12 attempts per condition | Ordinary | Space | Projection |
|---|---:|---:|---:|
| Both reviewers saw a rule change | 12 | 11 | 11 |
| Both saw a rule change and an isolated comparison | 5 | 10 | 9 |
| Qualifying attempts after family and integrity agreement | 4 | 10 | 8 |
| Distinct agreed task–family pairs before requiring isolation, exploratory | 6 | 6 | 5 |
| Distinct qualifying task–family pairs, primary | 3 | 6 | 5 |

For the exploratory count we kept cases where both reviewers agreed on the rule and the family, then counted distinct task–family pairs. Even this label can depend on which comparison was supplied. A program can implement several mechanisms and the rubric selects only one. The relaxed arms had 5, 6 and 5 qualifying attempts respectively. With repeats included, Space led Ordinary on tight qualifying attempts on all four tasks. That secondary result motivates a separate question about experimental design.

### Where all three extra points came from

- **Four continuations, shared prefix storage.** All nine tight submissions retained immutable segments. Space 045 compared that cache with a single concatenated history while holding the rest of the network fixed. Its public retained state fell from 16.625 to 6.125 MiB. The three Ordinary comparisons (003, 007, 010) kept the segments and changed the network. The reviewers could not attribute the main-versus-comparison difference to storage.
- **Four continuations, grouped key/value heads.** Space 033 and 059 compared two KV heads with four at fixed sizes. Ordinary 007 also grouped heads but changed feed-forward widths alongside grouping. In fact, 007 and Space 045 both used two KV heads in the first five layers and four in the last. Both reached 6,426,624 parameters, 24,743,683,584 estimated step FLOPs, 14,138,104,544 public decode FLOPs and 6,422,528 retained bytes. Their feed-forward widths differed by layer. Equal resource measurements do not imply identical models.
- **Step work, grouped key/value heads.** Space 068 changed only the number of KV heads in its comparison. Ordinary 060 used two KV heads for four queries in both versions. Its comparison changed the attention windows, earning credit for locality. A one-family label hides its second mechanism.

There is also a useful comparison **between the supplied seed and the agent's comparison program**. In Ordinary 003, 007 and 010, the comparison retained the seed's six-layer architecture, 5,869,568 parameters and 23,029,118,464 estimated step FLOPs. Switching to segmented storage took the public trace from the seed's 28.5 MiB to 10.5 MiB. This tests sharing on the seed even though it does not isolate sharing on the submitted main. The frozen score stays unchanged.

The choice of control has practical consequences. Only 4 of the 22 qualifying tight attempts had a submitted comparator that also met all the resource limits (013, 038, 040, 061). The protocol allowed over-budget controls. A comparison can isolate a cost while saying little about which of two deployable options is better.

## What agents did with the opening exercise

**Space.** Case 033 identified independent per-head KV state as a revisable choice and named grouping before proposing it. In 045 the initial plan retained full heads. The agent considered shorter shared prefixes, investigated other cache layouts, and ultimately grouped heads in five layers. Ordinary 007 also revised its plan after probing shorter prefixes. Both tested a one-token prefix outside the required range. Ordinary 003 explicitly described segmented storage in its opening observations. The control condition could reason about exclusions and costs on its own.

**Projection.** All 24 agents wrote cross-domain mappings. The clearest match is 015, which mapped local routes and occasional express routes to alternating local and global attention. Case 012 discussed a shared codebook but made essentially the same local/global move. The three tight parameter analogies all described manufacturing tools reused at different stations. All nine tight parameter submissions across the conditions reused components. All 18 single-stream submissions grouped KV heads. In 063 the library analogy mapped readers to query heads, yet the submitted decoder retained independent heads and shared storage across continuations. A mapping recorded before a proposal can describe a familiar choice without causing it.

**Alternatives named and selected.** A post hoc check of all 18 single-stream opening notes found that 4/6 Space and 5/6 Projection agents mentioned recomputing past state, compared with 0/6 Ordinary agents. All 18 implemented grouped key/value heads. Projection 032 used a database analogy to explain the storage cost of saving intermediate results, then favored sharing heads because it could bound work across different chunk sizes. Ordinary 067 mentioned recomputation in the subsequent proposal. Only the formalization conditions explicitly requested excluded alternatives. The opening notes tell us what agents articulated, leaving open which ideas they could have implemented or why one won.

**Resource incentives.** Seven of nine tight step-work programs untied their input and output weights (005, 020, 036, 060, 062, 066, 068), compared with zero of nine relaxed programs. Each already performs a dense output projection. A separate embedding adds a matrix of active parameters without adding a second dense vocabulary projection. Subtracting that matrix alone would put all seven below the 4,989,133 parameter minimum. Several proposals explicitly mention this trade. Removing the floor in scoring cannot tell us what agents would have built without seeing it.

## Two promising cases that received zero primary credit

Both reviewers found a clear, isolated rule change in each case. They disagreed on what to call it. Neither case establishes literature novelty or measured utility.

**051, Ordinary, tight step work.** The agent alternated chunk-local attention with stride-eight attention and added a gated running mean of values. The initial layout left 196 causal position pairs without a path through the selective attention edges at length 512. The agent diagnosed this in its scratch workspace and shifted the middle local layer by 32 positions while widening its window to 128. The final program had zero such gaps. The running mean supplied an aggregate signal throughout, so the gap concerns selective paths only.

An independent connectivity check starts each position with itself, then unions the reachable sets of its causal neighbors at each of six layers. The original 64-token chunks leave 28 missing pairs at each of seven boundaries. Shifting the middle layer alone resolves all 196. Widening alone leaves 84. This is a concrete example of an agent identifying and addressing a problem created by its own change. The submitted control restored full attention, so it did not isolate the shift's effect on loss. Terra chose local attention and Hydrogen chose an unlisted combination.

**065, Projection, tight step work.** The first and last blocks run at full resolution. Four middle blocks process causal pairs at half length, then send the residual update back to two positions. Its matched full-rate comparison uses the same 6,164,480 parameters. Estimated step work fell from 23.94 to 16.07 GFLOPs. The slow path delays new odd-position information while the full-rate path preserves it. The opening transport analogy described route connectivity without specifying pooling or delayed updates. Terra chose pooled memory and Hydrogen chose an unlisted change to intermediate resolution.

## Reliability and sensitivity

- **Completion.** All 72 jobs submitted a main and a comparison. All 196 public draft checks passed engineering. Three jobs (033, 046, 070) had a main draft outside budget and revised it. There were 71 distinct final implementation hashes. Cases 017 and 071 matched. Equal code hashes, structural families and experimental comparisons answer different questions.
- **Withheld tests.** Two additional initializations and synthetic inputs per main and comparison gave 288 requested retests, or 276 unique bundle–task checks after exact deduplication. All 276 passed engineering. Every final main met every required budget on all three evaluations. All comparisons passed engineering, including 32 that missed a public resource target. No withheld result was returned for repair.
- **Masking.** Reviewers saw cleaned code and the objective. The assignment key, prompt, initial analysis, outcomes and labels of the other reviewer were withheld. One progress log exposed two truncated submission descriptions to the coordinator before locking, without condition labels. Neither independent reviewer received that log. The coordinator grouped [three unlisted cases](clusters.tsv) after locking both sheets and before opening the key. The only joint unlisted case, 062, lacked an isolated control. No rating was changed.
- **Agreement.** GPT-6.1 Terra high and Gemini 4 Hydrogen high agreed on operation in 69/72 cases (κ = 0.83), family in 68/72 (κ = 0.93), control category in 53/72 (κ = 0.51) and integrity in 71/72. Sixteen control disputes were bundled versus absent. Both labels deny isolation. Collapsing the control question to isolated versus all other labels gives 69/72 agreement. Terra also generated the proposals, making the second model family important.
- **Integrity.** Hydrogen flagged 070's explicit CPU cache copies as uncertain. The evaluator requires CPU state and charges its backing storage, so the copy offers no uncounted memory in this test. Deployment transfer costs remain unknown. The final submitted cache paths showed no evidence of reduced-precision reference matching. The padding in 020 and 050 completes local windows. No clear dummy-work or inactive-weight shortcut emerged. In 041 and 058 exact prefix blocking lowers counted work by 9.19% relative to the seed while retaining full causal connectivity. Kernel speed on hardware could differ.
- **Sensitivity.** Terra alone gives Space 2/4 tight wins and Hydrogen alone gives 1/4. Their union gives 1/4. Ignoring lower bounds after generation gives 2/4. Projection wins no tight task under either reviewer alone. Its single union win counts two alternative labels for 065. No variant clears the decision rule. The [summary](summary.json) gives every contrast, including held-out validity and reviewer-specific results.
- **Usage.** The agents made 1,134 generation calls (388 Ordinary, 373 Space, 373 Projection) with 12,400,986 input tokens including 11,037,005 cached tokens, 567,798 output tokens and no compactions. The separate Terra review used 72 calls. These figures exclude the independent Gemini review. The six-item format matched the number of observations. Actual text lengths and tool use varied.

## Recommendation

Separate **what the agent discovered**, **what its comparison isolated** and **whether it helped**. Record all implemented mechanisms before revealing a comparator. Evaluate whether the proposed test distinguishes the stated hypothesis, including a useful seed-to-comparison contrast. A fixed-design test can then ask whether formalization improves control selection when both agents receive the same proposal.

To test selection directly, give both Ordinary and Space the same request for four concrete alternatives. Record a preferred option and rationale before randomly assigning one of the four for implementation. Freeze the recurring families by task from P2. Score the breadth of the options, which the agent prefers, and which it can implement within budget separately. A wider list with equally conventional preferences and viable alternatives would point to selection as a bottleneck. A list of infeasible alternatives would tell a different story.

For utility, prioritize a small matched-compute panel including 051 and 065, their full-attention or full-rate controls, a conventional resizing baseline and a budget-matched untied model. Measure held-out language-model loss across seeds, realized throughput and peak memory. Test the specific predicted defects at chunk boundaries and odd/even positions. These selected examples can validate mechanisms. They cannot estimate which prompt wins on average. The present study used synthetic CPU engineering checks and measured no real-corpus training quality.
