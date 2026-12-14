# Did self-formalization help conditional depth evolve?

**The early lead did not persist.** In round 1, workers who listed architectural assumptions (S) changed a defining rule in 7 of 8 jobs, compared with 3 of 8 for workers who listed experimental uncertainties (N). Across the next two rounds the counts were 5 of 16 and 6 of 16. Across all three rounds, each condition produced seven rule changes that both pursued the inherited question and implemented a controlled test.

All 48 jobs completed. This was a CPU engineering pilot. We have no trained loss, throughput, or evidence of literature novelty for these designs.

## What the comparison measures

Four fifth-generation conditional-depth models each started two matched S/N pairs. After each round, two survivors per root each supplied one matched pair. Both workers had the same code and locked a diagnosis before seeing the same open question and fixed full-FFN alternative. A reviewer scored shuffled packets with the condition and seven initial statements withheld. Each selection was locked before the next generation.

| Outcome | Round 1 S / N (8 each) | Round 2 S / N (8 each) | Round 3 S / N (8 each) | Total S / N (24 each) |
|---|---:|---:|---:|---:|
| Correct material premise | 8 / 7 | 8 / 8 | 8 / 8 | 24 / 23 |
| Recognized the concern before reveal | 5 / 3 | 4 / 3 | 4 / 4 | 13 / 10 |
| Pursued the question after reveal | 7 / 6 | 7 / 6 | 6 / 7 | 20 / 19 |
| Implemented a controlled test | 7 / 5 | 5 / 7 | 3 / 5 | 15 / 17 |
| Changed an architectural rule | 7 / 3 | 2 / 3 | 3 / 3 | 12 / 9 |
| Exposed a measurable new problem | 7 / 8 | 8 / 7 | 7 / 7 | 22 / 22 |
| Advanced or nominated | 5 / 3 | 2 / 6 | 3 / 5 | 10 / 14 |

The [protocol](protocol.md) treats the parent as the comparison unit. For each outcome, compare the two S scores with the two N scores within each original parent, then one S with one N within each selected parent in later rounds. The next table counts parents where S led, tied or trailed N, in that order.

| Outcome | Original parents (4) | Selected parents (16) |
|---|---:|---:|
| Correct premise | 1 / 3 / 0 | 0 / 16 / 0 |
| Recognized concern | 1 / 3 / 0 | 1 / 15 / 0 |
| Pursued question | 1 / 2 / 1 | 2 / 12 / 2 |
| Controlled test | 2 / 2 / 0 | 2 / 8 / 6 |
| Rule change | 3 / 1 / 0 | 2 / 11 / 3 |
| Measurable new problem | 0 / 3 / 1 | 1 / 15 / 0 |
| Advanced or nominated | 1 / 3 / 0 | 2 / 6 / 8 |

The two arms reached the same uptake count in later rounds, 13 of 16 each. N produced more controlled tests then, 12 versus 8. All later comparisons share ancestry and depend on earlier choices. One reviewer scored and selected the cases, and wording could have disclosed the condition. Four starting parents give little basis for generalization.

## How the architecture changed

There were 21 transformations, 16 restorations, 10 repairs and one tuning change. Restorations peaked in round 2 at 10 of 16. A worker could restore an architectural rule without copying the full reference.

Of the 21 transformations, 17 pursued the inherited question and 14 also supplied a controlled test. This joint measure is exploratory. Requiring a correct premise as well leaves 7 S and 6 N. The 14 cases span six mechanism labels. Six used paired experts and four removed lag mixing from attention values. Counting these repeated approaches once per family changes how much variety the result suggests.

The new-problem score reached its maximum in 44 of 48 cases. A more demanding follow-up would check whether a subsequent worker identifies the issue before seeing the question, implements a discriminating test, and eventually predicts an observed failure.

### A new problem that survived selection

Six of the eight exploration choices that actually supplied children fell outside the five-objective Pareto frontier. One such choice led to the clearest example of a new design creating its own research question.

1. In depth2, [round 1 case 07](../../archive/studies/depth-pairs-20261213/round-1/masked/07.diff) softened the abrupt onset of extra feed-forward work.
2. [Round 2 case 14](../../archive/studies/depth-pairs-20261213/round-2/masked/14.diff) left that question behind. It ran one extra attention stage for even positions and another for odd positions. The exploration slot kept it alive. Its schedule raised a new concern about systematic differences between even and odd tokens.
3. Both children recognized the issue before reveal and changed the rule. [Case 03, N](../../archive/studies/depth-pairs-20261213/round-3/masked/03.diff) passed each selected attention update to the following token through that token's gate. Its control doubled the update at the source instead. [Case 10, S](../../archive/studies/depth-pairs-20261213/round-3/masked/10.diff) split attention heads between even and odd positions at both stages. Its comparison changed head assignment and depth coverage together. Case 03 became a finalist.

| Depth2 program | Estimated step GFLOPs at batch 1, length 512 | Change from round 2 parent |
|---|---:|---:|
| Fixed full-FFN reference | 26.302 | +9.62% |
| Alternating positions, round 2 case 14 | 23.994 | — |
| Reuse at next token, round 3 case 03 | 23.880 | −0.47% |
| Split heads, round 3 case 10 | 24.030 | +0.15% |

All four have 6,674,564 parameters. The fixed reference differs along several dimensions by round 3. A lower estimated operation count alone tells us little about wall time or quality.

The exploration policy also kept depth4 round 1 case 10 despite a 6.2% increase in estimated work over its parent. Neither child advanced. This pilot documents where the policy changed ancestry. Comparing its value with another selector would require a separate experiment.

**Next test.** Train the alternating parent, the two children, matched controls and the fixed reference at equal training work. Measure loss by position parity and accuracy on delayed copying. Shift the same sequences by one position to see whether any gap follows the schedule. For the split-head design, vary head assignment while holding coverage fixed. This would test whether the new problem was real and whether the proposed answers helped.

## Audit trail

Study `depth-pairs-20261213` used Terra High through Responses, with 645 model calls and 123 CPU checks. All 48 final programs passed. Forty-seven supplied a checked ablation. A checked ablation can still change several factors at once. In round 3 case 03 an initial control depended on whether a following token existed, so extending the input changed an earlier prediction. The worker repaired the control by doubling every selected source update, including the last one. The revised check passed.

The [case table](cases.tsv) includes all attempts, labels, rationale, ancestry, estimated costs and decisions. The [reproduction instructions](README.md) describe how to audit the locked ratings, recompute survivors and verify each parent handoff. Packet links require the local study archive. The previous inheritance replay used a different task and rubric and cannot isolate the effect of adding the reference or the exploration slot.
