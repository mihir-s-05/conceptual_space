# Sensitivity of the earlier depth pilot

The [original pilot](../../depth/results.md) and its frozen decisions are unchanged. These checks use the same 48 jobs. They do not generate new architecture proposals.

## Would small cost differences change ancestry?

Yes. At a tolerance of 1% the Pareto frontier changes in five of the twelve root-round groups. **Three groups would select different pairs**, including one that supplied a subsequent generation.

| Round and root | Recorded investigation, exploration | With tolerance |
|---|---|---|
| 1 depth2 | 07, 09 | 13, 09 |
| 3 depth1 | 05, 16 | 05, 15 |
| 3 depth4 | 13, 08 | 08, 06 |

The striking case is depth2. With the FLOP estimates tied, case 13 matches case 07 on factual support, uptake and test, and has fewer parameters. The original case 07 led to the alternating attention schedule. Its children are still part of the record, but the path depended on tiny probe differences. The other two changed pairs were finalist nominations. This calculation holds each observed group fixed. We cannot reconstruct what other descendants would have proposed.

Two work estimates tie when the larger is at most 1.01 times the smaller. For dominance a tie contributes no preference. For each seat, after higher-priority criteria, compare each candidate to the cheapest remaining estimate, then break ties by parameter count and case ID. This prevents overlapping intervals from creating arbitrarily wide ties. The 1% threshold is a sensitivity assumption, not an empirical confidence bound. The [frontier table](frontiers.tsv) retains every group.

## Independent classification

A fresh, tool-free Terra high classification used only a cleaned code diff for each operation and only the inherited question plus parts of the committed proposal for uptake. The original reviewer saw richer packets. The comparison measures robustness to a change of reviewer and evidence. Each of the 94 distinct inputs received one call. Identical inputs share a rating.

| Binary outcome | Agreement | Cohen's κ |
|---|---:|---:|
| Transformation | 42/48 | 0.751 |
| Clear uptake | 38/48 | 0.521 |
| Both | 36/48 | 0.423 |

The original and new ratings give 10 and 8 joint successes for S and 7 and 5 for N. They agree on **six specific successes for S and three for N**. This two-part measure leaves out the controlled-test requirement in the pilot's earlier three-part exploratory outcome. The largest structural disagreement was five original restorations classified as transformations. A change of evidence or rubric can affect whether a return to a familiar architecture qualifies.

The text-only arm classifier identified 22/48 original packets and 26/48 shortened proposals. Chance was 24/48. Neither beat its shuffled-label comparison convincingly. This does not establish that individual phrases never revealed an arm.

## The parity example

In the [original records](../../depth/cases.tsv), depth2 round 2 case 14 raised the possibility of systematic odd/even differences. Round 3 cases 03 and 10 both named the issue before reveal. Their inherited code already exposed the alternating schedule and both later received the parent's question. That supports recognition and follow-through.

Round 3 case 09 on the other branch is stronger evidence for a separate origin of the concern. Its parent, round 2 case 12, asked about token difficulty. Case 09 introduced alternating *feed-forward* work and raised a parity concern without seeing case 14's attention design. Both branches share a root and both passed through an exploration seat at some point. No measured loss yet demonstrates that either schedule actually causes a problem.

[Joined ratings](cases.tsv) · [Diff evidence](model-programs.tsv) · [Question evidence](model-questions.tsv) · [Agreement and cue diagnostics](summary.json)
