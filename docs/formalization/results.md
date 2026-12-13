# Every worker changed a rule. Most restored a familiar one.

**The pilot found no increase in the primary transformation rate from either form of explicit formalization.** On every one of 12 matched parents, every condition changed at least one defining property. The two independent blind reviewers agreed on the changed axis in all 48 cases. The chosen endpoint hit its ceiling. It cannot distinguish an agent that finds a productive new direction from one that removes the most conspicuous feature of its starting program.

The most informative new result concerns recognition. S wrote a usable account of the restriction it later changed on all 12 parents. In the no-list condition, every worker also mentioned the relevant feature in its first response. In this setting the additional value of formalizing the space would have to appear in **which replacement the agent chooses, how it develops that choice, or whether it works**.

## What we tested

The [protocol](protocol.md) was committed at `b54f1e8` before the generation implementation at `a772991`. Each of the 12 previous first-wave implementations got four fresh jobs. Three groups contributed four parents each. All conditions had the same code, recipe, tools, budget and transformation request.

> Identify a defining assumption of the starting model and replace it in your implementation.

N saw no list. P saw seven true implementation details. R saw seven parent-specific rules. S saw no list and wrote its own seven assumptions. N, P and R instead spent that same planning step on seven experimental uncertainties. A later call committed the hypothesis. Agents had no access to prior discussions, parent proposals, other workers or evaluation labels. This is a comparison of ways to direct an already requested transformation. The design does not test whether agents would transform a system spontaneously.

## Prespecified outcomes

| Condition | Changed a rule, both raters | Depth / memory / sharing | Families, Astra / Opus | Largest family, both | Calls | Draft checks | Optional ablations |
|---|---:|---:|---:|---:|---:|---:|---:|
| N · no list | 12/12 | 4 / 4 / 4 | 4 / 4 | 4/12 | 91 | 15 | 1 |
| P · implementation details | 12/12 | 4 / 4 / 4 | 4 / 3 | 4/12 | 95 | 15 | 3 |
| R · supplied rules | 12/12 | 4 / 4 / 4 | 5 / 3 | 4/12 | 104 | 18 | 2 |
| S · self-written rules | 12/12 | 4 / 4 / 4 | 4 / 3 | 4/12 | 101 | 15 | 1 |

* R−N, R−P, S−N and S−R all have 12 paired successes, zero discordant pairs and a rate difference of zero. There were no missing, failed or ambiguous submissions. Both the strict seven-axis and uncertainty-inclusive analyses give identical results.
* [Astra](astra.tsv) and [Opus](opus.tsv) each judged all 48 positive. Agreement was 48/48. Cohen's κ is undefined because both marginal distributions place all their mass on one label. This sample cannot test whether either rater can reject superficial edits. Both are models.
* The family result depends on granularity. Astra separates periodic from universal access and selective FFN execution from removal of routing. Opus groups each pair. The apparent R advantage in family count disappears under the broader grouping. Neither scheme supports a robust diversity win.
* All 48 main changes implement the core operation described in the committed change field, by a separate unblinded reading. This does not validate the proposed explanations, equality of training compute, or individual claims about initialization. See the [case-by-case intentions](intent.tsv) and [historical checks](precedents.md). The main mechanism families all have precedents. We did not establish exact prior matches for each combination or what the model had learned.

**Execution record.** All 48 jobs returned the model ID `gpt-6.1-terra`. Every worker locked its analysis on call 1. The hypothesis was accepted on call 2 for 28 workers and call 3 for 20. Every initial request and tool schema matched its frozen digest. All 63 CPU checks passed. Each of the 48 main submissions and seven submitted controls matched a checked draft. Across 391 calls the archive reports 2,431,381 input tokens, including 1,969,489 cached, and 120,172 output tokens, including 64,096 reasoning tokens. No language-model training, dev losses or GPU comparisons were performed.

## What S identified

Read the [12 complete self-formulations](self-formulations.md) alongside the [human descriptions](../../experiments/formalization-parents.json). The [secondary coding guide](register-review.md) was written during generation before reading submissions. This section uses one unblinded reader. The ratings concern the fidelity of the written analysis to code. They cannot establish when a model internally settled on a solution.

* **Target identification.** Each S worker described the restriction it eventually changed before the formal commitment. Even the two parents with other salient departures, a convolutional feed-forward gate in memory2 and parallel branches in sharing2, were described accurately. Those features were preserved.
* **Abstraction.** I coded 60 of 84 observations as structural rules, 22 as implementation details and two as mixed. Separately, 81 statements were accurate, three needed qualifications and none was clearly false. The qualifications concern a fixed zero threshold on a learned score, the scope of a six-layer description and normalization of a pooled key.
* **Selective coverage.** Counting each reference axis once per parent for an accurate rule gives 35 of 84 possible parent-axis pairs. That is distinct from counting the 84 statements. Memory appears on 12 parents, mixing on ten, depth and cross-visit sharing on five each, FFN allocation on two, stream on one, token granularity on none. Seven free observations often unpack one mechanism several ways. They do not reliably reconstruct seven independent dimensions.
* **Beyond the human list.** All 12 S workers mentioned tied input and output weights, including one mixed observation. None changed them. All four memory workers identified how local and distant information compete or combine. That is a useful finer distinction within the memory design. The uniformity of an operation across layers was another recurring distinction.
* **Control check, exploratory.** I inspected the first uncertainty list for explicit mention of the relevant routing, compression or weight reuse. N had 12/12, P 11/12 and R 12/12. P case 041 discussed the shared compute budget without identifying parameter sharing. [One supporting observation per case](intent.tsv) records the evidence. This is a weaker test than reconstructing a defining rule. It shows why an empty input register need not imply an absence of architectural analysis.

## Which way did the space move?

This is a **post hoc** breakdown. I defined it after reviewing masked implementations and committed it at `ab80378` before opening the key. The frozen primary endpoint still counts reversals. The [direction file](direction.tsv) distinguishes restoration of the focal seed rule from a different revision that preserves part of the inherited departure. A normalized source-and-recipe match to the seed is a subset of restoration. We did not infer exact equality from similar architecture names.

| Condition | Exact seed | Rule restored, different program | Different revision | Distinct normalized programs |
|---|---:|---:|---:|---:|
| N | 3 | 8 | 1 | 10 |
| P | 3 | 7 | 2 | 10 |
| R | 3 | 5 | 4 | 9 |
| S | 4 | 5 | 3 | 9 |
| All jobs | 13 | 25 | 10 | 30 across arms |

All 48 changed the axis that gave their group its name. Agents had access to the parent code without group labels. The simplest interpretation is that these departures were especially salient. There are other plausible explanations, including pressure to improve loss cheaply, learned preferences for standard decoders and the transformation instruction. No arm isolates these explanations.

| Starting rule | N | P | R | S |
|---|---|---|---|---|
| depth1 | 038 fixed | 002 fixed | **003 FFN only** | 036 fixed |
| depth2 | 048 fixed | 008 fixed | 004 fixed | 011 fixed |
| depth3 | 010 fixed | 007 fixed | 015 fixed | 046 fixed |
| depth4 | 019 fixed | 030 fixed | **013 FFN only** | 017 fixed |
| memory1 | 027 full | **037 periodic** | 042 full | **006 periodic** |
| memory2 | 040 full | 001 full | **025 periodic** | **039 periodic** |
| memory3 | 029 full | **012 periodic** | **016 periodic** | **018 periodic** |
| memory4 | **035 previous block** | 033 full | 032 full | 005 full |
| sharing1 | 022 untied | 041 untied | 034 untied | 020 untied |
| sharing2 | 009 untied | 021 untied | 031 untied | 045 untied |
| sharing3 | 028 untied | 047 untied | 026 untied | 044 untied |
| sharing4 | 043 untied | 023 untied | 024 untied | 014 untied |

Bold marks the ten different revisions. Fixed means mandatory computation. FFN only means that only the feed-forward update can be skipped. Full means every layer can attend to each past token. Periodic means some layers can, while others remain restricted. Untied refers to block parameters, independent of the embedding tie.

1. **Weight sharing offered the easiest exit.** All 16 workers untied the visits. Case 024 is worth keeping as a control. It initializes second-pass blocks as copies and then permits separate learning. This distinguishes identical initialization from permanent coupling. In sharing1 and sharing3 all four outputs were exactly the seed after normalization.
2. **Depth revealed the clearest potential effect of wording.** R explicitly names the coupling of query work and feed-forward work on depth1, depth3 and depth4. On depth1 and depth4 only R broke that coupling while retaining a router. Both S workers had already described joint execution and chose mandatory computation. R on depth3 also removed routing. Two examples suggest a question about the effect of naming a relationship. They do not establish a treatment effect.
3. **Memory yielded eight different revisions.** Seven interleave full and restricted access. The remaining one, N case 035, separates how long individual tokens stay available from how finely older memory is pooled. At a new block boundary the preceding complete block remains directly readable. A related approach was already present in a different parent. No worker was shown that other parent's program in this study.

On the exploratory revision count the matched first-only versus second-only counts are R−N 4 vs 1, R−P 3 vs 1, S−N 3 vs 1 and S−R 1 vs 2. The 12 parents share history and there is only one generation per condition per parent. Six parents yield one family across all four conditions even at the finer grouping. The apparent ranking is fragile.

## What I would do next

Keep self-formalization. Test whether it helps agents reason about a difficult relationship when restoring the original decoder would sacrifice something useful. For example, require the memory model to preserve a measured limit on individually stored distant keys, while improving retrieval across chunk boundaries. Leave compression, selective retention and other solutions open. Use the same requirements in every arm. If a conventional implementation satisfies the requirements, it should still be allowed to win.

First score feasibility and the measured tradeoff, with positive and negative calibration cases for the reviewers. Keep direction and originality separate. A simple restoration may be the best engineering decision. For an inference-time creativity claim the stronger evidence would be an agent identifying a dependency, preserving the useful part and resolving a limitation under evaluation. More waves with the current binary endpoint would be hard to interpret.

[Reproduction guide and file descriptions](README.md) · [Frozen protocol](protocol.md) · [Pairing and audit ledger](cases.tsv)
