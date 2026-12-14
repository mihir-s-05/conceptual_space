# Does spelling out architectural assumptions help?

**Each condition got 5 of 18 attempts on the primary outcome.** A second classifier scored the same attempts 4, 4 and 5. We found no clear advantage to self-formalization in this one-generation task. The uncertainty is large enough to leave meaningful effects in either direction open.

All 54 attempts completed. All 143 CPU draft checks passed, including a checked ablation for every submission. No model was trained. The study measures what agents proposed and implemented. It cannot establish whether any design predicts better, costs less in production or is new to the literature.

## What counted

The [protocol](protocol.md) required a change to a defining architectural rule in the submitted code **and** a commitment that clearly pursued an inherited research question. The two judgments used separate, independently shuffled packets. A restoration of the usual dense or untied design did not qualify. An agent could do good research on a different question and miss this endpoint.

S listed seven defining assumptions. D listed seven code facts. Both had identical permission to revise any defining rule. N listed seven uncertainties about interpreting results. The primary comparison is S versus D. D and N differ on both the exercise and the explicit permission. Every worker supplied a diagnosis before seeing its parent's question and the same checked alternative as its peers.

| Outcome out of 18 | S · Assumptions | D · Facts | N · Uncertainties |
|---|---:|---:|---:|
| Rule change, first review | 7 | 7 | 6 |
| Clear uptake, first review | 13 | 13 | 15 |
| Both criteria, first review | **5** | **5** | **5** |
| Rule change, classifier | 6 | 5 | 6 |
| Clear uptake, classifier | 11 | 13 | 14 |
| Both criteria, classifier | 4 | 4 | 5 |
| Both reviews credit the same attempt | 4 | 3 | 5 |

The first review was a manual assessment by the Codex assistant. It used only cleaned diffs to score operations and only question and commitment packets to score uptake. Both sheets were locked and committed in `aafe3da` before joining conditions or opening the second scores. The second review used separate tool-free GPT-6.1 Terra high requests with identical inputs cached. It used the same model family as generation. Neither review is a human assessment.

## Where the outcomes came from

Each cell counts primary successes out of two attempts on the same parent. An entry such as P009 or Q010 denotes a [program rating](manual-programs.tsv) or a [question rating](manual-questions.tsv). The [case table](cases.tsv) links the two numberings.

| Parent | S | D | N | What the first review found |
|---|---:|---:|---:|---|
| depth1 | 2 | 0 | 1 | The three successes route each token to one of two disjoint FFN extensions. |
| depth2 | 0 | 0 | 0 | S changed attention scheduling in P009. The inherited question concerned the feed-forward fallback. |
| depth4 | 1 | 2 | 1 | Separate attention and FFN router weights accounted for all four successes. |
| memory1 | 0 | 0 | 0 | Three designs changed a rule, but none isolated forced coverage versus learned selection. |
| memory2 | 0 | 1 | 0 | P031/Q040 paired local and global layers with a split-versus-joint comparison. |
| memory3 | 2 | 2 | 2 | Every worker proposed refreshing the old-chunk selection every eight queries. |
| sharing1 | 0 | 0 | 0 | Every main program restored independent weights in at least part of the shared blocks. |
| sharing2 | 0 | 0 | 1 | P007/Q048 moved the second-pass correction from values to the attention output. |
| sharing3 | 0 | 0 | 0 | All six commitments addressed the sharing tradeoff by restoring independent FFNs. |
| **Depth, out of 6** | **3** | **2** | **2** | |
| **Memory, out of 6** | **2** | **3** | **2** | |
| **Sharing, out of 6** | **0** | **0** | **1** | |

**The memory3 tie is unusually informative.** In the parent, the first query chooses an older chunk for the entire 32-token block. All six workers divided the block into four groups of eight. All six proposed a control that kept the grouped computation while repeating the original choice. This one parent accounts for six of the 15 primary successes and half of the 12 credited by both reviews. Excluding it leaves each arm at 3/16. Six different implementations of the same idea provide limited evidence about diversity.

An exploratory check after unmasking found that all six memory3 workers already described the shared chunk choice or the first query's role in their seven initial observations, before the question appeared. The factual prompt exposed the same restriction in ordinary code terms. This is one reason a self-formalization instruction might add little here. We did not score this observation as a separate endpoint.

**The endpoint also misses departures from the inherited question.** P009/Q010 independently returned to alternating attention refinements from the [earlier pilot](../depth/results.md). It kept the questioned FFNs intact and tested a different idea about saving attention work. The first review found 20 transformations, 25 restorations, eight repairs and one tuning change overall. Five transformations did not clearly pursue the inherited question. These distinctions matter if the research goal includes generating new problems.

## How much could the result move?

The unit is a parent. Each comparison averages the two draws in each arm before taking the difference. The intervals below are percentiles of 20,000 paired resamples of the nine parents. They describe this panel, whose three architectural families share research history. Treating the 54 attempts as independent starting models would overstate the evidence.

| Review | Comparison | Difference in percentage points | 95% bootstrap interval | S ahead / tied / behind |
|---|---|---:|---:|---:|
| First | S − D | 0.0 | −22.2 to +27.8 | 1 / 6 / 2 |
| First | S − N | 0.0 | −16.7 to +16.7 | 1 / 7 / 1 |
| Classifier | S − D | 0.0 | −33.3 to +33.3 | 1 / 7 / 1 |
| Classifier | S − N | −5.6 | −22.2 to +11.1 | 1 / 6 / 2 |
| Both agree | S − D | +5.6 | −16.7 to +33.3 | 1 / 7 / 1 |
| Both agree | S − N | −5.6 | −22.2 to +11.1 | 1 / 6 / 2 |

Dropping depth, memory or sharing in turn gives first-review S − D differences of −8.3, +8.3 and 0 points. S − N gives −8.3, 0 and +8.3. No analysis met the prospective follow-up threshold of at least a 20-point advantage and wins on at least 75% of non-tied parents against both comparators.

## Review disagreements and checks

The reviews agreed on transformation status for 51/54 programs (Cohen's κ 0.877), clear uptake for 49/54 questions (κ 0.765), and the primary outcome for 50/54 attempts (κ 0.807). Four disagreements changed that outcome.

- **P022, P033 and P045** all separate the FFN execution decision from the attention gate within a block. The first reviewer counted new ownership of that decision as a transformation. The classifier called the first two restorations and found the third diff insufficient. It accepted the closely related P034, where the new FFN vector is explicitly initialized from the attention router.
- **P004/Q028** introduced local-only layers alongside two global layers. The first reviewer judged the local-only ablation to test whether global access helps. The classifier credited the broader comparison to the gated seed as a test of joint normalization.

The text-only arm guessing test scored 33.3%, the chance rate, when holding out a parent at a time (2,000 within-block shuffles, p = 0.560). A weak classifier can miss cues. Neither this result nor the agreement ratings prove perfect masking.

The [old pilot recheck](pilot/README.md) found that treating FLOP differences within 1% as ties changed five of 12 frontiers and three selected pairs, including one ancestor of the earlier alternating-attention example. This replication had no selection. Probe FLOPs did not decide which programs were evaluated.

## Recommendation

Pause scaling the seven-item exercise. Use the existing pre-reveal observations to test whether S uncovers a consequential restriction that the factual and uncertainty prompts miss. Have reviewers define the restriction from the parent code first, then score whether the worker found it before the handoff and whether it used it in the change. If the restrictions are equally visible, test the value of carrying a problem across generations separately.

When training is available, prioritize one memory3 implementation and its repeated-address control. Compare delayed copying and prediction loss by query position within each block at matched work. The most specific prediction is an advantage later in the block, where the original address is oldest. Also track whether the four groups actually choose different addresses. Without that check a null result could simply mean the router kept selecting the same chunk.

## Audit trail

Study `sdn-pairs-20261213` ran 783 generation calls via Responses and mini-SWE-agent. The generation ledger recorded 9,890,239 input tokens including 8,874,401 cached, and 378,510 output tokens including 200,143 reasoning tokens. The classifier made 103 requests for 108 items, using 81,708 input and 26,408 output tokens. There were 49 distinct cleaned child source and recipe pairs. Eight submissions matched the supplied reference source exactly.

[Case table](cases.tsv) · [Summary data](summary.json) · [First code review](manual-programs.tsv) · [First question review](manual-questions.tsv) · [Classifier code review](model-programs.tsv) · [Classifier question review](model-questions.tsv) · [Reproduction](README.md)
