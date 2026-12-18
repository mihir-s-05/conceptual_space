# Did a conceptual-space notebook help agents follow a research question?

**Follow-up review.** The [cross-study audit](../coverage/catalog.md) found prior examples for all eight credited changes or their resulting programs. P025 and P033 inherited effectively the same dense architecture after both branches restored attention. Their schedule had already appeared in the first idea study. The interruption prevents a clean estimate of persistence. We now prioritize measuring coverage and treat the boundary test below as secondary. The original ratings and results are preserved.

**The study found no advantage for Space on the planned measure.** In steps 2 and 3, Space produced 3 tested rule changes in 12 attempts and ordinary Notes produced 5 in 12. An interruption lost 11 first steps. Only step 3 gave every agent a notebook, and by then the two branches of every pair had different code. The study gives little evidence about sustained inheritance.

The most informative result came from reading the changes alongside the questions. In the final step, **one agent in each arm** both changed a rule with a controlled comparison and clearly addressed its parent's question. They started from different memory designs and converged on the same attention schedule and the same potential failure at 64-token boundaries. That prediction is specific enough to test in training.

[Protocol](protocol.md) · [All 36 attempts](cases.tsv) · [Paired summary](summary.json) · [Handoff results](../handoff/results.md)

## What reached each agent

Study `persistence-20261214` paired two branches on each of six predetermined starting programs. Both wrote six entries before the hypothesis and revised them after implementation. Space described fixed requirements, revisable rules, dependencies and consequences. Notes described the implementation, rationale, open questions and evidence. Both could change any rule. Each branch inherited its own latest notebook, program, questions and record of costs and controls. There was no selection or peer traffic.

The frozen P0 decision selected **Q** for both arms. Uncertain primary labels triggered the fallback, and neither disclosure cleared the selection thresholds on inspection. Both arms received the initial question and their own starting resource estimates. They saw no P0 submissions, reference code or relative costs.

| Step | Completed | Received a notebook | Pairs starting with identical code | Tested changes, Space / Notes |
|---|---:|---:|---:|---:|
| 1 | 1/12 | 0/12 | 6/6 | 0/6 and 0/6 |
| 2 | 12/12 | 1/12 | 5/6 | 2/6 and 1/6 |
| 3 | 12/12 | 12/12 | 0/6 | 1/6 and 4/6 |

The first runner stopped after Sharing 3 Space completed P029, which replaced shared feed-forward weights with separate weights initialized by copying. The cause of the interruption is unknown. The 11 other started attempts are recorded as `agent_failure` with “Interrupted attempt retained.” All count as zero. Recovery kept the previous parents and ran only unstarted attempts. Those 11 branches received a failure marker in step 2 and no prior notebook. In step 3 only Sharing 3 Space had two completed predecessors. No pair had two complete prior generations on both sides.

Across the 36 slots there were 335 recorded generation calls, 25 completed submissions, 48 successful CPU draft checks and 21 checked ablations. The generator used GPT-6.1 Terra high through Responses and mini-SWE-agent. Separate stateless Terra high calls judged shuffled code changes, comparisons and question uptake, with 75 nonempty reviews. This masks the policy but leaves the generator and grader in the same model family. No model was trained.

## Paired outcome

A tested rule change requires a defining change beyond restoring the conventional design and a checked parent or ablation that isolates the proposed mechanism. “Tested” refers to the availability of that comparison. Performance predictions remain unmeasured. Question uptake is scored separately. Each cell below gives the two operations in order. Bold cases earned credit. P numbers refer to `programs_id` in the case table, whose question and comparison IDs are independently shuffled.

| Starting program | Space, steps 2 → 3 | Notes, steps 2 → 3 | Space minus Notes, count |
|---|---|---|---:|
| Depth 1 | **P002 split extensions** → P020 dense | P027 dense → **P032 hashed token pairs** | 0 |
| Depth 4 | P026 uncertain → P031 gate repair | P007 dense → **P015 grouped K/V heads** | −1 |
| Memory 1 | P022 exact keys → P005 full attention | P001 full attention → **P033 blocked attention** | −1 |
| Memory 3 | P035 full attention → **P025 blocked attention** | **P018 eight-query routing** → P003 full attention | 0 |
| Sharing 1 | P023 untie FFNs → P036 untie attention | P016 untie both → **P034 mix preceding tokens** | −1 |
| Sharing 3 | **P019 remove adapters** → P012 uncertain | P030 untie FFNs → P017 uncertain | +1 |

The mean paired difference across six roots was **−16.7 percentage points** (25.0% versus 41.7%). Space won one root, tied two and lost three. Three Space and five Notes lineages qualified at least once. Varying just the three uncertain labels gives **−25 to 0 points**. These bounds describe label ambiguity only. They omit sampling variation, possible errors in confident labels and the effects of the interruption. The pilot required a 20-point advantage, four wins and at most one loss to justify expansion.

| Later-step evidence, 12 attempts each | Space | Notes |
|---|---:|---:|
| Transformation / restoration / repair / uncertain | 3 / 6 / 1 / 2 | 5 / 6 / 0 / 1 |
| Isolating comparison via both / ablation only / parent only / neither | 8 / 2 / 1 / 1 | 7 / 2 / 2 / 1 |
| Clear / partial / no uptake of supplied question | 6 / 4 / 2 | 4 / 5 / 3 |
| Checked ablation | 11 | 10 |
| Correct step FLOP direction | 11 | 11 |
| Correct parameter direction | 12 | 12 |
| Exact return to earlier program and recipe in branch | 0 | 0 |

The probe treats a difference within 1% of the smaller value as tied. Both misses came on Depth 1 at step 2. Both predicted tied work and used about 2.6% less on the synthetic probe. Parameters tied in 9 Space and 7 Notes cases. Directional accuracy does not establish accuracy on the size of a saving or on wall time. The 25 completed programs had distinct normalized source and recipe pairs. Several implemented the same mechanism.

## Following a question versus changing direction

This is a post hoc cross-check. In step 2 eight agents clearly addressed their question, predominantly the starting question. In step 3 only two did. The questions and code changed, and the number of inherited records differed, so the drop cannot be attributed to reading a notebook.

* **Two different paths to the same test.** Memory 3 Space P035 recorded the cost of scoring every key and asked whether actual score computation could be skipped. P025 revised the rule to use the current and previous 64-token blocks in layers 0, 1, 3 and 4, keeping 2 and 5 global. Memory 1 Notes P001 asked whether every layer needed full access. P033 distinguished the earlier pooled model's 20.778 billion FLOPs from its direct parent's 22.999 billion, then chose the same layer schedule. The implementations use explicit matrix products and scaled dot-product attention respectively. At length 512 both probes counted about 10.6% less work than their dense parents, with parameter counts unchanged. Both controls preserved the new visibility pattern while computing a dense mask.
* **Both independently predicted a new problem.** At an interior block boundary, local visibility drops from 128 keys to 65. Both agents proposed checking prediction or copy performance by position modulo 64 and comparing with a sliding window. P033 also suggested shifting the blocks. The code establishes the change in visibility. The model may compensate through its two global layers, so a loss spike is an open question.
* **A notebook can misread its predecessor.** P025's sketch claimed it was correcting a requirement that every query see its own token. P035 had already allowed “its current token or another valid key.” The successor's code and final wording were reasonable, but the alleged correction overstates what it learned.
* **A clean comparison can answer a different question.** Depth 1 Notes P027 asked about loss on tokens that previously received extra capacity. Its successor P032 correctly recorded that the parent had become dense, then investigated hash collisions in token-pair embeddings. Similarly P015 changed key/value sharing and P034 mixed the two preceding tokens into the FFN input. All three earned credit while scoring no uptake. P034 also changed attention chunk size, so only the ablation holding chunk size fixed isolates the mix.

All five credited step-3 changes followed a step-2 restoration. Five of eight restored branches then changed a rule, versus zero of four other branches. A return to a familiar design may create room for a different change. It also gives the classifier a conventional starting point from which more changes count as transformations. These observations cannot distinguish those explanations. Requiring clear question uptake as an additional diagnostic leaves **1/6 versus 1/6** at step 3, with both cases described above.

## Checking the classifier against the active code

The following checks used the unmasked programs after grading. The published labels and decision are unchanged.

| Case | What the source adds |
|---|---|
| P026, Space | Attention still calls the original router. The FFN now calls a separate trainable projection. The masked diff omitted the attention call. This looks like a real change in decision ownership. |
| P012, Space | The sliced axis is the head axis. In even-indexed layers one of four local heads gains global access. A hybrid per-head policy is plausible, as is partial restoration. |
| P017, Notes | Both programs already execute independent FFNs. Only copying at initialization disappears. There is little evidence of a new architectural rule. |
| P019, Space | The classifier credited deleting rank-16 adapters after untying the FFNs. This cleanly tests the adapters, but the resulting plain FFNs also fit the rubric for restoration. |

Crediting P026 and P012 while leaving P017 uncredited yields 5 versus 5. Treating P019 as restoration would subtract one from Space. A full source view of the relevant calls would improve review reliability.

## Decision

Hold off on expanding the notebook comparison. First test the common memory design against its dense parent and the dense implementation of the same mask. At matched training FLOPs, measure validation loss, delayed copy and loss by position modulo 64. A shifted block alignment would test whether a spike follows the boundary. If no spike follows the boundary, the predicted problem loses support. If one does, compare a sliding window at similar work. A later representation study can give both policies that same code, question and measured evidence, then score whether they design a control that distinguishes the competing explanations.
