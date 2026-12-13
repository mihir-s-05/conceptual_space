# What changed after five more generations?

**The strongest evidence for going deeper is a chain of problems and responses.** Four branches that began by changing depth ended up running attention for every token and deciding how much feed-forward computation each token receives. Within that convergence, one branch made a hard routing decision less disruptive. A memory branch recovered exact access to selected history, then raised a new question about who gets to choose what to retrieve. Both are testable. Neither has a measured quality benefit yet.

[Design](../lineage.md) · [How to reproduce the review](../lineage-review.md) · [84 code ratings](ratings.tsv) · [Branch histories and costs](trajectories.tsv) · [72 first readings and subsequent revisions](readings.tsv) · [Prior work](precedents.md)

## What ran

The study `deep-s-20261213` reused 12 first-generation programs from the earlier independent run, with no later history. Four branches in each of three groups continued for five further generations. Each branch kept its own checked descendant. Exploration, transformation, revisitation and independent research rotated among the four workers. Earlier generations were available across groups on request. Current drafts and live discussion were unavailable. Each original parent also received one independent restart with just its own inherited material.

All 60 descendants and 12 restarts passed the CPU engineering checks. All 72 included a checked ablation. Equal causal isolation or equal cost of those controls has not been established. Of 147 draft checks, 146 passed. The first main draft of 053 passed the basic checks but hit a PyTorch autograd hook error during profiling. A subsequent draft passed. All 12 evolving lines therefore have five actual parent-to-child steps.

The worker ran GPT-6.1 Terra on high reasoning effort through Responses, with 50 turns available. There were 918 calls for evolution and 165 for restarts. Total usage was 16,278,517 input tokens, including 14,552,381 cached, and 424,556 output tokens, including 196,944 reasoning tokens. No model was trained. All performance claims in the agents' records are hypotheses.

## What S contributed to the process

In all 72 transcripts the worker recorded seven statements on turn two, from the cleaned parent code and recipe. Only then did it receive the inherited register, role, prior change, measurements and any parent research note. Each worker compared the two accounts and saved a sketch before committing to an experiment on a later turn. The accepted implementation carried a revised register forward. The audit checked this order and matched each submitted source to a passing draft.

S here includes a second stage with an inherited register. In the [previous matched study](../formalization/results.md), the S worker only had its own list. All new workers got both stages, including restarts. We cannot estimate the effect of S from this study.

Three examples show why keeping the stages separate matters. Filter [readings.tsv](readings.tsv) by the three-digit case ID to read each record in order.

* **018, a factual correction.** Reading the control flow alone, the worker claimed a dense block ran twice. Comparing accounts exposed the actual order of the six blocks, 0, 1, 2, 4, 5, 3. No weights were reused by that rearrangement. The worker then split an optional feed-forward path into two separately trainable groups. Both routers start with identical decisions. Their ability to specialize remains open.
* **072 → 067, a problem carried forward.** At generation five, every token got at least 176 of 704 feed-forward channels. The worker explicitly raised the hard switch at zero as a remaining risk. At generation six the first reading identified the shared narrow path. The inherited account made the exact split and the missing threshold gradient explicit. The sketch then targeted the jump. Previously the extra 528 channels were off for a nonpositive score and entered with approximately half weight just above zero. The child still gathers only positive rows, but weights the extra channels by `sigmoid(s) × tanh(4s)`. That contribution now tends to zero at the threshold. It can still have a kink, and tiny positive scores can pay for work with little effect. The [code diff](../../archive/studies/deep-s-20261213/blind/067.diff) supports continuity for this term. It does not establish smoother training. Importantly the basic switch already existed before 072.
* **009 → 045, a problem left open.** In four compressed layers the first query of each 32-token block chooses one eligible old block per head. Its raw tokens replace its summaries. The worker asked whether that first query represents later queries. The next worker recognized that restriction independently, then borrowed disjoint pooling from 084 in another memory branch. It gave each summary its own half-block and position. This changes the evidence used for selection. A later query still cannot choose a different block. [The change](../../archive/studies/deep-s-20261213/blind/045.diff) addresses coverage, leaving the original concern unresolved.

The last two pairs would disappear under a simple count of changed axes. In both pairs the second change preserves its parent's categorical state. A good downstream test would distinguish raising a problem, proposing a response, changing the relevant computation and demonstrating a benefit.

## How far the branches moved

A state records which decoder rules differ from the conventional seed and the mechanism on each affected axis. A different label on one axis counts as a change. A program can change while keeping the same labels. A state is new to the archive when neither the seed nor an earlier generation has its labels. Simultaneous matches are counted once per job. Restarts compare only against the seed and generation one.

| Cohort, 12 each | Changed from direct parent | State absent earlier | Distinct states in cohort | At least two axes from seed | Same count folding FFN allocation into depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 inherited | 12 | 12 | 8 | 2 | 2 |
| G2 | 9 | 8 | 9 | 2 | 2 |
| G3 | 11 | 11 | 10 | 5 | 3 |
| G4 | 8 | 6 | 10 | 5 | 2 |
| G5 | 9 | 6 | 10 | 7 | 4 |
| G6 | 6 | 5 | 11 | 6 | 3 |
| One-step restarts | 11 | 11 | 11 | 3 | 3 |

* **43 of 60** descendants changed their parent's categorical state. Of those, 36 reached a state absent from all earlier waves, six reached a state already seen elsewhere and one reached the conventional state. Across the 60 there were 36 distinct states, including repeats of earlier states. All 12 endpoints differed from their own G1 state. All 84 cleaned child programs with recipes had distinct digests and none exactly matched the seed.
* **Depth converged.** At G6 all four branches used dense attention and made a token-specific feed-forward width decision after attention. The four endpoints differ in how they route, weight or mix the channels. Counting partial-width execution as both a depth and a feed-forward allocation departure inflates the apparent breadth. Combining those two lowers the G6 multi-axis count from six to three, equal to the restart count.
* **Returns were selective.** Case 080 restored serial sublayers. At G6, 005 restored individual access to all distant tokens while keeping local mixing, 008 restored separate weights while keeping alternating attention, and 076 returned to all conventional rule labels with copied initial weights. The restart in 052 described a restoration at block granularity, but tokens can still skip the FFN. On the stricter execution definition, no restart fully restored its focal rule.
* **History did not guarantee more variety.** Both G6 and the restarts had 11 states. Restart 062 introduced a causal copying path in one step. The new-state count uses a growing reference set, making it harder to qualify over time. Neither the counts nor the early decline in novelty relative to the archive establish an effect of evolutionary depth. The [old pilot](../formalization/results.md) restored the focal rule on 38/48 attempts. New one-step restarts already behave differently. Changes in instructions, parent disclosure, objectives and incentives prevent crediting evolution or S alone.

| New job priority | Jobs | Changed parent | State absent earlier | At least two axes from seed |
| --- | ---: | ---: | ---: | ---: |
| Exploration | 15 | 9 | 8 | 6 |
| Transformation | 15 | 12 | 12 | 8 |
| Revisitation | 15 | 10 | 8 | 6 |
| Independent within evolution | 15 | 12 | 8 | 5 |
| Independent restart | 12 | 11 | 11 | 3 |

The transformation priority merits a matched follow-up. Roles rotated deterministically, branch histories overlap and the independent workers within evolution can retrieve prior work. These are descriptive counts with dependent observations.

## All twelve trajectories

Case numbers in the second column run from G1 through G6. The restart in the last column always descends directly from G1. For the concrete difference at any step see the evidence column in [trajectories.tsv](trajectories.tsv).

| Branch | Six cases in order | What developed | Separate restart |
| --- | --- | --- | --- |
| Depth 1 | 055 → 015 → 016 → 032 → 012 → 018 | Move a mandatory block to the end, make attention dense, add common FFN channels, route after attention, split optional channels across two routers. | 064 makes just one of two conditional attentions dense. |
| Depth 2 | 030 → 047 → 073 → 011 → 072 → 067 | Add attention to optional refinements, make attention dense, rescore the FFN, guarantee a quarter of the channels, taper the rest at the boundary. | 062 copies likely successors of matching earlier positions into output logits. |
| Depth 3 | 058 → 004 → 065 → 013 → 054 → 082 | Keep all queries, add a fallback, change its balancing gradient, mix preceding inputs before attention, expand guaranteed work. | 061 keeps FFN skipping and runs all queries. |
| Depth 4 | 074 → 040 → 069 → 042 → 038 → 071 | Retain dense attention, split the FFN, weight the base by the complement of the extension, rescore after attention, finally remove base gating. | 052 keeps FFN skipping and runs all queries. |
| Memory 1 | 079 → 014 → 056 → 029 → 084 → 037 | Increase pooling slots, restore full access in two layers, unify normalization there, partition and further subdivide older regions. | 060 puts full access in two layers. |
| Memory 2 | 021 → 081 → 003 → 059 → 057 → 005 | Split distant summaries, extend exact local coverage, introduce full layers and gate paths, then restore exact distant access everywhere. | 049 adds the prior chunk to the local path. |
| Memory 3 | 048 → 051 → 066 → 036 → 009 → 045 | Learn pooling, make two layers exact, change pooled positions, retrieve one old block at full resolution, partition its selectors. | 002 uses multiple smaller averages. |
| Memory 4 | 033 → 077 → 017 → 026 → 022 → 078 | Extend the window, split means, give some heads exact history, learn the pools and shift distant scores by query. | 041 makes two layers exact. |
| Sharing 1 | 083 → 035 → 001 → 046 → 063 → 053 | Keep middle reuse, add output corrections, alternate attention spans, adapt queries, keys and FFN inputs, then specialize hidden gains. | 006 adapts queries. |
| Sharing 2 | 020 → 025 → 068 → 080 → 010 → 070 | Untie FFNs, adapt repeated queries and keys, serialize the paths, adapt values and mix recent tokens at FFN input. | 039 unties FFNs. |
| Sharing 3 | 028 → 044 → 050 → 023 → 007 → 008 | Free attention weights, adapt shared FFN outputs and inputs, alternate attention spans, then give FFNs independent copies. | 031 adapts repeated query, key and value projections. |
| Sharing 4 | 075 → 043 → 034 → 019 → 027 → 076 | Free norms and the last block, free remaining attention weights, add FFN corrections, then untie the remaining FFNs. | 024 frees the FFNs first. |

## What the archive enabled

Among 60 evolving jobs, 43 opened a candidate, 39 opened one beyond the immediate parent and conventional seed, 23 listed job history, and nine opened a transcript. Eight received at least one other group's job summary. No recorded read opened another group's candidate or transcript. Thirty-three jobs declared transfers. Fifteen revisitation workers used a concrete earlier reference. Reads and self-reported influence are different evidence. The 084 → 045 reuse is supported by the donor read and the change to the pool mask. No restart made an archive retrieval.

## When an expensive step pays back some cost

The search recorded several objectives without an aggregate score or a parent-relative veto. Branches survived regardless of rank. The available quantitative projection minimizes parameter count and estimated training work on one untrained 512-token example. No new endpoint was on that two-cost frontier when compared with all six generations. A useful model may still be dominated on these two costs. Agent cache estimates are unverified. These data cannot measure peak memory, speed, trained routing, or quality.

| Branch | Synthetic GFLOPs per step, G1 to G6 | Parameters in millions, G1 → G6 |
| --- | --- | --- |
| Sharing 1 | 23.000 → 23.293 → 21.762 → 21.838 → 22.004 → 22.006 | 4.264 → 4.437 |
| Sharing 3 | 23.000 → 23.000 → 23.143 → 23.391 → 21.402 → 21.401 | 4.264 → 5.996 |
| Sharing 4 | 23.001 → 23.001 → 23.000 → 23.000 → 23.095 → 22.999 | 3.459 → 5.870 |

Three branches later reversed increases in estimated work. Cases 001 and 007 used alternating local and global attention. Each followed at least one rise above 1%. Case 076 removed small corrections while untying full matrices. Its preceding rise was only 0.41%. The comparison uses unrounded counts. No increased parameter count later came back to or below its own pre-increase value. None of the twelve endpoints improved or matched both G1 costs.

A strict parent cap would have interrupted these observed paths. Alternating attention could also have been introduced earlier. To test whether the detour matters, compare the original parent, the expensive intermediate, the cheap change applied directly to the original parent, and both changes together. Sharing 1 provides the cleanest example, cases 083, 035 and 001 plus the missing direct alternative.

## What would change our conclusion

1. Test 072 and 067 against the same initial weights. Measure routing occupancy, update sizes near zero and loss at equal cumulative training work. Include a scale control since attenuation changes useful signal as well as continuity.
2. Compare 036, 009 and 045 on delayed copy by query offset within a block. Construct examples where the first query and later queries need different old chunks. Use an independent pooling-position control to separate position from coverage.
3. Before claiming an effect of self-formalization, randomize matched branches to S or a time-matched reading task, then reveal identical inherited material. Hold role schedule, objectives, retrieval, model calls and checking budgets fixed. Compare independent repeated searches at equal total cost if testing depth. Keep follow-up problem resolution and external precedent separate from structural distance.

### Review limits

One reviewer scored shuffled, cleaned program pairs and locked [ratings.tsv](ratings.tsv) at `3f07b1a` before joining role, generation, statement or proposal data. The reviewer knew the earlier project and could recognize related implementations. There was no second blind rater for this run. Labels are coarse judgments and the sensitivity check, examples and literature comparisons are exploratory. The source-pair links are local to a checkout with the study archive. The tables and readings are included in the repository.
