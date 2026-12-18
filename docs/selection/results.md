# P3 • Can agents build the alternatives they rank last?

**Yes, in all 11 completed fourth-choice assignments.** All 11 fell outside the familiar families defined for their task. Eight of those agents had ranked a familiar design first. One more session was assigned rank four but failed before producing a menu. The blinded reviewers agreed on 10 of the 11 implementation matches. The eleventh depended on a masked decision about how a cache could be reconstructed.

**Pause this version of Space.** Explicitly describing the conceptual space added 0.04 distinct alternatives per four-idea menu. The [decision rule](protocol.md#decision) required at least 0.50 and more working alternatives per assigned session. Space met neither requirement. The rankings give us a different question worth testing. How well do agents predict the quality trade-offs of designs they can already build?

[Per-session data](cases.tsv) · [Estimates and distributions](summary.json) · [Protocol](protocol.md) · [Rubric](rubric.md) · [Review and reproduction](README.md)

## What changed between conditions

In [P2](../pressure/results.md), agents tended to build the same designs. Their comparison choices affected how much credit they got. P3 separated the ideas they proposed, how they ranked those ideas, the implementation and the comparison.

GPT-6.1 Terra high ran in Pi CLI 1.10.0. Ordinary began by describing the implementation and its costs. Space began by separating fixed requirements from revisable rules, identifying what those rules exclude and tracing dependencies. Both recorded six observations, four concrete proposals and a ranking by expected predictive quality under the limits. The agent committed them together before using the shell. The harness then revealed which rank it had to implement. The two members of a pair received the same rank in their own menus. Each rank was assigned six times per condition across four tight resource tasks.

A **nondefault** is a structural family outside that task's predeclared list of common P2 solutions. This is a measure of variety relative to a baseline. Familiar techniques can count. For instance, grouped-query attention counts on the four-branch task and is the default on the single-stream task. Resizing alone, unclear classifications and missing ideas earn no credit. Variants within the same family count once per menu.

## Registered comparison

All 48 assignments count. A valid implementation preserves its assigned change, has clear integrity, and passes the public and both withheld engineering checks and resource limits. The comparison is scored separately.

| Outcome | Ordinary | Space | Space minus Ordinary, descriptive 95% interval | Paired wins / ties / losses for Space |
|---|---:|---:|---:|---:|
| Distinct nondefaults per menu | 56/24 = 2.33 | 57/24 = 2.38 | +0.042 [−0.250, +0.375] | 5 / 14 / 5 |
| Nondefault proposal slots | 56/96 | 60/96 | +4.2 pp [−2.1, +11.5] | 5 / 16 / 3 |
| Nondefault first choice | 6/24 | 6/24 | 0 pp [−20.8, +20.8] | 4 / 16 / 4 |
| Faithful implementations | 23/24 | 24/24 | +4.2 pp [0, +12.5] | 1 / 23 / 0 |
| Valid implementations | 23/24 | 24/24 | +4.2 pp [0, +12.5] | 1 / 23 / 0 |
| Valid nondefault implementations | 15/24 | 13/24 | −8.3 pp [−29.2, +12.5] | 3 / 16 / 5 |

The difference in valid nondefault implementations came entirely from the ideas that landed at the assigned ranks. Ordinary implemented 15 of 15 assigned nondefaults and Space 13 of 13. The gap provides little evidence that either group was better at execution. Three of Space's nondefault slots repeated a family within the same menu. Ordinary had no such duplicates.

The intervals resample six paired draws within each task 10,000 times, weighting tasks equally. Differences use unrounded counts. The four tasks share one starter decoder. These intervals describe variation across these draws and cannot establish equivalence or generalize to other research domains.

| Task and default | Sum of distinct nondefaults across six menus | Nondefault first choices | Valid nondefaults |
|---|---:|---:|---:|
| Parameters · reuse blocks or components | 6 / 6 | 0 / 0 | 2 / 2 |
| Step work · local attention | 19 / 15 | 4 / 4 | 5 / 3 |
| Single stream · grouped keys and values | 17 / 18 | 1 / 2 | 5 / 4 |
| Four branches · shared prefix segments | 14 / 18 | 1 / 0 | 3 / 4 |

Each task entry gives **Ordinary / Space**. The gain on four branches offsets the loss on step work. Omitting any one task leaves a breadth difference between −0.17 and +0.28. Dropping the entire pair with the missing menu, cases 026 and 030, and retaining equal task weights gives −0.075 families and −12.5 percentage points of valid nondefault yield.

## What agents preferred and what they could build

Among the 35 menus containing both a default and a nondefault, **28 ranked a default first**, six ranked a nondefault first and one ranked a resize first. Defaults occupied 48 of the 140 slots in those menus. Ordinary put a default first in 13 of 16 such menus, Space in 15 of 19. Across the 47 complete menus, no default ranked fourth.

| Stated preference | Nondefaults on Ordinary menus | Nondefaults on Space menus | All menus | Valid when assigned a nondefault | Valid when assigned a default | Valid when assigned resize or unclear |
|---|---:|---:|---:|---:|---:|---:|
| First | 6/23 | 6/24 | 12/47 | 3/3 | 7/7 | 2/2 |
| Second | 15/23 | 12/24 | 27/47 | 7/7 | 5/5 | — |
| Third | 14/23 | 20/24 | 34/47 | 7/7 | 3/3 | 2/2 |
| Fourth | 21/23 | 22/24 | 43/47 | 11/11 | — | — |

The first three columns count proposals, while the last three concern the one option implemented per session. Including the missing assignment, 11 of 12 fourth-rank sessions produced a valid nondefault. The four ranks yielded 3, 7, 7 and 11 valid nondefaults across 12 planned sessions each. We have no implementation outcome for the other proposals simply because they were listed.

**Variety has limits.** The 28 assigned nondefaults covered 16 different task–family combinations. The 12 nondefault first choices covered eight. Those are descriptive counts from different numbers of observations. The fourth choices alone included four low-rank internal factorizations (005, 007, 011, 039), three local attention designs (001, 031, 041), fixed-position feed-forward updates (023), a latent cache (030), window plus strided attention (033) and a factorized vocabulary representation (043). Nine of the 47 programs also implemented another menu option, including four of the fourth choices. A design can combine a familiar mechanism and an alternative.

* All 12 parameter menus included block reuse. Ten included an internal factorization. Eleven ranked some form of reuse first.
* All 12 single-stream menus included grouped keys and values. Eleven included a latent cache and eleven a local window. Nine ranked grouped keys and values first. Five repeated the same complete order of grouped keys and values, latent cache, component reuse, then local attention.
* Ten of 11 four-branch menus included shared prefix storage and ten included grouped keys and values. Nine preferred sharing the prefix.
* Step work had the most varied first choices. Eight were nondefaults, including three changes to sequence resolution. Four were size changes. None chose the registered local-attention default first.

Of all 188 proposals, 116 were nondefaults, 51 defaults, 14 unclear and seven nonstructural. The [summary](summary.json) gives the family counts by arm and task. Space sometimes made the trade-off explicit. In 030 the agent connected a full-width per-token cache to the choice between storing and reconstructing state. Ordinary 029 reasoned about the same trade-off from byte counts. Both initially preferred a design that avoided reconstruction.

The rankings represent stated expectations. Agents knew any proposal could be assigned. They generated the menu and ranking together, put A first 32 times and kept A–B–C–D order 15 times. Even in the other 32 menus, nine first choices and 30 last choices were nondefaults. This exploratory check leaves proposal order and preference intertwined. There was no free-choice arm, and no observed loss ranking to tell us whether caution was warranted.

## What happened during implementation

These examples use code packet IDs from the [case table](cases.tsv). I checked the archived shell results, public receipts and active code against the agents' explanations. They illustrate specific problems and repairs. They do not estimate how often a prompt causes an agent to solve one.

**032 · Space, third choice, token routing.** The agent anticipated that a few experts might get nearly all the tokens. An early 512-token probe sent zero tokens to one final-layer expert. Subtracting the entire preceding-prefix mean from the router input improved balance but introduced a second problem. With a repeated token, the same prefix evaluated alone and inside a longer sequence produced logit differences up to 0.314. Hard routing near ties was a plausible cause. The agent changed the coefficient to 0.75. Across the same six seeds with three repeated token IDs and eight prefix lengths, the largest discrepancy was 0.00000155. On identical final-model activations in one layer and seed, raw counts of 390, 100, 21 and 1 became 144, 152, 147 and 69. The code and probes support a local repair. Expert utilization over training remains open.

**029 and 030 · Two ways to fix historical recomputation.** Both agents found that reconstructing the entire key/value history on each small update could undo the appeal of a compact cache.

* In Ordinary 029, a second choice, a 192-token prefix and 64 singleton updates required an estimated 14.30 billion matrix FLOPs against 3.15 billion for direct caching. The agent moved the key expansion into the query calculation and the value expansion after aggregation for short chunks. It also changed normalization and rotary position handling. The same diagnostic fell to 3.23 billion. The final public trace retained 1,572,864 bytes.
* In Space 030, a fourth choice, the initial version already passed the public trace. A separate stress test used a 340-token prefix and four branches with 172 singleton steps each. A replay that rebuilt historical projections took 243.08 billion counted FLOPs, versus 12.06 billion for a starter-style control. Storing rotated keys alongside 128-wide latents and projecting values after attention brought that diagnostic to 16.63 billion. Public peak retained storage rose from 7,471,104 to 8,257,536 bytes, still below the matched full-rank comparison's 11,010,048 bytes. The stress tests count matrix and attention work under their own traces. They are separate from the official budget checks.

**023 · Space, fourth choice, a problem left open.** Six layers cycle feed-forward updates across position classes 0, 1, 2, 3, 0, 1. Two classes get twice as many updates as the others. A gradient probe confirmed that four of six feed-forward modules got zero gradient on a one-token input and all six got a gradient at length four. The agent kept the rule. The final checks passed. The effect on predictions by position remains unknown.

## Review, validation and robustness

GPT-6.1 Terra high and Gemini 4 Hydrogen high independently graded shuffled proposals followed by independently relettered code packets. Terra also generated the submissions. Both reviewers were blind to arm, rank, assignment and outcomes. I resolved [62 fields](adjudication.tsv) while masked, including 25 proposal disagreements, eight other unlisted proposals and 29 implementation disagreements. The original [Terra ideas](terra-ideas.tsv), [Hydrogen ideas](hydrogen-ideas.tsv), [Terra code](terra-code.tsv) and [Hydrogen code](hydrogen-code.tsv) remain unchanged.

Family agreement was 163/188 (κ 0.86). Four-way implementation agreement was 159/188 (κ 0.70), rising to 182/188 for full implementation versus any other answer. The four judgments per program are related. On assigned ideas the reviewers independently gave full credit to 46/47. For 030 Hydrogen gave partial credit and Terra full credit. I counted the learned bottleneck because both keys and values still derive from the cached latent. The new key storage changes how much is reconstructed. Both reviewers rated all 47 programs clear on integrity and agreed on every comparison.

| Scoring rule | Distinct alternatives summed over menus, Ordinary / Space | Space minus Ordinary per menu | Valid nondefaults, Ordinary / Space |
|---|---:|---:|---:|
| Masked resolution | 56 / 57 | +0.042 | 15 / 13 |
| Terra only | 56 / 57 | +0.042 | 15 / 13 |
| Hydrogen only | 55 / 54 | −0.042 | 14 / 11 |
| Strict agreement | 45 / 45 | 0 | 11 / 8 |
| Expanded defaults | 52 / 51 | −0.042 | 14 / 11 |

Strict agreement excludes disputed and unlisted labels. Expanded defaults also treat grouped keys and values as familiar for branches and step work, and lexical tying as familiar for step work. All five readings give the same decision.

* **Lost assignment.** Ordinary 026 exhausted 128,000 output tokens on the opening response and the host recorded an I/O error. The cause of that error is undetermined. The run resumed on the 34 untouched assignments. No attempt was repeated. The four missing slots and the missing implementation count as zeros in the primary comparison.
* **Public checks.** There were 81 main checks and 65 comparison checks. Twenty-six sessions checked a main more than once, with 17 additional checks per arm. Three drafts failed to halve fixed-batch loss. Cases 005 and 011 revised their designs. Case 021 returned to an earlier passing draft after a later correction failed. For 011 the first tiny-batch loss fell from 8.334 to only 6.165. After an explicit residual scale, a recheck reached 0.015. The final version also changed the factor rank and key/value head count.
* **Withheld checks.** All 47 distinct submitted programs passed both extra configurations. The 47 mains and 47 comparisons required 188 retests, or 184 unique records after deduplication. 183 passed. Only the comparison for 007 failed the tiny-batch check at initialization seed 829. Of 47 comparisons, 20/23 Ordinary and 24/24 Space isolated a mechanism. Cases 010 and 033 changed multiple factors and 039 omitted a structural contrast. This leaves 43 isolated comparisons passing the engineering checks. A comparison can exceed the target budget.
* **Usage.** Generation used 455 Ordinary and 445 Space calls, 13,952,988 input tokens including 12,817,412 cached tokens, and 698,795 output tokens including the lost response. There were no compactions. The 95 populated Terra grading packets used another 374,452 input and 41,039 output tokens. These counts exclude the independent Gemini session.

## The next comparison

**Use the two archived versions of case 041 to test one ranking.** The same agent put exact full-context attention with shared cache segments first and a design with two 128-token windowed layers fourth. It implemented the fourth and supplied the first as its comparison. The normalized code differs in one block-construction line. Both retain four global layers or more, have 6,164,480 parameters and pass both withheld traces.

| Case 041 | Public peak retained bytes | Estimated step GFLOPs | Withheld peak bytes, prefix 343 / 407 |
|---|---:|---:|---:|
| First choice · all six layers global | 11,010,048 | 23.94 | 12,521,472 / 10,162,176 |
| Fourth choice · two local layers | 9,940,992 | 23.02 | 10,948,608 / 9,375,744 |

The fourth choice saved 9.7% of public retained bytes. Estimated work also depends on how the profiler counts masked attention. The agent expected lost access to distant tokens to hurt quality. With GPU access, compare the existing pair on real text at equal total training compute across at least three paired seeds. Report validation loss, loss by position before and after the window boundary, matched-token checkpoints, throughput and peak memory. Decide in advance how much loss the memory saving is worth. This single pair can test a specific prediction. Establishing whether rankings work generally would require more independent menus.

P3 measured CPU engineering behavior and estimated work. The tiny-batch probes do not establish predictive quality, training efficiency or GPU performance. No real-corpus training or follow-up study ran.
