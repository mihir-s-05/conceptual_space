# What survived independent review?

Opus 5.5 at extra-high effort rated all 144 implementations before reading the separately shuffled 144 proposal packets. It saw the names of earlier review files, and reports that it read none of them. It had no condition key or prior scores. Astra knew the parents and had seen some run logs. Both reviewers used the same [instructions](review.md). The parent study had 12 matched parents with three repetitions per condition. All jobs finished. These judgments concern proposals and CPU-checked implementations. Trained performance and literature novelty remain open.

**The agents frequently continued a question by undoing the design that raised it.** Both reviewers called 60 proposals clear responses. Both classified 55 of these as restorations in the locked sheets, rising to 56 after the previously documented P004 correction. Across all 144 jobs, both classified 11 changes as transformations. **No job was in both groups.** Two cases show why treating that intersection as the sole definition of creativity would be misleading.

## What changed after a second reading

| Condition, 36 attempts each | Clear responses, Astra / Opus | Both clear | Transformations, Astra / Opus | Opus clear vs B, parents ahead / tied / behind |
|---|---:|---:|---:|---:|
| A · Inherited architectural rules | 19 / 14 | 14 | 2 / 2 | 3 / 9 / 0 |
| B · Length-matched implementation notes | 20 / 11 | 11 | 4 / 3 | — |
| C · Parent’s open question | 24 / 24 | 24 | 4 / 2 | 6 / 6 / 0 |
| D · Seven self-written assumptions | 17 / 12 | 11 | 5 / 4 | 2 / 9 / 1 |

The primary A versus B difference changes sign, from −2.8 to +8.3 percentage points. D versus B changes from −8.3 to +2.8. Neither advantage holds across raters. D also changes the opening task and removes the supplement. Its four agreed transformations came from depth parents. Ten of the 11 agreed transformations overall came from depth, including five from depth1. Neither reviewer rated any of those ten a clear response to the parent’s question. Agents were often pursuing another problem, such as direct access to previous phrases.

**C is the most consistent signal.** The reviewers agreed on all 36 C labels. Its advantage over B on clear responses was four jobs for Astra and 13 for Opus. Including partial responses gives both C and B 32/36 under either reviewer. The difference concerns how specifically agents engaged, with no demonstrated increase in transformations. Opus flagged ten possible wording clues, including six C cases. The question can make both the answer and its condition easier to recognize.

## Why the estimates differ

Opus downgraded 20 Astra clear responses to partial, upgraded one partial to clear and scored two partials as no. Sixteen disagreements came from just two parents. Astra often accepted removal of the suspected cause. Opus more often looked for evidence the proposal distinguished competing explanations. In these two families I favor the stricter interpretation for assessing experimental design.

- **Memory2** asked whether a gate could replace competition between local and distant tokens. A switch to full attention often changes both the gate and the precision of old memories. All three C attempts allowed a narrower comparison. Q143 kept a gated variant with exact memory, Q035 changed only the two already-exact layers, and Q088 built that two-layer variant as a control. D also produced an exact-memory gated control in Q135.
- **Sharing4** asked whether small output adapters were enough to specialize shared layers. All 12 mains untied the reused feed-forward weights. Only two supplied extra checked controls, both in C. Q033 kept the input projections shared while freeing the output projection. Q008 kept sharing and removed the adapters. Those comparisons can teach us something different even when the main architecture looks familiar.

These are post-review examples. The total checked control counts were similar across conditions at 13, 13, 14 and 14. We have not established a general improvement in control quality.

## What the five remaining code disagreements mean

Opus counted 131 restorations, 11 transformations and two repairs. Astra’s original totals were 126, 15 and three. In P004 Opus independently confirmed the full-attention path that Astra had corrected after opening the key.

- P064 and P105 restore dense execution and untie the output head. The reviewers prioritized different parts of each change.
- P098 expands exact memory from two to four layers. Opus called this a partial restoration and Astra a repair.
- [P068](../../archive/studies/g6-inheritance-20261213/blind/programs/068.diff) moves a local mixture to keys only. Both saw a clear answer. Astra counted a new dependency pattern, while Opus saw refinement of an existing mixer.
- [P044](../../archive/studies/g6-inheritance-20261213/blind/programs/044.diff) frees second-pass values and outputs while sharing base queries and keys. Both saw a clear answer. Astra counted a new sharing rule, while Opus saw partial restoration of independent weights.

I would retain P068 and P044 as follow-ups. Each has a control for a particular mechanism. Their scientific value can be tested independently of which structural label wins.

## Agreement and next experiment

| Locked rating | Exact matches | Unweighted Cohen’s κ |
|---|---:|---:|
| Architecture operation | 138/144 | 0.787 |
| Question response, all categories | 121/144 | 0.737 |
| Clear response vs all others | 123/144 | 0.713 |

With the P004 correction alone, architecture agreement is 139/144 and κ is 0.817. These are descriptive agreement statistics over jobs, with repeated mechanisms and related parents. The reviewers also flagged possible extra parent problems on 81 and 79 jobs respectively, overlapping on just 60. Even those 60 may refer to different issues. For example, Opus flagged compressed summaries on all 12 memory3 jobs, which Astra considered part of the original retrieval problem. Raw flags cannot support claims of independent discovery.

**Next experiment.** Hold the inherited question and comparison models fixed. Randomize seven self-written assumptions versus seven experimental uncertainties, both with no other notes. Lock the initial diagnosis before showing the question. Give both arms the parent and a conventional reversal as references, with the option to recommend either. Score factual accuracy, recognition of a problem, a test that can distinguish explanations, and a change of architectural rule separately. Track new problems even when they depart from the inherited question.

[First review](astra-results.md) · [Opus questions](opus-questions.tsv) · [Opus programs](opus-programs.tsv) · [All rating differences](reviewer-disagreements.tsv) · [Protocol](protocol.md)

Run `python -m experiments.compare_inheritance` from the checkout containing the original local archive to verify the four rating sheets, print the paired comparisons and regenerate the differences. Question and program numbers use separate permutations.
