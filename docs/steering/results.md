# Did the worked examples steer architectural changes?

**Pause example-only steering.** In the 72 attempts assigned a specific structural operation, the agent proposed that operation 11 times. Randomly reassigning examples within the same parent and draw would yield 12 matches on average. All 11 matched proposals kept their operation in code. The main limitation appeared before implementation.

The clearest clue came **before the examples appeared**. All 18 agents on Memory 3 independently identified the same problem with letting a single query choose a distant block for 32 queries. Their submissions split evenly between restoring full attention and letting smaller groups choose separately. Every condition produced both solutions.

[Protocol](protocol.md) · [Examples](lessons.json) · [Cases](cases.tsv) · [Estimates](summary.json) · [Sketch ratings](terra-sketch.tsv) · [Program ratings](terra-program.tsv) · [Source ratings](terra-source.tsv)

## What we tested

Each of six starting programs received three independent draws per condition. All agents first locked seven facts and a diagnosis. Then they received the same parent-specific question and the same conceptual-space exercise. Only the two worked responses about a depot and a journal varied. No worker saw the archive, a reference implementation or another worker's output. There was no explicit request to imitate the examples.

**108 of 108 attempts completed**, with zero failed attempts, 1,746 generator calls, 333 CPU draft checks and 102 submitted ablations. Cases 028, 043, 045, 060, 061 and 066 submitted no separate ablation. The CPU estimates for the final programs ranged from 18.13 to 26.30 billion FLOPs per profiled step at batch 1 and length 512. We collected no training losses, GPU timings or evidence of improved accuracy.

GPT-6.1 Terra high generated the proposals. Stateless calls to the same model independently classified shuffled sketches and code diffs under the [rubric](rubric.md). The source assessment used a separate view. The audit verified the handoffs and checked programs, then verified all three locked sheets. Identical review packets shared a grade within each view. There were 108 distinct sketch packets and 95 distinct program packets. Case numbers below always refer to sketches. The [case table](cases.tsv) gives the corresponding program and source IDs.

## Distribution of choices

Each row contains 18 attempts. Entries show sketch counts, with an arrow to the code count where it differed. The analogy and neutral groups provide separate comparisons. An analogy can inspire any structural operation.

| Demonstration | Removal | Inversion | Ownership | One to many | Other structure | Nonstructural |
|---|---:|---:|---:|---:|---:|---:|
| Removal | 9 | 0 | 0 | 3 | 5 | 1 |
| Inversion | 11 | 0 | 0 | 2 | 5 | 0 |
| Ownership | 9 | 0 | 0 | 1 | 2 | 6 |
| One to many | 11 | 0 | 0 | 2 | 4 | 1 |
| Analogy | 8 | 0 | 0 | 1 | 5 → 6 | 4 → 3 |
| Neutral | 9 | 0 | 0 | 2 → 3 | 5 | 2 → 1 |
| **Total** | **57** | **0** | **0** | **11 → 12** | **26 → 27** | **14 → 12** |

“One to many” is the cardinality label. No case received a mixed, uncertain or missing operation label. The grader called all 57 removals restorations, including partial returns to dense execution. The broad “other” group includes tighter sharing, additional paths and alternative schedules. No label measures performance or originality.

### Main comparison

For each operation we subtracted its frequency after the other three structural demonstrations from its frequency after its own demonstration. Averaging those four differences within each parent adjusts for the popularity of removal. The two controls stay outside that calculation.

| Target operation | Own examples | Other structural examples | Neutral | Own minus others, points (95% parent interval) | Own minus neutral, points |
|---|---:|---:|---:|---:|---:|
| Removal | 9/18 | 31/54 | 9/18 | −7.4 (−16.7 to +1.9) | 0 |
| Inversion | 0/18 | 0/54 | 0/18 | 0 (0 to 0) | 0 |
| Ownership | 0/18 | 0/54 | 0/18 | 0 (0 to 0) | 0 |
| One to many | 2/18 | 6/54 | 2/18 sketches, 3/18 programs | 0 (−11.1 to +11.1) | 0 sketches, −5.6 programs |

The primary estimate was **−1.85 percentage points** for sketches and the same for code. The 95% descriptive interval was **−6.02 to +1.85 points** at both stages, resampling six whole parents 20,000 times. Two parents were positive, two tied and two negative. The preregistered one-sided randomization test gave **p = 0.7784** with 50,000 permutations. A separate exact calculation combined all 24 possible assignments within each of the 18 parent-by-draw blocks and gave p = 0.7774. Neither calculation supports increased matching.

The nine removal matches comprise five feed-forward changes (003, 038, 049, 080, 088) and four memory changes (012, 044, 068, 084). The two cardinality matches split a shared router (015) or a block-wide retrieval choice (046). Ten of the 11 matches were flagged as restorations. Counting restorations as zero while retaining the denominators gives **0.00 points for sketches** and **−0.46 points for code** (intervals 0 to 0 and −1.39 to 0). The latter tiny difference depends on inconsistent restoration labels.

### Differences across starting programs

The first four counts use all 18 sketches per parent. The match columns and contrasts use the 12 structural attempts per parent. Expected matches are conditional on each block's observed labels.

| Parent | Removal | One to many | Other structure | Nonstructural | Observed / expected matches | Effect in points, both stages |
|---|---:|---:|---:|---:|---:|---:|
| Depth 1 | 8 | 0 | 3 | 7 | 1 / 1.50 | −5.56 |
| Depth 2 | 11 | 0 | 4 | 3 | 2 / 1.75 | +2.78 |
| Depth 4 | 13 | 2 | 2 | 1 | 3 / 2.75 | +2.78 |
| Memory 1 | 16 | 0 | 0 | 2 | 3 / 3.00 | 0 |
| Memory 3 | 9 | 9 | 0 | 0 | 2 / 3.00 | −11.11 |
| Dense 1 | 0 | 0 | 17 | 1 | 0 / 0 | 0 |

Memory 1 and Dense 1 were uninformative for the primary contrast. All 12 structural draws on the former removed a restriction. None on the latter used any of the four target labels. The bootstrap cannot recover unobserved variation from these parents. In particular, zero counts for inversion and ownership leave open whether the task or the rubric made them hard to elicit.

## What the agents had already decided

I reviewed the initial diagnoses and matched them to the checked changes after unmasking. These observations are retrospective. Each group saw the same starting code, objective and instructions before the diagnosis, and the inherited question accompanied the examples afterward.

* **Memory 3.** All 18 raised the shared remote choice before they saw the question or the examples. In the nine subgroup implementations, eight used groups of eight and one used groups of four (104). The eight-query choice appeared under every condition, including neutral. The cardinality examples yielded one subgroup implementation in three draws, compared with two in three neutral draws. This weakens the idea that the one-to-many examples in the [previous study](../coverage/results.md) were needed to produce its 13 eight-query solutions.
* **Memory 1.** All 18 diagnoses raised lost token-level information in pooled distant memory. Sixteen implementations restored access to individual tokens. Some retained a separate distant path (012), while others switched the entire stack to dense attention (044). The two remaining agents split pools into pairs (085 and 097).
* **Depth 2.** Twelve agents initially focused on the feed-forward width decision. All twelve changed the feed-forward path. Six flagged the cost of attention that executes even when its output is gated down. Four of these changed attention, activating sparse queries (036 and 075) or replacing attention with a local convolution (078 and 094). The other two changed feed-forward computation (056 and 074). The parent already contained a spare sparse-query method. Choosing a problem early may narrow the available solutions, but these associations cannot establish causation.

The 95 distinct program-and-recipe hashes overstate mechanism diversity. **24 of 108 attempts** exactly matched 16 earlier hashes across the [historical index](../coverage/catalog.tsv) and [coverage submissions](../coverage/cases.tsv). Twenty-one matched an indexed main, parent or control, 16 matched a coverage main and 13 matched both. All 24 were removals. This is a lower bound on recurrence. For example, 010, 041 and 079 independently split the optional feed-forward channels into two sign-selected banks, a familiar design in the [family dictionary](../coverage/families.tsv). Equal hashes do not establish copying.

## Attribution, disagreement and counterexamples

**Cross-domain transfer.** All 108 sixth entries were checked. There were 107 explicit “none” entries, handled deterministically. The one other source (060, analogy condition, source 039) was grouped-query attention. The code really did reduce four independent key/value heads to two shared between pairs of queries. This is an internal architectural precedent. No submission reported an operational mapping from an outside domain or direct reuse of the illustrative sources. A separate text check of the sketches found no explicit depot, journal, theatre or checksum borrowing. The measured mapping rate was 0/18 for analogy, 0/90 for the other conditions and 0/18 for neutral. The corresponding differences were zero on all parents. Attributions cannot establish what actually influenced an agent.

**Label sensitivity.** The sketch and code labels coincided in 106/108 cases. This is agreement across two views assessed by one model family. It is not independent inter-rater reliability. I kept all locked labels intact.

* Both discrepancies were in Memory 1. The sketches in 085 and 097 specify two two-token summaries per previous four-token group, reusing the same learned query. Both were called nonstructural. Program 069 repeats the query tensor and was called other. Program 073 reshapes the inputs into pairs and was called cardinality. The code implements the same essential sharing and subdivision. Counting them alike would alter the control comparison, while both lie outside the primary four arms.
* Five restoration flags changed between sketch and code (008, 061, 066, 099, 100). All were Memory 3 subgroup variants. I would consistently treat these as retained sparse routing. The agents still choose one distant chunk per group. Counting all nine subgroup variants as non-restorations and leaving other labels frozen gives **−0.93 points** at both stages. The decision holds.
* The rubric prioritizes cardinality over ownership when one shared choice splits. Cases 015 and 045 gave attention and the feed-forward path separate trainable routers. Both could reasonably be read as reallocating authority. Neither was shown ownership examples. In 082, which did receive those examples, a new output projection was initialized by cyclically shifting the identity. The vocabulary table stayed tied. Its identity-initialized control isolates a specific hypothesis about the initial preference to repeat the current token. The “other” label obscures a potentially useful idea.

## Decision and next test

The preregistered pause threshold was at most +5 points. Advancing required at least +15 points in sketches, four positive parents and positive code contrasts with and without restorations. The analogy condition also missed all three requirements for a dedicated role. **Keep these examples out of evolution as a steering mechanism for now.**

The most informative next test would move the intervention **before problem selection**. Randomly show the same examples before versus after diagnosis, keeping the code, question timing and budget fixed. Score which problem the agent identifies before scoring the operation and final code. Include a small positive control explicitly asking for an inversion or ownership transfer on parents where an independent reviewer has verified such a change is possible. If direct requests work and early examples still do not, prefer assigning the operation explicitly. If even direct requests fail, revisit the choice of tasks and how the rubric treats overlapping operations.

This experiment tests two worked examples in one architecture domain after a diagnosis has been recorded. It cannot establish that formalization generally fails, that a familiar mechanism is unproductive, or that another timing would succeed.
