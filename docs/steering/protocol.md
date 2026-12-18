# Do worked examples steer how agents transform a conceptual space?

Freeze this protocol, the [examples](lessons.json), the [rubric](rubric.md) and runner before generation. The question is whether randomly changing the demonstrated operation changes the distribution of chosen mechanisms. The [coverage study](../coverage/results.md) motivated this test. Its two examples both relaxed a single-choice rule.

## Design

Use the identical six starting programs and questions from coverage. Each of three draws on each parent forms a block of six independent jobs. Randomize order within blocks and parent order within draws with seed 2026121501. All 108 attempts count. There is no selection, inheritance, shared archive, peer discussion, web access, reward for novelty or training.

Each job uses GPT-6.1 Terra high via Responses, mini-SWE-agent, the existing research tools, 50 turns and five CPU checks including an optional ablation. Run one first attempt before expanding to 16 workers and six CPU slots. Keep any interrupted attempt, resume only never-started jobs, and verify actual tool calls, handoff, model and checked code against the manifest.

Lock seven observations and a diagnosis before revealing the parent question and two unrelated examples. The same six-entry conceptual-space exercise follows in all arms. In each example all readers see the same facts. Change only the worked response. The demonstration either removes a requirement, inverts a dependency, relocates decision authority, relaxes cardinality, imports an analogy or traces the current design as a neutral diagnostic. The responses are matched within each example under o200k_base. No arm name, explicit instruction to imitate, history list, cost comparison or reference implementation is shown.

The structural comparisons identify the effect of these worked responses. Words and the parts of the vignette they emphasize vary with the operation. The neutral response includes no design change, so comparison with neutral alone cannot isolate operation-specific steering. Analogy is a source of ideas that can accompany any structural change. Analyze it separately. All arms have the same optional opportunity to report an influence.

## Measurement

Use separate shuffled views for the saved first sketch and the checked main program. The sketch reviewer sees the starting code and proposed change. The implementation reviewer sees the starting code and cleaned diff, without the proposal. Neither sees the assigned examples, provenance entry, arm, other grades or history. Remove explicit example references from the sketch. A separate source view contains the proposed change and the original sixth entry. It may reveal wording cues, so never use it for assigning structural labels. A blank or explicit “none” entry supplies no evidence of transfer.

Use one stateless GPT-6.1 Terra high classifier per distinct packet and rubric, with cached grades and no tools. Lock the ratings before joining the conditions. Keep mixed, other, nonstructural, uncertain and missing cases in the denominator. A saved first sketch counts even if later implementation fails. Failed implementations have no code credit. Report operational failures and inspect examples after locking. Same-family grading, possible cue leakage, the small set of related parents and the inherited questions limit interpretation.

## Decision and estimates

Primary endpoint is **specific steering of the first sketch**. Among the four structural arms, for each operation compare the proportion assigned that label in its own arm with the proportion assigned the same label in the other three structural arms. Average those four differences equally within parent, then across parents. This subtracts ordinary preferences for particular operations. Show the full six-arm distribution as well as the four individual comparisons, including each versus neutral.

Repeat on the independently scored code. Report the fraction of on-target sketches whose programs retain the same label, exact program repeats and the sensitivity excluding conventional restorations from positive labels while retaining all denominators. A return to dense operation can remove a constraint. It provides limited evidence of exploratory breadth. Check repeated mechanisms within positive cases before interpreting a shift as greater diversity.

For both stages use 20,000 draws resampling whole parents for descriptive 95% percentile intervals. Use a one-sided randomization check on the primary statistic with 50,000 within-parent, within-draw permutations of the four structural assignments, seed 20261215 and a plus-one correction. Report positive, tied and negative parent counts. A constant bootstrap distribution cannot rule out rare effects. Individual operations, neutral comparisons and code are secondary.

Separately compare the analogy arm with the mean of the other five arms and with neutral on the fraction of sketches with a concrete mapping from another domain. Show direct reuse of the supplied examples separately. Check the proposed mapping against final code before claiming implementation. This measures reported reasoning, never latent provenance.

For a pilot decision, advance to testing differentiated roles only if sketch steering is at least +15 percentage points, positive on at least four parents, with positive code steering and a positive code contrast after excluding restorations. If sketch steering is at most +5 points, pause example-only steering. Otherwise treat it as unresolved. For analogy, require a gain of at least 15 points over the other five, mapped examples on at least three parents and at least two distinct outside sources supported in code before considering a dedicated role. These thresholds guide the next study. No result here establishes literature novelty, training quality or a benefit from evolution.
