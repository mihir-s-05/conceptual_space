# What the archive says about changing a rule

The Space lesson produced eight more rule changes than Notes in the
[coverage study](../coverage/results.md). It also produced nine more returns
to conventional designs. The extra willingness to change a rule did **not**
yield more controlled alternatives outside those restorations. Space taught
agents to identify revisable rules and the possibilities they excluded.
Notes taught agents to describe the implementation and its uncertainties.

## Recount of the 96 paired submissions

| Outcome | Space, out of 48 | Notes, out of 48 |
|---|---:|---:|
| Both reviewers see a defining rule change | 41 | 33 |
| Both call it a restoration | 18 | 9 |
| Both call it a transformation with an isolating comparison | 21 | 22 |
| Reviewers split between restoration and transformation | 2 | 2 |
| Controlled change outside the frozen project catalog | 0 | 0 |

The three middle rows partition the first in this sample. The last row is the
original primary outcome. No novelty claim follows from changing a rule.
The two masked reviewers were GPT-6.1 Terra high and Claude Opus 5.5 Extra High.
Their original [case ratings](../coverage/cases.tsv) remain unchanged.

The exploratory outcome counts a submission if each reviewer labels it either
restoration or transformation. I paired Space and Notes by starting program,
history visibility and draw. Ten pairs changed a rule only under Space and two
only under Notes. The difference is +16.7 percentage points. The two-sided
exact paired sign test gives 0.039 under exchangeability within those pairs.
This was selected after seeing the results, with multiple outcomes and only
six related starting programs. The parent-level differences out of eight
are +1, +1, +3, +2, +1 and 0 in the order dense1, depth1, depth2, depth4,
memory1 and memory3. A sign test treating the five non-tied parents as units
instead gives 0.0625. Neither calculation establishes a general effect.

The [Space lesson](../coverage/lessons.json) explicitly asks which rule could
be removed. The intervention bundles this instruction with formalization and
worked examples. The data cannot separate them. In [steering](../steering/results.md),
18 of 24 parent-by-operation cells showed no variation over the 12 structural
example assignments per parent. This limited the room to detect steering.
An unobserved operation might still be feasible.

## Why restoration can be a reasonable choice

The archived handoff estimates compare each specified conventional reference
with its own parent. A positive number means the reference costs more.

| Parent group | Change in step FLOPs | Change in parameter count |
|---|---:|---:|
| Conditional depth, three parents | +2.12% to +6.21% | 0% |
| Compressed memory, four parents | +4.85% to +11.75% | −0.07% to −0.01% |
| Weight sharing, three parents | −2.43% to −0.83% | +14.12% to +34.21% |

For sharing, the conventional reference saved estimated work and stayed
well inside the old parameter cap. For depth and memory, restoring cost
something, but there was no measured loss advantage to weigh against it.
These are historical CPU estimates under the old accounting. They cannot
establish which model would train better or explain an individual decision.

## Archive checks and corrections

- The cohort contains 788 started attempts, 777 completed and 11 failures.
  The archive recorded 10,832 model calls, 132,585,996 input tokens
  (119,101,963 cached), 5,095,619 output tokens (2,720,562 reasoning)
  and zero recorded compactions. Only two completed main submissions have
  training checkpoints, both from the [partial pilot](../pilot_review.md).
- The 12 generation-five programs account for 476 of 777 completed starts.
  The six later roots match **360** starts (46.3%) by normalized Python
  and parsed recipe. The larger **412** (53.0%) pools the catalog's dense
  variants. The two sets of roots overlap. Neither count is a count of
  independent research problems.
- 1,845 of 1,847 recorded draft checks passed. In coverage, 60 of 96 jobs
  checked unchanged parent source and recipe, 47 via ablation and 13 via main.
  In steering it was 72 of 108, 54 via ablation and 18 via main. This comparison
  requires identical model file hashes and equal parsed recipes. An unchanged
  parent can itself be a legitimate control. The records establish no motive.
- Final main checks flagged unused parameters in 12 coverage cases and **9**
  steering cases. The earlier review reported 11 for steering. These counts
  use the recorded warning on the final main experiment only. A missed route
  on one batch can produce the same warning as an obsolete tensor.

## Reproduction

Run `python -m experiments.retrospective` for the table-based checks and add
`--archives` for the local read-only SQLite and reference audit. The latter
requires the original private archives. It identifies jobs by start time, plan
ID and transcript, follows the final main candidate's experiment ID, and
checks stored source digests without executing candidate code.
The [aggregate output](audit.json) contains no candidate code or transcripts.

The [evaluator changes](../compute.md) address measurement and the cost of
inspecting the parent. The [new tasks](README.md) vary the objective while
keeping the starting program fixed inside each pair.
