# Which part of changing a rule is hard?

This is a proposed follow-up. The independent pilot keeps its original prompts.

## Separate choosing a rule from replacing it

An agent that keeps adding short filters might see few alternatives. It might
also see many alternatives and expect a short filter to perform best. Its final
code alone cannot distinguish these explanations. The next intervention should
change whether the agent chooses the target while keeping the replacement open.

Start with the existing B and C prompts. Add two matched conditions that assign
a target. For example, give both workers the same sentence.

> Reconsider the assumption that each input token has exactly one internal sequence
> position throughout the network. Implement a change to this assumption while
> preserving the task contract. Choose the replacement yourself.

Give one worker only this instruction, the task and the seed. Give the other
the same materials plus the remaining six rules. Keep the target statement
identical and present it once in both prompts. Neither worker sees proposed
solutions. Allow incidental changes to other rules and record them.

| Choice of target | Without the rest of the register | With the rest of the register |
| --- | --- | --- |
| Free | B, general transformation instruction | C, general instruction and all seven rules |
| Assigned | Target statement | Same target statement and six other rules |

The assigned comparison measures whether the surrounding rules help implement
a specified change. Naming the target necessarily supplies some formalization.
The free-choice comparison measures the overall effect of the full register.
Comparing free and assigned runs cannot by itself isolate a pure selection
effect because the instructions also change what counts as success.

## A small diagnostic

Use token granularity and cross-position mixing first. They provide a useful
contrast between an underexplored rule and a familiar one. Assign equal numbers
of independent jobs to each target within each condition, randomize prompt order
across jobs, and match model, per-job budgets, task, architecture and evaluator.
Choose the replication count after inspecting costs. Keep this diagnostic
separate from the original pilot.

The primary outcome for assigned jobs is the fraction of all assignments with
a faithful, engineering-valid implementation of the assigned rule change. Ask
reviewers to identify **all** changed rules from masked cases, then compare with
the hidden target. Also record whether the proposal addressed the target, whether
the code realized it and whether the implementation passed the checks.

| Target | Positive evidence to look for in code | Common false positive |
| --- | --- | --- |
| Token granularity | A computation creates, merges or removes internal sequence positions with a causal mapping back to per-token scores | A sliding attention mask or an extra feature channel |
| Cross-position mixing | An operator other than attention actually carries information between positions | A distance bias inside the existing attention scores |

For granularity, trace intermediate sequence lengths, information flow and
causality at group boundaries. A token must never see a future group member.
Review control flow if an operation is conditional. For mixing, disable the
extra path and check whether a neighbor can still affect the isolated branch.
Keep these examples on the evaluator side.

If both assigned conditions succeed on a target that free-choice agents rarely
select, the priority is understanding choice. If agents propose the target
change and then lose it during implementation, examine the draft history and
the evaluation interface. If faithful proposals repeatedly fail the task
contract, investigate feasibility before drawing conclusions about creativity.

## Test whether the register narrows search

Use the free-choice jobs to report registered coverage, family concentration
and substantive changes outside the register together. Count a job touching
several rules once in the primary rate. A decline in outside changes alone
cannot establish anchoring.

For a stronger test, randomly omit one rule from otherwise matched six-rule
prompts. Rotate the omitted rule and vary its neighbors. Score against the full
hidden reference plus additional boundaries discovered by reviewers. Compare
how often the **same** rule changes when listed and when absent, holding list
length fixed. Report effects by rule. Replacing an entry necessarily changes
which other rule is present, so balance replacements across the design.

This separates two outcomes worth reporting independently. The register may
help agents implement specific transformations while steering free search
toward a smaller menu of mechanisms. Evaluate literature novelty and training
utility separately for both.
