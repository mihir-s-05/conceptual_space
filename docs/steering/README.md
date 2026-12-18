# Do the examples steer the ideas?

[Results](results.md) · [Study protocol](protocol.md) · [Worked examples](lessons.json) · [Masked grading rubric](rubric.md) · [Previous coverage results](../coverage/results.md)

The earlier few-shot prompts illustrated two changes from one choice to several. The agents repeatedly proposed turning one routing decision into four. This study tests how much that kind of convergence depends on what the examples demonstrate.

Each worker sees the same two starting situations. A parcel depot assigns vans and a journal assigns proofreaders. Only the worked responses vary.

| Condition | What the examples do |
|---|---|
| Removal | Eliminate a mandatory signature or cover sheet. |
| Inversion | Derive routes from arrival times or issue dates from deadlines, reversing the starting dependency. |
| Ownership | Move the assignment decision from a central planner to individual workers. |
| Cardinality | Allow multiple vans per parcel or proofreaders per article. |
| Analogy | Apply a theatre standby cue to dispatch or a transmission checksum to manuscript versions. |
| Neutral | Trace the existing workflow and investigate delays. |

All six conditions get the same conceptual-space instructions and can propose any design. Each is run three times per starting program across six programs, for 108 attempts. No archive list is shown. The depot responses each use 39 tokens and the journal responses 37 under o200k_base. Including the common question and notebook instructions, the handoff length within each parent is identical across the six conditions.

## Reading the comparison

Suppose all agents remove a constraint, whatever example they saw. All the removal examples will appear to have worked, but agents with other examples will be just as likely to choose removal. The primary score subtracts that background rate for each structural operation. It then averages the four differences. The neutral group gives another baseline. Cross-domain reasoning is measured independently because an analogy can inspire any operation.

The first sketch and the checked code are graded in separate requests. This distinguishes a change in proposed ideas from one that carries through to implementation. The source assessment uses the sketch's own attribution. Naming another field alone earns no transfer credit. The same model family generates and reviews these packets. CPU checks and estimated step FLOPs provide no evidence about trained quality.

## Local workflow

Use the [existing sandbox setup](../handoff/README.md). Study ID is `steering-20261215`. The first verification freezes generation inputs in the local archive and checks the six CPU profiles. Generation and classification use paid inference. Other commands are offline.

```sh
python -m pytest -q tests/test_steering.py
python -m experiments.steering verify STUDY
python -m experiments.steering run STUDY
python -m experiments.steering status STUDY
python -m experiments.steering_review export STUDY
python -m experiments.steering_review classify STUDY
python -m experiments.steering_review report STUDY
```

The generation command runs the first worker before expanding to 16. Its final step audits the transcripts. If interrupted, check the operating system for an active runner and inspect the saved error before resuming in the same study. A started attempt is retained even if incomplete. Status alone cannot distinguish an interrupted attempt from a live one.

Classification automatically runs the export audit, shuffles the three views separately, caches distinct packet judgments and locks each sheet. Explicit “none” and missing entries need no classifier call. A resume reuses cached grades. The report command verifies the three locks, joins their independent IDs, and writes `cases.tsv` and `summary.json` in this directory. The case ID is the sketch ID. Use the corresponding program and source IDs to look up the other views. Keep unmasked packets and the mapping to original job names inside the local archive.
