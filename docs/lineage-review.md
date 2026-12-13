# Reading the evolution study

See the [frozen design](lineage.md) and [completed study](lineage/results.md). All commands below work offline in the project environment. While the study runs, use the status command. It only reads aggregate counts from the archives. The old generation-one jobs are excluded from the 72 new jobs.

```sh
python -m experiments.lineage_review deep-s-20261213 --status
```

After every worker has finished, prepare anonymized cases. This checks each completed submission against the initial request, accepted calls, disclosure timing, register, CPU results and matching draft. The fresh reviewer gets only the normalized parent and child programs and recipes. Hold back key.json, trajectories, arm, role, sketches, registers and proposals until the rating sheet is saved. Keep the private shuffle seed unchanged. There are 84 packets, including 12 initial seed-to-parent transitions so that branch histories can be reconstructed.

```sh
python -m experiments.lineage_review deep-s-20261213
python -m experiments.lineage_review deep-s-20261213 docs/lineage/ratings.tsv
```

## Blind coding

Read the two programs and their unified diff without executing them. Write UTF-8 TSV with a header of four columns separated by tabs.

```text
case	state	family	evidence
```

* Preserve the three-digit case ID. Use family `missing` for unavailable children. Record which code paths are enabled by the actual configuration. Ignore disabled classes.
* For the child, encode its departures from the [conventional decoder](../boxes/decoder_rules_v1.json) as space-separated `axis=label` entries. A blank state has no coded departures. Use the [eight axis codes](formalization/blind-rubric.md). Use consistent, short operation labels, including composite labels for simultaneous changes on one axis. State denotes a structural restriction, independent of its numeric bounds. A partial reversion retains the surviving restriction. Do not count learning rate, threshold, width, ordinary positional features or normalization alone.
* The family describes the central change **from this parent**. Group variants irrespective of layer number, head number or coefficient. Name a removed restriction by what replaces it. Evidence should state a concrete computational difference or explain why an edit is within the existing space. Score an unchanged mechanism separately from outright failure. Use readable names for new paths beyond the original axes.
* A closer-to-seed state is a direction, with no implication about its desirability. A hybrid may remove part of a restriction even though the number of changed dimensions stays fixed. Read the evidence for that distinction. Code claims of new problems and prior work separately after unmasking.

## After unmasking

Use the case ID to join [the 84 transitions](lineage/trajectories.tsv) with [the 72 new jobs' readings](lineage/readings.tsv). Read the case ID as text to keep leading zeros. Filter by branch and arm before sorting by wave. Each restart has wave 2 and its own G1 parent. It never enters an evolving branch's history. A blank state in the rating sheet means all axes have their conventional values.

The readings export puts the seven initial observations first, followed by the worker's comparison with the inherited register, proposed change, the code reviewer's observation and the worker's next questions and revised register. The first observations were locked before any disclosure. Only the reviewer evidence column represents the masked code assessment. Other qualitative fields are agent reports. Whitespace is normalized for display. The local JSON retains the full text. Regenerating the report also writes readings.tsv next to the trajectories.

The script writes trajectories.json with the full evidence and trajectories.tsv for analysis under the study archive. A chain lists accepted ancestors, skipping failed attempts. For each program count unequal categorical axis values compared to the seed, parent and branch origin. Archive distance uses the nearest of the seed and earlier generations, including all groups. This measures the repertoire across time regardless of actual exposure. Compare with recorded reads and transfers. Restarts are assessed against the initial repertoire only. Same-generation siblings are separate.

The retained, restored and reappeared fields track unchanged non-default values, returns to default and recovery of earlier non-default values after an intervening change. Different non-default values still require inspection for hybrid or entirely new mechanisms. A program digest uses cleaned source and recipe. Matching digests are stronger evidence than matching architecture labels. Neither implies that a mechanism is novel in the literature.

The frontier field marks solutions undominated at the time on the two measured costs alone, pooling evolving branches. This descriptive projection omits quality and cache estimates. Resource recoveries identify a rise above the previous ancestor and the first later return to or below the earlier cost. They do not prove that the intervening rise was needed. Reviewers should separately check the proposed benefit or newly raised problem and the submitted implementation.
