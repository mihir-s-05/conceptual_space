# Running the conditional depth pilot

The completed three-round pilot has a [results report](results.md) and [48 case records](cases.tsv).

Read the [prospective protocol](protocol.md) before opening any ratings. The pilot requires the local g6-inheritance-20261213 archive, TinyStories manifest, the original evaluator and [WSL CPU sandbox](../../README.md). Set CSPACE_WSL_VENV to the Linux path to the installed evaluator environment. The run command uses paid model inference through the existing Responses configuration. All evaluation is CPU engineering only.

Choose a new study name for a new pilot. Commands below show the first round. Repeat for 2 and 3 after each selection. Run from the checkout root using the project Python environment.

```sh
python -m experiments.depth_pilot verify STUDY 1
python -m experiments.depth_pilot run STUDY 1
python -m experiments.depth_pilot status STUDY 1
```

Verify freezes that round’s jobs and checks each distinct parent. Run includes verification, skips completed or failed jobs, and preserves any interrupted job as a failure. Run exports the masked packets automatically. Use the export action to regenerate them without model calls. Keep the same archive and review seed.

Give the selector only the round’s masked folder and the protocol. Each JSON file includes a pre-reveal diagnosis and witness, the parent question, the commitment, cleaned source, control if submitted and a post-check record. Inspect actual active paths, including conditional execution. Never execute a candidate outside the sandbox. Keep the seven initial observations, jobs and key private until all rounds are scored. In each round directory save ratings.tsv for completed cases only with this tab-delimited header and two-digit case IDs. Use lowercase short mechanism labels and no tabs or newlines in evidence.

```text
case	fact	recognition	uptake	test	operation	mechanism	opening	evidence
```

```sh
python -m experiments.depth_pilot select STUDY 1
```

Selection locks the ratings and both survivor identities per root. Each survivor contributes its checked implementation, recipe and open question. The fixed full-FFN comparison still comes from the original root. Other prior workflow materials never enter the next worker’s context.

After all three selections run `python -m experiments.depth_results STUDY` to audit the links, reproduce the matched comparisons and write cases.tsv in the local study folder. The first round groups repeated pairs by original root. Later rounds use the selected parent slots and remain dependent through common ancestry. Keep the archive with the study. Aggregate tables alone cannot reconstruct the model calls.
