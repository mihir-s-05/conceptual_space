# Reference code and cost disclosure

[Results of all 68 attempts](results.md) · [Case table](cases.tsv) · [Parent-level summary](summary.json)

Read the [prospective protocol](protocol.md) and the [paired notebook follow-up](../persistence/README.md). The study varies what a worker sees after committing its diagnosis. Q is the parent's question, R adds a reference implementation, and V adds a relative work and parameter comparison. The implementation is in [handoff.py](../../experiments/handoff.py), [the isolated runner](../../experiments/blocked.py) and [the review](../../experiments/handoff_review.py).

Use the local generation-six archive, original TinyStories manifest, pinned Windows environment and Linux CPU sandbox described in the [root setup](../../README.md). Keep GPU visibility disabled. For a fresh study, substitute an unused name for STUDY. The generation and classification commands use paid inference. A verified study is safe to inspect with status while generation runs.

```sh
python -m experiments.handoff verify STUDY
python -m experiments.handoff run STUDY
python -m experiments.handoff status STUDY
python -m experiments.handoff_review classify STUDY
python -m experiments.handoff_review report STUDY
```

Verify prepares all arms, checks the frozen prompt digests and runs a common CPU probe per unique parent. Run repeats verification with cached probes. One attempt runs first to catch endpoint failures before fan-out. The Windows environment uses up to 18 simultaneous workers and six sandbox slots. An exclusive lock protects the study. After an interruption run the same study name only once the original process has exited. Started jobs left incomplete become failures. Finished jobs are never regenerated. Classify and report reconstruct submitted programs and audit the actual messages. Classify uses the existing rubric on clean diffs and caches identical requests. Report only uses cached grades.

The study lives under `archive/studies/STUDY/`. Its manifest records dependencies, exact inputs and assignments. The key joins shuffled program reviews to jobs. The case table records the classifier's evidence, exact reference matches, status and check counts. The summary includes parent-specific rates, sensitivity to missing ratings, and the contrast distribution from 20,000 whole-parent resamples. Intervals describe this small panel. The reference-match field compares normalized source and recipe. Several different programs can implement the same idea.
