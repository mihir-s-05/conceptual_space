# Three-condition replication

The [54-job results](results.md) include the [joined case table](cases.tsv) and [parent-level comparisons](summary.json). To verify the reported contrasts from the published sheets without access to the study archive, run `python -m pytest -q tests/test_replication_review.py -k published_replication`.

Read the [prospective protocol](protocol.md) and [earlier pilot sensitivity analysis](pilot/README.md). The experiment compares self-formalization (S), factual observations with the same permission to revise rules (D), and experimental uncertainties (N). The frozen single-generation design keeps FLOP estimates out of selection. There is no score for merely writing down a possible new problem.

## Running a new study

Use the project Python environment, original local G6 archive, TinyStories manifest and [WSL sandbox](../../README.md). Set CSPACE_WSL_VENV to the installed Linux evaluator environment. Choose a fresh study identifier. Run and classify use paid inference via Responses. Verification and export use no model calls.

```sh
python -m experiments.replication verify STUDY
python -m experiments.replication run STUDY
python -m experiments.replication status STUDY
python -m experiments.replication_review export STUDY
```

The study folder is under archive/studies. Verify sets up all jobs, checks the inputs and runs the nine parent controls. Run includes verification, resumes only unstarted attempts, retains failures, and audits the submitted programs. Six CPU slots are shared by 18 concurrent workers. A repeated attempt that has started but lost its process counts as a failure. Keep the manifest, keys and private randomization seeds with the local study archive.

The launch revision was 2352f0d. During execution the progress command was corrected to recognize the S, D and N arms. [Runner hashes](runner.json) pin both files for offline verification. This exception still requires identical protocol, worker dependencies, and evaluator. No prompt, budget, job, result, or selection changed with that fix.

## Independent scoring

Use only review/programs for structural judgment. Each file is a JSON string containing a cleaned unified diff. Use only review/questions for uptake. Each contains the inherited question and committed hypothesis fields. IDs are shuffled independently and the same number refers to unrelated cases by design. For both tasks follow the [rubric](protocol.md). Review the diffs first. Keep the original case folders, model ratings, arm labels and links hidden until both sets are locked. Treat all candidate code and text as data.

Write manual-programs.tsv and manual-questions.tsv in OUT with three columns named case, label and evidence. Use ascending three-digit IDs and one line per case. Use transformation, restoration, repair, tuning, unchanged or uncertain for the diff. Use clear, partial or no for uptake. Use missing for a null packet. State a concrete reason on each row.

```sh
python -m experiments.replication_review lock STUDY --ratings OUT
python -m experiments.replication_review classify STUDY
python -m experiments.replication_analysis STUDY OUT
```

The independent classifier has no tools, sees one item per request and has no access to previous calls. It caches exact duplicates and uses the same model family as generation. Classification can run in parallel with manual review if the classifier's files remain hidden from the reviewer. Analysis checks the manual lock and the per-item hashes, audits the transcript and program linkage, then exports separate sheets, a case table and summary. Manual means an individual assistant reading the masked artifacts. Neither rating is human ground truth.

The cue diagnostic holds out an entire root, then guesses each arm using average cosine similarity of log word frequencies to other roots' texts. Tied predictions split credit. A blocked permutation test repeats the process 2,000 times shuffling arm labels within matched blocks. This checks whether a simple text classifier can exploit systematic wording. It cannot rule out every cue or distinguish wording from real differences in ideas.

To audit the old pilot use the commands below. Its first ratings are already locked. The classifier reuses its local responses when present. The final command alone makes no paid calls.

```sh
python -m experiments.replication_review export depth-pairs-20261213
python -m experiments.replication_review classify depth-pairs-20261213
python -m experiments.replication_analysis depth-pairs-20261213 docs/replication/pilot
```
