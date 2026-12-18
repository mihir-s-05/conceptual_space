# Paired evolution with persistent research records

[Results and interruption audit](results.md) · [All 36 attempts](cases.tsv) · [Paired summary](summary.json)

The [protocol](protocol.md) fixes six paired lineages and three steps. Both policies maintain a working record, with either a conceptual space or ordinary research notes. The first step begins with matched code and no inherited notebook. Each later step receives the branch's own checked code, empirical work and parameter estimates, predictions, prior questions, control costs and updated notebook. The two histories can diverge. The [runner](../../experiments/persistence.py) verifies the [handoff study](../handoff/README.md) from cached ratings before selecting a common first handoff. The prior agents' generated solutions remain hidden.

Use a completed HANDOFF study and a distinct new STUDY identifier under the same CPU environment. Run and classify use paid inference. Verify prepares the next available round with CPU probes. Status is read-only. Audit reconstructs the chain, validates the frozen decision and checks each transcript and each transition. A restarted run uses the same names and only begins attempts that have never started.

```sh
python -m experiments.persistence verify STUDY --source HANDOFF
python -m experiments.persistence run STUDY --source HANDOFF
python -m experiments.persistence status STUDY --source HANDOFF
python -m experiments.persistence audit STUDY --source HANDOFF
python -m experiments.persistence_review classify STUDY
python -m experiments.persistence_review report STUDY
```

The decision, round manifests, transition hashes, review inputs and cached ratings live in `archive/studies/STUDY/`. The [review code](../../experiments/persistence_review.py) masks and shuffles operations, question matches and tests separately. The summary reports the first step separately from the two later ones. Calls are stateless, although the classifier and generator are from the same family. Report reproduces the analysis without new requests.

Use the case table to inspect structural and control judgments separately. The intervention changes both how agents write their working record and what their successors receive. A passing control is evidence about the design of a comparison. The CPU probe does not train on a corpus. No outcome here establishes improved prediction quality, historical novelty or discovery of a real training failure.
