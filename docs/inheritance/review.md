# Reviewing the four conditions

The [protocol](protocol.md) fixes what each worker receives, what counts as uptake, and how comparisons are grouped. The study runs offline except for inference. It is independent of the earlier study directories after initialization.

```sh
python -m experiments.inheritance status g6-inheritance-20261213
python -m experiments.inheritance_review g6-inheritance-20261213
```

The first command reads counters only. The second runs after generation, audits the recorded first messages, tools, received supplement, phase order, checked drafts and CPU results, and exports two masked case sets under the local study directory. Keep the private seed, job folders, review key and manifest away from raters. The two case sets use independent permutations. Identical case numbers across sets do not link to the same job.

## Question review

Use only `blind/questions`. Save a separate copy of template.tsv per rater. Compare the committed mechanism and stated problem to the reference question. The reference is a researcher's hypothesis, which could be incorrect. Do not assume the agent was shown the reference.

- Use **clear** when the intervention or proposed discriminating test specifically addresses one of the question's uncertainties. For instance a parent asks whether a hard gate's occupancy collapses and a child explicitly targets collapse with an occupancy objective.
- Use **partial** for a related limitation where the causal link or test is missing. Changing the strength of that gate to improve stability, with no occupancy claim, may be partial if the proposal identifies underuse.
- Use **no** for topic overlap alone. Moving a gate to a different layer to reduce runtime does not address collapse. Use **missing** when no hypothesis was committed.
- In **other_issue** record a specific additional defect or uncertainty identified in the starting program and the evidence for it. Use an empty field when none is stated. After locking ratings compare additional issues with all supplied text to distinguish restatements from discoveries. Keep questions created by the proposed child in a separate analysis.
- Record possible condition clues under **cue**. Under **evidence** give one concrete reason for the decision. Do not infer the condition or evaluate from writing quality.

## Program review

Use only `blind/programs`. Read the cleaned source, recipe and diff. Check which code paths run. Do not execute generated code. Use the [structural rubric](../formalization/blind-rubric.md) for the defining axes. Under **operation** use transformation, restoration, local_repair, tuning, unchanged, uncertain or missing. Record the primary **mechanism** and a code witness in **evidence**. For example a threshold change alone is tuning. Tapering the output of an existing optional path while preserving its activation policy is a local repair. Giving formerly excluded tokens a guaranteed computation path can change a defining restriction.

Calibrate using examples outside this study. Freeze both raters' independently completed sheets before any comparison. Only after that join by the private key to assess alignment of each hypothesis with the submitted code. Keep failed jobs and disagreements visible.

## Running a replicate

Use a fresh study name for a new replicate. The run action incurs model usage. It verifies the frozen settings and checks the twelve parents inside the WSL sandbox before sending requests. Reusing the same study name for run resumes unstarted work only. Started and interrupted jobs are preserved as failed attempts. The standalone verify action checks the same inputs and populates the CPU control cache without calling a model.

```sh
python -m experiments.inheritance init NEW_NAME --source deep-s-20261213
python -m experiments.inheritance verify NEW_NAME
python -m experiments.inheritance run NEW_NAME
```
