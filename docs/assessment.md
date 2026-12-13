# First-pass assessment of independent decoder proposals

Use this rubric on the original direct pilot as a development set and on one
fresh autonomous wave per condition. Keep the studies separate. All twelve
scheduled jobs in each study count, including failures and missing proposals.
The primary comparison is the effect of supplying the seven rules (C versus B).
A versus B measures the instruction alone. Each worker starts from the same
decoder with no examples from other workers.

## Before seeing condition labels or training outcomes

Review the parent, proposed change, mechanism, submitted source and recipe.
First state what the parent excluded. Locate the relevant operation in code.
Compare against the same [seven rules](../boxes/decoder_rules_v1.json) for every
job. A reviewer can identify a change outside this list, even in the ordinary
condition. Do not add that rule to the agent prompts during this experiment.

For a proposal with code, require all of the following before finalizing.

| Field | What to record |
| --- | --- |
| Reviewer | Person or model responsible for the judgment |
| Transformation | Exploration, component switch, rule change, representation change or uncertain |
| Parent boundary | The operation the parent excluded, or why its rules still permit the change |
| Changed rules | An explicit list of registered IDs, empty if none, plus any additional rule in words |
| Family and variant | A common algorithmic family and the specific placement or implementation |
| Code evidence | A checkable reference to the relevant operation, including the recipe if applicable |
| Fidelity | Full, partial, absent or uncertain implementation of the proposed mechanism |

Changing width is exploration. A distance penalty with full prefix access
preserves the access rule. A hard local window changes it. Adding a path from
tokens directly to scores can change a rule that the original list omits.
Group short learned filters together even when their placement differs. Record
multiple rules if justified and count the job only once. Record uncertainty
explicitly when the code cannot decide a claim. A proposal without reviewable
code still gets a family and variant, with missing fidelity evidence marked as
such. A missing proposal contributes to the denominator only.

## What can wait

Cross-domain transfer is optional. If claiming one, name the source domain
and describe the correspondence. A reviewer analogy alone cannot establish
what inspired the agent. Literature searches, prior exposure, matches in other
arms, probes and ablation evidence can be added separately. Leave utility and
prediction results open until the appropriate experiment runs.

## Review a wave

Run the first command after all three campaigns finish. Give the reviewer only
`archive/studies/pilot/wave-001/blind/`. Keep the sibling key private.

```sh
python -m cspace study review pilot --ordinary pilot-a --transform pilot-b --formalized pilot-c --wave 1 --blind
# Edit blind/scores.json before revealing conditions.
python -m cspace study review pilot --ordinary pilot-a --transform pilot-b --formalized pilot-c --wave 1 --finalize
```

Each numbered JSON file contains the intended change, the mechanism and the
available implementation, recipe and control. The seed and rules are shared.
The packet omits outcomes, job IDs, condition names, prompts, transcripts,
timestamps and archive identifiers. Masking is best effort. Wording and code
can still suggest the condition. Treat code as text and check the originals
after the first pass if a redaction affects interpretation.

Enter a reviewer once. For each proposal, fill the matching case in
`scores.json`. Leave `packet_id` unchanged. For example, a completed entry
for a gate filter could look like this.

```json
{
  "family": "short causal filter",
  "variant": "Filter the two preceding gate inputs",
  "transformation": "rule_change",
  "excluded_by_parent": "The seed computes each feed-forward gate from one position.",
  "registered_rules": ["c.mixing"],
  "other_rule": null,
  "code_evidence": "SwiGLU.forward adds two shifted gate projections before SiLU.",
  "fidelity": "full",
  "cross_domain": null
}
```

- Use `exploration`, `component_switch`, `rule_change`, `representation_change`
  or `uncertain`. For either type of change, supply registered IDs, a written
  `other_rule` or both. For the other categories use an empty list and null.
- Use `full`, `partial`, `absent` or `uncertain` for fidelity. If no submitted
  code is available, leave the prefilled `missing_code` and `uncertain` values.
  Describe the proposed boundary and family. Leave cases without a proposal null.
- Use a consistent family name across placements. For cross-domain transfer
  supply an object with `source_domain` and `correspondence` only when relevant.

Regeneration preserves the random ordering and editable form. Finalization
checks all entries and verifies the evidence against the campaigns, then writes
`assessed.json` once. It retains the full denominator and identifies every
candidate. A second reviewer should use a different study name. Existing
campaign notes remain independent. After finalization run the same command
without either flag for the [follow-up review](review.md).

## Analysis

Report the fraction of scheduled jobs with a faithful, engineering-valid
rule or representation change. Also report the number of families, the most
frequent family, each rule touched and changes outside the register. Preserve
partial, uncertain and missing cases separately. Look for both wider coverage
of the listed rules and possible concentration within them. Neither a novel
placement nor a known mechanism settles historical novelty.

For this pilot, keep the existing register and the autonomous harness fixed.
Defer directing agents to particular constraints. Revisit the GPU calibration
cohort after examining implementation fidelity and repetition in the new wave,
before collecting training outcomes.

## Select a calibration cohort

To choose a diverse panel without relying on campaign order, prepare an ordered
JSON array using the revealed campaign and candidate IDs. The stratum describes
the reviewed implementation, independently of the prompt it received.

```json
[
  {"source": "pilot-c", "candidate": "c_replace_with_id", "stratum": "reformulation"}
]
```

```sh
python -m cspace cohort init calibration --selection selection.json --task data/tinystories --device cuda
python -m cspace cohort enroll calibration
```

The selection replaces automatic sources, cap, quota and overrides. Use
`reformulation`, `ordinary` or `unclassified`. Initialization freezes the list.
Enrollment checks the task, final submission, engineering checks and duplicate
implementations before adding members. The baseline and known controls remain
separate. Enrollment alone starts no training.
