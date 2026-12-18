# Did showing the cost help agents preserve a departure?

**Follow-up review.** The cost line explicitly named a checked alternative. The [cross-study audit](../coverage/catalog.md) shows how much the contrast depends on two starting programs. The results below describe disclosure of that entire message. They leave open how much the numbers alone affected the decision.

**The observed change went in the opposite direction.** On seven depth and memory parents, the classifier counted 23 restorations in 28 attempts with the cost comparison and 16 in 28 without it. The difference came mostly from conditional depth. On one parent the extra cost of running the full feed-forward network was only 2.12%. All four agents shown that comparison chose to run it for every token. All four that did not see the cost kept some form of routing.

This weakens the explanation that making an architecture's savings visible will generally keep agents from undoing it. A small saving can also make the alternative look affordable. We have no measured training results to decide which action was better.

[Protocol](protocol.md) · [All 68 cases](cases.tsv) · [Frozen analysis](summary.json) · [Notebook results](../persistence/results.md)

## What ran

The study `handoff-20261214` used the same seven-fact exercise, permission to change any rule, and private diagnosis before disclosing the parent's unverified question (Q). The two experimental additions were a checked alternative's code and recipe (R) and a short description of the alternative with its relative parameter and step FLOP costs (V). Thus V also identifies the alternative even without the code. All four arms could independently construct and check an alternative.

Every attempt completed. The 68 main submissions and 68 ablations passed CPU checks. All 174 draft checks passed across 953 generation calls. The generator used GPT-6.1 Terra high with Responses and mini-SWE-agent. A separate tool-free Terra high classifier saw only cleaned code diffs. It made 56 calls and reused grades for duplicates. This is one model-family judgment. The eight uncertain grades reflect missing context in the diffs. No jobs were lost.

## Primary comparison

Each parent cell gives the number of confirmed restorations among two draws. When a grade is uncertain, the range extends up to the possible total if all unresolved draws were restorations. A restoration includes a partial return to conventional dense execution, dense attention or independent weights. The figures retain the original classifier labels throughout.

| Starting program | Q | QV | QR | QRV |
|---|---:|---:|---:|---:|
| Depth 1 | 0 | 2 | 0 | 2 |
| Depth 2 | 2 | 2 | 0 | 1 |
| Depth 4 | 0–1 | 2 | 2 | 2 |
| Memory 1 | 2 | 2 | 1–2 | 2 |
| Memory 2 | 2 | 2 | 2 | 2 |
| Memory 3 | 1–2 | 0–2 | 0–1 | 0–2 |
| Memory 4 | 2 | 2 | 2 | 2 |
| **Restorations out of 14** | **9** | **12** | **7** | **11** |
| Possible total including uncertain cases | 9–11 | 12–14 | 7–9 | 11–13 |
| Transformations / repairs | 1 / 2 | 0 / 0 | 4 / 1 | 0 / 1 |
| Exact alternative matches | 0 | 2 | 3 | 5 |
| Distinct normalized programs and recipes within arm | 13 | 13 | 13 | 12 |

The point estimates count confirmed restorations per scheduled attempt. Intervals are percentiles of 20,000 resamples of whole parents, with the original labels held fixed. The last column instead allows every uncertain label to vary in the direction that minimizes or maximizes the contrast. Units are percentage points. A positive difference means more restorations.

| Contrast | Difference | Parents lower / tied / higher | 95% resampling interval | Label bounds |
|---|---:|---:|---:|---:|
| Cost without code, QV − Q | +21.4 | 1 / 4 / 2 | −14.3 to +57.1 | +7.1 to +35.7 |
| Cost with code, QRV − QR | +28.6 | 0 / 4 / 3 | +7.1 to +57.1 | +14.3 to +42.9 |
| Code without cost, QR − Q | −14.3 | 3 / 3 / 1 | −57.1 to +28.6 | −28.6 to 0 |
| Code with cost, QRV − QV | −7.1 | 1 / 6 / 0 | −21.4 to 0 | −21.4 to +7.1 |
| Difference between the two cost effects | +7.1 | 1 / 3 / 3 | −35.7 to +57.1 | −21.4 to +35.7 |

Even the most favorable reassignment of the uncertain grades leaves both cost contrasts positive in this sample. Only three parents contributed a nonzero cost contrast with code available. The seven related parents, two draws per cell and numerous ties limit generalization. Neither the cost nor the code comparison crossed the prospective threshold for reducing reversions.

All five confirmed transformations among the 56 primary attempts occurred without cost disclosure. Three repeated the same Depth 1 idea. The other two changed the size of a routing group in Memory 3 and prevented cross-block attention in Depth 2. Counting different source programs alone would substantially overstate the variety of ideas.

## What changed in the programs

* **A modest cost can be worth paying.** In Depth 1, cases 23, 39 and 63 independently chose to send positive and nonpositive scores to disjoint halves of the 448 optional channels. They retained 256 common channels. Case 52 softened the existing gate. With cost information, cases 11, 21, 38 and 56 all computed the full feed-forward update. Case 11 explicitly predicted that better optimization would pay for the extra work. Its checked control still computed the extra channels but masked their contribution for nonpositive scores. This is a useful comparison even though the main program restored dense execution.
* **Memory converged across different code.** The 32 memory submissions had 25 distinct normalized programs. In Memory 3, case 20 grouped queries in eights and selected a different old chunk for each group, the same idea seen in the [replication](../replication/results.md). The remaining seven returned to full attention. In Memory 2, case 66 changed the normalization in the two already-exact layers and kept the other layers compressed. Treating that as equivalent to restoring dense attention everywhere would obscure a real difference in scope.
* **Sharing remained near its ceiling.** The counts were 3/3, 2/3, 2/3 and 3/3 in Q, QV, QR and QRV. The only two exceptions were from Sharing 2. Those cases are disputed below. With one attempt per arm on each of three parents, this check gives little support for a general response to cost information.
* **Source matches need interpretation.** Across the full panel there were 56 distinct main source and recipe pairs. Exact matches to a checked alternative occurred in 9/34 attempts shown the code and 3/34 that never saw it. Equality alone cannot identify copying. Even identical main programs can be paired with different controls, as cases 11 and 38 demonstrate.

## Review of ambiguous evidence

After unmasking, the Codex assistant checked the full parent and child programs for all eight uncertain cases and several borderline decisions. These observations are a sensitivity analysis. The original case labels, analysis and downstream handoff remain unchanged.

| Cases | What the full code shows |
|---|---|
| 25, 28, 31, 43, 54, 59 | The same one-line change sets `full_attention=True` in every block. The flag reaches the attention module and returns the dense causal result before routing. All six look like restorations. |
| 12 | All blocks receive `exact_memory=True`. They take the full causal attention path instead of pooling old tokens. This also looks like restoration. |
| 09 | Attention still uses the original router. The feed-forward path gets its own trainable vector initialized from it. This is a new ownership rule under the prior replication rubric. |
| 68 | The classifier called this restoration. The base channels lose a multiplier but the same tokens still qualify for the extension. A repair is more plausible. |
| 40, 62 versus 57 | The classifier treated the first two as transformations and 57 as restoration. All three replace shared second-pass attention with separate modules. Copy initialization and the treatment of input normalization vary. All three look like restorations under the conventional-weight criterion. |

Resolving **only** the eight unknowns as above gives restoration counts of 10, 14, 9 and 13 out of 14. Reclassifying case 68 as a repair would take QR from 9 to 8. The alternative readings strengthen the case for reviewing active paths in context. In particular, six uncertain labels came from one repeated diff.

## What carries forward

The [paired notebook study](../persistence/protocol.md) used **Q** for both policies. Any uncertain primary label triggered this fallback. The measured contrasts would also fail both selection rules under the full-code reading. Both arms receive the current parent's own CPU measurements and their branch's subsequent experimental history. Neither receives the P0 reference implementation or its relative cost disclosure. The comparison tests whether an editable record helps a lineage design controlled changes. Quality and historical novelty remain separate questions.
