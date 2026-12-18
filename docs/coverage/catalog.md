# What had the agents already tried?

Across 14 groups of experiments, **573 completed submissions yielded 468 distinct normalized programs and recipes**. The catalog assigns one primary intervention to each main submission using 107 descriptive categories. These categories include restorations, local repairs and tuning. The number of categories depends on how finely the interventions are divided. It is not a count of original inventions.

[Program and control index](catalog.tsv) · [Mechanism definitions](families.tsv) · [Primary annotations](assignments.tsv) · [History by study](history.json) · [Starting designs](roots.json)

## Reassessment

The 68 jobs in the handoff study produced 56 distinct programs but only 14 primary families. **Every one of those families had appeared in an earlier study.** In the notebook study 23 of 25 completed submissions used an earlier primary family. The two other labels describe removing adapters and changing initialization. Both reached an exact endpoint already in the archive.

The eight notebook cases that earned credit under the original rule-change measure illustrate why the endpoint and the path both matter.

| Program | Change | Earlier observation |
|---|---|---|
| P002 | Route to one of two channel groups in addition to common channels | Handoff 63 |
| P015 | Two key/value heads for four query heads | Replication 49 |
| P018 | Select a distant chunk once per eight queries | Handoff 20 |
| P019 | Delete adapters after untying feed-forward weights | Handoff 13 had identical normalized final code and recipe after a different edit |
| P025 and P033 | Four local layers using current and previous 64-token blocks and two global layers | [Ideas C, first worker](../literature/ideas.md#ideas-20261212-cj001_0--alternating-local-and-global-attention) |
| P032 | Add hashed adjacent-token embeddings | [Inheritance 023 and 138](../inheritance/opus-programs.tsv) used two hash tables |
| P034 | Mix the two prior positions into the feed-forward input | [Deep evolution 070](../lineage/ratings.tsv) |

These are retrospective mechanism matches. They do not establish copying, prior training exposure or equal performance. P019 was a clean adapter experiment relative to its immediate parent. That local contribution coexists with an earlier identical endpoint. P017, an uncertain case outside this table, likewise reached Handoff 02 and 45 after removing copied initialization.

## Corrections to earlier interpretations

* The [handoff](../handoff/results.md) cost line named the conventional design and called it checked. It could cue the choice. Without reference code, omitting Depth 1 and 4 changes confirmed returns from 9/10 without the cost line to 8/10 with it, or 10/10 in both after resolving the three unknowns from source. With reference code, the remaining five parents still move from 5/10 to 7/10 on frozen labels. The study identifies the effect of the whole message. It cannot isolate how agents value a specific saving.
* The [notebook](../persistence/results.md) interruption left five comparable pairs in step 2 without notebooks. Each arm had one tested change among those five. Step 3 gave every worker a notebook but different code across each pair. The branch outcomes remain descriptive. They cannot isolate the benefit of reading a persistent space.
* P025 and P033 had different ancestors but effectively the same six-layer dense attention design immediately beforehand. The 64-token boundary prediction was untested and neither case had a successor. The same-mask dense control addresses computational work. Testing the boundary effect requires changing alignment or visibility, for example by shifting blocks or using a sliding window.

## Scope and method

The source is the frozen set of completed research jobs in the campaign and study archives listed in [the census](../../experiments/mechanism_catalog.py). The original pilot, direct submissions, autonomous agents, evolution, independent and discussion groups, revision, formalization, deep evolution and restarts, inheritance, depth, replication, handoff and persistence are included. A cloned wave is counted once by job ID, original start time and transcript hash. The unused SDN setup and unstarted jobs produced no proposals. All eleven interrupted attempts remain in the index. Separate controls contribute 418 entries with 381 distinct programs. Sixty-seven controls exactly match a main in the combined corpus. The unsubmitted drafts, starting controls and repeated evaluations are outside the generated submission count.

The index binds annotations to paths, jobs and program hashes. It normalizes source without execution and records the parsed tree hash, source-plus-recipe hash and available parameter and work fingerprints. Blank fields denote unavailable evidence. Four early independent restarts had no research parent designated. Compare work only on the same convention, batch and length. Equal work is a clue, never proof of equivalence. The early smoke pilot contains two trained runs. The catalog uses implementation evidence only.

The annotations combine prior case-level reviews with retrospective assistant grouping. One label captures the primary intervention, so a mixed proposal may have additional mechanisms. This is a working taxonomy. A family can represent a change of access, an ownership decision, a timing policy or a repair. A new label can therefore describe a familiar endpoint. Secondary controls are indexed for exact matches but do not get separate main-intervention labels. Review any apparent novelty against them before drawing conclusions. In history.json, new means absent from earlier groups in the listed study order. Draws within a group never count against one another.

The new study shows a randomized list of families previously tried on that exact starting code and recipe. P001 additionally pools the original six-block dense seed and P035, which differ in equivalent attention implementation or expression formatting. This broadens the dense list to 53 submissions. The other five lists each have 29–33 submissions. A separate project-wide check detects familiar techniques transferred between parents. All exposure lists and annotations were fixed before the new draws.
