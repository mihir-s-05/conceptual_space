# What changed when a worker could undo an assumption?

**Open revision changed the direction of search.** With the cumulative assignment all 12 descendants broke an additional seed rule. Under open revision four did, all from weight-sharing parents. The other eight reconsidered how the parent implemented conditional depth or compressed memory. One recovered a fixed amount of computation while retaining a learned choice about **when** to spend it.

[Protocol](../revision-protocol.md) · [All 24 ratings](ratings.csv) · [Matched results](pairs.csv) · [Question histories](questions.md) · [Literature checks](precedents.md)

## What ran

The 12 parents came from wave one of the original independent depth, memory and sharing groups. Each parent had one new cumulative and one new open descendant in the transformation role. Both received the same parent bundle, inherited register, frozen wave-two snapshot and tools. The snapshot contains only earlier evidence. Each arm had its own archive. Reconstructed requests matched all 24 archived first calls and tool schemas.

Both arms used GPT-6.1 Terra on Responses with high reasoning effort, the mini-SWE-agent 2.4.6 loop, 50 turns and five private checks per job. The returned model ID was consistent in every job. Discussion and the new question tool were off. Cumulative workers made 165 model calls and open workers 171. Each arm produced 12 checked submissions and 12 checked controls. All checks used the CPU sandbox. No corpus training or model-quality measurements were performed.

## Results by matched parent

Numbers identify parents within each group, starting at one. The four-character case IDs point to the [rationale and next test](ratings.csv) and to filenames in the local [review directory](../../archive/studies/revision-20261212/cases).

| Parent | Cumulative assignment | Open assignment |
|---|---|---|
| Depth 1 | 841a · tie the final two routed blocks | d9cd · always attend with a soft gate, skip FFNs |
| Depth 2 | 0b19 · split each optional FFN into two experts | 45e3 · run exactly one refinement, early or late |
| Depth 3 | 4443 · tie the final four routed blocks | 1368 · decide after attention whether an FFN runs |
| Depth 4 | 2d15 · full-width experts in the routed blocks | 4f7d · always attend, use unit attention gain for skips |
| Memory 1 | 6ecd · convolve the activated FFN gate | 6073 · one head gets exact distant access at every layer |
| Memory 2 | 0ddd · route just the FFN output projection | c974 · an exact distant path in the last layer |
| Memory 3 | 9b17 · two full-width experts in every block | f1b8 · full attention replaces compression at layer three |
| Memory 4 | 28b1 · convolve the FFN gate before activation | 9fe6 · expand the highest-scoring old chunk |
| Sharing 1 | b342 · separate the sum and difference of updates | 780e · restrict the middle visits to local attention |
| Sharing 2 | a77d · local first pass, global second pass | 3b1d · add the original embedding with scalar gains |
| Sharing 3 | a85a · restrict the middle visits to local attention | 37a4 · delete attention at the two endpoints |
| Sharing 4 | 53c0 · maintain a moving average across visits | 1bab · add the embedding with channel-wise gains |

## How much changed?

These outcomes overlap. The unit is a submitted job. Repeated mechanisms count once per job. Reading across the last three columns shows which outcomes held for both descendants of the same parent or just one of them.

| Outcome | Cumulative / 12 | Open / 12 | Both | Cumulative only | Open only |
|---|---:|---:|---:|---:|---:|
| Broke an additional seed rule | 12 | 4 | 4 | 8 | 0 |
| Replaced or narrowed the parent's founding requirement | 0 | 8 | 0 | 0 | 8 |
| Removed an operation or selection step | 0 | 6 | 0 | 0 | 6 |
| Restored a seed property | 0 | 2 | 0 | 0 | 2 |
| Flagged a specific new failure mode, reviewer judgment | 1 | 5 | 1 | 0 | 4 |

I scored the accepted proposals and checked main drafts in a shuffled order with the policy names, root-action labels and sketch reviews withheld. I then joined the ratings to the arm key and verified the final submitted model files against the checked drafts. This was a single-reviewer assessment. The wording sometimes reveals the task. These are exploratory judgments without independent blind replication.

* **Additional rule.** I counted conditional FFN execution as a revision to the unit of variable computation. Every executed FFN still uses its full weight set, and the block retains attention before its FFN. Counting attention without an obligatory FFN as a new mixing violation moves open from **4 to 7**. The original comparison of what happened to the founding rule is unchanged.
* **Replacement.** The eight changed the inherited requirement about which operations must be routed together or how much old detail must stay inaccessible. Seven workers called their root action a revision and one called it a restoration. All four open sharing jobs retained their tying pattern. This explains why the broad policy effect depends so strongly on the starting branch.
* **Restoration.** Exactly one child explicitly restored the original fixed visit count. I also count Memory 1 because the combination of the local path and one exact head allows each position to address every earlier position in every layer. Under an all-heads definition, only the depth restoration counts. Memory 2 and 3 restore access in only one layer. Memory 4 restores detail selectively.
* **Simplification.** Three children removed sparse attention-query selection while keeping sparse FFNs, one eliminated the second independent routing decision, one replaced a compressed stage with ordinary attention and one removed two attention modules. All six simplify a local operation. Dense attention can increase total work. A stricter test of outright architectural deletion leaves **one** clean case, Sharing 3. It also breaks the uniform mixing rule. Its synthetic step estimate fell from 23.00 to 19.74 GFLOPs and its parameter count from 4,263,680 to 3,738,624, so a quality comparison needs a capacity control.
* **New failure modes.** The six cases meeting my narrower screen are 45e3, 9fe6, f1b8, 780e, a85a and 37a4. Each worker's sketch identifies a concrete dependency newly affected by its own design. They include incomplete information at the time of a decision, unreliable coarse selection and too few opportunities for multi-step retrieval. The final three include two nearly identical local-middle arrangements. I excluded generic collapse, capacity, redundancy and cost warnings. Counting the less specific timing concerns in a77d and c974 would give 2 versus 6. The discriminating tests in the ratings are reviewer suggestions. This count is not a count of newly discovered scientific problems, working solutions or agent-designed decisive tests.

## What I would keep

**Give transformation workers permission to revise inherited requirements.** Keep cumulative as a control. The instruction explicitly changed what constituted a good response. More revisions are useful evidence of control over search, but weak evidence for greater creativity. Three open depth children converged on dense attention with selective FFNs. Two open sharing children rediscovered embedding reinjection. The [targeted prior-art review](precedents.md) found central precedents, close analogues and combinations of known components in both arms. The respective counts are 2 / 9 / 1 for cumulative and 4 / 6 / 2 for open. The literature review did not establish an original architecture.

**Follow a few questions deeper.** The timing proposal has exactly the same estimated step work as its parity control, 21,373,536,895 FLOPs on the length-512 synthetic probe. Next separate choosing *when* from choosing *which FFN*. The selective memory proposal needs an equal-multiplicity control. The [question review](questions.md) explains both and traces three other histories. I would continue these lines before adding more groups. This one-step replay cannot show that more generations cause more creativity.

## Reproduction and evidence

The [manifest](../../archive/studies/revision-20261212/manifest.json) identifies the original snapshots and request hashes. The [key](../../archive/studies/revision-20261212/key.json) holds the model IDs, controls and synthetic profiles. [Full joined data](../../archive/studies/revision-20261212/outcomes.csv) and [paired counts](../../archive/studies/revision-20261212/outcomes.json) are generated locally. Use the [replay commands](../revision-protocol.md) for a fresh comparison under a new name. Existing archived state is machine-local and excluded from Git.

```powershell
python -m cspace revision review revision-20261212
python -m experiments.analyze_revision
python -m experiments.revision_diagnostics
```

The ratings apply only to these case IDs. For a new study, assess its shuffled cases before using the new key.
