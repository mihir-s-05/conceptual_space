# What the decoder agents rediscovered

**Review dated 12 December 2026, Pacific time** · [All 90 cases](cases.csv) · [Source register](sources.md) · [Problem discovery and non-additive changes](problems.md)

The archive shows repeated rediscovery of established methods and a smaller set of interesting differences. The most promising contributions are often specific questions about a new constraint. Once a model can skip computation, for example, how can it learn the value of the computation it skipped? A close precedent for the general problem still leaves room for a good experiment on the proposed solution.

## What already existed?

The table counts one final proposal per completed job, including repeated proposals. It describes evidence available by the time of submission. The detailed chapters cover each case relative to its parent. The seven submissions in the last column represent **six** different design directions because two groups independently proposed the same cyclic parallel block.

| Campaign chapter | Submissions | Precedent | Near | Components |
| --- | ---: | ---: | ---: | ---: |
| [November smoke pilot and December direct prompts](ideas.md) | 14 | 5 | 8 | 1 |
| [Autonomous independent pilots](autonomous.md) | 12 | 9 | 3 | 0 |
| [Four waves from one root](evolution.md) | 16 | 7 | 9 | 0 |
| [Variable depth](depth.md) | 16 | 6 | 10 | 0 |
| [Earlier-token memory](memory.md) | 16 | 3 | 10 | 3 |
| [Parameter sharing](sharing.md) | 16 | 6 | 7 | 3 |
| **All campaigns** | **90** | **36** | **47** | **7** |

- **Precedent** means a primary source demonstrates the central operation in substantially the same setting. Layer count, constants, surrounding architecture, dataset, optimization and motivation may differ. An explicit algebraic specialization qualifies when it implements the same action. This label does not establish identity of whole architectures.
- **Near** means the closest documented design changes something material, such as the quantity being estimated, the information available, the type of gate, or the computational setting.
- **Components** means the search verified individual ingredients but left the defining arrangement unconfirmed. Standard combinations can land here. This is weak evidence for historical originality.
- **Unresolved** would mean insufficient evidence even for a component comparison. No case needed that label. The broader priority question remains open for many cases.

These are unblinded qualitative judgments. They do not estimate plagiarism, the probability of memorization, training benefits, or a population novelty rate. The headline total of 83 includes 47 cases with a material difference. A stricter standard requiring the entire configuration and ablation to match would give a smaller count. A family-level count would be higher.

## Eight comparisons that changed the interpretation

| Archived proposal | Closest verified evidence | What remains distinct |
| --- | --- | --- |
| First and current values mixed equally, four-wave `j001_2` | [ResFormer, equation 7](https://arxiv.org/html/2410.17897v3) gives precisely the 50/50 blend. | Subsequent head-specific and token-dependent variants are separate questions. [Attention Residuals](https://arxiv.org/abs/2603.15031) attends over earlier layer outputs, a different object. |
| Q/K/V filters in five autonomous jobs and other campaigns | [Primer, Figure 4](https://papers.nips.cc/paper_files/paper/2021/file/2f3c6a4cd8af177f6456e7e51a916ff3-Paper.pdf) filters projected Q, K and V. | Kernel, initialization and normalization order vary. [LFM2](https://arxiv.org/html/2511.23404) also uses short convolutions, mainly in dedicated gated blocks interleaved with attention. |
| Repetition caches in direct A and autonomous B | [Iyer and Ostendorf, §3.1](https://www.isca-archive.org/icslp_1996/iyer96_icslp.pdf) use conditional n-gram caches. [Generalized Induction Head, Figure 3](https://arxiv.org/html/2411.00066v2) retrieves successors by matching context. | The candidates apply particular recency weights, gates or logit adjustments. A hashed embedding encodes a phrase without retrieving observed successors. |
| Previous-key/current-value heads in the four-wave run | [KV Shifting Attention, equation 5](https://arxiv.org/html/2411.19574) directly represents that operation by fixing its coefficients. | Head selection and hard shifts are design choices. The training target remains next-token prediction. [Multi-token prediction](https://arxiv.org/abs/2404.19737) trains predictions of several future tokens. |
| Skip a token's query and FFN while keeping its key and value | [Learning to Skip, Algorithms 2–3](https://arxiv.org/html/2311.15436) already describes this asymmetry. | The exact router and its learning signal vary. [Default MoE, §3](https://arxiv.org/pdf/2504.12463v1) estimates unobserved expert outputs with moving averages. The two descendants instead learn token-dependent predictors of skipped block residuals. |
| Add the log of the number of old tokens to a summary score | [ToMe, equation 1](https://arxiv.org/pdf/2210.09461) gives the algebra. [SemantiCache, equations 3–4](https://arxiv.org/pdf/2603.14303) applies it to pooled LM keys and values. | Grouping, the exact recent window and position encoding differ. The correction by itself is established. |
| Alternate or consecutively repeat the middle blocks | [Mixture-of-Recursions, Table 5 and Appendix F](https://arxiv.org/html/2507.10524) compares both patterns with unique endpoints. | Per-visit norms, scales and specific controls vary. [Relaxed Recursive Transformers](https://arxiv.org/html/2410.20672) also establishes depth-specific low-rank corrections to tied weights. |
| Put a causal filter immediately before both FFN projections | [Convolution for Large Language Models, Table 1, P14](https://arxiv.org/pdf/2607.18413) evaluates the same placement. | It was submitted [20 July 2026](https://arxiv.org/abs/2607.18413), after the model's configured cutoff and before the proposal. The initial identity filter, kernel and experimental hypothesis still differ. |

## The seven cases with evidence for ingredients only

The descriptions below name the unresolved step and a test. Each linked chapter contains the supporting comparisons.

| Job | What the search did not establish | Useful control |
| --- | --- | --- |
| [ideas A, 1.0](ideas.md) | A full trainable zero-initialized correction on a tied output embedding, so the two projections begin identical but keep coupled gradients. | Copy-initialize an independent head and compare early gradient dynamics. |
| [independent memory, 1.1](memory.md) | Joint use of old chunk means with a causal gate-only filter inside SwiGLU. | Vary compression and filtering independently. |
| [discussion memory, 2.1](memory.md) | The same three-tap filter on a token stream and a persistent chunk stream. Its taps span radically different distances. | Compare shared, independent and one-stream-only filters. |
| [discussion memory, 2.3](memory.md) | The exact comparison of per-token rotation followed by pooling against endpoint rotation of a normalized pooled key. | Isolate normalization order before attributing a gain to rotation. |
| [independent and discussion sharing, 1.1](sharing.md) | The same three cyclically repeated blocks with attention and FFN reading the same incoming state. Two jobs, one recipe. | Compare sequential and parallel layouts with and without sharing. |
| [independent sharing, 2.0](sharing.md) | Moving FFN width from unique endpoints to repeated interior blocks while keeping total executed width fixed. | Match unique parameter count separately. Reuse changes how many parameters a unit of executed width purchases. |

I would prioritize the skipped-route predictor, the shared filter at two resolutions and the width-reallocation experiment. The first has a close conceptual precedent and a particularly sharp falsification test. The latter two ask whether a new structural relationship is useful. A mechanism can be worth testing even if a literature match is strong.

## Cutoff, priority and provenance

The 88 December submissions list `gpt-6.1-terra` in both campaign settings and returned model records. The archive sets a 1 June 2026 knowledge cutoff and a 26 October release date. For these 88 cases the pre-cutoff counts are **35 Precedent, 45 Near, 8 Components**. Later literature moves [ideas C, job 1.1](ideas.md) to Precedent by its submission date. The other later references refine the comparisons without changing categories. The two November smoke jobs used a different configured model, have no recorded cutoff or returned-model evidence, and both have Near judgments by the time of that pilot. Their individual proposal timestamps are unavailable, and the relevant evidence dates back to 2016–2025.

The bold labels within the six chapters use the cutoff where available. The late change is marked inline. In [cases.csv](cases.csv), `by_configured_cutoff` is blank for the smoke jobs and `at_submission` is the result used in the table. The dates in [sources.md](sources.md) do not establish what appeared in any training set. An earlier paper could be unknown to the model. An idea in a later paper could already have circulated or be independently derivable. A pre-cutoff family resemblance gives particularly little information about the origin of a specific implementation. The archived prompts and agent retrievals are a separate source of evidence.

## What changed across waves?

Across the last 48 jobs, direct precedents decline from nine in the first wave to six in the second. Near comparisons increase from 12 to 15. The count supported only by components stays at three per wave. Across both waves the no-board run has nine precedents, 12 near comparisons and three component cases. The discussion run has six, 15 and three. The repeated cyclic parallel design appears in both runs. These are small, dependent samples with evolving parents. They provide no convincing causal evidence that the board or an extra wave increased historical novelty.

There is a trap in rewarding hard-to-match combinations. Of the six Components cases in these two studies, **four came from the worker instructed to change another rule**. Two of those four are the same cyclic parallel recipe. A score based on failing to find a paper that covers the whole combination would reward a worker for making its description more specific, even when another group independently arrived at the same design. The [case inventory](cases.csv) makes this check reproducible by filtering on `assigned_root`, `at_submission` and `role`.

The more informative result is how a research question first appears and then changes hands. The [problem analysis](problems.md) traces three examples back to sketches, parent text and code, describes all 24 second-wave edits, and proposes tests for deciding whether the newly identified obstacles matter.

## Scope and checks

The unit is a main proposal from each completed job in the [local campaign inventory](../../archive/campaigns/transcripts.md). The 90 main candidate IDs are distinct. All 90 submitted model byte strings were checked against their recorded SHA-256. The 88 exported model files agree with those objects after newline normalization. The two older pilot cases have transcripts and archive objects. There are 71 linked ablation IDs, 48 preliminary sketches, two unrun pilot slots and a separate calibration enrollment of existing candidates and manual controls. These do not count as additional main proposals. Worker suffixes run from zero to three. For example, 2.0 denotes `j002_0`, the first worker in wave two. The CSV joins cases to candidate IDs, recorded parents, paths, source URLs and chapter line numbers. Four reconstruction jobs have no assigned parent and retrieved the seed. Local archive links require the original experimental workspace.

Six parallel reviews started from proposals, implementations and parents. I then checked references, looked for closer matches by equation and operation, and reconciled labels across chapters. Examples include the KV count correction, the four middle-layer schedules, per-position missing outputs, and the difference between a rule and its implementation. The register documents a direct access limitation for one workshop PDF. Search covered public papers, proceedings, author reports and selected reference code. It cannot exclude unindexed, unpublished, differently named or proprietary work. These judgments are separate from the original campaign assessments and were made with the condition visible.

Only the November smoke jobs have early training comparisons in their source campaigns. Both implementations execute all recurrent steps and trail the parent at both reported checkpoints. The other 88 jobs have engineering results only. No benefit or speedup follows from a literature match or passing CPU checks.
