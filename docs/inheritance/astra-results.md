# What the agents did with the parent’s question

**First review, 13 December 2026.** I would keep self-formalization in the next test and change what the agent has to demonstrate. Agents repeatedly identified a constraint and removed the mechanism that created it. They seldom explored a different way of retaining its useful property.

This is one reviewer’s exploratory reading of all 144 generation-six replays. Opus has yet to rate them. I knew the parents and had seen some run logs. I scored separately shuffled question and program packets and locked both sheets in `c2d3685` before joining them to conditions. Proposal wording could reveal a condition. Keep this report and the linked data away from the next reviewer. No trained losses, real throughput comparisons or literature novelty judgments are available here.

## Did supplying the conceptual space help?

Each of 12 parents contributed three jobs per condition. Clear means the commitment addressed a particular uncertainty in the parent’s archived question. It can still be a poor experiment. The question is an agent’s hypothesis and may itself be wrong. No jobs failed, so completed-only and all-job totals coincide.

| What the worker received or wrote | Clear | Partial | No | Clear difference vs B | Parents ahead / tied / behind B |
|---|---:|---:|---:|---:|---:|
| A · Inherited construction rules | 19 | 12 | 5 | −2.8 pp | 0 / 11 / 1 |
| B · Length-matched implementation notes | 20 | 12 | 4 | — | — |
| C · Parent’s open question alone | 24 | 8 | 4 | +11.1 pp | 4 / 7 / 1 |
| D · Wrote seven assumptions independently | 17 | 14 | 5 | −8.3 pp | 0 / 10 / 2 |

The primary comparison gives me no reason to prefer A to B for continuity. Eleven equal counts also leave little information about small effects. The 12 matched parents share three lineages. Repeated jobs under a parent cannot stand in for independent lineages.

C has the most clear responses, with two qualifications. Counting partial responses as well gives C and B exactly 32/36 each. Removing the four sharing parents gives **17/24 for each** on clear responses. On sharing2, two C workers specified output-only comparisons. On sharing3, two made delayed retrieval explicit, though every worker there untied the feed-forward networks. In this sample, spelling out the question seems more promising for getting a specific test than for diversifying the architecture.

D is the only arm asked to write assumptions. A, B and C first wrote seven uncertainties. Only A and B had comparable supplement lengths. D versus B changes both the initial exercise and the presence of notes. The study cannot identify the causal effect of generating the seven rules alone.

## Recognition and response diverged

| Condition | Restored a conventional rule | Changed a defining rule in a new direction | Local repair | Clear and transformative |
|---|---:|---:|---:|---:|
| A | 34 | 2 | 0 | 0 |
| B | 32 | 4 | 0 | 2 |
| C | 31 | 4 | 1 | 2 |
| D | 30 | 5 | 1 | 1 |
| Total | **127** | **15** | **2** | **5** |

A restoration reverses a particular departure, such as reinstating per-token access to old context. Other nonstandard features often survived. Removing a restriction can itself be creative. This classification records the direction relative to the original decoder, with no judgment about utility or global novelty.

- **73 of 80 clear responses** restored a conventional rule. The remaining seven include two local repairs. Of the 15 transformations, nine went after another problem, one partly addressed the reference and five clearly addressed it. Counting only continuity would miss most of the transformations.
- **All 24 D workers on memory and sharing** identified the key compression, routing or weight reuse rule in their seven observations. Twenty-three reversed the departure. One increased the number of exact-attention layers. All five D transformations came from depth parents.
- **108 distinct cleaned programs** fall into 19 coarse mechanism labels. Five parents produced the same mechanism on all 12 attempts. On memory4, 12 distinct programs gave all heads full-resolution attention. Mechanism labels intentionally collapse initialization, scaling and implementation details.

### The most informative example

The memory3 parent let the first query in a 32-token block choose an older block for all 32 queries in that head. Would later queries need different information? All three D workers independently described that exact asymmetry before proposing a change. All **12/12** workers addressed it. Eleven gave every layer full attention. One went from two to four full layers. Nobody designed a different chooser for later queries.

On memory1, the question asked whether forcing coverage of each four-token group improved on letting learned selectors search the whole segment. Again all 12 chose full attention. This time **0/12** clearly addressed the comparison. The same broad response can earn perfect or zero uptake depending on the specificity of the question.

### Three alternatives worth inspecting

These three clear responses changed a rule beyond restoring dense computation or untying a vocabulary head. The checked files contain the proposed mechanisms. Their empirical predictions remain open.

- **[Depth3 C2](../../archive/studies/g6-inheritance-20261213/blind/programs/068.diff)** moved local history into keys alone. Earlier words could help locate a token without directly blending its query and value with those neighbors. A checked control froze the lag weights at zero. This is my first pick for a follow-up because the control asks whether contextual keys add anything beyond cleaning up queries and values.
- **[Sharing2 C3](../../archive/studies/g6-inheritance-20261213/blind/programs/044.diff)** let the second pass learn its own value and output maps while sharing the base queries and keys. Its checked control freed just the output map and retained the value adapter. Capacity and adapter work still differ.
- **[Memory2 B2](../../archive/studies/g6-inheritance-20261213/blind/programs/119.diff)** alternated local-only and global layers. Some layers now have no direct distant path. This changes access while eliminating the separate memory gate. It also shows why a transformation relative to this parent is a much weaker claim than an original invention.

Two other clear transformations, P064 and P105, combined removing conditional computation with untying the vocabulary head. Treating both as primarily restorative lowers transformations from 15 to 13, with three clear matches. The remaining clear matches are the examples above.

## What the restorations cost

| Family | Restorations out of 48 | Transformations | Median change in step FLOPs among restorations | Median change in total parameters among restorations |
|---|---:|---:|---:|---:|
| Conditional depth | 35 | 13 | +2.95% | −0.02% |
| Memory | 45 | 1 | +8.57% | −0.03% |
| Sharing | 47 | 1 | −0.83% | +32.33% |

Each comparison uses the archived child and its own parent at batch 1, length 512. These are synthetic step estimates and parameter counts. Input-dependent routing, actual memory traffic and training dynamics can change the tradeoff. All 45 memory restorations increased estimated step work. All 47 sharing restorations increased parameter count and slightly reduced estimated work. The task asks for predicted quality at equal training FLOPs. Spending more parameters to remove sharing can be a reasonable choice under that objective.

Even a restoration can contain an interesting implementation. [Memory3 A1](../../archive/studies/g6-inheritance-20261213/blind/programs/058.diff) computed full causal attention in 64-query tiles, skipping whole future tiles. It cost about 1.4% more estimated work than its parent, compared with 11.7% more for the full-matrix implementation in A2. Timing this would be worthwhile.

## Additional problems and implementation checks

I flagged 20, 22, 14 and 25 possible extra parent issues in A through D. After checking supplied text and questionable premises, I retained **10, 20, 13 and 25** as possible additional concerns. These counts are highly sensitive to what the handoff already said. An explicit register supplies many facts that a source index leaves implicit. Similar concerns recur, including lost remote-token identity and interference between shared layers. The 68 cases count jobs, and several jobs raised the same concern.

I excluded ten A cases conservatively where the concern largely repeated a supplied restriction. I retained more specific inferred consequences, such as the discontinuity at the routing threshold in Q039. I excluded Q053 and Q054 for assuming a seventh visit in a six-visit parent, and Q127 for relying on different attention masks within pairs that actually use the same mask. Q054 also contains a valid readout concern. Counting it would add one to B. The largest plausible signal for D is a willingness to turn to other problems. Against B, the filtered count is higher on three parents, tied on eight and lower on one. This is weak evidence.

I compared all committed changes with the active code. The main mechanism was present in all 144 at the level of the labels used here. This judgment does not validate the rationale, every constant, compute matching or predictions. The study separately verified 54 optional control submissions on CPU.

**Correction after joining.** In [P004](../../archive/studies/g6-inheritance-20261213/blind/programs/004.diff) I originally counted a local repair. Its constructor passes `exact_memory=True` in every layer. The mixed version was the control. P015 really does restrict the new path to two layers. The locked counts were 126 restorations, 15 transformations and three repairs, including 72 restorations among 80 clear responses. The tables above correct P004 only. The original sheets are unchanged.

## Next test

I would keep the freedom to reverse a choice. Put the parent and its strongest conventional reversal in the evaluation set up front. Ask which tradeoff a proposed third design improves, and let the agent recommend either reference if it cannot justify an alternative. This changes the research task, so test it separately from any change in prompting.

Start with memory3. Measure delayed retrieval by position within the block, alongside loss, actual work and memory. A later query may benefit from selecting a different chunk even if the first query works well. Permit temporary regressions across generations. For a clean test of self-formalization, compare seven assumptions to seven uncertainties, both without inherited text, on identical parents with identical references and budgets. Lock a diagnosis before showing any parent question. Score whether a new mechanism preserves an advantage under a measurable tradeoff and whether the diagnosed failure actually occurs.

## Reproduce

Run `python -m experiments.analyze_inheritance` in the original checkout with the local archive. This reads the locked ratings, checks the matched design and packet hashes, and regenerates [summary counts](astra-summary.json), [parent cells](astra-parents.tsv) and the private [linked rows with first-reading evidence](../../archive/studies/g6-inheritance-20261213/astra-linked.tsv). The [follow-up sheet](astra-followup.tsv) uses question numbers and one-based observation indices. Its issue checks and implementation comparisons were made after opening the key.

[Protocol](protocol.md) · [Run audit](run.md) · [First reviewer rules](astra-method.md) · [Question judgments](astra-questions.tsv) · [Program judgments](astra-programs.tsv)
