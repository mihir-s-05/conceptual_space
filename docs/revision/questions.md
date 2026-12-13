# What research questions survived across generations?

[Study results](README.md) · [How to reproduce the comparison](../revision-protocol.md) · [Earlier problem analysis](../literature/problems.md)

The strongest evidence of progress across generations is a **better test**. In the independent depth group, a child kept its initial solution but made its control substantially more informative after reviewing earlier work. In the four-wave study, a worker explicitly reused a first-wave mechanism three generations later. These are different kinds of continuity. The archive has strong evidence of architectural inheritance, some evidence of problem refinement and little direct evidence of deliberate transfer of unresolved problems across groups.

## What a worker actually saw

The offline export covers 88 jobs across four sources. These include the original parents once and their 24 new paired descendants. Each record keeps the arm, parent, wave, transcript digest, times of the accepted sketch and commitment in model turns, recorded issues, proposed tests and retrievals. The transcript links include the supplied brief. There is no access to private model reasoning.

| Archive | Jobs | What to look for |
|---|---:|---|
| [Single group over four waves](../../archive/studies/evolution-20261212/questions.md) | 16 | Mechanism transfer and a return to a much older parent |
| [Linked groups without discussion](../../archive/studies/independent-20261212/questions.md) | 24 | Private sketches and on-demand research history |
| [Linked groups with discussion](../../archive/studies/discussion-20261212/questions.md) | 24 | Peer coordination after private sketches |
| [Matched descendants](../../archive/studies/revision-20261212/questions.md) | 24 | Two policies with the same first-wave evidence |

There were 24 eligible second-wave workers in the earlier linked studies. Five opened older transcripts, all in the revisitation role. Four did so only after sketching, and one did so before sketching. Every opened transcript was from the worker's own group. In the matched study, all 24 workers had the transformation role. None opened an older transcript. Three workers in each arm received nonempty lists of earlier jobs, including peer summaries. Two cumulative workers opened the same in-group candidate. There was no explicit other-group candidate read in either set of second-wave jobs. Group summaries were visible on request, so the lack of full reads cannot establish independent invention.

The old history filter matched campaign names. Six earlier second-wave searches by starting rule returned nothing. The matched replay deliberately preserved that behavior. Five more such searches failed, all in the cumulative arm, and one of those workers retried without a filter. The two policies had the same opportunity to retrieve evidence, but actual exposure varied. Fresh studies support both names and rule IDs. This matters for any claim about willingness to consult the archive.

## Question histories

### 1. How does the router learn about missed work?

**Origin.** A [first-wave depth worker](../../archive/campaigns/independent-20261212-depth/transcripts/j001_2.txt) anticipated that hard selection might deprive skipped tokens of a learning signal. The [revisitation worker](../../archive/campaigns/independent-20261212-depth/transcripts/j002_2.txt) proposed a cheap fallback and initially planned to disable it for comparison. It then read the earlier transcript, starting on turn four. In its committed test it kept the forward computation and detached the fallback's gradient through the routing probability. This better separates additional forward capacity from the gradient effect, though it also affects upstream derivatives. The timing supports a possible contribution from history. The transcript alone cannot establish causation.

**A different solution.** Another [child on a different parent](../../archive/campaigns/independent-20261212-depth/transcripts/j002_0.txt) proposed a predictor trained on visited examples with a zero-forward gradient term. Its own sketch flags bias on skipped examples. A [parallel discussion branch](../../archive/campaigns/discussion-20261212-depth/transcripts/j002_0.txt) reaches the same family of solutions after inheriting a more explicit diagnosis. No worker has resolved the resulting selection-bias question. Sample skipped positions, compute the missing update offline and measure sign agreement with the predicted effect by routing-score bin.

**What happened in the replay.** Three open descendants kept conditional FFNs and always ran attention. This avoids missing attention updates. It does not reveal the value of an FFN that did not run. The fourth made selection complementary and identified another limitation. Its early decision cannot use the state at the later site. The two original second-wave repairs were outside the replay snapshot. Related questions can recur without direct transfer.

### 2. Does fine retrieval help because of detail or because a chunk receives more weight?

[The earlier memory branch](../../archive/campaigns/independent-20261212-memory/transcripts/j001_2.txt) used a log-size adjustment. In the discussion run [two private sketches overlapped](../../archive/campaigns/discussion-20261212-memory/transcripts/j002_0.txt) and [one worker switched to pooling and rotation order](../../archive/campaigns/discussion-20261212-memory/transcripts/j002_3.txt). This is a case of coordination around an existing problem.

The [new selective expansion proposal](../../archive/studies/revision-20261212/open/independent-20261212-memory/transcripts/j002_3.txt) identifies the risk of selecting the wrong chunk using a compressed key. I found a second issue while checking its attention formula. With a zero query, two old chunks and one current token, all visible logits are equal. One summary has probability 1/3. Replacing it with four exact entries raises the chosen chunk's total probability to 4/6. Duplicating its mean four times gives exactly the same increase without restoring any detail. Full attention to all nine original positions would give that chunk 4/9. Subtracting log(4) from the four expanded logits recovers 1/3 in this example. This last manipulation preserves the parent's weighting and need not approximate full attention on heterogeneous keys.

This is **my diagnosis**. The worker's own test compares against the compressed parent. A [sibling's final-layer control](../../archive/studies/revision-20261212/open/independent-20261212-memory/transcripts/j002_1.txt) suggests the missing comparison. Duplicate the selected mean four times, then separately vary oracle versus learned chunk selection. This is a specific opportunity to transfer a control across branches. Neither sibling saw the other.

### 3. Does the timing of computation matter independently of the amount?

[The first-wave parent](../../archive/campaigns/independent-20261212-depth/transcripts/j001_1.txt) can process zero, one or two optional FFNs per token. The [new open child](../../archive/studies/revision-20261212/open/independent-20261212-depth/transcripts/j002_1.txt) spends exactly one, after block two or four. The early choice has access to less context from prior layers but more opportunities to affect subsequent attention. The worker recognizes the information asymmetry and commits a position-parity control.

The early and late FFNs still have distinct weights. A gain could reflect expert specialization. Tie their weights, compare learned timing to a fixed or shuffled schedule matched for early-route frequency, and measure the downstream loss of each forced choice on a diagnostic copy. This is worth testing even if the best model remains fixed depth. A parent assumption has been separated into two independent design decisions.

### 4. What state does a shared operator need across visits?

The earlier [parallel two-stream proposal](../../archive/campaigns/independent-20261212-sharing/transcripts/j002_1.txt) looks different from the [new signed memory proposal](../../archive/studies/revision-20261212/cumulative/independent-20261212-sharing/transcripts/j002_0.txt). For a given pair of attention and FFN updates A and F, the old streams receive 1.5A + 0.5F and 0.5A + 1.5F. Their average therefore accumulates A + F, and their difference accumulates A − F. The new state carries exactly those two coordinates. The new implementation uses serial sublayers and learned read coefficients, so the complete models can behave differently. The earlier result was unavailable to this worker.

The [analytical checks](../../experiments/revision_diagnostics.py) verify this identity for a sequence of supplied updates. To test the contribution of the new read policy, hold ordering fixed and compare learned coefficients with the fixed coefficients implied by the older streams. Counting two named state designs as two independent discoveries would overstate diversity.

### 5. Does more evolutionary depth produce a scientific agenda?

The [four-wave archive](../../archive/studies/evolution-20261212/README.md) supplies the longest trace. One lineage preserved [early lexical values](../../archive/campaigns/evolution-20261212/transcripts/j001_0.txt), [localized early attention](../../archive/campaigns/evolution-20261212/transcripts/j002_0.txt), [adopted a different branch's shifted keys](../../archive/campaigns/evolution-20261212/transcripts/j003_0.txt), then [added context to the lookup](../../archive/campaigns/evolution-20261212/transcripts/j004_0.txt) using a first-wave donor. The fourth proposal addresses ambiguity when the same predecessor occurs in different contexts. A separate [wave-four worker](../../archive/campaigns/evolution-20261212/transcripts/j004_2.txt) returned directly to the first lexical-value parent to test whether the blend should depend on the source token.

This is credible multi-generation reuse. No corpus measurement forced the next question. A stronger demonstration would see a descendant explicitly cite an earlier uncertainty, choose a new discriminating test, observe its result and change direction. For the next run I would keep group count fixed, continue a few branches deeper and count these transitions per eligible descendant. Preserve a matched history-only arm if testing question search.

## Using the index

For fresh groups, `python -m cspace evolve init NAME --question-index` enables `search_questions` for every role. Add the task and executor settings as usual. Search covers completed earlier waves of the same linked study, including failed attempts with a sketch. Text matches all case-insensitive query terms within the returned fields. A page has at most four jobs and each text field has an 800-character excerpt. Use the returned ref to inspect the transcript. A null explicit question means the index has only proposal or sketch material. Optional `open_question` records an unresolved issue. Optional `revisit_question` cites a previously retrieved ref on a later turn. This tracks the worker's claim separately from code donor credit. No mechanism is automatically marked resolved.

Offline commands read the archived records directly. They do not alter earlier prompts or require model calls.

```powershell
python -m cspace questions evolution-20261212
python -m cspace questions independent-20261212 --kind linked
python -m cspace questions discussion-20261212 --kind linked
python -m cspace questions revision-20261212 --kind revision
```

Each command creates `questions.md` and `questions.json` under the study directory. Null timing means no matching stored call was found. A read only counts as earlier if the result could have arrived before the corresponding model turn. The five histories above are selected interpretations. The export does not infer semantic equivalence or discovery from word overlap.
