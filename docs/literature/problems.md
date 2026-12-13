# When a rule change creates a research question

**Follow-up.** The proposed [matched revision study](../revision/README.md) has now run.
The [question histories](../revision/questions.md) trace the later evidence and limitations.

[Overview](README.md) · [Literature by job](cases.csv) · [Original seven rules](../../boxes/decoder_rules_v1.json) · [Parent-by-parent audit](../../archive/studies/evolution-pair-20261212/conceptual-evolution.md)

A useful question for a reviewer is **what can now go wrong that the parent never had to handle?** A second question is who first noticed it. A worker can inherit a diagnosis and add a good solution. Another can identify a new failure mode and propose a familiar fix. Those contributions deserve different credit.

## Three examples from the actual branches

### 1. How can a decision to skip a block learn that it was wrong?

In a fixed stack every token visits every layer. After hard routing, a skipped position supplies no observed residual for the expensive update it did not take. The inherited active-path gate can receive a task gradient for a visit. A balancing loss can affect a skip. Neither observes the payoff of the missed visit.

The [independent depth worker’s brief and sketch](../../archive/campaigns/independent-20261212-depth/transcripts/j002_0.txt) are the strongest example I found of diagnosing a new issue on an inherited branch. The parent explains how to get gradients through active gates. I found no explicit statement of the missing counterfactual in the material visible before this worker's sketch. The sketch identifies that gap and proposes fitting a cheap predictor of the residual on visited positions. The [discussion depth worker](../../archive/campaigns/discussion-20261212-depth/transcripts/j002_0.txt) also sketches this repair before seeing contemporary peer sketches. Here the preceding worker's proposal and code already identify the missing signal, and its [wave-one transcript](../../archive/campaigns/discussion-20261212-depth/transcripts/j001_0.txt) records prior peer discussion. I would credit the second worker with a repair and give the earlier group credit for recognizing the problem. An absence of explicit wording in an inspected brief cannot establish independent invention.

In both children, multiplying the detached prediction by a probability minus its detached copy adds zero to the forward computation while supplying a backward signal. The independent child isolates that signal to the router and multiplies it by four. The discussion child also allows a gradient into the representation. Both introduce selection bias because the proxy learns from the subset the router chose. [Panda et al., Figure 1 and §3](https://arxiv.org/pdf/2504.12463v1) already address missing outputs in sparse expert routing by estimating per-expert defaults. The estimator and the object being predicted differ here. See [both code reviews](depth.md).

**Discriminating test.** Freeze a checkpoint, randomly sample skips across score bins and force a visit on a diagnostic copy. Preserve the prefix and hold the other routing decisions fixed for a local comparison. Compare the proxy's predicted direction of the task-loss change with the measured change for the target position, and separately with the total downstream change. Include a per-block moving average and a no-surrogate baseline. Record sign agreement, calibration and error on skipped versus normally visited rows. Charge diagnostic work separately. Then compare training under matched compute. If the simple average predicts equally well, the learned predictor has little support even if training improves for another reason.

### 2. What weight should one summary carry when it represents 32 tokens?

Compression creates a counting problem in a joint softmax. With 32 identical old logits and one equally scored recent token, the old group receives 32/33 of the mass. A single equally scored summary receives 1/2. Adding `log(32)` restores 32/33. With heterogeneous keys the sum of exponentials generally differs from the exponential of the mean times 32. A mean value also need not equal the correct weighted value. Rotation at the endpoint and renormalization can change even the assumed summary score.

The [independent memory worker](../../archive/campaigns/independent-20261212-memory/transcripts/j001_2.txt) used the correction in wave one. In the other run, [the parent](../../archive/campaigns/discussion-20261212-memory/transcripts/j001_0.txt) had already considered multiplicity and deliberately omitted it. [Worker one](../../archive/campaigns/discussion-20261212-memory/transcripts/j002_0.txt) and [worker four](../../archive/campaigns/discussion-20261212-memory/transcripts/j002_3.txt) then privately proposed the same correction. Worker four changed to examining rotation order after seeing the overlap. This is useful revisitation and coordination. It would overstate the evidence to count three first discoveries. [ToMe, equation 1](https://arxiv.org/pdf/2210.09461) and [SemantiCache, equations 3–4](https://arxiv.org/pdf/2603.14303) establish the operation externally.

**Discriminating test.** Compare exact attention with compressed attention offline on the same hidden states. Vary within-chunk key dispersion and chunk size. Measure old-group mass error separately from errors in value retrieval. Test mean pooling before and after rotation while controlling normalization separately. The submitted order change also moves normalization. A fixed offset should correct the identical-logit case but can leave large errors on a single unusually relevant token.

### 3. Are two visits to a shared block asking its weights to do incompatible things?

Once different visits share parameters, their updates can conflict even when each visit works well alone. The [first sharing sketch without discussion](../../archive/campaigns/independent-20261212-sharing/transcripts/j001_0.txt) already anticipates this. The [discussion descendant](../../archive/campaigns/discussion-20261212-sharing/transcripts/j002_0.txt) proposes a depth-specific low-rank correction. [Relaxed Recursive Transformers](https://arxiv.org/html/2410.20672) gives direct prior art. It remains possible that any benefit would come from added capacity.

**Discriminating test.** Temporarily make weight-identical copies for each visit so the backward pass gives separate gradients. Check their cosine similarity and norms across batches and compare with a rank-matched shared correction. Negative cosine alone does not establish harm. A successful prediction should identify which visits benefit more from specialization than from the capacity control.

## How much of the search was additive?

The seven seed rules give one way to count boundary changes. A different count would track modules, paths or learned parameters. The two can move in opposite directions. Sharing two FFNs challenges the original requirement for distinct weights, imposes an equality on this implementation, and reduces the parameter count. Untying only attention removes an equality while adding parameters. A training-only surrogate adds a component while leaving every forward decision unchanged at fixed parameters.

The following is a retrospective description of all 24 second-wave changes. Column headings refer to the intended role. Compare with [the original proposals](../../archive/studies/evolution-pair-20261212/proposals.md) and the [code-based audit](../../archive/studies/evolution-pair-20261212/rule-audit.json). The verbs describe a dominant edit and can overlap.

| Group and condition | Develop | Transform | Revisit | Alternative |
| --- | --- | --- | --- | --- |
| Depth, independent | Add a training surrogate | Tie two optional FFNs | Add a small fallback | Replace learned routers with sign tests |
| Depth, discussion | Add a training surrogate | Replace sequential branches with parallel ones | Change the routing input to a bigram | Remove learned routers in favor of signs |
| Memory, independent | Condition the old gate on the query | Route to one of two FFNs and move a filter | Split one summary into four | Replace two learned paths with one joint softmax and means |
| Memory, discussion | Correct summary mass | Tie a new filter across two scales | Normalize the pooled key | Move rotation and normalization before pooling |
| Sharing, independent | Reallocate FFN width | Split one state into two | Release the FFN tie | Release the attention tie |
| Sharing, discussion | Add a low-rank correction | Restrict first-pass context | Reorder repeated visits | Release attention ties and change the FFN cycle |

All 24 retained the broad founding relaxation. The workers classified 16 as retaining and eight as revising the root, with zero restorations. On review, six descendants clearly changed another seed rule, two were borderline and 16 stayed within their inherited set of relaxed seed rules. The two counts of 16 describe different sets. All six clear further changes came from the six assignments asking for one. The same role accounted for the six extra changes in wave one. This is strong evidence of an instruction shaping the search. The data do not establish an intrinsic tendency in the model.

[More is More](https://arxiv.org/abs/2409.02569) observed additive bias on other tasks and other models. [An experiment on problem construction in teams](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2018.02098/full) motivates examining how a question is framed. Neither study validates a creativity score for these agents.

## A small change to the next experiment

The optional [open revision assignment](../../cspace/agents/evolution.py) changes only the transformation worker when its parent is a non-seed candidate. The founding jobs stay the same. An inherited worker can remove, replace, reimpose, narrow, relax or combine a rule, or change an additional one. There is no reward for edit count. Other roles, tools, communication and budgets stay unchanged. The original assignment remains the default for replication. No new research campaign was launched.

For an initial test I would hold communication off, pair the same parents and frozen evidence in both conditions, randomize evaluation order, and conceal the prompts and arm labels from reviewers. A fresh pair of studies shares the initial decoder but can produce different first-wave parents. A strict paired comparison would need explicit replay of the same archived parents. The flag alone does not implement replay. A later effect on other workers through an evolved archive would require a separate group-level comparison.

For each case record these judgments separately. Leave a field empty when it does not apply.

1. **Boundary change.** Which rule held, what replaces it, and what example is now possible or ruled out? Compare with the actual parent and with the common seed.
2. **Mechanism.** Which operations, parameters or information paths were added, removed, retied, reordered or left unchanged? Permit several tags. Include a simpler alternative where one is plausible.
3. **Problem origin.** Was a specific obstacle introduced by the change, already present, or merely asserted? Identify the first visible record and whether the worker was given the diagnosis. Separate anticipation, diagnosis, proposed repair and verified repair.
4. **Test.** State an observation that would distinguish the concern from a budget, capacity or optimization effect. A contrived complication with no discriminating test receives no special credit.
5. **Literature and outcomes.** Judge precedent for the problem and for the repair independently. Keep engineering checks, mechanism evidence and eventual matched-compute utility separate.

My preferred early signal is whether workers identify a consequence of their revised rule that yields a useful test or simpler successor. Record that outcome after generation. Asking every worker to invent a new problem would introduce another demand effect.
