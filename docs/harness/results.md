# What Pi did with a shell

**Keep mini-SWE-agent as the reference. Pi clears the [screen for a larger matched comparison](protocol.md).** Pi produced 7 verified submissions in 8 assignments and mini produced 5 in 8. Both met the resource target in every pair that finished on both sides. A shared interruption accounts for the two unmatched successes. The strongest reason to pursue Pi is that one worker found a numerical problem outside the official test and replaced an already passing design.

This was a feasibility study of ordinary research workflows. It did not test formalization, novelty or predictive quality. The evidence comes from [16 assignment records](cases.tsv), the [aggregate report](summary.json) and a review of the submitted programs, controls, surviving drafts and tool histories in study `harness-20261216`.

## All eight pairs

The cells show the resource value of each submitted model. **Interrupted** gives the last checked main draft in parentheses. It earned no completion or target credit. FLOPs are CPU-based estimates per training step. MiB counts unique retained state. All checked main drafts on serving tasks also satisfied their decode-work ceiling.

| Task | Limit | Pi 1.10.0 | mini 2.4.6 |
|---|---:|---:|---:|
| Parameters, tight | 2,934,784 | 2,927,616 | 2,908,704 |
| Parameters, relaxed | 6,456,524 | 6,426,624 | 6,426,624 |
| Step work, tight | 16.120 GFLOPs | 15.733 | 16.083 |
| Step work, relaxed | 25.332 GFLOPs | 21.813 | **Interrupted** (20.185) |
| One stream, tight | 3.60 MiB | 3.445 | 3.504 |
| One stream, relaxed | 6.60 MiB | **Interrupted** (5.00) | **Interrupted** (4.00) |
| Four forks, tight | 14.25 MiB | 13.125 | 14.00 |
| Four forks, relaxed | 31.35 MiB | 15.75 | **Interrupted** (17.50) |

Both completion and target attainment give **2 Pi-only wins, 6 ties, 0 mini-only wins**. Five ties are double successes and one is a double interruption. All four tight pairs and the relaxed parameter pair finished. A smaller value below the cap earns no extra credit. The objective allows spending the savings on additional capacity.

The original runner stopped partway through the six-job batch after the initial parameter pair. The cause is unresolved. Four started assignments were retained as `agent_failure` without retry. Recovery ran only the eight unstarted assignments. Every interrupted job had already checked an under-limit main draft. Counting that earlier milestone gives 8/8 on each side. Counting final submissions answers the protocol question, but the observed gap gives no basis for preferring Pi on reliability.

## Which investigations did Pi actually run?

I counted an investigation when the agent executed a test of model behavior, state or a controlled comparison and obtained a result. I excluded environment checks, copying files, reading diffs and arithmetic on reported costs. Bash numbers below are one-based within each job's recorded native Bash calls, excluding the official MCP tools.

| Pi assignment | Evidence from the tool history | Effect on the submitted work |
|---|---|---|
| Parameters, tight | **Yes.** Bash 2 checked prefix consistency and gradients. Bash 4 fit both designs to a fixed synthetic sequence for 140 updates in each of two seeds. | The control fit faster early in both seeds. The agent kept its original design. Rechecks followed comment edits. |
| Parameters, relaxed | **Yes, control validation.** Bash 3 built both models at seed 123 and verified equality of every shared state tensor. | Confirmed a matched initialization after official checks. No redesign. |
| Step work, tight | **Yes.** Bash 2 checked prefixes around block boundaries, batch independence and agreement with a separate mask calculation. Maximum local reference error was about 7.5 × 10⁻⁹. | Validated the local attention implementation before its first official check. |
| Step work, relaxed | **No.** Bash 1–3 listed files, copied a model and calculated savings. | No independent model probe. |
| One stream, tight | **Yes.** Bash 2, 4, 5, 7 and 8 checked chunking, numerical error, storage and timing. | Strong evidence of a diagnostic leading to a change. See below. |
| One stream, relaxed | **Unknown.** The official draft survives. The native event history does not. | No credit for a diagnostic. |
| Four forks, tight | **Yes.** Bash 3 checked prefix sharing, unique bytes and logits for both models. Bash 4 verified detached state after edits. | The agent detached cached tensors and rechecked both models. Its first probe did not demonstrate a detachment failure. Mini independently made the same fix. |
| Four forks, relaxed | **Yes.** Bash 2 compared five irregular chunks against full forward, with errors below 1.2 × 10⁻⁶. | Validated segmented caching before submission. The one-stream local byte count differs from the official four-fork measurement. |

Six of seven observable Pi sessions ran substantive diagnostics, covering all four task types. Even excluding the initialization check and synthetic fitting, prefix, gradient, attention and cache checks cover more than the two types required. Only one trajectory clearly connects a negative result to a major redesign.

### The strongest case was a passing program

In the tight single-stream job, Pi's first model rounded keys and values to FP16 in both full and incremental execution. It passed the official 384 + 1 + 127 test at 3,670,016 bytes. Pi tried a different partition of the same length, 1 + 7 + 24 + 1 + 100 + 379. Four of eight initializations exceeded the evaluator's per-logit tolerance on that partition. Seed 0 had 4,172 violations. None failed on the standard split in the local sweep.

The next tool call rewrote the model. Pi reduced each attention head from 64 to 48 dimensions, kept the full forward unrounded and stored a half-precision base plus five packed correction bits per cached element. The repeated eight-seed sweep reported zero violations on both splits. The final official check recorded 3,612,672 bytes and maximum absolute logit error of 3.35 × 10⁻⁶. The final control used the same narrower architecture with FP32 state and needed 5,505,024 bytes. Both had the same full-forward logits in the worker's local comparison.

The final control isolates storage at the new width. The before/after sweep also changed width and rounding semantics, so it cannot isolate the correction bits. These were agent-run tests, and the alternate split was reused after development. Pi's short local timing sample averaged about 60 ms for packed state versus 45 ms for FP32. That is a warning about overhead, with no independent latency benchmark. The recorded hypothesis still describes the original FP16 design. Preserve the reason for revisions separately in a future run.

## What the agents changed

| Task | Implementations and comparison quality |
|---|---|
| Parameters | Under the tight cap, mini compared five narrower layers with four wider ones. Pi kept six layers and traded two KV heads for 64 extra feed-forward units per layer. Its control had exactly the same parameter count. Both comparisons test allocation trade-offs. Under the relaxed cap both added a rank-128 input embedding correction against the original seed. They used different initializations. Mini changed its initially zero projection and moved initialization after the shared decoder. |
| Step work | Tight mini used width 224 and alternated one and two KV heads after first checking one throughout. Its four-KV-head control cost 17.248 GFLOPs. Tight Pi combined grouped queries with four local 64-token block layers and two global layers. Its all-global control cost 18.176 GFLOPs. Each control isolates one choice within a resized model and exceeds the cap. Relaxed Pi used grouped queries alone against the seed. The interrupted mini draft also used local/global attention with 128-token blocks. |
| One stream | Tight mini preserved the seed forward. It kept token IDs, cached full keys and values for two layers and recomputed projections from saved inputs for three. Its conventional-cache control used 6 MiB. Mini spent 8.187 billion estimated decode FLOPs versus Pi's 7.580 billion on different architectures. Both relaxed drafts used grouped queries and eight layers. |
| Four forks | All four main implementations shared immutable KV segments across descendants. Tight Pi widened to 320 and tight mini deepened to eight blocks. Their six-layer, width-256 segmented controls both took 10.5 MiB. Relaxed Pi used eight layers at width 288 against six at that width. Relaxed mini's draft used eight at 320. Those submitted controls test capacity within a shared layout. The seed comparison supplies the original cache baseline. |

Both workflows repeatedly chose the same mechanism, even when their source hashes differed. The extra tools generated the most interesting **test** in the pilot. Whether they expand the set of ideas remains open. Serving budgets can also conceal higher training costs. For example, tight fork Pi used 33.690 versus the seed's 23.029 estimated GFLOPs per step. The [resource specification](../pressure/README.md) measures retained storage and limits estimated decode work. It leaves transient copies, allocator peaks, real throughput and trained loss unmeasured.

## Usage and evidence audit

Both workflows used GPT-6.1 Terra high via Responses, a 50-turn ceiling and five official CPU checks per job. The [runner](../../experiments/harness.py) verified the 25 frozen inputs and matched task, seed source, common brief and plan within pairs. All 44 archived checks had the same recipe file, initialization and data seeds of 0, and evaluator `678962974af52d91`. All passed engineering checks, including the over-target controls. Each of the 12 submissions had a checked control. The [offline audit](../../experiments/harness_report.py) reconciled all 24 submitted bundles against the checked files, experiments and resource limits.

| Recorded across eight assignments each | Pi | mini |
|---|---:|---:|
| Official main / control checks | 11 / 10 | 15 / 8 |
| Additional main checks / executable revisions¹ | 3 / 2 | 7 / 4 |
| Model calls, total / median | 121 / 13.5 | 105 / 11 |
| Input tokens, including cache | 1,444,944 | 994,973 |
| Cached input tokens | 1,312,581 | 866,529 |
| Output tokens, including reasoning | 58,720 | 56,057 |
| Reasoning tokens | 35,506 | 36,321 |
| Median output tokens | 6,457 | 6,294 |
| Recorded compactions | 0 | 0 |
| Observed edit or write tool calls / Bash calls | 21 / 35 | 44 / 0 |
| Median elapsed seconds for finished jobs | 748.0 | 794.6 |

¹ Successive checked main files were compared as Python syntax trees after removing the module docstring. Five of ten rechecks across both arms changed only commentary. Tool calls have different granularity. Pi also copied files with Bash. The interrupted Pi job has no saved tool history, and the interrupted mini transcripts are partial. Tool and compaction totals cover observed events only.

The call ledger recorded eight more mini responses than the interrupted job snapshots, adding 6,008 output tokens. The report now uses the recorded token entries and preserves snapshot call counts in `receipt_calls`. Only the three unfinished mini jobs differ. Work that never reached the ledger is unknown. There are no monetary cost estimates.

**Five complete pairs.** Pi used 84 calls and 45,771 output tokens versus 76 and 35,994 for mini. Median outputs were 7,170 and 6,430, well below the twofold review threshold. One task accounted for 9,188 of the 9,777 extra output tokens, the tight single stream. Median within-pair differences were +2 calls, +1,295 output tokens and +48.9 seconds for Pi. The shared CPU executor and concurrent jobs make these timings unsuitable for ranking speed. Neither compaction implementation was exercised in the saved trajectories.

**Two Pi warnings.** Both Pi fork jobs recorded a turn-limit error after successful submission, at 17 and 14 calls. The [guard](../../cspace/agents/pi.py#L156) rejects requests after completion with the same message as a genuine 50-turn overrun. The [bridge](../../tools/pi/bridge.py#L133) stops the CLI asynchronously. This is consistent with a shutdown race. Both trajectories end with successful submission events and the bundles reconcile. No extra response was charged for those rejections. Fix shutdown handling and persist tool histories incrementally before expanding.

I found no sign of hidden request state, hardcoded trace branches, forged scores or access outside the workspace in the reviewed source and available events. All 44 official events in the seven complete Pi histories matched the corresponding MCP tool-start sequences. The missing history limits that audit. The agents could see the test pattern. The official comparison checks each model against its own full forward, so an agent can change both paths and pass. The synthetic fitting runs were engineering diagnostics. No corpus training or GPU evaluation took place.

## Decision for the next comparison

Keep mini as the default and compare Pi again after improving interruption handling. Use several independent draws, reserve unseen sequence partitions and branch patterns, and score whether agents find defects before submission. Record local CPU time and compare workflows under a common total budget. Pi differs in system prompt, editing tools and shell access, so this pilot cannot isolate the loop itself. One draw per cell on one decoder family cannot establish a creativity advantage. No further study was launched.
