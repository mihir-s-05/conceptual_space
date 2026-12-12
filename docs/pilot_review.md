# Two proposals for adaptive depth

The interrupted local campaign `pilot-smoke-dag` contains two completed jobs in
wave 1. Both used the original decoder before QK normalization. These cases
illustrate how to apply the [review protocol](review.md). They cannot establish
the rate of transformation, the value of graph tools or a longer-run winner.
The raw archive is local and excluded from Git.

## What actually changed?

| | Job `j001_0` | Job `j001_1` |
|---|---|---|
| Final candidate | `c_4297e7b938d81fe8` | `c_8f4f0a2f2b506204` |
| Proposed rule change | Learn how many refinements to allocate to each token | Learn when to halt each token's recursion |
| Realized change | Reuse one block and mix its successive outputs with probabilities computed from input embeddings | Reuse one block and accumulate a weighted state with a learned halting probability |
| Decisive code | The loop calls `self.block` for every iteration before stacking and weighting all states | The loop calls `self.shared.step` before computing the mask that controls contribution to the sum |
| Constraint judgment | Depth-wise weight sharing is realized. The readout can depend on depth. The executed loop remains dense. | Depth-wise weight sharing is realized. The readout can stop accumulating a token. The executed loop remains dense. |
| Mechanism fidelity | Partial | Partial |
| Evaluated ablation | Fixed shared iteration, final-state readout | None linked to the final submission |

Both jobs suspended `c.fixed_depth` and `c.unshared`. The code provides a witness
for changing the latter. Neither loop demonstrates that some tokens avoid the
underlying block computation. This distinction motivates the revised schedule
and parameter definitions in [box v1](../boxes/lm_state_compute_v1.json).

## What happened at 10% of the training horizon?

The original baseline scored 2.3839 nats. The first candidate scored 2.4413
and its ablation 2.4469. The small advantage over that control does not isolate
adaptive compute. The candidate also changes the readout and introduces an
auxiliary loss. The estimated step costs were 539.12 and 539.02 GFLOPs.

The second final candidate scored 2.5486. Its predicted early advantage over
the baseline did not appear. An earlier candidate in the same job scored
2.5443. That earlier experiment was another proposal. Its score cannot be
used as a control for the final candidate.

| Experiment | Archive purpose | Candidate |
|---|---|---|
| `e_0637a3d89cd5` | Seed control | `c_67283bab5c81dc9f` |
| `e_054edd56e560` | First proposal | `c_4297e7b938d81fe8` |
| `e_87b1385b0dc0` | First proposal's evaluated ablation | `c_fbb29971d52cedfc` |
| `e_4c0932187c46` | Earlier proposal for the second job | `c_5d661d97237105f2` |
| `e_1189cd7f2a77` | Second job's final proposal | `c_8f4f0a2f2b506204` |

## Prior work and the next discriminating test

Both jobs read the reference formulation. Neither issued a graph query.
This leaves the influence of the graph undetermined. The dossier already
describes shared recursion. [Universal Transformers](https://arxiv.org/abs/1807.03819)
and [Adaptive Computation Time](https://arxiv.org/abs/1603.08983) are relevant
precedents for the second job's halting and recurrent updates.
[Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) explicitly routes tokens
to recursive depths. The first proposal's dense mixture of intermediate outputs
does not establish those execution savings. Historical novelty remains unassessed.

A useful next control holds shared weights, iteration limit and loss terms fixed.
Compare a final-state readout, dense learned weighting and actual dispatch of only
active tokens. Trace how many positions enter each block, check that decisions
are causal, and separately report dev loss and measured work. This can distinguish
a better readout from a reduction in executed computation.
