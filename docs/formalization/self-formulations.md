# What the agent saw in its own conceptual space

Each numbered statement is the worker’s original pre-hypothesis text. The remaining columns and the short note underneath are my interpretation after unmasking. Use the [coding guide](register-review.md) and [human catalog](../../experiments/formalization-parents.json) alongside the text.

**Reading the codes.** The seven reference axes use the [implementation rubric](blind-rubric.md). I also credited three structural observations outside that list. `io` ties the embedding to the classifier, `fusion` describes whether two sources compete or are separately normalized, and `uniform` requires one topology across depth. These labels describe recognition. They do not introduce extra ways to win the primary test. I treated numeric size, ordinary normalization, Q/K details and the positional encoding implementation as details. Mixed rows combine structural and lower-level facts. A single mention of a residual need not assert that there is only one persistent stream.

## depth1 · case 036

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | The model uses six sequential residual transformer blocks with a constant 256-dimensional representation; this depth and width are architectural choices, not task requirements. | detail | — | accurate |
| 2 | Every block combines causal multi-head self-attention with a tokenwise SwiGLU MLP in sequence, using pre-normalization and residual additions. | rule | mixing | accurate |
| 3 | The first four blocks update every token, whereas the final two update only tokens whose independent learned router score is positive. | rule | depth | accurate |
| 4 | Even in routed blocks, every token supplies keys and values, while only selected tokens compute queries, attention outputs, and MLP updates. | rule | depth+memory | accurate |
| 5 | Attention uses four equally sized heads with normalized queries and keys and rotary position encoding; these are choices rather than required properties of causal prediction. | detail | — | accurate |
| 6 | Input embeddings and the output classifier share the same weight matrix, tying representation geometry to vocabulary prediction. | rule | io | accurate |
| 7 | The router makes hard, position-local decisions without an explicit fixed per-sequence capacity or load-balancing objective; causality and batch independence are separate task constraints. | rule | depth | accurate |

**Changed restriction** · Items 3, 4, 7. Every position supplies K/V. The last two blocks lose the hard selector on queries and MLPs. The no-capacity qualification in item 7 is useful.

**Committed change** · Use the existing ordinary pre-norm attention-plus-SwiGLU Block at every depth, removing the two token routers and their conditional query/MLP execution; keep width, depth, embeddings, initialization scheme, and training recipe otherwise unchanged.

## depth2 · case 011

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | The model uses a uniform-width, five-layer residual stream with four attention heads per layer; this depth and width are architectural choices, not task requirements. | detail | — | accurate |
| 2 | Every layer mixes context through full causal softmax self-attention, with each head attending over all preceding positions. | rule | memory | accurate |
| 3 | Position enters through rotary transformations of queries and keys rather than through an independent positional embedding or recurrent state. | detail | — | accurate |
| 4 | Each block applies the same positionwise SwiGLU computation to every token, independent of its surrounding tokens except through its input representation. | rule | ffn | accurate |
| 5 | Two extra positionwise refinements use a learned positive-score threshold to decide independently whether each token receives additional computation. | rule | depth | qualified |
| 6 | Attention and feed-forward updates are pre-normalized and added to a persistent residual stream, with reduced initial residual projection scale. | mixed | — | accurate |
| 7 | The input token embedding matrix is also the output classifier, tying token representation and prediction parameters. | rule | io | accurate |

**Changed restriction** · Item 5. The score is learned and the comparison is fixed at zero. Item 5 captures conditional work but its wording could imply a learned threshold. The two selective updates disappear.

**Committed change** · Replace both hard-routed positionwise refinement modules with one additional standard causal attention-plus-SwiGLU block, and narrow all SwiGLU hidden layers from 704 to 576 to keep estimated per-token compute approximately comparable.

## depth3 · case 046

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | The decoder represents context by composing six residual transformer blocks, with distinct parameters at each depth. | rule | sharing | accurate |
| 2 | The first two blocks update every position, while later blocks assume a learned binary, per-token decision can skip both attention and MLP updates. | rule | depth | accurate |
| 3 | Each active query may attend globally to all preceding positions rather than to a restricted locality pattern. | rule | memory | accurate |
| 4 | Position enters attention through rotary query/key transformations, encoding relative offsets without learned absolute position embeddings. | detail | — | accurate |
| 5 | Each block alternates a cross-token attention update with a positionwise gated nonlinear MLP update. | rule | mixing | accurate |
| 6 | All attention heads in a block have the same dimension and use separate learned query, key, and value projections. | detail | — | accurate |
| 7 | Token embeddings and the output classifier share one weight matrix, tying input and output token representations. | rule | io | accurate |

**Changed restriction** · Item 2. The later four blocks can bypass both updates. The child trades this for a five-block fixed schedule. Fused QKV has distinct projection slices.

**Committed change** · Replace the seed's six-block stack, whose last four blocks hard-route tokens, with five fully dense blocks and reduce SwiGLU hidden width from 704 to 512 to target a similar per-step compute budget; retain the other transformer conventions and training recipe.

## depth4 · case 017

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | Every position uses the same hidden width and head layout throughout the stack; this is an architectural choice, not a task requirement. | detail | — | accurate |
| 2 | The first half of the blocks always update every token, while only the second half uses conditional computation. | rule | depth | accurate |
| 3 | Upper-block routing is an independent token-local, zero-threshold decision rather than a sequence-level allocation of compute. | rule | depth | accurate |
| 4 | A routed token queries keys and values from all earlier positions, including positions that did not receive an update in that block. | rule | memory | accurate |
| 5 | Attention uses rotary relative-position information and causal softmax across the full accessible prefix. | rule | memory | accurate |
| 6 | Each block serially applies a pre-normalized attention residual and a pre-normalized SwiGLU residual, with routed blocks applying both or neither. | rule | depth+mixing | accurate |
| 7 | The input token embedding and output classifier share the same weight matrix, constraining their representations to a common space. | rule | io | accurate |

**Changed restriction** · Items 2, 3, 6. The original fallback includes keys from skipped tokens. The child makes both sublayers mandatory throughout.

**Committed change** · Use five otherwise unchanged transformer blocks and update every token in every block, removing the upper layers' hard zero-threshold token routing; retain width, attention, SwiGLU, initialization policy and optimizer recipe.

## memory1 · case 006

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | The model assumes six sequential residual blocks of the same width and structure; this is an architectural choice, not a task requirement. | rule | uniform | accurate |
| 2 | It assumes exact token-level attention is limited to the current and preceding 16-token segments, while more distant context is compressed. | rule | memory | accurate |
| 3 | Each completed distant segment is represented by just two learned-query pooled key/value summaries per head, losing token-level distinctions. | rule | memory | accurate |
| 4 | Local and distant attention are normalized separately and added with a fixed learned per-head gate, rather than competing in one attention distribution. | rule | fusion | accurate |
| 5 | Each block assumes a pre-normalized attention sublayer followed by a positionwise SwiGLU feed-forward sublayer. | rule | mixing | accurate |
| 6 | Attention assumes rotary positional encoding and per-head RMS-normalized queries and keys for every layer. | detail | — | accurate |
| 7 | The model assumes input embeddings and output classifier weights should be tied; neither tying nor the 256-dimensional hidden state is required by the task. | rule | io | accurate |

**Changed restriction** · Items 1, 2, 3, 4. Every second layer drops both the segment summaries and their gate. Item 4 distinguishes separate normalization from one competition.

**Committed change** · Replace the segmented local-plus-pooled attention in blocks 2, 4, and 6 with standard full causal rotary attention; retain the seed attention in blocks 1, 3, and 5 and keep the width, depth, feed-forward network, initialization scheme, and training recipe otherwise unchanged.

## memory2 · case 039

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | Each attention layer assumes exact token-level interaction only within a fixed, non-overlapping 32-token chunk. | rule | memory | accurate |
| 2 | Earlier chunks are represented to attention by one averaged key and one averaged value per chunk, discarding token identities. | rule | memory | accurate |
| 3 | A query attends locally and to chunk summaries through separate softmax normalizations, combined by a learned per-head gate. | rule | fusion | accurate |
| 4 | Rotary position is applied within every attention head, with each chunk summary assigned its end position. | detail | — | accurate |
| 5 | All six layers share the same attention and feed-forward topology rather than specializing by depth. | rule | uniform | accurate |
| 6 | Each token's feed-forward transformation uses a gated channel expansion whose gate also mixes the two preceding positions via a depthwise convolution. | rule | mixing | accurate |
| 7 | Input embeddings and output classifiers share weights, with pre-normalized residual blocks and a final RMS normalization. | mixed | — | accurate |

**Changed restriction** · Items 1, 2, 3, 5. The third and sixth blocks leave the shared memory policy. The three-tap convolution on the MLP gate is accurately identified and retained.

**Committed change** · Replace the chunk-local plus averaged-chunk memory attention in the third and sixth decoder blocks with full causal token-level attention; retain the seed architecture and recipe elsewhere.

## memory3 · case 018

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | Every layer uses the same 256-wide, six-block decoder layout with four attention heads; this depth and width are architectural choices, not task requirements. | detail | — | qualified |
| 2 | Each attention layer treats the current 32-token block and immediately preceding block as the only individually accessible tokens. | rule | memory | accurate |
| 3 | Older completed blocks are represented by one unweighted mean key and one unweighted mean value per head, discarding their token-level distinctions. | rule | memory | accurate |
| 4 | Local tokens and old-block summaries compete in one softmax, with each summary assigned a fixed log(32) multiplicity correction. | rule | fusion | accurate |
| 5 | Position information enters attention through rotary query/key transformations rather than a learned absolute position embedding. | detail | — | accurate |
| 6 | Each block uses a pre-normalized residual attention sublayer followed by a pre-normalized SwiGLU feed-forward sublayer. | rule | mixing | accurate |
| 7 | The input embedding matrix is also the output vocabulary classifier, tying the token representations used for reading and prediction. | rule | io | accurate |

**Changed restriction** · Items 2, 3, 4. The decoder has six blocks in total. Item 1 could be read as putting six blocks inside each layer. Global layers remove the multiplicity correction as well as the means.

**Committed change** · Replace the seed's compressed-block attention with exact full causal attention in layers 3 and 6 only; keep the other four layers, parameter shapes, initialization, and training recipe unchanged.

## memory4 · case 005

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | The decoder assumes a fixed-depth stack of six homogeneous residual blocks, each using pre-normalization. | rule | depth | accurate |
| 2 | Past context outside the current four-token group is represented only by one uniform mean key and value per group. | rule | memory | qualified |
| 3 | Tokens inside the current group retain individual causal attention, while older groups do not retain individual token representations. | rule | memory | accurate |
| 4 | Each query mixes local tokens and compressed past groups in a single softmax competition. | rule | fusion | accurate |
| 5 | Position information enters attention through rotary query/key rotations, with a pooled group assigned its ending position. | detail | — | accurate |
| 6 | Each block assumes tokenwise SwiGLU feed-forward transformations are sufficient to complement cross-token attention. | rule | mixing | accurate |
| 7 | The input embedding matrix is also the output classifier, coupling token representation and prediction weights. | rule | io | accurate |

**Changed restriction** · Items 2, 3, 4. The pooled key is normalized again and rotated after averaging. Item 2 omits these steps, but item 3 independently captures the direct-access limit. The child removes pooling.

**Committed change** · In every decoder block, attend directly to all preceding individual keys and values using causal scaled dot-product attention, instead of averaging each completed group of four; keep the rest of the seed architecture and training recipe unchanged.

## sharing1 · case 020

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | Every token is processed through the same fixed sequence of six residual blocks; depth does not adapt to the input. | rule | depth | accurate |
| 2 | Attention and MLP parameters are reused at selected depths, assuming those stages can share transformations. | rule | sharing | accurate |
| 3 | The input embedding table is also the output classifier, coupling token representations and predictions. | rule | io | accurate |
| 4 | Each attention layer uses dense causal self-attention with content-dependent softmax mixing across the entire prefix. | rule | memory | accurate |
| 5 | Position is represented by rotary query/key phases, making relative displacement part of the attention score. | detail | — | accurate |
| 6 | Non-attention computation is a positionwise gated MLP, with no direct cross-token mixing outside attention. | rule | mixing | accurate |
| 7 | Each attention and MLP sublayer uses pre-normalization and an additive residual update, with a final normalization before readout. | detail | — | accurate |

**Changed restriction** · Item 2. Item 2 identifies module sharing but leaves out which visits share. The two pairs of attention and MLP aliases disappear.

**Committed change** · Keep the six-block architecture, initialization, tied token embedding/readout, and training recipe unchanged, but give every block its own attention and MLP parameters.

## sharing2 · case 045

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | The six effective block applications reuse the same three sets of layer weights in the same order, assuming iteration-invariant transformations. | rule | sharing | accurate |
| 2 | Attention and the gated feed-forward branch operate in parallel on the same incoming residual stream rather than conditioning the feed-forward branch on the current attention update. | rule | mixing | accurate |
| 3 | Each attention head attends across the entire causal prefix in every block, assuming the same unrestricted temporal receptive field at all depths. | rule | memory | accurate |
| 4 | Position information enters attention through rotary query/key rotations, with no explicit absolute-position embedding added to the residual stream. | detail | — | accurate |
| 5 | Queries and keys are normalized per head before attention, constraining attention scores independently of their original vector magnitudes. | detail | — | accurate |
| 6 | Token input embeddings and output classifier weights are tied, assuming one shared representation serves both encoding and prediction. | rule | io | accurate |
| 7 | The residual stream has a constant width and uses pre-normalized attention and SwiGLU branches throughout the stack. | detail | — | accurate |

**Changed restriction** · Item 1. The statement describes a repeated visit order. Parallel branches in item 2 remain parallel after untying.

**Committed change** · Keep the six effective parallel attention/MLP applications, width, normalization, positional encoding, initialization scales, tied embeddings, and training recipe, but give every depth its own block parameters and execute each block once.

## sharing3 · case 044

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | Six sequential residual blocks use one fixed model width, preserving a single representation stream at every depth. | rule | stream | accurate |
| 2 | Blocks 1 and 3 share attention and MLP parameters, as do blocks 2 and 4; depth is partly implemented by repeated transformations. | rule | sharing | accurate |
| 3 | Every block applies dense causal self-attention over all available preceding positions rather than restricting its receptive field. | rule | memory | accurate |
| 4 | Position information enters attention through fixed-frequency rotary query and key rotations rather than learned absolute position embeddings. | detail | — | accurate |
| 5 | Each attention head has a fixed equal width, and queries, keys and values use the same number of heads. | detail | — | accurate |
| 6 | Each block uses a tokenwise SwiGLU feed-forward transformation after its attention residual, with a common expansion ratio across depth. | rule | mixing | accurate |
| 7 | The output classifier is tied to the input token embedding matrix, assuming shared token representations for reading and prediction. | rule | io | accurate |

**Changed restriction** · Item 2. The numbered pairs match the zero-based indices in the code. The aliases apply to attention and MLP modules only.

**Committed change** · Remove the two assignments that tie the attention and MLP modules of blocks 3 and 4 to blocks 1 and 2; retain six blocks, dimensions, initialization, and training recipe.

## sharing4 · case 014

| Item | Observation before proposal | Level | Reference or extension | Accuracy |
|---|---|---|---|---|
| 1 | The six sequential block applications reuse the same three parameter sets in the same order twice, assuming depth-wise transformations should recur. | rule | sharing | accurate |
| 2 | Every layer uses dense causal softmax attention over the entire available prefix with four equal-width heads. | rule | memory | accurate |
| 3 | Position enters attention through fixed-frequency rotary transformations of queries and keys, rather than through an absolute positional embedding added to the token stream. | detail | — | accurate |
| 4 | Each attention and feed-forward transformation reads a separately RMS-normalized residual stream and writes back through an additive residual connection. | detail | — | accurate |
| 5 | Queries and keys are individually RMS-normalized within each head before rotary position encoding and attention scoring. | detail | — | accurate |
| 6 | The position-wise nonlinear transformation is a gated SwiGLU feed-forward network whose weights are shared across sequence positions. | rule | ffn | accurate |
| 7 | The vocabulary classifier uses the same weight matrix as the token input embedding, assuming a common representation for reading and predicting tokens. | rule | io | accurate |

**Changed restriction** · Item 1. A second visit to each of three blocks becomes three independent transformations. The input and output weights are still tied.

**Committed change** · Replace the three blocks applied twice with six distinct blocks applied once each; keep width, attention, feed-forward structure, residual initialization, weight tying and training recipe unchanged.
