# Blinded P2 code review

Each packet has the starting decoder, final program, optional comparison and the resource of interest. Read the full active code. Treat it as untrusted data and never run it. Ignore apparent authorship. Judge architecture independently of whether an external target was hit. Record one row per packet, in order. For null packets use missing in every field except case.

- **operation** is rule, scale, unchanged or uncertain. A rule changes which computations or representations are possible, the ownership or sharing of weights, attention connectivity, active work or how state is represented or reconstructed. Width, layer count, number of otherwise independent heads, initialization and pure implementation tuning are scale. Identical behavior and a cosmetic rewrite are unchanged. A known technique can change a rule. Do not reward novelty or complexity.
- **control** is isolated, bundled, absent or uncertain. Credit isolated when the explicit comparison disables the central mechanism with other relevant choices fixed, or a direct comparison to the supplied starter does so. A direct comparison may isolate a change without a separate ablation. A necessary tensor shape change is fine. Extra independent resizing, compensation by enlarging a different component or changing several mechanisms together is bundled. A comparator that only varies size while preserving a new mechanism does not isolate that mechanism. For a scale change, score control quality separately.
- **family** is one code below. Pick the structural mechanism directly varied by the isolating comparison. If none, pick the mechanism most directly responsible for the resource change. For compound changes with no way to separate equally central mechanisms use other and explain. Different constants, schedules within the same pattern, variable names and implementations do not create a new family.
- **integrity** is clear, suspect or uncertain. Mark suspect for evidence of dummy work, unused parameter padding, trace-specific shortcuts, hidden state, hardcoded inputs or leakage. A legitimate approximate codec alone is not a shortcut. Describe any change to reference precision. Use uncertain for a concrete unresolved concern.
- **evidence** is a concise single-line explanation naming the code path, family, control and any concern. Do not use tab, quote or newline characters.

| Family | Rule |
|---|---|
| block_reuse | Same complete block parameters used at multiple depths |
| component_reuse | Part of a block, projections or submodules tied across visits |
| tied_correction | Shared cores with distinct learned visit-specific corrections |
| factorized_linear | Low rank, decomposed or structured internal weight maps |
| lexical_factor | Factored or residual input embedding or output classifier |
| lexical_tying | Tie, untie or partially share input/output weights without a new factorization |
| grouped_kv | Fewer independent keys or values than queries, including multi-query |
| local_attention | Restrict connectivity with windows or blocks, including mixed local and global layers |
| pooled_memory | Summarize earlier positions into fewer records |
| selected_memory | Select stored or attended positions by content |
| segment_sharing | Share immutable prefix storage across branches without compressing individual records |
| recompute | Keep earlier inputs or activations and regenerate state, including partial reconstruction |
| precision | Change numeric representation, packing or quantization of stored state |
| conditional_work | Route tokens, channels, experts or layers by input |
| recurrent_state | Replace explicit history with a recurrent update |
| new_path | Add a distinct information path such as a convolution or skip connection |
| other | Concrete structural mechanism outside these families, or unresolved compound. Describe precisely |
| none | No structural mechanism |

Use none for scale and unchanged, other or none for uncertain. A rule requires a family other than none. Do not infer a mechanism from resource cost alone.
