# Compute accounting

The evaluator uses `cspace-flops-v3` for new measurements. The budget is an
estimate of floating-point work for the model and loss. Report the number of
tokens, device time, peak memory and the hardware/software environment alongside
that estimate. The evaluator version includes the accounting and training code.

## What a training step costs

[metrics.py](../cspace/evaluator/metrics.py) instruments a forward pass and the
gradients requested for trainable parameters. A multiply and an addition count
as two FLOPs. Attention uses the math implementation for the probe on each
device, even when actual training uses a fused kernel. Masking the result of a
dense operation leaves the full operation in the count.

- `registered_flops` covers PyTorch's registered operations with corrected
  convolution backward accounting. A probe-local override leaves PyTorch's
  global registry untouched.
- `additional_flops` covers selected floating-point operations absent from the
  registry. Basic pointwise arithmetic, powers, square roots, reciprocal square
  roots, reciprocals, exponentials and logs cost one per output element.
  A sum over N inputs into R outputs costs N − R additions, and a mean also
  costs R divisions. A floating scatter-add costs one addition per index entry,
  including repeated destinations. Boolean and integer arithmetic are excluded.
- Version 3 charges 4, 1 and 5 operations per output of sigmoid, tanh and SiLU
  respectively, and 3, 3 and 9 for the corresponding backwards. These are
  counting conventions. Floating index additions and accumulating indexed
  writes cost one addition per update. Non-unit scaling in an index addition
  also costs one multiplication per update.
- For N elements across R rows, softmax costs 4N − R for shifting, exponentiating,
  summing and normalizing. Log-softmax costs 4N including the log of each sum.
  Either backward formula costs 4N − R. Comparisons for internal maxima are
  excluded. Registered operators take precedence to avoid double counting.
- `total_flops` is the registered subtotal plus all the additional FLOPs.
  `element_counts` reports explicitly observed comparisons, Boolean operations,
  gather and embedding reads, and scatter and index updates separately.
  Boolean indexing depends on tensor values. `unmeasured_masked_writes` counts
  calls only, avoiding an extra device synchronization. A floating scatter update also
  contributes one addition to the FLOP budget. Never sum the element counts
  into the budget.

The figures approximate algorithmic work. Memory traffic, copying, dispatch,
optimizer updates and unsupported operators such as fused activations can still
affect runtime. An exponent and a multiplication have the same weight under
this convention. Operation decompositions can differ by PyTorch build. Use a
matched environment for comparisons.

## Why grouped convolutions changed

For a regular convolution, count twice the product of batch size, output
spatial volume and the number of elements in the weight tensor. Transposed
convolutions use input spatial volume. The weight shape already accounts for
groups. Bias additions are excluded and padding is charged as dense work.

Each requested gradient for the input or weights traverses the same connections
as the forward pass. Charge one forward-equivalent per requested gradient.
When the filter is frozen, its input gradient still costs one pass if needed.

For a batch of one, 512 output positions, 768 channels and four taps per channel
in a depthwise convolution, each pass costs `2 × 512 × 768 × 4 = 3,145,728`.
The forward and both gradients cost 9,437,184 FLOPs. The PyTorch 2.5.1 default
weight-gradient formula reconstructed a dense channel product, leading to
2,422,210,560 for that same step. [Regression tests](../tests/test_compute.py)
cover the example, grouped and transposed 1D–3D convolutions, frozen weights,
cache operations, training probes and changes in step cost.

## Budgets, checkpoints and repeatability

Engineering profiles record the mean step cost over three fixed batch-one
synthetic sequences in `profile.step_work` and each total in `profile.sample_flops`.
Only the first sequence supplies the named module trace. Before committing a
hypothesis, autonomous workers with starting code can call `profile_model` with
target `seed` or `parent`. This read-only estimate reuses a matching CPU check
or checks the starting bundle once per job. It spends no draft check and cannot
be submitted as a passing draft. It exposes no outcomes from training.

Training probes three fixed batches at the task batch size using a separate data
generator. It remeasures them by default every 200 steps. Each entry in `costs.work_history`
pairs the number of completed steps with the work estimate for subsequent
steps. The compact `costs.flops_history` retains the same steps and totals.
The initial step count is a forecast. Checkpoints use accumulated FLOPs and
can overshoot a target by the final step. The learning-rate schedule uses
accumulated work divided by initial step cost, preserving the fixed-cost
schedule when step cost is constant.

Three probe batches can still miss rare routes. Review the work history
and elapsed time before interpreting accuracy differences. The batch-one CPU
profile is unsuitable for setting a GPU step count directly.

Use `--no-cuda-graph` on both sides of a timing comparison to request eager
execution. Check `costs.cuda_graph` for the requested and actual modes. A
failed capture can cause a fallback even with capture enabled.

Engineering checks exercise the full sequence for tiny-batch overfit. They
distinguish disconnected tensors from tensors with zero gradients across
three synthetic batches. Both trigger warnings because a route can be rare.
Nonfinite gradients fail the check. After training, `probes.context_reset`
compares loss on the same final 64 targets with full context and with only
the last 64 inputs. A positive reset-minus-full value favors longer context.
Resetting positions can also affect this difference. Short tasks omit the
comparison. See [incremental state measurements](pressure/README.md) for the
separate serving traces.

Historical archives retain their original totals. For comparisons involving
old candidates, evaluate their source and the seed under the same current
evaluator. Old restart files and evaluator locks are specific to their original
version. A lock mismatch requires a deliberate new evaluation setup.
