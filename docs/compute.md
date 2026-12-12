# Compute accounting

The evaluator uses `cspace-flops-v2` for new measurements. The budget is an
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
- For N elements across R rows, softmax costs 4N − R for shifting, exponentiating,
  summing and normalizing. Log-softmax costs 4N including the log of each sum.
  Either backward formula costs 4N − R. Comparisons for internal maxima are
  excluded. Registered operators take precedence to avoid double counting.
- `total_flops` is the registered subtotal plus all the additional FLOPs.
  `element_counts` reports explicitly observed comparisons, Boolean operations,
  gather reads and scatter updates separately. A floating scatter update also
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

Engineering profiles record `profile.step_work` for one synthetic sequence.
Training measures a separate probe at the task batch size and periodically
repeats it, by default after every 200 steps. Each entry in `costs.work_history`
pairs the number of completed steps with the work estimate for subsequent
steps. The compact `costs.flops_history` retains the same steps and totals.
The initial step count is a forecast. Checkpoints use accumulated FLOPs and
can overshoot a target by the final step. The learning-rate schedule uses
accumulated work divided by initial step cost, preserving the fixed-cost
schedule when step cost is constant.

A single probe batch may miss data-dependent routing. Review the work history
and elapsed time before interpreting accuracy differences. The batch-one CPU
profile is unsuitable for setting a GPU step count directly.

Historical archives retain their original totals. For comparisons involving
old candidates, evaluate their source and the seed under the same current
evaluator. Old restart files and evaluator locks are specific to their original
version. A lock mismatch requires a deliberate new evaluation setup.
