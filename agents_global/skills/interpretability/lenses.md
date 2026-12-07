# Logit and Jacobian lenses

A lens reads an intermediate layer's residual stream as if it were the last layer's, showing what the model would predict if it stopped there. The logit lens applies the final normalization and output head directly; the Jacobian lens first maps the residual through a fitted linear approximation of the remaining layers, which reads early layers better. Use this when you want to read what an intermediate layer already predicts, or to find the depth at which the final prediction forms. Background: the logit lens (nostalgebraist 2020, a blog post, not on arXiv) and the tuned lens, which learns a map per layer ([Belrose et al. 2023, arXiv:2303.08112](https://arxiv.org/abs/2303.08112)).

## Recipe

1. Write a `readout(h)` callable that applies the model's final normalization and unembedding to a residual `h`, in fp32 (`outputs.md`). Check it once: `readout` of the final residual reproduces the model's logits.
2. Capture each layer's residual on an evaluation set, with `hooks.py` `capture` or a hook that records the input of every block. Skip the first few positions of each document and padding.
3. Logit lens: `lens_scores(readout(h[l]), final_logits, targets)` per layer gives top-1 agreement with the final prediction, `KL(final || lens)` and accuracy against the next token.
4. Jacobian lens: build `basis, captured = cotangent_basis(W_U, k)` (optionally restricted to frequent token rows) and report `captured`, the share of the unembedding's energy the basis keeps. Write `forward(batch)` to return the per-layer residuals still in the autograd graph and the final residual; the toy model in the self-test shows the shape. Fit `J = fit_jacobian_lens(forward, fit_batches, basis, positions=...)` on documents disjoint from the evaluation set, then score `jacobian_lens(h[l], J[l], readout)` like the logit lens.
5. Plot both lenses' agreement and KL against depth, with the run-to-run floor (two unmodified runs) for reference.

## Pitfalls

- The logit lens assumes intermediate layers use the final layer's basis. Early layers often do not, so a low logit-lens agreement there need not mean nothing is predicted; the Jacobian lens corrects for the basis drift to first order.
- The Jacobian lens is a linear map fitted around the average operating point. It is exact for a linear stack and an approximation otherwise; fit and evaluate on disjoint documents, and report agreement on both to check for overfitting.
- Fitting costs one backward pass per basis vector per batch, all through the same graph (retained between passes). Use the basis to cut that cost and say how many vectors and what `captured` share you used.
- The residuals returned by `forward` must require grad. When parameters are frozen, call `requires_grad_()` on the first residual inside the forward so the graph reaches every later one.
- With attention, the gradient at a position also collects paths through later positions, so the fitted map is a position-averaged total sensitivity, not the same-position Jacobian. State this when comparing to a tuned or same-position lens.
- If the readout contains input-dependent gates (a learned mix of several residual streams before the head), report two lenses: gates recomputed on the intermediate state, and gates frozen to those computed on the final state. When the recomputed lens collapses and the frozen one does not, the gates, not the content, are off-distribution on intermediate states.
- If `readout` contains no scale-invariant normalization, a mapped residual's norm matters; rescale it to the final residual's mean norm before the readout and say so.
