# Routes of an effect

Use this when an intervention changes the output and you need to know how much of the change goes directly to the output and how much through something in between (a mediator): a normalization's per-token scale, a gate, a downstream unit, or one part of what the intervention removed. The basic method reruns the intervention with the mediator held at its baseline value: the change that remains is the direct effect, and the rest went through the mediator. Background: direct and indirect effects ([Pearl 2001, arXiv:1301.2300](https://arxiv.org/abs/1301.2300)), applied to language models by [Vig et al. 2020, arXiv:2004.12265](https://arxiv.org/abs/2004.12265), and integrated gradients ([Sundararajan et al. 2017, arXiv:1703.01365](https://arxiv.org/abs/1703.01365)).

## Recipe

1. Record the mediator in a baseline pass: the norm's per-token scale with `capture(norm, fn=partial(rms_scale, eps=norm.eps), inputs=True)` (`layer_norm_scale` and the norm's bias for a LayerNorm), and any downstream gate or unit with `capture`.
2. Total effect: run the intervention with everything free.
3. Direct effect: run it again with the mediator frozen at its baseline value (`freeze_norm_scale`, and `hooks.replay` for gates or units).
4. Report both per token and the mediated share `mediated_share(total, direct) = 1 - sum|DE| / sum|TE|`.
5. Check the freeze once: freezing with scales recorded on the same, unmodified input reproduces the output.

## Exact Shapley values over factor combinations

When the output depends on `k` factors that the intervention changes (for example a norm's numerator, its scale and a read gate), compute each factor in the base and the intervened pass, then evaluate the output for all `2^k` combinations of base and intervened versions (`subset_values(evaluate, k)`, practical up to about `k = 5`). `shapley` splits the total exactly among the factors, `singles` and `leave_one_out` give each factor's effect alone and its effect when reverted alone, and `interaction` is the total minus the sum of the singles. Report the interaction beside the Shapley values.

## Integrated gradients along a scale path

When the factors are smooth functions of a scale `alpha` on the removed write (1 unmodified, 0 removed), `integrated_gradients(path, loss, steps)` attributes `L(1) - L(0)` to each factor, with `dx/dalpha` from forward-mode differentiation and `dL/dx` from autograd. The terms must sum to the exact difference: require a completeness residual below about 1% and raise `steps` until they do. The terms have the sign of `L(1) - L(0)`, the unablated minus the ablated value; negate them to report the effect of the ablation. Per-token terms are valid only when tokens do not interact inside `loss` (a tail after the last attention layer). Shapley values use only the endpoint combinations and integrated gradients the path the factors take as `alpha` goes from 0 to 1: when the two agree, the split is robust; when they disagree, the factors interact.

## Scale paths, sub-paths and donor patches

- Trace the effect at `alpha` in a grid that includes values above 1 (`scale_path`). An effect that keeps its direction above 1 is a dose response; a large `midpoint_nonlinearity` means a single endpoint comparison misrepresents the curve.
- Remove one sub-path at a time (one part of the write, such as its component on one channel vs the rest) while keeping the others, and compare with removing everything.
- A layer's direct effect from cached residuals alone: subtract the layer's write (its output residual minus its input residual, or that minus its mean for a mean ablation) from the final residual and read the result out. No later layer is recomputed, but the readout recomputes the final norm's scale on the modified residual, so the number includes the route through that scale; freeze the scale (`freeze_norm_scale`) for the strictly direct path; a full ablation of the same layer gives the total, and their difference the mediated part.
- To test what information a site carries, patch its activation from a donor token or input (`hooks.donor_patch`); an output that follows the donor shows the site carries the information that differs between them.

## Pitfalls

- Partial ablations are not additive. Removing part A and part B separately does not sum to removing both. Report the interaction, and read single-component results as directions (which sign, which factor matters more), not as sizes; take sizes from Shapley values or integrated gradients.
- Freezing can enlarge an effect; never assume the direct effect is a fraction of the total. An RMS-type norm divides by the stream's overall size, so removing a large write shrinks that size and scales every other channel up, partly undoing the removal. Freezing the scale removes this compensation, so the direct effect can exceed the total and the mediated share turns negative; report it as compensation, not as an error.
- Frozen values must come from the same tokens in the same order; `freeze_norm_scale` and `replay` raise when the call count differs.
- Compute the tail and the head in fp32 (`outputs.md`), or rounding swamps the completeness residual.
