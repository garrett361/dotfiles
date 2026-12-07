# Ablations

Use this when removing a unit, head or channel to test whether the model needs it: which replacement value to use, what to compare against, and how to score the result. `hooks.md` covers the mechanics (`ablate_units`, `AblationSpec`, `positions`, `donor_patch`); `routes.md` covers splitting an effect into the paths it takes. Background: how the replacement and the metric change the result ([Zhang and Nanda 2023, arXiv:2309.16042](https://arxiv.org/abs/2309.16042)), and later layers compensating for an ablation ([McGrath et al. 2023, arXiv:2307.15771](https://arxiv.org/abs/2307.15771)).

## Recipe

1. Fix the token set and the loss mask (the tokens the training loss scores, with `ignore_index` targets excluded). Every arm scores exactly these tokens.
2. Choose the replacement (next section). For a heavy-tailed unit run both zero and median ablation and report both.
3. Score paired per-token differences: the same tokens with and without the ablation, `dNLL[t] = NLL_ablated[t] - NLL_base[t]` on masked tokens, plus the entropy change and the top-1 change rate from fp32 logits (`scripts/outputs.py` `compare`). Put an interval on the pooled difference with `scripts/bootstrap.py paired`, which clusters by document.
4. Baseline: the same ablation on random units of the same layer, the same count and the same replacement rule, at least five draws. Report the target effect beside that distribution, not beside zero.
5. Floor: run the unmodified model twice (or in two batch orders) and report the run-to-run per-token difference; effects below it are not measured.
6. Necessity vs specificity: report the effect on the target tokens and the collateral effect on all other masked tokens. A unit whose removal raises the loss everywhere is necessary but not specific to the hypothesis.
7. When the hypothesis is about particular query positions, ablate only there (`positions=`) and compare with ablating everywhere: if both give the same target effect, the other positions do not matter for it. If the position-restricted effect is larger, the other positions were compensating (downstream units adapt to the ablation's write elsewhere); report both and do not read the everywhere effect as an upper bound.

## Choosing the replacement

- Zero: simplest. Off-manifold when the unit rarely sits near 0, for example a unit with a large constant offset, where zeroing writes a large change on every token.
- Mean over a reference set: close to typical activations for a light-tailed unit. For a heavy-tailed unit (rare, very large values) the mean is pulled toward the tail, to a value the unit almost never takes, so mean ablation writes a sizable constant on every token and is itself off-manifold.
- Median over the reference set: the typical value, insensitive to the tail. Prefer it to the mean for heavy-tailed units and report zero beside it.
- Constant: a control. Replacing with a fixed value tests whether a constant write (a bias-like offset, an attention sink's output) explains the effect.
- Scale by `alpha`: a dose-response curve from 1 toward 0, and above 1 to test that the effect continues in the same direction (`routes.md`, scale paths).
- Resample: patch in the unit's activation at the same position of a different, randomly chosen document (`donor_patch` or `replay`); average over several donors. It is on-manifold for the unit alone, but resampling one unit while its siblings that read the same input keep the current context can be off-manifold jointly (their outputs no longer agree); compare with resampling the whole layer.
- Report zero, mean and resample together, since their order is informative: zero far above mean says the unit mostly writes a constant (a bias stand-in); mean or resample above zero says its per-token content is specific, so a wrong value hurts more than none.
- Subspace projection: replace `x` with `mu + P_k (x - mu)`, where `P_k` projects onto the top-`k` eigenvectors of the centered covariance and `mu` is the reference-set mean (to remove the subspace instead, use `x - P_k (x - mu)`). Baseline: the same with random `k`-dimensional subspaces. The model was not trained at rank `k`, so the loss rise overstates what a model trained at that size would lose.
- Compute means and medians over the same masked token population the evaluation uses, and say which reference set they came from.

## Pitfalls

- Mean ablation exaggerates attention-output effects. A head's output depends strongly on position and context, so its mean over all tokens is a vector the head rarely writes at any one position; the downstream damage then partly measures the off-distribution write rather than the lost information. Compare with zero, position-matched means or resample ablation before quoting a size.
- Recomputing only the tail needs the gate in `hooks.md`.
- Ablating several units or parts together is rarely the sum of ablating each alone. Report the joint effect and the interaction (`routes.md`) instead of summing single effects.
- Unpaired comparisons (different tokens or documents per arm) mix the effect with sampling noise; always score the same tokens.
- Selecting units by their ablation effect and then reporting that effect on the same tokens is circular: select on one document split, measure on another (`statistics.md`).
