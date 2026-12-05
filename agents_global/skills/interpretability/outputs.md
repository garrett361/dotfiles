# Output-side measurements

Use this when scoring what an intervention does to the model's predictions (loss, entropy, top-1, KL), when testing whether it acts as a temperature change, whether a written direction is invisible to the output head, or whether it pushes predictions toward token frequencies. `scripts/outputs.py` implements the functions named below; its module docstring documents them.

## Recipe

1. Compute logits with `fp32_logits(h, head_weight, softcap)`: the hidden state is rounded to the head's dtype, as the model feeds it, and the matmul runs in fp32. Near a softcap `tanh` saturates, and low-precision logits collapse onto a few values whose argmax ties flip on rounding noise, inflating top-1 change rates.
2. Score per token with `token_metrics` and `compare` (NLL, entropy, top-1 change, `KL(base||alt)`), restricted to the training loss mask, and put intervals on pooled differences with `scripts/bootstrap.py paired`.
3. Report the floor: top-1 agreement and KL between two unmodified runs.

## Temperature test

`centered_logit_fit(z0, z1)` fits the base pass's centered logits as a multiple of the intervened pass's. Cosine near 1 with slope away from 1 means the intervention mostly rescales the logits, a temperature change; a large residual means it reshapes them. Unweighted, the long tail of unlikely tokens dominates the fit; weighted by `mean_probability(z0, z1)`, the likely tokens do. The two slopes can disagree, even on which side of 1 they fall, so use the entropy change as the summary of sharpening vs flattening and quote the slopes with their weighting named.

## Null space and logit variance

- `null_space_basis(W, k)` gives the bottom-k right singular vectors of the unembedding, and `null_share(V0, v)` the share `rho` of a written direction `v` inside them; `rho` near 1 means the head barely reads `v`.
- Use the effective unembedding when something sits between the residual and the head: with a final norm of gain `gamma`, the head reads `W[v, d] gamma[d]`, so pass `W * gamma`. Report `rho` at several `k` beside the singular values, since the choice of `k` sets the answer.
- `logit_variance(W, v)` is small for a direction that moves every logit alike, which changes nothing after the softmax.
- A direction the head cannot read can still matter: it adds to the final norm's denominator and so shrinks every other direction, a temperature effect through the norm. Test it by freezing the final norm's scale (`routes.md`).

## Unigram alignment

Build log unigram frequencies from the targets of the same corpus, smoothed (for example add 0.5 to every count), and restrict comparisons to tokens that occur. `unigram_correlation(logit_change, log_unigram)` tests whether an intervention moves logits along token frequency; `kl_to_unigram` with and without the intervention tests whether it pushes the output distribution toward the unigram distribution.

## Pitfalls

- Logits computed in the model's low precision inflate top-1 change rates and bury small KL values; always use fp32 logits for these comparisons.
- A temperature claim from the slope alone depends on the weighting; the entropy change does not.
- `rho` from the raw unembedding misleads when a norm gain or projection precedes the head; use the effective unembedding.
