# Effective dimensionality

Use this when you have activation vectors from one site (a residual stream after layer `L`, an MLP's hidden activation, an attention output) and want one number for how many directions they spread over, or want to compare that number across checkpoints, layers or inputs. Background: the participation ratio as a dimensionality measure ([Gao et al. 2017, doi:10.1101/214262](https://doi.org/10.1101/214262)), the entropy effective rank (Roy and Vetterli 2007, not on arXiv) and the stable rank ([Rudelson and Vershynin 2007, arXiv:math/0503442](https://arxiv.org/abs/math/0503442)).

## The three measures

All three come from the eigenvalues `lam[k]` of the channel covariance (centered) or second-moment (uncentered) matrix of the vectors, which are also the squared singular values of the data matrix divided by the row count.

| Measure | Formula | Most sensitive to |
|---|---|---|
| Participation ratio (PR) | `(sum_k lam[k])^2 / sum_k lam[k]^2` | the few largest directions |
| Entropy effective rank | `exp(H(p))`, `p[k] = lam[k] / sum_j lam[j]`, `H(p) = -sum_k p[k] log p[k]` | the long tail |
| Stable rank | `sum_k lam[k] / max_k lam[k]`, which is `‖A‖_F^2 / ‖A‖_2^2` | the single largest direction |

Each equals `K` when `K` eigenvalues are equal and the rest zero, and 1 for a single direction. On uneven spectra they disagree: report PR as the headline, the other two as checks, and plot the spectrum when they disagree by a lot.

## Recipe

1. Fix the token set: the same documents and positions for every arm you compare. A different token set moves the spectrum more than most real effects.
2. Capture the vectors at the site (`scripts/hooks.py` `capture`), upcast to float32, and save them as a rows x channels `.npy` with a matching array of document ids, one per row. If they would not fit in memory, accumulate sums instead (next section).
3. Decide on centering. Center (covariance) when the question is how many directions the variation spans. Leave uncentered (second moment) only when the mean direction is itself the object; uncentered, a large mean offset adds one dominant eigenvalue. State which you used.
4. Run `uv run --script scripts/effdim.py acts.npy --clusters doc_ids.npy`. It prints the three measures as given, without the highest-variance channel, and after per-channel standardization, each with a basic bootstrap interval over documents, plus the top channel's and the top eigenvalue's share of the variance.
5. Add `--curve` to see PR against sample size, one column per variant; read the column of the variant you report. A curve still rising at full size means the estimate is limited by the sample: compare arms only at equal size, and treat the difference with care.
6. Compare checkpoints or layers with `--compare other.npy` over the same rows: it resamples the same documents for both arms and prints the paired difference with its interval.

## Many tokens or wide sites

`effdim.py` on rows holds several float64 copies of them and solves a channels x channels eigenproblem per variant and replicate, so never save a cloud larger than memory.

1. In the capture hook, add each chunk to a `scripts/moments.py` `MomentAccumulator`. It keeps, per cluster and in float64, the token count `n`, the channel sum `S1[c] = sum_t x[t,c]` and the Gram `S2[c,c'] = sum_t x[t,c] x[t,c']`. Sums from data-parallel ranks merge by addition.
2. The covariance is then `C = S2/n - outer(mu, mu)` with `mu = S1/n`. This one-pass formula cancels when `|mu|` is much larger than the spread, so pass a fixed reference vector near the mean (the same on every rank), which the accumulator subtracts before summing.
3. Use one cluster per document while clusters x channels^2 float64 values fit; otherwise buckets of whole documents (`statistics.md`).
4. Save the sums and run `uv run --script scripts/effdim.py moments.npz --moments`: the same tables, with intervals from Poisson weights on the per-cluster sums. `--compare` and `--curve` work as for rows.

## A linear readout of a cloud

For a readout `z[t,e] = W[e,c] x[t,c] + b[e]`, the centered covariance of `z` is `W C W^T`. Centering commutes with an affine map, but not with a nonlinearity, and the uncentered second moment depends on `b`. The nonzero eigenvalues of `W C W^T` are those of `C^(1/2) G C^(1/2)` with `G = W^T W`, so `PR(z) = tr(CG)^2 / tr(CGCG)` and the other measures come from a channels x channels matrix, without forming `z`. When the readout splits into blocks along its output axis (heads, streams), use each block's `G_s = W_s^T W_s`. `effdim.py --readout W.npy [--readout-blocks S]` prints these with intervals, from rows or sums; `readout_pr` and `readout_spectrum` are importable. PR is invariant to rotations, not to general linear maps, so measure what the next nonlinearity sees.

When a nonlinearity follows, replace `G` with `M = E[J^T J]`, where `J` is the Jacobian of the next output with respect to the site. For a gate `y = sigmoid(a) * v` with `a = W x`, `M ≈ W^T diag(E[sigmoid'(a)^2 v^2]) W`, a local linearization that is exact only if the slope does not depend on `x`. Alternatively use `M = E[g g^T]` with `g` the loss gradient at the site. `tr(CM)^2 / tr(CMCM)` is then the PR of `M^(1/2) C M^(1/2)` (`readout_pr(c, m)`). Report the fraction of tokens where the gate saturates (`sigmoid'(a)` near 0) beside it.

## Before concluding capacity is unused

A low effective dimension describes how one site's variance spreads, at one checkpoint on one token set. It does not show that the site needs fewer directions, still less that a smaller parameterization would train as well: extra width or rank can help optimization reach a solution the trained model then expresses in few directions. Only training at the smaller size settles a sizing decision. Before reporting a rank, width or head count as oversized, run these checks:

1. Variance beyond the candidate size. For a candidate size `k`, report `1 - (sum_{j<=k} lam[j]) / (sum_j lam[j])` with `lam` sorted in decreasing order, computed from the eigenvalues, beside PR. PR follows the largest eigenvalues, so a long light tail can hold much of the variance while PR stays small: one eigenvalue of 1 and 63 of 0.01 give PR of about 2.6, yet 37% of the variance lies outside the top 3 directions. The entropy rank in the table above is the tail-sensitive check.
2. Projection ablation. Variance is not function: a direction that matters for few tokens barely moves the spectrum. Project the site onto its top-`k` subspace (`ablations.md`, subspace projection) and report the loss change overall and per source, with an interval over documents.
3. Per-source coverage. A pooled covariance weights each source (domain, dataset or task) by its token share, so a rare source's directions barely register. For each source, report `tr(P_k C_s) / tr(C_s)`, the share of its variance inside the pooled top-`k` subspace, where `P_k` projects onto the top-`k` eigenvectors of the pooled covariance and `C_s` is the source's covariance; a low share means the pooled subspace misses that source's directions.

## Per-token vectors vs a covariance over tokens

These measures describe the covariance of the cloud of tokens, not any one vector: a single vector always has rank 1. If the question is how spread one token's vector is across channels, that is a different quantity, for example the per-vector participation ratio `(sum_d x[d]^2)^2 / sum_d x[d]^4` averaged over tokens. Name which of the two you report; they can move in opposite directions.

## Pitfalls

- Small samples bias every measure low. A centered covariance from `N` rows has rank at most `N - 1`, so PR is capped by the row count when channels outnumber rows. Even with more rows than channels, sampling noise spreads the eigenvalues: for isotropic data in `K` dimensions the sample PR is about `K / (1 + K / N)`. Use many more rows than the dimension you expect, compare arms at equal `N`, and show the `--curve`.
- Resample documents, not tokens. Tokens of one document share context, so a token-level bootstrap gives intervals that are too narrow (`statistics.md`).
- Resampling itself biases these measures. A bootstrap draw holds about 63% distinct documents, and duplicated rows add no new directions, so replicate values sit below the point estimate. `effdim.py` therefore reports the basic interval (the replicates' spread reflected about the point estimate), and warns when the shift exceeds both half the interval width and 1% of the point estimate; that warning means the estimate is limited by the sample, not that the interval is precise. The basic interval can exclude the point estimate and can extend above the rank.
- One massive channel dominates. A single channel with variance orders of magnitude above the rest (common in residual streams) collapses PR and stable rank toward 1, whatever the other channels do. Report the measures with and without the top channel and after per-channel standardization (which gives the correlation matrix's spectrum), with the top channel's share of the variance. If the variants disagree strongly, the finding is "one channel dominates", not a dimensionality. To name the top few channels, tell a constant offset from a high-variance channel, and see the geometry with them masked, use `geometry.md`.
- Outlier tokens (document starts, special tokens, sink positions) can dominate a pooled covariance as a massive channel does; report the measures with them excluded (`geometry.md`).
- A dominant direction need not sit on one channel. When the top eigenvalue's share is large but no single channel's is, dropping a channel does nothing; report the top eigenvalue's share and the spectrum instead.
- Cross-checkpoint comparisons need the same token set, the same `N`, the same centering and the same site (before or after a normalization layer changes the answer). A difference inside the paired interval is not a difference.
- Bootstrap cost grows as the cube of the smaller of rows and channels per replicate. `effdim.py` defaults to 200 replicates; for very wide sites lower `--n` or run the eigensolves on a GPU, and say how many replicates you used.
- Per-channel standardization is itself unstable for heavy-tailed channels, since a few extreme rows set the standard deviation; also report robust scaling (divide each channel by its median absolute deviation, MAD) before running `effdim.py`. The MAD needs the rows, so from sums report only the standardized variant and say so.
- Save float32 (`statistics.md`).
- When stacking heads, streams or layers as extra rows, center within each group first, or the offsets between groups dominate the pooled spectrum. Concatenating them along the channel axis needs no per-group centering, since global centering already centers each block.
- Name the token selection rule (documents, positions, masks, any activation threshold) beside every dimensionality number; a selected subset has its own spectrum.
