# Effective dimensionality

Use this when you have activation vectors from one site (a residual stream after layer `L`, an MLP's hidden activation, an attention output) and want one number for how many directions they spread over, or want to compare that number across checkpoints, layers or inputs.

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
2. Capture the vectors at the site (`scripts/hooks.py` `capture`), upcast to float32, and save them as a rows x channels `.npy` with a matching array of document ids, one per row.
3. Decide on centering. Center (covariance) when the question is how many directions the variation spans. Leave uncentered (second moment) only when the mean direction is itself the object; uncentered, a large mean offset adds one dominant eigenvalue. State which you used.
4. Run `uv run --script scripts/effdim.py acts.npy --clusters doc_ids.npy`. It prints the three measures as given, without the highest-variance channel, and after per-channel standardization, each with a basic bootstrap interval over documents, plus the top channel's and the top eigenvalue's share of the variance.
5. Add `--curve` to see PR against sample size. A curve still rising at full size means the estimate is limited by the sample: compare arms only at equal size, and treat the difference with care.
6. Compare checkpoints or layers with `--compare other.npy` over the same rows: it resamples the same documents for both arms and prints the paired difference with its interval.

## Per-token vectors vs a covariance over tokens

These measures describe the covariance of the cloud of tokens, not any one vector: a single vector always has rank 1. If the question is how spread one token's vector is across channels, that is a different quantity, for example the per-vector participation ratio `(sum_d x[d]^2)^2 / sum_d x[d]^4` averaged over tokens. Name which of the two you report; they can move in opposite directions.

## Pitfalls

- Small samples bias every measure low. A centered covariance from `N` rows has rank at most `N - 1`, so PR is capped by the row count when channels outnumber rows. Even with more rows than channels, sampling noise spreads the eigenvalues: for isotropic data in `K` dimensions the sample PR is about `K / (1 + K / N)`. Use many more rows than the dimension you expect, compare arms at equal `N`, and show the `--curve`.
- Resample documents, not tokens. Tokens of one document share context, so a token-level bootstrap gives intervals that are too narrow (`statistics.md`).
- Resampling itself biases these measures. A bootstrap draw holds about 63% distinct documents, and duplicated rows add no new directions, so replicate values sit below the point estimate. `effdim.py` therefore reports the basic interval (the replicates' spread reflected about the point estimate), and warns when the shift exceeds half the interval width; that warning means the estimate is limited by the sample, not that the interval is precise.
- One massive channel dominates. A single channel with variance orders of magnitude above the rest (common in residual streams) collapses PR and stable rank toward 1, whatever the other channels do. Report the measures with and without the top channel and after per-channel standardization (which gives the correlation matrix's spectrum), with the top channel's share of the variance. If the variants disagree strongly, the finding is "one channel dominates", not a dimensionality. To name the top few channels, tell a constant offset from a high-variance channel, and see the geometry with them masked, use `geometry.md`.
- A dominant direction need not sit on one channel. When the top eigenvalue's share is large but no single channel's is, dropping a channel does nothing; report the top eigenvalue's share and the spectrum instead.
- Cross-checkpoint comparisons need the same token set, the same `N`, the same centering and the same site (before or after a normalization layer changes the answer). A difference inside the paired interval is not a difference.
- Bootstrap cost grows as the cube of the smaller of rows and channels per replicate. `effdim.py` defaults to 200 replicates; lower `--n` for very wide sites and say how many you used.
- Per-channel standardization is itself unstable for heavy-tailed channels, since a few extreme rows set the standard deviation; also report robust scaling (divide each channel by its median absolute deviation, MAD) before running `effdim.py`.
- Save float32: float16 overflows to infinity above 65504, and one `inf` poisons the whole spectrum.
- When pooling over heads, streams or layers, center within each group first, or the offsets between groups dominate the pooled spectrum.
- Name the token selection rule (documents, positions, masks, any activation threshold) beside every dimensionality number; a selected subset has its own spectrum.
