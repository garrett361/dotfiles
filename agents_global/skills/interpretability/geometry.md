# Spectra and geometry

Use this when you want to know how many directions a weight matrix (or a product of low-rank factors) uses, whether an activation cloud is dominated by a shared offset or a few massive channels, or how a set of rows (router rows, expert or unembedding vectors) sits relative to each other. For the covariance-based effective dimensionality of activations with bootstrap intervals, use `effective-dimensionality.md`.

## Recipe

1. Weight matrices: `spectra.py weight W.npy`. Report the participation ratio, entropy rank and stable rank of the squared singular values, the top singular value's energy share and `s1/s2`, beside the participation ratio of a random Gaussian matrix of the same shape. A rising top-1 share or `s1/s2` over checkpoints means one direction is taking over; plot the top singular values to see whether it is one outlier or a steepening spectrum.
2. Low-rank factors `W = U V^T` (`U` [m, r], `V` [n, r], small `r`): do not form `W`. `spectra.py lowrank U.npy V.npy` takes the singular values of the `r x r` core `R_u R_v^T` from the QR factors `U = Q_u R_u`, `V = Q_v R_v`. For PR alone, `lowrank_pr` uses `tr(AB)^2 / tr(ABAB)` with `A = U^T U` and `B = V^T V`, the same form as a readout of a cloud (`effective-dimensionality.md`).
3. Activation clouds (rows x channels, upcast to float32 before saving): `spectra.py cloud acts.npy --top-k 4`. Compare raw against centered participation ratio and top-1 share. If raw is near 1 and centered is not, a shared offset dominates; the mean pairwise cosine and the mean-vector norm fraction say how strongly every row points the same way.
4. Outlier channels, from the same command: the top-k channels by mean square, their share of the total, and each one's DC fraction (near 1: a constant offset shared by every row; near 0: a channel whose variance is large). The per-row excess kurtosis before and after masking them shows whether they account for the heavy tail, and the masked geometry is the bulk without them.
5. Sets of rows: `spectra.py rows W.npy`. The nearest-neighbour cosine finds near-duplicate rows (redundant experts, collapsed router rows); the off-diagonal quantiles and the mean unit-row norm show whether all rows share a common direction; raw against unit-row participation ratio shows how much of the spectrum comes from row norms alone.

## Pitfalls

- A falling participation ratio can be one bias coordinate. Before calling a representation lower dimensional, check the centered value and the value with the top channels masked; if only the raw value moved, the finding is a growing offset.
- Compare a weight with a random matrix of the same shape and init scale. An `m x n` Gaussian has PR of about `mn/(m+n)`, near `min(m, n)` when one side is much longer, so a flat spectrum is not evidence that the rank is used. Directions training left at init keep at most roughly the init's squared Frobenius norm (less after weight decay), so `||W0||_F^2 / ||W||_F^2` bounds their share of the weight's energy. For a readout's variance this bound holds only in expectation, because random directions are independent of the input covariance.
- Report per-row or per-entry maxima beside a matrix's norm (`workflows.md`).
- Massive channels often sit at specific positions (the first token of a document, delimiters). Compare the statistics on position 0 alone against the remaining positions before pooling them.
- When stacking heads, experts or layers as extra rows, center within each group first, or the between-group offsets dominate the pooled spectrum; concatenating them along the channel axis needs no per-group centering.
- `row_pairs` forms an N x N cosine matrix; subsample rows when N is in the tens of thousands, and say so.
- For a stack of matrices (experts, heads), reshape or loop so each call sees one 2-D matrix, and state which axis holds the rows.
