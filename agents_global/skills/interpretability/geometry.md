# Spectra and geometry

Use this when you want to know how many directions a weight matrix uses, whether an activation cloud is dominated by a shared offset or a few massive channels, or how a set of rows (router rows, expert or unembedding vectors) sits relative to each other. `scripts/spectra.py` implements everything below; its module docstring documents the functions and the CLI. For the covariance-based effective dimensionality of activations with bootstrap intervals, use `effective-dimensionality.md`.

## Recipe

1. Weight matrices: `spectra.py weight W.npy`. Report the participation ratio, entropy rank and stable rank of the squared singular values, the top singular value's energy share and `s1/s2`. A rising top-1 share or `s1/s2` over checkpoints means one direction is taking over; plot the top singular values to see whether it is one outlier or a steepening spectrum.
2. Activation clouds (rows x channels, upcast to float32 before saving): `spectra.py cloud acts.npy --top-k 4`. Compare raw against centered participation ratio and top-1 share. If raw is near 1 and centered is not, a shared offset dominates; the mean pairwise cosine and the mean-vector norm fraction say how strongly every row points the same way.
3. Outlier channels, from the same command: the top-k channels by mean square, their share of the total, and each one's DC fraction (near 1: a constant offset shared by every row; near 0: a channel whose variance is large). The per-row excess kurtosis before and after masking them shows whether they account for the heavy tail, and the masked geometry is the bulk without them.
4. Sets of rows: `spectra.py rows W.npy`. The nearest-neighbour cosine finds near-duplicate rows (redundant experts, collapsed router rows); the off-diagonal quantiles and the mean unit-row norm show whether all rows share a common direction; raw against unit-row participation ratio shows how much of the spectrum comes from row norms alone.

## Pitfalls

- A falling participation ratio can be one bias coordinate. Before calling a representation lower dimensional, check the centered value and the value with the top channels masked; if only the raw value moved, the finding is a growing offset.
- Tensor-wide norms hide single entries. A matrix's Frobenius norm can stay flat while one entry or row grows; also report the per-row or per-entry maximum.
- Massive channels often sit at specific positions (the first token of a document, delimiters). Compare the statistics on position 0 alone against the remaining positions before pooling them.
- Pool statistics across heads, experts or layers only after centering within each one, or the between-group offsets dominate the pooled spectrum.
- `row_pairs` forms an N x N cosine matrix; subsample rows when N is in the tens of thousands, and say so.
- For a stack of matrices (experts, heads), reshape or loop so each call sees one 2-D matrix, and state which axis holds the rows.
