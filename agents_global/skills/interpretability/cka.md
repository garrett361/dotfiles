# Layer similarity with CKA

CKA (centered kernel alignment, [Kornblith et al. 2019, arXiv:1905.00414](https://arxiv.org/abs/1905.00414)) scores how alike two representations of the same tokens are, from near 0 for unrelated ones to 1 for ones equal up to a rotation and an overall scale. Use this when you want to know which layers compute similar representations of the same tokens, where along depth the representation changes fastest, or how depth splits into regions; or when comparing the same layer across checkpoints or models.

## Recipe

1. Capture each layer's residual stream (or any site) on the same tokens in the same order, upcast to float32, and save either one `(layers, rows, channels)` array or one array per layer. Use the same row subset for every layer; a few thousand tokens from many documents is usually enough.
2. Run `uv run --script scripts/cka.py layers.npy --regions 3 --save cka.npy`. It prints the map, the CKA between adjacent layers and the contiguous regions that maximize the mean CKA within regions minus the mean CKA between them.
3. Read the adjacent-layer CKA as a profile over depth: a dip marks a layer that rewrites the representation. Read the regions as a summary of the map's block structure, and plot the map.
4. To compare checkpoints, compute `linear_cka(x_a, x_b)` for the same layer and the same rows in both, and repeat for a few layers to get the profile of change.
5. Put an interval on a CKA value by resampling documents (`statistics.md`, `bootstrap.py`'s `cluster_resamples`) and recomputing it on each draw.

## Pitfalls

- Linear CKA is dominated by the highest-variance directions. A massive channel shared by every layer makes all layers look alike; recompute with outlier channels masked (`geometry.md`) or on unit-normalized rows, and report both.
- CKA of unrelated representations is not 0 on a finite sample, and its level is not a constant: for centered Gram matrices `K` and `L` of `N` rows it is about `N mean_i(K_ii) mean_i(L_ii) / (||K||_F ||L||_F)`, the energy on the diagonals (each row's own norm), which is `D / (D + N)` for isotropic data with `D` channels and lower for decaying spectra, so it can change several-fold between layers on the same tokens. Compute the shuffled-row baseline (permute the rows of one layer) per layer at the same size and report it beside every value.
- Rows must be the same tokens in the same order in every layer. A mismatch silently lowers every value.
- The region split always returns regions, even on a map without block structure. Report the contrast beside the regions, and check that the split is stable under document resampling or a different `--regions`.
- With fewer rows than channels, `cka_map` holds one N x N Gram matrix per layer in memory (`8 L N^2` bytes); with more rows it works pair by pair in channel space instead.
- Exhaustive search over boundaries grows as the layer count to the power `regions - 1`; it is instant for three or four regions at a few dozen layers.
