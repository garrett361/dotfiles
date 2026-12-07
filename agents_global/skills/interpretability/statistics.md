# Statistics for interpretability findings

Use this when putting an interval on an effect measured over tokens, documents or training steps, or when deciding whether an effect is real or carried by a few documents. Background: the bootstrap ([Efron 1979, doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552)), the block bootstrap for dependent series ([Künsch 1989, doi:10.1214/aos/1176347265](https://doi.org/10.1214/aos/1176347265)) and the Wilson score interval ([Wilson 1927, doi:10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953)).

## Recipe

1. Resample at the level where samples cluster: documents for tokens (cluster bootstrap), contiguous blocks for training steps (block bootstrap).
2. Score an ablation as paired per-token differences (paired ablation effects).
3. Choose a token-pooled or document-equal statistic and say which.
4. Report how concentrated the effect is (concentration).
5. Label the number. Every reported number carries its sample (token set, `N` tokens in `M` documents, checkpoint), its statistic (pooled or document-equal, mean or median) and its interval type (for example: 95% percentile interval, cluster bootstrap over documents, 2000 replicates, seed 0). A toy example: "mean loss change on target tokens +0.12 nats, 95% percentile interval [0.08, 0.17], cluster bootstrap over 400 documents (31,000 tokens), document-equal; top 5 documents hold 9% of the effect".

## Cluster (document) bootstrap

Tokens of one document share context, so they are not independent samples. A token-level bootstrap treats `N` correlated tokens as `N` independent ones and gives intervals that are too narrow. Resample documents with replacement, keep every token of each drawn document, recompute the statistic on the pooled tokens, and repeat (2000 replicates for a 95% percentile interval): `cluster_bootstrap(values, doc_ids)`, or `bootstrap.py cluster values.npy doc_ids.npy`.

- The number of documents, not tokens, sets the interval width. With only a handful of documents no bootstrap gives a trustworthy interval: report the per-document values instead.
- A statistic that resampling itself biases (spectral measures such as the participation ratio) needs the basic interval, `basic_interval`, rather than the percentile interval; `effective-dimensionality.md` explains why.
- Similarity and dimensionality measures are biased at finite size (CKA of independent isotropic noise is about `D / (D + N)` for `D` channels and `N` rows, not 0; `cka.md`), so compare each against a null baseline at the same `N`, such as shuffled rows.
- A statistic pooled over cells of (unit, interval) or (document, checkpoint) needs the unit or the document as the cluster: cells of one unit share its noise level and its events, so resampling cells gives intervals that are too narrow.

## Token-pooled vs document-equal

A pooled mean weights each document by its token count, so long documents dominate. For a document-equal mean or median, reduce each document to one value first, then bootstrap with each document as its own cluster (`clusters = np.arange(n_docs)`). When the two disagree, a few long documents drive the pooled value.

## Concentration

Report the top-`k` documents' share of the total effect and the estimate with them removed (`bootstrap.py cluster ... --top-k K`, or `concentration`). If removing them flips the sign or moves the interval across zero, the finding is about those documents: present them as examples, not as a general effect. `leave_top_out(values, clusters, ks=(1, 3, 10))` repeats the check at several `k` in one call.

## Paired ablation effects

An ablation scored on the same tokens as the unmodified model is a paired comparison: work with the per-token differences `d[t] = alt[t] - base[t]` on the training loss mask, never with two separately averaged losses. `paired_delta(base, alt, doc_ids, mask)` (or `bootstrap.py paired`) gives the pooled difference `Delta = sum_t d[t] / N` and its document-clustered ratio-estimator standard error, with variance `n/(n-1) sum_i (d_i - Delta w_i)^2 / N^2`, where `d_i` is document `i`'s summed difference, `w_i` its token count, `n` the number of documents and `N` the number of tokens. It also reports the largest per-token difference, which should sit well above the run-to-run floor.

## Poisson bootstrap with shared weights

`PoissonBootstrap(doc_ids)` draws one Poisson(1) weight per document and replicate, once. Every statistic computed from the same instance uses the same draws, so a difference or ratio of two statistics on the same tokens (alt vs base, one category's share of another) gets its interval from replicate-wise arithmetic, keeping the pairing. It needs only per-document sums, so it is cheap for many statistics over many tokens.

- A statistic built from sums (a covariance spectrum from moments, a ratio) gets its interval the same way: keep the sums per cluster, take `PoissonBootstrap(clusters).weights` (replicates x clusters), recompute the statistic from each replicate's weighted sums, and report the basic interval when resampling biases it (`effdim.py --moments`).
- In a subgroup of `k` documents, a replicate in which all of them draw weight 0 is NaN (probability `exp(-k)` each), and `.ratio` raises if any of the `n` replicates is: about a 9% chance at `k = 10` with 2000 replicates, near certain at `k <= 6`. Report per-document values for such subgroups.
- If per-document sums are too large to keep (a Gram per document), assign whole documents at random to about 100 buckets (`scripts/moments.py` `bucket_ids`) and use the buckets as clusters.

## Prevalence

For a share `k / n` (documents containing a pattern, tokens above a threshold), report the Wilson score interval (`wilson_interval`, or `bootstrap.py wilson K N`): unlike the normal approximation it stays inside [0, 1] and is sensible at `k = 0`. When the items cluster (tokens within documents), compute the prevalence per document or use the cluster bootstrap instead.

## Block bootstrap for step series

Quantities tracked over training steps or checkpoints (a unit's mean activation per checkpoint, a loss difference per step) are autocorrelated. State the lag-1 autocorrelation `r1` beside every interval (`lag1_autocorr`). Resample contiguous blocks with `block_bootstrap(series, block)`: choose the block several times longer than the lag where the autocorrelation falls near zero, and report the interval at two block lengths to show it is stable. For a rough check, an AR(1) series of `n` steps holds about `n (1 - r1) / (1 + r1)` independent steps. To put an interval on a correlation or regression slope between step series, pass an `(n_steps, k)` array and a `stat` over its columns: rows are resampled together.

## Spikes in step series

A resumed run logs some steps twice: keep the last value per step first (`dedupe_steps`), after setting the attempts aside as a paired comparison (`forks.md`). Then flag spikes against a causal baseline, the median of the previous `window` values (`rolling_median_spikes`, or `bootstrap.py spikes`), never a centered or global median, which lets the spike and later steps set their own baseline. State the window and the ratio, and report how many steps had too little history to be scored.

## Pitfalls

- An interval whose edge sits near zero can include or exclude zero depending on the bootstrap seed. Rerun with two or three seeds and more replicates; if the conclusion changes, report it as unresolved rather than picking the seed that excluded zero. Random choices in the experiment itself (which random units form the baseline) need their own repeats, separate from bootstrap seeds.
- Two disjoint halves that agree are one draw of the sampling spread: their difference has about twice the full sample's standard error. That makes them a stability check, not an interval.
- Selecting tokens or units by the quantity you then report is circular. Tokens chosen because unit `u` is high there will show `u` high there, and regression to the mean will make it look lower when measured again. Select on one split of documents and measure on a held-out split, or select by an independent criterion (token identity, a label) and then measure the unit.
- A change between two checkpoints carries checkpoint noise (where the iterate happened to be) on top of the document interval; `forks.md` estimates it.
- A float16 array overflows to infinity above 65504, which turns heavy-tailed activations or summed losses into `inf` and every statistic on them into `inf` or NaN. Save float32 (or `log10|a|`). The `bootstrap.py` CLI refuses non-finite inputs.
