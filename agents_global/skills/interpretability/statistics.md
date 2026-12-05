# Statistics for interpretability findings

Use this when putting an interval on an effect measured over tokens, documents or training steps, or when deciding whether an effect is real or carried by a few documents. `scripts/bootstrap.py` implements the methods named below; its module docstring documents them.

## Cluster (document) bootstrap

Tokens of one document share context, so they are not independent samples. A token-level bootstrap treats `N` correlated tokens as `N` independent ones and gives intervals that are too narrow. Resample documents with replacement, keep every token of each drawn document, recompute the statistic on the pooled tokens, and repeat (2000 replicates for a 95% percentile interval): `cluster_bootstrap(values, doc_ids)`, or `bootstrap.py cluster values.npy doc_ids.npy`.

- The number of documents, not tokens, sets the interval width. With only a handful of documents no bootstrap gives a trustworthy interval: report the per-document values instead.
- A statistic that resampling itself biases (spectral measures such as the participation ratio) needs the basic interval, `basic_interval`, rather than the percentile interval; `effective-dimensionality.md` explains why.

## Token-pooled vs document-equal

A pooled mean weights each document by its token count, so long documents dominate. For a document-equal mean or median, reduce each document to one value first, then bootstrap with each document as its own cluster (`clusters = np.arange(n_docs)`). Report which one you used. When the two disagree, a few long documents drive the pooled value.

## Concentration

Report the top-`k` documents' share of the total effect and the estimate with them removed (`bootstrap.py cluster ... --top-k K`, or `concentration`). If removing them flips the sign or moves the interval across zero, the finding is about those documents: present them as examples, not as a general effect.

## Block bootstrap for step series

Quantities tracked over training steps or checkpoints (a unit's mean activation per checkpoint, a loss difference per step) are autocorrelated. State the lag-1 autocorrelation `r1` beside every interval (`lag1_autocorr`). Resample contiguous blocks with `block_bootstrap(series, block)`: choose the block several times longer than the lag where the autocorrelation falls near zero, and report the interval at two block lengths to show it is stable. For a rough check, an AR(1) series of `n` steps holds about `n (1 - r1) / (1 + r1)` independent steps.

## Seed sensitivity near zero

An interval whose edge sits near zero can include or exclude zero depending on the bootstrap seed. Rerun with two or three seeds and more replicates; if the conclusion changes, report it as unresolved rather than picking the seed that excluded zero. Random choices in the experiment itself (which random units form the baseline) need their own repeats, separate from bootstrap seeds.

## Circular selection

Selecting tokens or units by the quantity you then report is circular. Tokens chosen because unit `u` is high there will show `u` high there, and regression to the mean will make it look lower when measured again. Select on one split of documents and measure on a held-out split, or select by an independent criterion (token identity, a label) and then measure the unit.

## Labeling a number

Every reported number carries its sample (token set, `N` tokens in `M` documents, checkpoint), its statistic (pooled or document-equal, mean or median) and its interval type (for example: 95% percentile interval, cluster bootstrap over documents, 2000 replicates, seed 0). A toy example: "mean loss change on target tokens +0.12 nats, 95% percentile interval [0.08, 0.17], cluster bootstrap over 400 documents (31,000 tokens), document-equal; top 5 documents hold 9% of the effect".
