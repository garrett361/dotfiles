# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Cluster and block bootstrap intervals, plus how concentrated an effect is in its top clusters.

`cluster_bootstrap(values, clusters, stat=np.mean, n=2000, seed=0, ci=0.95)` resamples whole clusters (documents) with
replacement, keeps every row of each drawn cluster, and applies `stat` to the pooled rows; `values` may be 1-D or have
more axes, with its first axis aligned with `clusters`. For a document-equal statistic, reduce each document to one
value first and pass `clusters=np.arange(n_docs)`. `cluster_resamples(clusters, n, seed)` yields the resampled row
indices themselves, for statistics of several outputs or paired comparisons that must share draws.

`block_bootstrap(series, block, stat=np.mean, n=2000, seed=0, ci=0.95)` is a moving-block bootstrap for an
autocorrelated series (one value per training step or checkpoint): contiguous blocks of length `block` are drawn with
replacement and concatenated to the series length. `lag1_autocorr(series)` gives the lag-1 autocorrelation to state
beside it.

`concentration(values, clusters, k)` returns the top-k clusters by absolute summed effect, their share of the summed
absolute per-cluster effect, and the rows left after dropping them.

Each bootstrap returns an `Estimate(point, low, high)`: the statistic on the full data and a percentile interval.
`basic_interval(point, replicates, ci)` gives the basic (reverse percentile) interval instead, for statistics that
resampling itself biases (duplicated documents lower spectral measures such as the participation ratio).

The CLI reads `.npy` files. `cluster` prints the estimate and, with `--top-k K`, the top-K clusters' share and the
estimate without them; `block` prints the estimate and the lag-1 autocorrelation; `--self-test` checks the methods on
synthetic data with known structure.

Usage:
  uv run --script bootstrap.py cluster VALUES.npy CLUSTERS.npy [--stat mean|median] [--top-k K] [--n N] [--seed S]
  uv run --script bootstrap.py block SERIES.npy --block B [--stat mean|median] [--n N] [--seed S]
  uv run --script bootstrap.py --self-test
"""

import argparse
from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np

Stat = Callable[[np.ndarray], float]
STATS: dict[str, Stat] = {"mean": np.mean, "median": np.median}


class Estimate(NamedTuple):
    point: float
    low: float
    high: float


class Concentration(NamedTuple):
    top_clusters: np.ndarray
    share: float
    kept_values: np.ndarray
    kept_clusters: np.ndarray


def percentile_interval(point: float, replicates: np.ndarray, ci: float) -> Estimate:
    """Wrap a point estimate and the central `ci` percentile range of its bootstrap replicates."""
    tail = 100 * (1 - ci) / 2
    low, high = np.percentile(replicates, [tail, 100 - tail])
    return Estimate(float(point), float(low), float(high))


def basic_interval(point: float, replicates: np.ndarray, ci: float) -> Estimate:
    """Wrap a point estimate and the basic bootstrap interval, which reflects the replicates' shift about the point."""
    tail = 100 * (1 - ci) / 2
    q_low, q_high = np.percentile(replicates, [tail, 100 - tail])
    return Estimate(float(point), float(2 * point - q_high), float(2 * point - q_low))


def cluster_resamples(clusters: np.ndarray, n: int, seed: int) -> Iterator[np.ndarray]:
    """Yield `n` row-index arrays, each the rows of as many clusters as there are, drawn with replacement."""
    _, cluster_index = np.unique(np.asarray(clusters), return_inverse=True)
    rows_by_cluster = np.split(np.argsort(cluster_index, kind="stable"), np.cumsum(np.bincount(cluster_index))[:-1])
    rng = np.random.default_rng(seed)
    for _ in range(n):
        drawn = rng.integers(len(rows_by_cluster), size=len(rows_by_cluster))
        yield np.concatenate([rows_by_cluster[c] for c in drawn])


def cluster_bootstrap(
    values: np.ndarray,
    clusters: np.ndarray,
    stat: Stat = np.mean,
    n: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> Estimate:
    """Percentile interval for `stat` over rows, resampling whole clusters with replacement."""
    values = np.asarray(values)
    if len(values) != len(clusters):
        raise ValueError(f"{len(values)} rows but {len(clusters)} cluster ids")
    replicates = np.array([stat(values[rows]) for rows in cluster_resamples(clusters, n, seed)])
    return percentile_interval(stat(values), replicates, ci)


def block_bootstrap(
    series: np.ndarray,
    block: int,
    stat: Stat = np.mean,
    n: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> Estimate:
    """Percentile interval for `stat` over a series, resampling contiguous blocks of length `block`."""
    series = np.asarray(series)
    length = len(series)
    if not 1 <= block <= length:
        raise ValueError(f"block {block} must be between 1 and the series length {length}")
    blocks_per_replicate = -(-length // block)
    offsets = np.arange(block)
    rng = np.random.default_rng(seed)
    replicates = np.empty(n)
    for r in range(n):
        starts = rng.integers(length - block + 1, size=blocks_per_replicate)
        replicates[r] = stat(series[(starts[:, None] + offsets).ravel()[:length]])
    return percentile_interval(stat(series), replicates, ci)


def lag1_autocorr(series: np.ndarray) -> float:
    """Lag-1 autocorrelation of a series about its mean."""
    centered = np.asarray(series, dtype=float) - np.mean(series)
    return float(np.dot(centered[:-1], centered[1:]) / np.dot(centered, centered))


def concentration(values: np.ndarray, clusters: np.ndarray, k: int) -> Concentration:
    """Top-k clusters by absolute summed effect, their share of the total, and the rows without them."""
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    ids, cluster_index = np.unique(clusters, return_inverse=True)
    abs_sums = np.abs(np.bincount(cluster_index, weights=values))
    top = np.argsort(abs_sums)[::-1][:k]
    keep = ~np.isin(cluster_index, top)
    return Concentration(ids[top], float(abs_sums[top].sum() / abs_sums.sum()), values[keep], clusters[keep])


def format_estimate(name: str, estimate: Estimate, ci: float) -> str:
    """One line with a point estimate and its interval, naming the interval type."""
    return f"{name}: {estimate.point:.6g} [{estimate.low:.6g}, {estimate.high:.6g}] ({ci:.0%} percentile interval)"


def self_test() -> None:
    """Check intervals and concentration on synthetic data with known structure."""
    rng = np.random.default_rng(1)
    n_docs, rows_per_doc = 50, 20
    clusters = np.repeat(np.arange(n_docs), rows_per_doc)
    values = np.repeat(rng.normal(0, 1, n_docs), rows_per_doc) + rng.normal(0, 0.1, n_docs * rows_per_doc)
    by_doc = cluster_bootstrap(values, clusters)
    by_row = cluster_bootstrap(values, np.arange(len(values)))
    assert by_doc.point == by_row.point == np.mean(values)
    assert by_doc.low < 0 < by_doc.high, by_doc
    width_ratio = (by_doc.high - by_doc.low) / (by_row.high - by_row.low)
    assert width_ratio > 3, f"cluster interval only {width_ratio:.2f}x the row interval"
    print(f"cluster bootstrap: interval {width_ratio:.1f}x wider than the row bootstrap on clustered data")

    stacked = np.stack([values, values], axis=1)
    assert cluster_bootstrap(stacked, clusters, stat=lambda x: float(x[:, 0].mean())) == by_doc

    phi, length = 0.9, 2000
    noise = rng.normal(0, 1, length)
    series = np.empty(length)
    series[0] = noise[0]
    for t in range(1, length):
        series[t] = phi * series[t - 1] + noise[t]
    r1 = lag1_autocorr(series)
    assert abs(r1 - phi) < 0.05, r1
    blocked = block_bootstrap(series, block=50)
    iid = block_bootstrap(series, block=1)
    block_ratio = (blocked.high - blocked.low) / (iid.high - iid.low)
    assert block_ratio > 2, f"block interval only {block_ratio:.2f}x the iid interval"
    print(f"block bootstrap: lag-1 autocorrelation {r1:.2f}, interval {block_ratio:.1f}x wider than iid")

    spiked = values.copy()
    spiked[clusters == 7] += 1000
    conc = concentration(spiked, clusters, k=1)
    assert conc.top_clusters.tolist() == [7] and conc.share > 0.9, conc.share
    assert len(conc.kept_values) == len(values) - rows_per_doc and 7 not in conc.kept_clusters
    print(f"concentration: planted cluster found, top-1 share {conc.share:.2f}")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the requested estimate."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="command")
    for name in ("cluster", "block"):
        command = sub.add_parser(name)
        command.add_argument("values", help=".npy file of values (one per row, or one per step for block)")
        if name == "cluster":
            command.add_argument("clusters", help=".npy file of cluster ids, one per row")
            command.add_argument("--top-k", type=int, help="also report the top-K clusters' share and the rest")
        else:
            command.add_argument("--block", type=int, required=True, help="block length in steps")
        command.add_argument("--stat", choices=STATS, default="mean")
        command.add_argument("--n", type=int, default=2000, help="bootstrap replicates")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--ci", type=float, default=0.95)
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.command is None:
        parser.error("give a command or --self-test")
    values = np.load(args.values)
    stat = STATS[args.stat]
    if args.command == "cluster":
        clusters = np.load(args.clusters)
        estimate = cluster_bootstrap(values, clusters, stat, args.n, args.seed, args.ci)
        print(f"{len(values)} rows in {len(np.unique(clusters))} clusters")
        print(format_estimate(args.stat, estimate, args.ci))
        if args.top_k:
            conc = concentration(values, clusters, args.top_k)
            print(
                f"top {args.top_k} clusters {conc.top_clusters.tolist()} hold {conc.share:.1%} of the summed |effect|"
            )
            without = cluster_bootstrap(conc.kept_values, conc.kept_clusters, stat, args.n, args.seed, args.ci)
            print(format_estimate(f"{args.stat} without them", without, args.ci))
    else:
        estimate = block_bootstrap(values, args.block, stat, args.n, args.seed, args.ci)
        print(f"{len(values)} steps, block {args.block}, lag-1 autocorrelation {lag1_autocorr(values):.3f}")
        print(format_estimate(args.stat, estimate, args.ci))


if __name__ == "__main__":
    main()
