# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Cluster, Poisson and block bootstrap intervals, paired ablation effects with a clustered standard error, how
concentrated an effect is in its top clusters, prevalence intervals and spike detection on step series.

`cluster_bootstrap(values, clusters, stat=np.mean, n=2000, seed=0, ci=0.95)` resamples whole clusters (documents) with
replacement, keeps every row of each drawn cluster, and applies `stat` to the pooled rows; `values` may be 1-D or have
more axes, with its first axis aligned with `clusters`. For a document-equal statistic, reduce each document to one
value first and pass `clusters=np.arange(n_docs)`. `cluster_resamples(clusters, n, seed)` yields the resampled row
indices themselves, for statistics of several outputs or paired comparisons that must share draws.

`block_bootstrap(series, block, stat=np.mean, n=2000, seed=0, ci=0.95)` is a moving-block bootstrap for an
autocorrelated series (one value per training step or checkpoint): contiguous blocks of length `block` are drawn with
replacement and concatenated to the series length. `series` may also be `(steps, k)` with one column per quantity:
rows are resampled together, so a `stat` over columns (a correlation or regression slope between two step series)
gets a valid interval. `lag1_autocorr(series)` gives the lag-1 autocorrelation to state beside it.

`concentration(values, clusters, k)` returns the top-k clusters by absolute summed effect, their share of the summed
absolute per-cluster effect, and the rows left after dropping them. `leave_top_out(values, clusters, ks, stat)` gives
the statistic after dropping the top k clusters for each k, to check that no handful of documents carries the sign.

`paired_delta(base, alt, clusters, mask=None)` is the pooled per-token difference `Delta = sum(alt - base) / N` of a
paired intervention (the same tokens scored with and without it, `mask` usually the training loss mask) with the
document-clustered ratio-estimator standard error `sqrt(n/(n-1) sum_i (d_i - Delta w_i)^2) / N`, where `d_i` is
document i's summed difference, `w_i` its token count, `n` the number of documents and `N` the token count.

`PoissonBootstrap(clusters, n, seed)` draws one Poisson(1) weight per cluster and replicate once; `.ratio(num, den)`
gives the interval of `sum num / sum den` (a mean when `den` is omitted) and `.replicates(num, den)` the raw replicates.
Every statistic computed from one instance shares the same draws, so differences and ratios of paired statistics (alt vs
base on the same tokens) get correct intervals from replicate-wise arithmetic. A replicate in which every cluster with a
nonzero `den` draws weight 0 is NaN; `.ratio` raises when any are. For a subgroup of `k` clusters a replicate is NaN
with probability `exp(-k)`, so at least one of `n` is with probability `1 - (1 - exp(-k))^n` (about 9% at `k = 10`, `n =
2000`, and near certain at `k <= 6`): report per-cluster values for such subgroups.

`wilson_interval(k, n, ci)` is the Wilson score interval for a prevalence `k / n`, sensible at `k = 0` and small `n`.
`dedupe_steps(steps, values)` keeps the last value logged for each step (a resumed run logs some steps twice), and
`rolling_median_spikes(values, window, ratio, min_history)` flags the steps whose value is at least `ratio` times the
median of the previous `window` finite values (causal: the baseline never includes the step itself or later ones).

Each bootstrap returns an `Estimate(point, low, high)`: the statistic on the full data and a percentile interval.
`basic_interval(point, replicates, ci)` gives the basic (reverse percentile) interval instead, for statistics that
resampling itself biases (duplicated documents lower spectral measures such as the participation ratio).

The CLI reads `.npy` files and refuses non-finite values (a float16 array overflows to inf above 65504; save effects
in float32). `cluster` prints the estimate and, with `--top-k K`, the top-K clusters' share and the estimate without
them; `block` prints the estimate and the lag-1 autocorrelation; `paired` prints the paired difference with its
clustered standard error and Poisson interval; `spikes` prints the flagged steps; `wilson` prints a prevalence
interval; `--json OUT` also writes those numbers to a JSON file (`write_json`, which every numpy CLI here uses);
`--self-test` checks the methods on synthetic data with known structure.

Usage:
  uv run --script bootstrap.py cluster VALUES.npy CLUSTERS.npy [--stat mean|median] [--top-k K] [--n N] [--seed S]
  uv run --script bootstrap.py block SERIES.npy --block B [--stat mean|median] [--n N] [--seed S]
  uv run --script bootstrap.py paired BASE.npy ALT.npy CLUSTERS.npy [--mask MASK.npy] [--n N] [--seed S]
  uv run --script bootstrap.py spikes SERIES.npy --steps STEPS.npy [--window 200] [--ratio 2.0]
  uv run --script bootstrap.py wilson K N [--json OUT.json]
  uv run --script bootstrap.py --self-test
"""

import argparse
import json
import math
from collections.abc import Callable, Iterator, Sequence
from statistics import NormalDist
from typing import Any, NamedTuple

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


class PairedDelta(NamedTuple):
    delta: float
    se: float
    n_tokens: int
    n_clusters: int
    max_abs_diff: float


class SpikeScan(NamedTuple):
    baseline: np.ndarray
    ratio: np.ndarray
    spikes: np.ndarray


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


def leave_top_out(
    values: np.ndarray, clusters: np.ndarray, ks: Sequence[int] = (1, 3, 10), stat: Stat = np.mean
) -> list[tuple[int, float, float]]:
    """(k, top-k share of the summed |effect|, stat without the top k clusters) for each k."""
    out = []
    for k in ks:
        conc = concentration(values, clusters, k)
        out.append((k, conc.share, float(stat(conc.kept_values))))
    return out


def _cluster_sums(values: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Sum of values within each cluster, clusters ordered by id."""
    _, cluster_index = np.unique(np.asarray(clusters), return_inverse=True)
    return np.bincount(cluster_index, weights=np.asarray(values, dtype=np.float64))


def paired_delta(
    base: np.ndarray, alt: np.ndarray, clusters: np.ndarray, mask: np.ndarray | None = None
) -> PairedDelta:
    """Pooled mean of alt - base over tokens, with the document-clustered ratio-estimator standard error."""
    base, alt, clusters = np.asarray(base, np.float64), np.asarray(alt, np.float64), np.asarray(clusters)
    keep = np.isfinite(base) & np.isfinite(alt)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)
    diff, kept_clusters = alt[keep] - base[keep], clusters[keep]
    n_tokens = len(diff)
    delta = float(diff.sum() / n_tokens)
    doc_sums = _cluster_sums(diff, kept_clusters)
    doc_tokens = _cluster_sums(np.ones(n_tokens), kept_clusters)
    n_clusters = len(doc_sums)
    if n_clusters < 2:
        raise ValueError(f"a clustered standard error needs at least 2 clusters, got {n_clusters}")
    variance = n_clusters / (n_clusters - 1) * np.sum((doc_sums - delta * doc_tokens) ** 2) / n_tokens**2
    return PairedDelta(delta, float(math.sqrt(variance)), n_tokens, n_clusters, float(np.abs(diff).max()))


class PoissonBootstrap:
    """Poisson(1) weights per cluster and replicate, drawn once and shared by every statistic of the same rows."""

    def __init__(self, clusters: np.ndarray, n: int = 2000, seed: int = 0) -> None:
        self.clusters = np.asarray(clusters)
        n_clusters = len(np.unique(self.clusters))
        self.weights = np.random.default_rng(seed).poisson(1.0, size=(n, n_clusters)).astype(np.float64)

    def replicates(self, num: np.ndarray, den: np.ndarray | None = None) -> np.ndarray:
        """Replicates of sum(num) / sum(den) over rows, den defaulting to one per row."""
        if len(num) != len(self.clusters):
            raise ValueError(f"{len(num)} rows but {len(self.clusters)} cluster ids")
        denominator = np.ones(len(num)) if den is None else den
        top = self.weights @ _cluster_sums(num, self.clusters)
        bottom = self.weights @ _cluster_sums(denominator, self.clusters)
        return np.divide(top, bottom, out=np.full(len(top), np.nan), where=bottom != 0)

    def ratio(self, num: np.ndarray, den: np.ndarray | None = None, ci: float = 0.95) -> Estimate:
        """Percentile interval for sum(num) / sum(den) over rows."""
        denominator = np.ones(len(num)) if den is None else np.asarray(den, dtype=np.float64)
        point = float(np.sum(num, dtype=np.float64) / denominator.sum())
        replicates = self.replicates(num, den)
        empty = int(np.isnan(replicates).sum())
        if empty:
            used = len(np.unique(self.clusters[denominator != 0]))
            raise ValueError(
                f"{empty} of {len(replicates)} replicates drew weight 0 for all {used} clusters with a nonzero "
                "denominator: too few clusters for an interval, report per-cluster values"
            )
        return percentile_interval(point, replicates, ci)


def wilson_interval(k: float, n: float, ci: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for the proportion k / n."""
    if n <= 0:
        raise ValueError(f"need a positive total, got {n}")
    z = NormalDist().inv_cdf(0.5 + ci / 2)
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def dedupe_steps(steps: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted unique steps, each with the last value logged for it."""
    steps, values = np.asarray(steps), np.asarray(values)
    reversed_unique, reversed_index = np.unique(steps[::-1], return_index=True)
    return reversed_unique, values[::-1][reversed_index]


def rolling_median_spikes(
    values: np.ndarray, window: int = 200, ratio: float = 2.0, min_history: int = 20
) -> SpikeScan:
    """Flag values at least ratio times the median of the previous window finite values."""
    values = np.asarray(values, dtype=np.float64)
    baseline = np.full(len(values), np.nan)
    for i in range(len(values)):
        history = values[max(0, i - window) : i]
        history = history[np.isfinite(history)]
        if len(history) >= min_history:
            baseline[i] = np.median(history)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = values / baseline
    return SpikeScan(baseline, relative, np.flatnonzero(relative >= ratio))


def load_finite(path: str) -> np.ndarray:
    """Load a .npy array, refusing non-finite values."""
    array = np.load(path)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{path} holds non-finite values (dtype {array.dtype}; float16 overflows above 65504)")
    return array


def jsonable(obj: Any) -> Any:
    """Convert numpy values, named tuples and nested containers to plain JSON types, non-finite floats to None."""
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return jsonable(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, tuple) and hasattr(obj, "_asdict"):
        return jsonable(obj._asdict())
    if isinstance(obj, dict):
        return {str(key): jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(value) for value in obj]
    return obj


def write_json(path: str | None, results: dict[str, Any]) -> None:
    """Write a CLI's printed numbers to `path` as JSON, so a checker recomputes from a file, not from printed text."""
    if path is not None:
        with open(path, "w") as f:
            json.dump(jsonable(results), f, indent=1, allow_nan=False)


def json_parent() -> argparse.ArgumentParser:
    """A parent parser that gives a subcommand `--json OUT` without overriding the same option given before it."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", default=argparse.SUPPRESS, help="also write the printed numbers to this JSON file")
    return common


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
    paired_series = np.stack([series, series + rng.normal(0, 1, length)], axis=1)
    corr = block_bootstrap(paired_series, 50, stat=lambda x: float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]))
    assert corr.low < np.sqrt(1 / (1 + (1 - phi**2))) < corr.high and corr.high < 1, corr
    print(f"block bootstrap of a (steps, 2) array: correlation {corr.point:.2f} [{corr.low:.2f}, {corr.high:.2f}]")

    spiked = values.copy()
    spiked[clusters == 7] += 1000
    conc = concentration(spiked, clusters, k=1)
    assert conc.top_clusters.tolist() == [7] and conc.share > 0.9, conc.share
    assert len(conc.kept_values) == len(values) - rows_per_doc and 7 not in conc.kept_clusters
    print(f"concentration: planted cluster found, top-1 share {conc.share:.2f}")
    flipped = values - values.mean() - 0.2
    flipped[clusters == 3] += 20
    dropped = leave_top_out(flipped, clusters, ks=(1,))
    assert np.mean(flipped) > 0 > dropped[0][2], dropped
    print("leave_top_out: dropping one planted document flips the sign")

    effect = rng.normal(0, 0.5, n_docs)
    base = rng.normal(2, 1, n_docs * rows_per_doc)
    alt = base + np.repeat(effect, rows_per_doc) + rng.normal(0, 0.05, n_docs * rows_per_doc)
    paired = paired_delta(base, alt, clusters)
    assert abs(paired.delta - np.mean(alt - base)) < 1e-12 and paired.n_clusters == n_docs
    boot = np.array([np.mean((alt - base)[rows]) for rows in cluster_resamples(clusters, 2000, 0)])
    assert 0.8 < paired.se / boot.std() < 1.25, (paired.se, boot.std())
    loss_mask = np.ones(len(base), dtype=bool)
    loss_mask[::rows_per_doc] = False
    assert paired_delta(base, alt, clusters, loss_mask).n_tokens == len(base) - n_docs
    print(f"paired_delta: clustered SE {paired.se:.4f} vs cluster-bootstrap SD {boot.std():.4f}")

    poisson = PoissonBootstrap(clusters, n=2000, seed=0)
    pois = poisson.ratio(alt - base)
    resampled = cluster_bootstrap(alt - base, clusters)
    width_ratio = (pois.high - pois.low) / (resampled.high - resampled.low)
    assert abs(pois.point - paired.delta) < 1e-12 and 0.8 < width_ratio < 1.25, width_ratio
    shared = poisson.replicates(alt) - poisson.replicates(base)
    assert np.allclose(shared, poisson.replicates(alt - base))
    print(f"PoissonBootstrap: interval {width_ratio:.2f}x the resampling interval; shared draws pair exactly")
    subgroup = np.isin(clusters, [3, 4]).astype(np.float64)
    assert np.isnan(poisson.replicates(alt * subgroup, subgroup)).any()
    try:
        poisson.ratio(alt * subgroup, subgroup)
    except ValueError as err:
        assert "all 2 clusters" in str(err), err
    else:
        raise AssertionError("a two-cluster subgroup gave an interval")
    print("PoissonBootstrap: a subgroup of 2 clusters gets NaN replicates and ratio raises")

    record = {"estimate": pois, "counts": np.arange(3), "share": np.float32(0.5), "pairs": [(1, 2, 0.25)]}
    assert jsonable(record) == {
        "estimate": {"point": pois.point, "low": pois.low, "high": pois.high},
        "counts": [0, 1, 2],
        "share": 0.5,
        "pairs": [[1, 2, 0.25]],
    }
    assert json.loads(json.dumps(jsonable(record)))["counts"] == [0, 1, 2]
    assert jsonable({"gap": float("nan"), "tau": np.array([np.inf, 1.0])}) == {"gap": None, "tau": [None, 1.0]}
    print("jsonable: estimates, arrays, numpy scalars and tuples become plain JSON")

    assert wilson_interval(0, 10)[0] < 1e-12 and abs(wilson_interval(0, 10)[1] - 0.2775) < 1e-4
    low, high = wilson_interval(5, 10)
    assert abs(low - 0.2366) < 1e-4 and abs(high - 0.7634) < 1e-4
    print("wilson_interval: matches tabulated values at 0/10 and 5/10")

    logged_steps = np.array([1, 2, 3, 4, 5, 3, 4, 5, 6])
    logged = np.array([1.0, 1, 9, 9, 9, 1, 1, 1, 1])
    unique_steps, deduped = dedupe_steps(logged_steps, logged)
    assert unique_steps.tolist() == [1, 2, 3, 4, 5, 6] and deduped.tolist() == [1.0] * 6
    series = 1 + 0.01 * rng.normal(size=300)
    series[250] = 3.0
    scan = rolling_median_spikes(series, window=100, ratio=2.0)
    assert scan.spikes.tolist() == [250] and np.isnan(scan.baseline[:20]).all()
    later = series.copy()
    later[251:] = 100.0
    assert rolling_median_spikes(later, window=100, ratio=2.0).baseline[250] == scan.baseline[250]
    print("dedupe_steps, rolling_median_spikes: last value per step kept, planted spike found, baseline causal")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the requested estimate."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    sub = parser.add_subparsers(dest="command")
    common = json_parent()
    paired_cmd = sub.add_parser("paired", parents=[common])
    paired_cmd.add_argument("base", help=".npy file of per-token values without the intervention")
    paired_cmd.add_argument("alt", help=".npy file of per-token values with the intervention, same tokens")
    paired_cmd.add_argument("clusters", help=".npy file of cluster ids, one per token")
    paired_cmd.add_argument("--mask", help=".npy boolean file of tokens to keep (e.g. the loss mask)")
    paired_cmd.add_argument("--n", type=int, default=2000, help="Poisson bootstrap replicates")
    paired_cmd.add_argument("--seed", type=int, default=0)
    paired_cmd.add_argument("--ci", type=float, default=0.95)
    spikes_cmd = sub.add_parser("spikes", parents=[common])
    spikes_cmd.add_argument("values", help=".npy file of one value per logged step")
    spikes_cmd.add_argument("--steps", required=True, help=".npy file of the step of each value")
    spikes_cmd.add_argument("--window", type=int, default=200, help="previous steps in the median baseline")
    spikes_cmd.add_argument("--ratio", type=float, default=2.0, help="flag values at least this multiple of it")
    wilson_cmd = sub.add_parser("wilson", parents=[common])
    wilson_cmd.add_argument("k", type=float, help="count with the property")
    wilson_cmd.add_argument("n", type=float, help="total count")
    wilson_cmd.add_argument("--ci", type=float, default=0.95)
    for name in ("cluster", "block"):
        command = sub.add_parser(name, parents=[common])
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
    if args.command == "wilson":
        low, high = wilson_interval(args.k, args.n, args.ci)
        print(
            f"{args.k:g} / {args.n:g} = {args.k / args.n:.4g} [{low:.4g}, {high:.4g}] ({args.ci:.0%} Wilson interval)"
        )
        write_json(args.json, {"k": args.k, "n": args.n, "share": args.k / args.n, "low": low, "high": high})
        return
    if args.command == "paired":
        base, alt, clusters = load_finite(args.base), load_finite(args.alt), np.load(args.clusters)
        mask = None if args.mask is None else np.load(args.mask).astype(bool)
        paired = paired_delta(base, alt, clusters, mask)
        print(f"{paired.n_tokens} tokens in {paired.n_clusters} clusters, max |token diff| {paired.max_abs_diff:.4g}")
        print(f"delta (alt - base): {paired.delta:.6g}, clustered SE {paired.se:.4g}")
        keep = np.ones(len(base), dtype=bool) if mask is None else mask
        estimate = PoissonBootstrap(clusters[keep], args.n, args.seed).ratio(alt[keep] - base[keep], ci=args.ci)
        print(
            f"Poisson cluster bootstrap: [{estimate.low:.6g}, {estimate.high:.6g}] ({args.ci:.0%} percentile interval)"
        )
        write_json(args.json, {"paired": paired, "poisson interval": estimate, "replicates": args.n, "seed": args.seed})
        return
    if args.command == "spikes":
        steps, series = dedupe_steps(np.load(args.steps), np.load(args.values))
        scan = rolling_median_spikes(series, args.window, args.ratio)
        print(
            f"{len(steps)} unique steps, {len(scan.spikes)} at >= {args.ratio:g}x the median of the last {args.window}"
        )
        for i in scan.spikes:
            print(f"step {steps[i]}: {series[i]:.4g} ({scan.ratio[i]:.2f}x)")
        spikes = [{"step": steps[i], "value": series[i], "ratio": scan.ratio[i]} for i in scan.spikes]
        write_json(
            args.json, {"unique steps": len(steps), "window": args.window, "ratio": args.ratio, "spikes": spikes}
        )
        return
    values = load_finite(args.values)
    stat = STATS[args.stat]
    if args.command == "cluster":
        clusters = np.load(args.clusters)
        estimate = cluster_bootstrap(values, clusters, stat, args.n, args.seed, args.ci)
        print(f"{len(values)} rows in {len(np.unique(clusters))} clusters")
        print(format_estimate(args.stat, estimate, args.ci))
        results: dict[str, Any] = {"rows": len(values), "clusters": len(np.unique(clusters)), args.stat: estimate}
        if args.top_k:
            conc = concentration(values, clusters, args.top_k)
            print(
                f"top {args.top_k} clusters {conc.top_clusters.tolist()} hold {conc.share:.1%} of the summed |effect|"
            )
            without = cluster_bootstrap(conc.kept_values, conc.kept_clusters, stat, args.n, args.seed, args.ci)
            print(format_estimate(f"{args.stat} without them", without, args.ci))
            results |= {
                "top clusters": conc.top_clusters,
                "top share": conc.share,
                f"{args.stat} without them": without,
            }
    else:
        estimate = block_bootstrap(values, args.block, stat, args.n, args.seed, args.ci)
        r1 = lag1_autocorr(values)
        print(f"{len(values)} steps, block {args.block}, lag-1 autocorrelation {r1:.3f}")
        print(format_estimate(args.stat, estimate, args.ci))
        results = {"steps": len(values), "block": args.block, "lag-1 autocorrelation": r1, args.stat: estimate}
    write_json(args.json, results | {"replicates": args.n, "seed": args.seed, "ci": args.ci})


if __name__ == "__main__":
    main()
