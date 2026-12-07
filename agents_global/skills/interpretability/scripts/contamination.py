# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Eval contamination: sharp per-document loss drops with checks and surrogate nulls, n-gram overlap of eval documents
with a stream of training tokens, dose-response, and the cumulative share of documents ever overlapped.

Detection. Input is a `(documents, checkpoints)` array of per-document eval losses, the checkpoint steps, one group
label per document (its eval set) and optional token-count weights. `detect(values, steps, k, degree, weights)` runs
`trajectories.py` `smooth_residual` and `jumps`: each document's change in each interval, after its smooth trend in log
step and the shared common mode, in robust standard deviations of its other changes (the interval and its two neighbours
left out of the scale), flagged as a drop below `-k` or a rise above `k`. `group_excess(drops, rises, groups, k)` gives
each group's drop rate minus rise rate per document and interval, with a document-bootstrap interval (`trajectories.py`
`asymmetry`): noise symmetric in time gives zero, training on a copy of a document gives drops without matching rises.
Any sudden lasting improvement also counts (a skill learned at once, a step shared by one set), so the excess bounds
exposure events from below only once overlap scans show exposure is its cause. `drops_by_interval(drops, groups)` gives
each group's drops per document in each interval: a set-wide step (a data-mix or schedule change in one set; the common
mode removes only a step every set shares) piles its drops into one interval, while exposures spread over intervals.
`surrogate(values, steps, kind, rng, degree, weights)` replaces each document's residual by a surrogate added back to
its trend: `white` permutes the residual in time (keeps its distribution, removes autocorrelation), `ar1` draws a
Gaussian AR(1) series with the residual's lag-1 autocorrelation and variance, `phase` randomizes its Fourier phases
(keeps its power spectrum). `null_rates(values, steps, groups, k, kind, draws, seed, degree, weights)` runs detection on
surrogates and returns each group's drop and rise rates per draw: how often noise of that shape crosses `k`, a
model-based reference for the observed drop rate. The surrogates are symmetric in time, so their drop-minus-rise is zero
by construction and says nothing about the observed excess. Residuals that contain events give wider surrogates than
event-free noise, which makes the null rates conservative.

Overlap. An n-gram is a run of `n` consecutive tokens. `window_hashes(tokens, n, seed)` hashes every `n`-token window of
a 1-D array of token ids to uint64 (a polynomial rolling hash with a random odd base, then a 64-bit mixing step).
`OverlapScan(documents, n, seed)` keeps the distinct n-gram hashes of the eval documents as one sorted uint64 array
(about 24 bytes per eval n-gram with its index arrays); `.update(tokens)` marks those present in a chunk of training
tokens, so only the eval side is held in memory and the training stream passes through in chunks of any size.
`.shares()` gives each document's share of its distinct n-grams found (NaN for a document shorter than `n`), and
`.reset()` clears the marks between intervals. Windows do not cross chunk boundaries: pass whole rows, or overlap
consecutive chunks by `n - 1` tokens. With `H` distinct eval n-grams and `W` training windows, about `W H / 2^64`
windows match by hash collision (about 5 at `H = 10^8`, `W = 10^12`).

Scale. `dose_response(overlap, change, clusters, edges, n, seed, ci)` bins rows of (document, interval) by overlap and
gives each bin's mean loss change with a percentile interval from resampling documents (`clusters`) with replacement;
pass each change beyond its set's median change in the same interval. A change that grows with overlap says overlap
causes drops; a flat one says the overlap is boilerplate. `cumulative_share(met, weights, orderings, seed, band)` takes
a `(documents, intervals)` boolean array of documents meeting an overlap threshold in each scanned interval and gives
the weighted share that met it in any of the first `m` intervals for each `m`, averaged over random orderings of the
intervals with a band over orderings, beside the independence curve `1 - (1 - p)^m` for the mean rate `p`.
`recurrence(met)` compares the rate of meeting the threshold in another interval, given it was met in one, with the
marginal rate; a ratio well above 1 means the same documents recur, the cumulative curve flattens, and the independence
curve overstates prevalence.

The CLI reads an `.npz` with `values` (documents x checkpoints), `steps`, `groups` and optional `weights`, and prints
each group's excess, its drops per interval and the three surrogate null rates; `--json OUT` saves them; `--self-test`
checks every function on synthetic data with planted drops and planted copies.

Usage:
  uv run --script contamination.py curves.npz [--k 5] [--degree 3] [--null-draws 2]
  uv run --script contamination.py --self-test
"""

import argparse
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from bootstrap import cluster_resamples, write_json
from trajectories import asymmetry, jumps, lag1_autocorr, phase_surrogate, smooth_residual

SURROGATES = ("white", "ar1", "phase")
_MIX = (np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB))


def detect(
    values: np.ndarray, steps: np.ndarray, k: float = 5.0, degree: int = 3, weights: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean (documents, intervals) masks of drops and rises beyond k robust sds of each document's own changes."""
    return jumps(smooth_residual(values, steps, degree, weights), k)


def group_excess(drops: np.ndarray, rises: np.ndarray, groups: np.ndarray, k: float = 5.0) -> dict[str, Any]:
    """Per group: drop and rise rates per document and interval and their difference with a document-bootstrap
    interval."""
    groups = np.asarray(groups)
    return {str(g): asymmetry(drops[groups == g], rises[groups == g], k) for g in np.unique(groups)}


def drops_by_interval(drops: np.ndarray, groups: np.ndarray) -> dict[str, np.ndarray]:
    """Per group, the share of its documents flagged with a drop in each interval."""
    groups = np.asarray(groups)
    return {str(g): drops[groups == g].mean(axis=0) for g in np.unique(groups)}


def _ar1(residuals: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Gaussian AR(1) series with each row's lag-1 autocorrelation and variance."""
    r1 = np.clip(lag1_autocorr(residuals), -0.99, 0.99)[:, None]
    sd = residuals.std(axis=1, keepdims=True)
    innovations = rng.normal(size=residuals.shape)
    out = np.empty_like(residuals)
    out[:, :1] = innovations[:, :1]
    for t in range(1, residuals.shape[1]):
        out[:, t : t + 1] = r1 * out[:, t - 1 : t] + np.sqrt(1 - r1**2) * innovations[:, t : t + 1]
    return out * sd


def surrogate(
    values: np.ndarray,
    steps: np.ndarray,
    kind: str,
    rng: np.random.Generator,
    degree: int = 3,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Curves with each document's residual replaced by a white, AR(1) or phase surrogate, added back to its trend."""
    values = np.asarray(values, dtype=np.float64)
    residuals = smooth_residual(values, steps, degree, weights)
    if kind == "white":
        noise = rng.permuted(residuals, axis=1)
    elif kind == "ar1":
        noise = _ar1(residuals, rng)
    elif kind == "phase":
        noise = phase_surrogate(residuals, rng)
    else:
        raise ValueError(f"unknown surrogate {kind!r}; choose one of {SURROGATES}")
    return values - residuals + noise


def null_rates(
    values: np.ndarray,
    steps: np.ndarray,
    groups: np.ndarray,
    k: float = 5.0,
    kind: str = "ar1",
    draws: int = 2,
    seed: int = 0,
    degree: int = 3,
    weights: np.ndarray | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Each group's drop and rise rates per document and interval on `draws` surrogates of one kind."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    out: dict[str, dict[str, list[float]]] = {str(g): {"drop rate": [], "rise rate": []} for g in np.unique(groups)}
    for _ in range(draws):
        drops, rises = detect(surrogate(values, steps, kind, rng, degree, weights), steps, k, degree, weights)
        for g in np.unique(groups):
            out[str(g)]["drop rate"].append(float(drops[groups == g].mean()))
            out[str(g)]["rise rate"].append(float(rises[groups == g].mean()))
    return out


def window_hashes(tokens: Sequence[int] | np.ndarray, n: int = 13, seed: int = 0) -> np.ndarray:
    """uint64 hash of every n-token window of a 1-D token array."""
    tokens = np.asarray(tokens).astype(np.uint64)
    count = len(tokens) - n + 1
    if count <= 0:
        return np.empty(0, dtype=np.uint64)
    base = np.random.default_rng(seed).integers(0, 2**64, dtype=np.uint64) | np.uint64(1)
    hashes = np.zeros(count, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for offset in range(n):
            hashes = hashes * base + tokens[offset : offset + count]
        hashes ^= hashes >> np.uint64(30)
        hashes *= _MIX[0]
        hashes ^= hashes >> np.uint64(27)
        hashes *= _MIX[1]
        hashes ^= hashes >> np.uint64(31)
    return hashes


class OverlapScan:
    """Share of each eval document's distinct n-grams found in a stream of training token chunks."""

    def __init__(self, documents: Sequence[Sequence[int] | np.ndarray], n: int = 13, seed: int = 0) -> None:
        self.n, self.seed = n, seed
        per_document = [np.unique(window_hashes(d, n, seed)) for d in documents]
        self.sizes = np.array([len(h) for h in per_document], dtype=np.int64)
        all_hashes = np.concatenate(per_document) if per_document else np.empty(0, dtype=np.uint64)
        self.table = np.unique(all_hashes)
        self.slots = np.searchsorted(self.table, all_hashes)
        self.document_of_slot = np.repeat(np.arange(len(per_document), dtype=np.int32), self.sizes)
        self.found = np.zeros(len(self.table), dtype=bool)

    def update(self, tokens: Sequence[int] | np.ndarray) -> None:
        """Mark the eval n-grams present in one chunk of training tokens."""
        if len(self.table) == 0:
            return
        hashes = window_hashes(tokens, self.n, self.seed)
        positions = np.minimum(np.searchsorted(self.table, hashes), len(self.table) - 1)
        self.found[positions[self.table[positions] == hashes]] = True

    def shares(self) -> np.ndarray:
        """Per document, the share of its distinct n-grams found so far (NaN without n-grams)."""
        counts = np.bincount(self.document_of_slot, weights=self.found[self.slots], minlength=len(self.sizes))
        with np.errstate(invalid="ignore", divide="ignore"):
            return counts / self.sizes

    def reset(self) -> None:
        """Clear the marks, for the next interval."""
        self.found[:] = False


def dose_response(
    overlap: np.ndarray,
    change: np.ndarray,
    clusters: np.ndarray,
    edges: Sequence[float] = (0.0, 1e-9, 0.1, 0.3, 0.6, 1.0 + 1e-9),
    n: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> list[dict[str, Any]]:
    """Mean loss change per overlap bin `[low, high)` with a percentile interval from resampling documents."""
    overlap, change = np.asarray(overlap, dtype=np.float64), np.asarray(change, dtype=np.float64)
    bins = np.digitize(overlap, edges) - 1
    n_bins = len(edges) - 1

    def bin_means(rows: np.ndarray) -> np.ndarray:
        sums = np.bincount(bins[rows], weights=change[rows], minlength=n_bins + 1)[:n_bins]
        counts = np.bincount(bins[rows], minlength=n_bins + 1)[:n_bins]
        with np.errstate(invalid="ignore", divide="ignore"):
            return sums / counts

    in_range = np.flatnonzero((bins >= 0) & (bins < n_bins))
    point = bin_means(in_range)
    replicates = np.array([bin_means(rows[np.isin(rows, in_range)]) for rows in cluster_resamples(clusters, n, seed)])
    tail = 100 * (1 - ci) / 2
    intervals = []
    for column in replicates.T:
        finite = column[np.isfinite(column)]
        intervals.append(
            tuple(float(q) for q in np.percentile(finite, [tail, 100 - tail])) if len(finite) else (np.nan,) * 2
        )
    return [
        {
            "bin": (edges[b], edges[b + 1]),
            "rows": int(np.sum(bins == b)),
            "documents": len(np.unique(np.asarray(clusters)[bins == b])),
            "mean": float(point[b]),
            "interval": intervals[b],
        }
        for b in range(n_bins)
    ]


def cumulative_share(
    met: np.ndarray, weights: np.ndarray | None = None, orderings: int = 200, seed: int = 0, band: float = 0.95
) -> dict[str, np.ndarray]:
    """Weighted share of documents that met the threshold in any of the first m intervals, over interval orderings."""
    met = np.asarray(met, dtype=bool)
    w = np.ones(len(met)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    rng = np.random.default_rng(seed)
    curves = np.array(
        [w @ np.logical_or.accumulate(met[:, rng.permutation(met.shape[1])], axis=1) for _ in range(orderings)]
    )
    tail = (1 - band) / 2
    rate = float(w @ met.mean(axis=1))
    m = np.arange(1, met.shape[1] + 1)
    return {
        "intervals": m,
        "mean": curves.mean(axis=0),
        "low": np.quantile(curves, tail, axis=0),
        "high": np.quantile(curves, 1 - tail, axis=0),
        "independence": 1 - (1 - rate) ** m,
    }


def recurrence(met: np.ndarray) -> dict[str, float]:
    """Rate of meeting the threshold in another interval given it was met in one, against the marginal rate."""
    met = np.asarray(met, dtype=bool)
    per_document = met.sum(axis=1).astype(np.float64)
    intervals = met.shape[1]
    marginal = float(per_document.sum() / met.size)
    if marginal == 0:
        raise ValueError("no document met the threshold in any interval")
    conditional = float(np.sum(per_document * (per_document - 1)) / np.sum(per_document * (intervals - 1)))
    return {"marginal rate": marginal, "conditional rate": conditional, "ratio": conditional / marginal}


def _chunks(tokens: np.ndarray, size: int) -> Iterable[np.ndarray]:
    """Consecutive chunks of `size` tokens."""
    return (tokens[i : i + size] for i in range(0, len(tokens), size))


def self_test() -> None:
    """Check detection and its nulls, n-gram overlap, dose-response and the cumulative share on synthetic data."""
    rng = np.random.default_rng(0)
    documents, checkpoints, k = 2000, 40, 5.0
    steps = np.arange(1, checkpoints + 1) * 1000
    groups = np.where(np.arange(documents) < documents // 2, "clean", "web")
    noise = np.zeros((documents, checkpoints))
    noise[:, 0] = rng.normal(size=documents)
    for t in range(1, checkpoints):
        noise[:, t] = 0.3 * noise[:, t - 1] + np.sqrt(1 - 0.3**2) * rng.normal(size=documents)
    values = 3 + 2 * (steps / 1000.0) ** -0.3 + rng.normal(0, 0.3, size=(documents, 1)) + 0.01 * noise
    planted_rate = 0.01
    planted = (rng.random((documents, checkpoints - 1)) < planted_rate) & (groups == "web")[:, None]
    planted[:, :3] = planted[:, -3:] = False
    for d, interval in zip(*np.nonzero(planted)):
        lags = np.arange(checkpoints - interval - 1)
        values[d, interval + 1 :] -= 0.08 * (0.5 + 0.5 * np.exp(-lags / 2.0))
    drops, rises = detect(values, steps, k)
    excess = group_excess(drops, rises, groups, k)
    web_rate = planted[groups == "web"].mean()
    assert 0.5 * web_rate < excess["web"]["difference 95%"][0] and excess["web"]["difference"] < 1.1 * web_rate, excess
    assert excess["clean"]["difference 95%"][0] <= 0 <= excess["clean"]["difference 95%"][1], excess
    print(
        f"detect: planted drop rate {web_rate:.4f} in the web set, excess {excess['web']['difference']:.4f}"
        f" {np.round(excess['web']['difference 95%'], 4)}; clean set {excess['clean']['difference']:+.5f}"
    )
    for kind in SURROGATES:
        null = null_rates(values, steps, groups, k, kind)
        clean_null = max(null["clean"]["drop rate"])
        assert clean_null < 0.2 * excess["web"]["drop rate"], (kind, null)
        print(
            f"{kind} surrogate null: web drop rate {np.mean(null['web']['drop rate']):.4f}, clean"
            f" {np.mean(null['clean']['drop rate']):.5f}, against the web set's observed"
            f" {excess['web']['drop rate']:.4f}"
        )
    shifted = values.copy()
    shifted[groups == "clean", 21:] -= 0.2
    shifted[groups == "web", 11:] -= 0.2
    shifted_drops, shifted_rises = detect(shifted, steps, k)
    stepped = group_excess(shifted_drops, shifted_rises, groups, k)["web"]["difference"]
    by_interval = drops_by_interval(shifted_drops, groups)
    assert stepped > excess["web"]["difference"] + 0.003, stepped
    assert np.argmax(by_interval["web"]) == 10 and np.argmax(by_interval["clean"]) == 20, by_interval
    assert by_interval["web"][10] > 0.5 and np.delete(by_interval["web"], 10).max() < 0.2, by_interval["web"]
    print(
        f"drops_by_interval: two sets stepping at different intervals raise the web excess to {stepped:.4f}, but"
        f" {by_interval['web'][10]:.2f} of its documents drop in one interval"
        f" (at most {np.delete(by_interval['web'], 10).max():.3f} elsewhere)"
    )

    vocab = 50000
    eval_docs = [rng.integers(0, vocab, size=int(rng.integers(400, 600))) for _ in range(20)]
    eval_docs.append(rng.integers(0, vocab, size=8))
    copied = eval_docs[7]
    pieces = np.split(eval_docs[3][:400], 10)
    reformatted = np.concatenate([np.append(piece, rng.integers(0, vocab, 3)) for piece in pieces])
    stream = np.concatenate([rng.integers(0, vocab, 50000), reformatted, rng.integers(0, vocab, 30000), copied])
    stream = np.concatenate([stream, rng.integers(0, vocab, 20000)])
    scan = OverlapScan(eval_docs, n=13)
    for i, chunk in enumerate(_chunks(stream, 4096)):
        scan.update(np.concatenate([stream[max(i * 4096 - 12, 0) : i * 4096], chunk]))
    shares = scan.shares()
    expected = 10 * (40 - 13 + 1) / len(np.unique(window_hashes(eval_docs[3], 13)))
    assert shares[7] == 1.0 and abs(shares[3] - expected) < 1e-12, (shares[3], expected)
    assert np.all(np.delete(shares[:-1], [3, 7]) == 0) and np.isnan(shares[-1]), shares
    scan.reset()
    assert np.nansum(scan.shares()) == 0
    print(
        f"OverlapScan: a full copy shares 1.0, a copy reformatted every 40 tokens {shares[3]:.3f} (expected"
        f" {expected:.3f}), unrelated documents 0, a document shorter than n NaN"
    )

    doc_ids = np.repeat(np.arange(3000), 2)
    kind_of_doc = rng.choice(3, size=3000, p=[0.8, 0.1, 0.1])
    overlap = np.where(kind_of_doc == 1, 0.05, np.where(kind_of_doc == 2, rng.uniform(0.3, 1.0, 3000), 0.0))[doc_ids]
    effect = np.where(kind_of_doc == 2, -0.3, 0.0)[doc_ids] * overlap
    change = effect + rng.normal(0, 0.05, 3000)[doc_ids] + rng.normal(0, 0.02, len(doc_ids))
    response = dose_response(overlap, change, doc_ids, n=500)
    zero, boilerplate, top = response[0], response[1], response[-1]
    assert zero["interval"][0] <= 0 <= zero["interval"][1] and boilerplate["interval"][0] <= 0, response
    assert top["interval"][1] < -0.15 and response[2]["rows"] == 0, response
    print(
        f"dose_response: zero overlap {zero['mean']:+.3f}, boilerplate {boilerplate['mean']:+.3f},"
        f" overlap >= 0.6 {top['mean']:+.3f} {np.round(top['interval'], 3)}"
    )

    recurring_docs = rng.random(5000) < 0.05
    recurring = recurring_docs[:, None] & (rng.random((5000, 20)) < 0.3)
    curve, ratio = cumulative_share(recurring), recurrence(recurring)["ratio"]
    assert curve["mean"][-1] < 0.06 and curve["independence"][-1] > 0.2 and ratio > 10, (curve, ratio)
    independent = rng.random((5000, 20)) < 0.015
    flat, flat_ratio = cumulative_share(independent), recurrence(independent)["ratio"]
    assert abs(flat["mean"][-1] - flat["independence"][-1]) < 0.02 and 0.8 < flat_ratio < 1.2, (flat, flat_ratio)
    print(
        f"cumulative_share: recurring documents level off at {curve['mean'][-1]:.3f} where independence predicts"
        f" {curve['independence'][-1]:.3f} (recurrence ratio {ratio:.1f}); independent ones match"
        f" ({flat['mean'][-1]:.3f} vs {flat['independence'][-1]:.3f}, ratio {flat_ratio:.2f})"
    )
    print("self-test passed")


def main() -> None:
    """Parse arguments and print each group's excess drops, drops per interval and surrogate null rates."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("curves", nargs="?", help=".npz with values (documents x checkpoints), steps, groups, weights")
    parser.add_argument("--k", type=float, default=5.0, help="threshold in robust standard deviations")
    parser.add_argument("--degree", type=int, default=3, help="polynomial degree of the trend in log step")
    parser.add_argument("--null-draws", type=int, default=2, help="surrogate draws per null kind")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.curves is None:
        parser.error("give CURVES.npz or --self-test")
    with np.load(args.curves) as archive:
        values, steps, groups = archive["values"].astype(np.float64), archive["steps"], archive["groups"]
        weights = archive["weights"] if "weights" in archive.files else None
    drops, rises = detect(values, steps, args.k, args.degree, weights)
    results: dict[str, Any] = {"documents": len(values), "checkpoints": len(steps), "k": args.k}
    results["excess"] = group_excess(drops, rises, groups, args.k)
    results["drops by interval"] = drops_by_interval(drops, groups)
    for kind in SURROGATES:
        results[f"{kind} null"] = null_rates(
            values, steps, groups, args.k, kind, args.null_draws, args.seed, args.degree, weights
        )
    for name, value in results.items():
        print(f"{name}: {value}")
    write_json(args.json, results)


if __name__ == "__main__":
    main()
