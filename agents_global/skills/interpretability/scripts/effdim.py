# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Effective dimensionality of a set of activation vectors (rows x channels), with cluster-bootstrap intervals.

From the eigenvalues `lam` of the covariance (default) or, with `--no-center`, the second-moment matrix, prints the
participation ratio `(sum lam)^2 / sum lam^2`, the entropy effective rank `exp(H(p))` with `p = lam / sum lam`, and the
stable rank `sum lam / max lam`, each for three variants of the data: as given, without the highest-variance channel,
and with every channel scaled to unit standard deviation (unit root mean square with `--no-center`). The header names
the highest-variance channel and its share of the total variance, and the largest eigenvalue's share (a dominant
direction need not sit on one channel, and then dropping a channel does not remove it). Eigenvalues come from the
smaller of the channel covariance and the row Gram matrix, so more channels than rows is allowed (the measures are
then capped by the row count; see effective-dimensionality.md).

VECTORS is a `.npy` file or a `.npz` file (array named by `--key`). `--clusters FILE.npy` (or `--clusters-key` inside
the `.npz`) gives one cluster id per row, usually the document id; intervals then come from resampling whole clusters
(`--n` replicates, basic bootstrap interval at `--ci`). Resampling duplicates documents, which lowers these
measures, so the basic interval (reflected about the point estimate) is used rather than the percentile interval, and
the output warns when that shift exceeds both half the interval width and 1% of the point estimate. Without cluster
ids no interval is printed, since resampling rows of the same document understates the uncertainty.

With `--moments`, VECTORS is instead an `.npz` of per-cluster sums written by `moments.py` (`n`, `S1`, `S2`, optional
`reference`), for more rows than fit in memory. The same tables come from the covariance `S2/n - outer(mu, mu)`
(or the second moment), and each replicate recomputes it from the sums weighted by shared Poisson(1) cluster weights
(`bootstrap.py` `PoissonBootstrap`).

`--readout W.npy` adds the measures of a linear readout `z = W x + b` (`W` is outputs x channels) from the covariance
`W C W^T`, whose nonzero eigenvalues are those of `C^(1/2) G C^(1/2)` with `G = W^T W`, so `z` is never formed;
`--readout-blocks S` also reports each of S equal blocks of W's output axis (heads, streams). `readout_pr(c, g)` gives
the participation ratio `tr(CG)^2 / tr(CGCG)` without an eigensolve, for one `G` or a stack of per-block `G_s`, and
`readout_spectrum(c, g)` the eigenvalues.

`--compare OTHER` reads a second array (or, with `--moments`, a second sums file with the same cluster keys) over the
same rows (another checkpoint or layer on the same tokens) and also prints OTHER's measures and the paired difference
OTHER - VECTORS, both arms resampled with the same clusters. `--curve` prints the participation ratio of every
variant on random subsets of clusters (or rows) of growing size: a curve still rising at full size means the estimate
is limited by the sample, so compare arms only at equal size, and read the curve of the variant you report. `--json
OUT` also writes every printed number to a JSON file. `--self-test` checks the measures on synthetic data of known
dimension.

Usage:
  uv run --script effdim.py acts.npy --clusters doc_ids.npy [--n 200] [--seed 0] [--no-center]
  uv run --script effdim.py acts_a.npy --clusters doc_ids.npy --compare acts_b.npy
  uv run --script effdim.py acts.npz --key vectors --clusters-key doc_ids --curve
  uv run --script effdim.py moments.npz --moments [--compare other_moments.npz] [--readout W.npy]
  uv run --script effdim.py --self-test
"""

import argparse
from collections.abc import Callable
from typing import Any, TypeAlias

import numpy as np

from bootstrap import Estimate, PoissonBootstrap, basic_interval, cluster_resamples, write_json
from moments import MomentAccumulator, second_moment

MEASURES = ("participation ratio", "entropy rank", "stable rank")
VARIANTS = ("as given", "without top channel", "standardized")
SAMPLE_LIMITED_FRACTION = 0.01

Draw: TypeAlias = np.ndarray | None
TableFn: TypeAlias = Callable[[Draw], np.ndarray]


def matrix_spectrum(m: np.ndarray) -> np.ndarray:
    """Nonnegative eigenvalues, largest first, of a symmetric positive semidefinite matrix."""
    return np.clip(np.linalg.eigvalsh(m), 0, None)[::-1]


def spectrum(x: np.ndarray, center: bool) -> np.ndarray:
    """Nonnegative eigenvalues, largest first, of the covariance (or second-moment) matrix of the rows of x."""
    x = np.asarray(x, dtype=np.float64)
    if center:
        x = x - x.mean(axis=0)
    rows, channels = x.shape
    gram = x.T @ x if rows >= channels else x @ x.T
    return matrix_spectrum(gram / rows)


def participation_ratio(eigs: np.ndarray) -> float:
    """(sum lam)^2 / sum lam^2."""
    return float(eigs.sum() ** 2 / np.square(eigs).sum())


def entropy_rank(eigs: np.ndarray) -> float:
    """exp of the Shannon entropy of the normalized eigenvalues."""
    p = eigs[eigs > 0] / eigs.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def stable_rank(eigs: np.ndarray) -> float:
    """sum lam / max lam, equal to the squared Frobenius over squared spectral norm of the data matrix."""
    return float(eigs.sum() / eigs.max())


def spectrum_measures(eigs: np.ndarray) -> np.ndarray:
    """The three measures of an eigenvalue spectrum, in MEASURES order."""
    return np.array([participation_ratio(eigs), entropy_rank(eigs), stable_rank(eigs)])


def measures(x: np.ndarray, center: bool) -> np.ndarray:
    """The three measures of x, in MEASURES order."""
    return spectrum_measures(spectrum(x, center))


def channel_scale(x: np.ndarray, center: bool) -> np.ndarray:
    """Per-channel standard deviation, or root mean square without centering."""
    return x.std(axis=0) if center else np.sqrt(np.square(x).mean(axis=0))


def make_variants(top_channel: int, center: bool) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Functions mapping a data matrix to each variant, dropping the given top channel."""

    def standardized(x: np.ndarray) -> np.ndarray:
        scale = channel_scale(x, center)
        return x[:, scale > 0] / scale[scale > 0]

    return {
        "as given": lambda x: x,
        "without top channel": lambda x: np.delete(x, top_channel, axis=1),
        "standardized": standardized,
    }


def all_measures(x: np.ndarray, variants: dict[str, Callable[[np.ndarray], np.ndarray]], center: bool) -> np.ndarray:
    """Measures for every variant: shape (variants, measures)."""
    return np.stack([measures(fn(x), center) for fn in variants.values()])


def matrix_measures(m: np.ndarray, top_channel: int) -> np.ndarray:
    """Measures of a covariance (or second-moment) matrix for every variant: shape (variants, measures)."""
    scale = np.sqrt(np.clip(np.diag(m), 0, None))
    keep = scale > 0
    variants = (
        m,
        np.delete(np.delete(m, top_channel, axis=0), top_channel, axis=1),
        m[np.ix_(keep, keep)] / np.outer(scale[keep], scale[keep]),
    )
    return np.stack([spectrum_measures(matrix_spectrum(v)) for v in variants])


def readout_spectrum(c: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Eigenvalues of z = W x + b's covariance W C W^T (zeros aside), as those of C^(1/2) G C^(1/2) with G = W^T W."""
    lam, vec = np.linalg.eigh(c)
    root = (vec * np.sqrt(np.clip(lam, 0, None))) @ vec.T
    return matrix_spectrum(root @ g @ root)


def readout_pr(c: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Participation ratio tr(CG)^2 / tr(CGCG) of z = W x + b, for G = W^T W [C, C] or per-block G_s [S, C, C]."""
    cg = np.einsum("ab,...bc->...ac", c, g)
    return np.einsum("...aa->...", cg) ** 2 / np.einsum("...ab,...ba->...", cg, cg)


def readout_grams(w: np.ndarray, blocks: int) -> list[np.ndarray]:
    """G = W^T W for W [outputs, channels], followed by G_s for each of `blocks` equal output blocks when blocks > 1."""
    w = np.asarray(w, dtype=np.float64)
    if len(w) % blocks:
        raise ValueError(f"{len(w)} readout outputs do not split into {blocks} equal blocks")
    grams = [w.T @ w]
    if blocks > 1:
        grams += list(np.einsum("sec,sed->scd", *2 * [w.reshape(blocks, -1, w.shape[1])]))
    return grams


def readout_measures(c: np.ndarray, grams: list[np.ndarray]) -> np.ndarray:
    """Measures of each readout's spectrum: shape (len(grams), measures)."""
    return np.stack([spectrum_measures(readout_spectrum(c, g)) for g in grams])


def load(path: str, key: str | None) -> np.ndarray:
    """Load an array from a .npy file, or the named array from a .npz file."""
    data = np.load(path)
    if isinstance(data, np.lib.npyio.NpzFile):
        if key is None:
            raise ValueError(f"{path} is an .npz file: name the array with a key (has {list(data.keys())})")
        return data[key]
    return data


def top_variance_channel(x: np.ndarray, center: bool) -> tuple[int, float]:
    """Index of the highest-variance channel and its share of the total variance."""
    power = np.square(channel_scale(np.asarray(x, dtype=np.float64), center))
    top = int(np.argmax(power))
    return top, float(power[top] / power.sum())


def sample_limited(point: float, replicates: np.ndarray, estimate: Estimate) -> bool:
    """Whether resampling shifts the estimate by more than half the interval width and 1% of the point estimate."""
    shift = abs(replicates.mean() - point)
    return shift > (estimate.high - estimate.low) / 2 and shift > SAMPLE_LIMITED_FRACTION * abs(point)


def print_table(
    title: str, labels: tuple[str, ...], point: np.ndarray, replicates: np.ndarray | None, ci: float
) -> dict[str, Any]:
    """Print a labels x measures table, with basic intervals and a bias warning when replicates are given; return it."""
    print(f"\n{title}")
    print("| | " + " | ".join(MEASURES) + " |")
    print("|---" * (len(MEASURES) + 1) + "|")
    biased = []
    table: dict[str, Any] = {}
    for v, label in enumerate(labels):
        cells = []
        table[label] = {}
        for m, measure in enumerate(MEASURES):
            if replicates is None:
                cells.append(f"{point[v, m]:.3g}")
                table[label][measure] = point[v, m]
                continue
            est = basic_interval(point[v, m], replicates[:, v, m], ci)
            cells.append(f"{est.point:.3g} [{est.low:.3g}, {est.high:.3g}]")
            table[label][measure] = est
            if sample_limited(point[v, m], replicates[:, v, m], est):
                biased.append(f"{measure} ({label})")
        print(f"| {label} | " + " | ".join(cells) + " |")
    if biased:
        print(f"resampling shifts the estimate by more than half its interval width for {', '.join(biased)}:")
        print("the estimate is limited by the sample size (check --curve), so compare arms only at equal size")
    return table | {"sample limited": biased}


def print_dominance(name: str, top: int, share: float, eigs: np.ndarray) -> dict[str, Any]:
    """Print the highest-variance channel's and the largest eigenvalue's shares of the total variance; return them."""
    print(f"{name}: highest-variance channel {top} holds {share:.1%} of the total variance")
    print(f"{name}: largest eigenvalue holds {eigs[0] / eigs.sum():.1%} of the total variance")
    return {"top channel": top, "top channel share": share, "top eigenvalue share": eigs[0] / eigs.sum()}


def rows_arm(name: str, x: np.ndarray, center: bool) -> tuple[TableFn, TableFn, dict[str, Any]]:
    """Print an arm's dominance; return functions from a row-index draw (None: all rows) to its variant measures and
    to its covariance, and the dominance."""
    top, share = top_variance_channel(x, center)
    dominance = print_dominance(name, top, share, spectrum(x, center))
    variants = make_variants(top, center)

    def table(rows: Draw) -> np.ndarray:
        return all_measures(x if rows is None else x[rows], variants, center)

    def covariance(rows: Draw) -> np.ndarray:
        return np.cov(x if rows is None else x[rows], rowvar=False, bias=True)

    return table, covariance, dominance


def moments_arm(name: str, acc: MomentAccumulator, center: bool) -> tuple[TableFn, TableFn, dict[str, Any]]:
    """Print an arm's dominance; return functions from cluster weights (None: all ones) to its variant measures and
    to its covariance (or second moment) matrix, and the dominance."""
    _, n, s1, s2 = acc.stacked()

    def matrix(weights: Draw) -> np.ndarray:
        w = np.ones(len(n)) if weights is None else weights
        return second_moment(w @ n, w @ s1, np.tensordot(w, s2, axes=1), acc.reference, center)

    full = matrix(None)
    variance = np.clip(np.diag(full), 0, None)
    top = int(np.argmax(variance))
    dominance = print_dominance(name, top, float(variance[top] / variance.sum()), matrix_spectrum(full))
    return (lambda weights: matrix_measures(matrix(weights), top)), matrix, dominance


def readout_fn(covariance: TableFn, grams: list[np.ndarray]) -> TableFn:
    """A function from a draw to the readout measures of that draw's covariance."""
    return lambda draw: readout_measures(covariance(draw), grams)


def point_and_replicates(fn: TableFn, draws: list[np.ndarray] | None) -> tuple[np.ndarray, np.ndarray | None]:
    """A table on the full sample and, given draws, stacked over them."""
    return fn(None), None if draws is None else np.stack([fn(d) for d in draws])


def subsample_curve(
    n_clusters: int, rows_and_pr: Callable[[np.ndarray], tuple[int, np.ndarray]], draws: int, seed: int
) -> list[tuple[int, int, np.ndarray]]:
    """Mean participation ratio of every variant over random cluster subsets of growing size: (clusters, rows, PRs)."""
    rng = np.random.default_rng(seed)
    sizes = sorted({max(1, n_clusters // 2**k) for k in range(5)})
    curve = []
    for size in sizes:
        results = [
            rows_and_pr(rng.choice(n_clusters, size=size, replace=False))
            for _ in range(draws if size < n_clusters else 1)
        ]
        curve.append((size, int(np.mean([r for r, _ in results])), np.mean([pr for _, pr in results], axis=0)))
    return curve


def rows_curve_fn(
    x: np.ndarray, clusters: np.ndarray, center: bool
) -> tuple[int, Callable[[np.ndarray], tuple[int, np.ndarray]]]:
    """Cluster count and a function from a cluster subset to its row count and every variant's PR."""
    ids, cluster_index = np.unique(clusters, return_inverse=True)
    variants = make_variants(top_variance_channel(x, center)[0], center)

    def rows_and_pr(subset: np.ndarray) -> tuple[int, np.ndarray]:
        keep = np.isin(cluster_index, subset)
        return int(keep.sum()), all_measures(x[keep], variants, center)[:, 0]

    return len(ids), rows_and_pr


def moments_curve_fn(
    acc: MomentAccumulator, center: bool
) -> tuple[int, Callable[[np.ndarray], tuple[int, np.ndarray]]]:
    """Cluster count and a function from a cluster subset to its row count and every variant's PR, from the sums."""
    _, n, s1, s2 = acc.stacked()

    def matrix(subset: np.ndarray) -> np.ndarray:
        return second_moment(n[subset].sum(), s1[subset].sum(axis=0), s2[subset].sum(axis=0), acc.reference, center)

    top = int(np.argmax(np.diag(matrix(np.arange(len(n))))))

    def rows_and_pr(subset: np.ndarray) -> tuple[int, np.ndarray]:
        return int(n[subset].sum()), matrix_measures(matrix(subset), top)[:, 0]

    return len(n), rows_and_pr


def self_test() -> None:
    """Check the measures against synthetic data of known dimension."""
    rng = np.random.default_rng(0)
    k, d, n_docs, rows_per_doc = 10, 256, 100, 50
    rows = n_docs * rows_per_doc
    rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
    x = rng.normal(size=(rows, k)) @ rotation[:, :k].T
    pr, ent, stable = measures(x, center=True)
    expected = k / (1 + k / rows)
    assert abs(pr - expected) < 0.3, (pr, expected)
    assert abs(ent - k) < 0.3, ent
    assert k / 2 < stable < k, stable
    print(
        f"isotropic {k}-dim cloud in {d} dims: PR {pr:.2f} (expected {expected:.2f}),"
        f" entropy {ent:.2f}, stable {stable:.2f}"
    )

    small = x[:64]
    via_gram = spectrum(small, center=True)[:k]
    centered = small - small.mean(axis=0)
    via_cov = np.linalg.eigvalsh(centered.T @ centered / len(small))[::-1][:k]
    assert np.allclose(via_gram, via_cov), "Gram and covariance spectra disagree"

    massive_direction = x + 30 * rng.normal(size=(rows, 1)) * rotation[:, k]
    top, share = top_variance_channel(massive_direction, center=True)
    table = all_measures(massive_direction, make_variants(top, center=True), center=True)
    eigs = spectrum(massive_direction, center=True)
    assert table[0, 0] < 1.5 and table[1, 0] < 1.5 and eigs[0] / eigs.sum() > 0.9, table[:, 0]
    print(
        f"one massive direction spread over channels: PR {table[0, 0]:.2f}, still {table[1, 0]:.2f} without channel"
        f" {top} ({share:.0%} of the variance); the largest eigenvalue holds {eigs[0] / eigs.sum():.0%}"
    )

    spiked_channel = x.copy()
    spiked_channel[:, 3] += 30 * rng.normal(size=rows)
    top, share = top_variance_channel(spiked_channel, center=True)
    table = all_measures(spiked_channel, make_variants(top, center=True), center=True)
    assert top == 3 and table[0, 0] < 1.5 and table[1, 0] > k - 1.5, (top, table[:, 0])
    print(f"one massive channel: PR {table[0, 0]:.2f} as given, {table[1, 0]:.2f} without it")

    clusters = np.repeat(np.arange(n_docs), rows_per_doc)
    other = x @ rotation[:, :k]
    other[:, : k // 2] *= 0.3
    other = other @ rotation[:, :k].T
    diffs = np.array(
        [measures(other[r], True)[0] - measures(x[r], True)[0] for r in cluster_resamples(clusters, n=100, seed=0)]
    )
    est = basic_interval(measures(other, True)[0] - measures(x, True)[0], diffs, 0.95)
    assert est.high < 0, est
    print(f"paired difference after shrinking half the directions: {est.point:.2f} [{est.low:.2f}, {est.high:.2f}]")
    k_wide, few_rows = 50, 500
    sparse = rng.normal(size=(few_rows, k_wide)) @ rotation[:, :k_wide].T
    sparse_point = measures(sparse, True)[0]
    sparse_reps = [measures(sparse[r], True)[0] for r in cluster_resamples(np.arange(few_rows) // 10, n=200, seed=0)]
    corrected = basic_interval(sparse_point, np.array(sparse_reps), 0.95)
    assert sparse_point < k_wide - 2 and corrected.low < k_wide < corrected.high, (sparse_point, corrected)
    assert sample_limited(sparse_point, np.array(sparse_reps), corrected)
    print(
        f"{k_wide}-dim cloud from {few_rows} rows: PR {sparse_point:.1f}, basic interval"
        f" [{corrected.low:.1f}, {corrected.high:.1f}] covers {k_wide}"
    )
    tiny_shift = np.full(200, 99.5) + np.linspace(-0.1, 0.1, 200)
    assert not sample_limited(100.0, tiny_shift, basic_interval(100.0, tiny_shift, 0.95))
    print("a shift above half the interval width but below 1% of the estimate raises no warning")
    n_curve, rows_and_pr = rows_curve_fn(x, clusters, center=True)
    curve = subsample_curve(n_curve, rows_and_pr, draws=3, seed=0)
    assert curve[-1][0] == n_docs and curve[0][2][0] < curve[-1][2][0], curve
    print(
        f"subsample curve: PR {curve[0][2][0]:.2f} on {curve[0][1]} rows, {curve[-1][2][0]:.2f} on {curve[-1][1]} rows"
    )
    wide = rng.normal(size=(rows, 128))
    wide[:, 0] *= 30
    spiked_curve = subsample_curve(*rows_curve_fn(wide, clusters, center=True), draws=3, seed=0)
    as_given, without_top = (np.array([prs[v] for *_, prs in spiked_curve]) for v in (0, 1))
    assert as_given.max() < 1.5 and without_top[0] < without_top[-1] - 10, spiked_curve
    print(
        f"one massive channel over 128 dims: as-given curve flat below {as_given.max():.2f}, without it"
        f" {without_top[0]:.0f} -> {without_top[-1]:.0f}"
    )

    offset_x = spiked_channel + 50.0
    acc = MomentAccumulator(d, reference=offset_x[0])
    acc.add(offset_x, clusters)
    for center in (True, False):
        top, _ = top_variance_channel(offset_x, center)
        from_rows = all_measures(offset_x, make_variants(top, center), center)
        _, n, s1, s2 = acc.stacked()
        from_sums = matrix_measures(second_moment(n.sum(), s1.sum(axis=0), s2.sum(axis=0), acc.reference, center), top)
        assert np.allclose(from_rows, from_sums, rtol=1e-6), (center, from_rows, from_sums)
    print("measures from per-cluster sums match the rows for every variant, centered and uncentered")
    sparse_acc = MomentAccumulator(d)
    sparse_acc.add(sparse, np.arange(few_rows) // 10)
    weights = PoissonBootstrap(np.arange(few_rows // 10), n=200, seed=0).weights
    table_fn, _, _ = moments_arm("sums", sparse_acc, center=True)
    sums_point, sums_reps = point_and_replicates(table_fn, list(weights))
    assert sums_reps is not None
    sums_est = basic_interval(sums_point[0, 0], sums_reps[:, 0, 0], 0.95)
    assert abs(sums_point[0, 0] - sparse_point) < 1e-9 and sums_est.low < k_wide < sums_est.high, sums_est
    print(f"Poisson-weighted sums on the same cloud: basic interval [{sums_est.low:.1f}, {sums_est.high:.1f}]")

    w = rng.normal(size=(12, d))
    bias = rng.normal(size=12)
    c = np.cov(spiked_channel, rowvar=False, bias=True)
    z = spiked_channel @ w.T + bias
    grams = readout_grams(w, blocks=3)
    from_z = [spectrum(z, center=True)] + [spectrum(z[:, 4 * s : 4 * s + 4], center=True) for s in range(3)]
    assert np.allclose(readout_pr(c, np.stack(grams)), [participation_ratio(e) for e in from_z])
    assert np.allclose(readout_spectrum(c, grams[0])[:12], from_z[0], atol=1e-8)
    assert np.allclose(readout_measures(c, grams), np.stack([spectrum_measures(e) for e in from_z]), rtol=1e-6)
    print(f"readout of the cloud through a 12-output W in 3 blocks: PR {readout_pr(c, grams[0]):.3f} matches z itself")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the effective-dimensionality tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("vectors", nargs="?", help=".npy or .npz file of activation vectors, rows x channels")
    parser.add_argument("--key", help="array name inside an .npz VECTORS file")
    parser.add_argument("--clusters", help=".npy file with one cluster (document) id per row")
    parser.add_argument("--clusters-key", help="array name of the cluster ids inside the .npz VECTORS file")
    parser.add_argument("--moments", action="store_true", help="VECTORS (and COMPARE) are moments.py sums files")
    parser.add_argument("--compare", help="second array over the same rows; prints the paired difference")
    parser.add_argument("--compare-key", help="array name inside an .npz COMPARE file")
    parser.add_argument("--readout", help=".npy or .npz file of a readout weight W, outputs x channels")
    parser.add_argument("--readout-key", help="array name inside an .npz READOUT file")
    parser.add_argument("--readout-blocks", type=int, default=1, help="equal blocks of W's output axis to report")
    parser.add_argument("--no-center", action="store_true", help="use the second-moment matrix instead")
    parser.add_argument("--curve", action="store_true", help="print the participation ratio against sample size")
    parser.add_argument("--curve-draws", type=int, default=5, help="random subsets per curve size")
    parser.add_argument("--n", type=int, default=200, help="bootstrap replicates (each costs one eigensolve)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--json", help="also write every printed number to this JSON file")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.vectors is None:
        parser.error("give VECTORS or --self-test")
    if args.moments and (args.key or args.clusters or args.clusters_key or args.compare_key):
        parser.error("--moments files carry their own clusters: drop --key, --clusters, --clusters-key, --compare-key")
    if args.readout and args.no_center:
        parser.error("--readout needs centering: the readout's uncentered second moment depends on its bias")
    center = not args.no_center

    arms: list[tuple[str, np.ndarray | MomentAccumulator]]
    draws: list[np.ndarray] | None
    centering = "centered" if center else "uncentered"
    results: dict[str, Any] = {"centering": centering}
    if args.moments:
        paths = [args.vectors] + ([args.compare] if args.compare else [])
        accs = [MomentAccumulator.load(path) for path in paths]
        keys, n, _, _ = accs[0].stacked()
        if any(not np.array_equal(acc.stacked()[0], keys) or acc.channels != accs[0].channels for acc in accs[1:]):
            raise ValueError("COMPARE must hold the same cluster keys and channel count as VECTORS")
        channels = accs[0].channels
        print(f"{int(n.sum())} rows in per-cluster sums, {channels} channels, {len(keys)} clusters, {centering}")
        draws = None
        if len(keys) > 1:
            weights = PoissonBootstrap(keys, args.n, args.seed).weights
            draws = list(weights[np.all([weights @ acc.stacked()[1] > 0 for acc in accs], axis=0)])
        arms = list(zip(("VECTORS", "COMPARE"), accs))
    else:
        x = load(args.vectors, args.key)
        clusters = None
        if args.clusters:
            clusters = np.load(args.clusters)
        elif args.clusters_key:
            clusters = load(args.vectors, args.clusters_key)
        if clusters is not None and len(clusters) != len(x):
            raise ValueError(f"{len(x)} rows but {len(clusters)} cluster ids")
        other = load(args.compare, args.compare_key) if args.compare else None
        if other is not None and len(other) != len(x):
            raise ValueError(f"{len(x)} rows in VECTORS but {len(other)} in COMPARE")
        channels = x.shape[1]
        n_clusters = "no cluster ids" if clusters is None else f"{len(np.unique(clusters))} clusters"
        print(f"{x.shape[0]} rows, {channels} channels, {n_clusters}, {centering}")
        draws = None if clusters is None else list(cluster_resamples(clusters, args.n, args.seed))
        arms = [("VECTORS", x)] + ([] if other is None else [("COMPARE", other)])

    grams = None
    readout_labels: tuple[str, ...] = ("all",)
    if args.readout:
        w = load(args.readout, args.readout_key)
        if w.ndim != 2 or w.shape[1] != channels:
            raise ValueError(f"readout weight of shape {w.shape} does not read {channels} channels")
        grams = readout_grams(w, args.readout_blocks)
        if args.readout_blocks > 1:
            readout_labels += tuple(f"block {s}" for s in range(args.readout_blocks))

    interval = "" if draws is None else f", {args.ci:.0%} basic cluster bootstrap interval, n={len(draws)}"
    tables: dict[str, list[tuple[np.ndarray, np.ndarray | None]]] = {"": [], " readout W x + b": []}
    for name, data in arms:
        if isinstance(data, MomentAccumulator):
            table, covariance, dominance = moments_arm(name, data, center)
        else:
            table, covariance, dominance = rows_arm(name, data, center)
        results[f"{name} dominance"] = dominance
        tables[""].append(point_and_replicates(table, draws))
        results[name] = print_table(f"{name}{interval}", VARIANTS, *tables[""][-1], args.ci)
        if grams is not None:
            readout_table = readout_fn(covariance, grams)
            tables[" readout W x + b"].append(point_and_replicates(readout_table, draws))
            title = f"{name} readout W x + b"
            results[title] = print_table(f"{title}{interval}", readout_labels, *tables[" readout W x + b"][-1], args.ci)
    if len(arms) == 2:
        for title, labels in (("", VARIANTS), (" readout W x + b", readout_labels)):
            if not tables[title]:
                continue
            (base, base_reps), (alt, alt_reps) = tables[title]
            diff_reps = None if base_reps is None or alt_reps is None else alt_reps - base_reps
            paired_title = f"COMPARE - VECTORS{title}, paired"
            results[paired_title] = print_table(f"{paired_title}{interval}", labels, alt - base, diff_reps, args.ci)

    if args.curve:
        if args.moments:
            n_curve, rows_and_pr = moments_curve_fn(accs[0], center)
        else:
            n_curve, rows_and_pr = rows_curve_fn(x, clusters if clusters is not None else np.arange(len(x)), center)
        print("\n| clusters | rows | " + " | ".join(f"PR {v}" for v in VARIANTS) + " |\n" + "|---" * 5 + "|")
        results["curve"] = []
        for size, rows, prs in subsample_curve(n_curve, rows_and_pr, args.curve_draws, args.seed):
            print(f"| {size} | {rows} | " + " | ".join(f"{pr:.3g}" for pr in prs) + " |")
            results["curve"].append({"clusters": size, "rows": rows} | dict(zip(VARIANTS, prs)))
    write_json(args.json, results)


if __name__ == "__main__":
    main()
