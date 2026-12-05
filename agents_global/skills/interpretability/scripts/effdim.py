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
the output warns when that shift exceeds half the interval width. Without cluster ids no interval is printed, since
resampling rows of the same document understates the uncertainty.

`--compare OTHER` reads a second array over the same rows (another checkpoint or layer on the same tokens) and also
prints OTHER's measures and the paired difference OTHER - VECTORS, both arms resampled with the same clusters.
`--curve` prints the as-given participation ratio on random subsets of clusters (or rows) of growing size: a curve
still rising at full size means the estimate is limited by the sample, so compare arms only at equal size.
`--self-test` checks the measures on synthetic data of known dimension.

Usage:
  uv run --script effdim.py acts.npy --clusters doc_ids.npy [--n 200] [--seed 0] [--no-center]
  uv run --script effdim.py acts_a.npy --clusters doc_ids.npy --compare acts_b.npy
  uv run --script effdim.py acts.npz --key vectors --clusters-key doc_ids --curve
  uv run --script effdim.py --self-test
"""

import argparse
from collections.abc import Callable

import numpy as np

from bootstrap import basic_interval, cluster_resamples

MEASURES = ("participation ratio", "entropy rank", "stable rank")
VARIANTS = ("as given", "without top channel", "standardized")


def spectrum(x: np.ndarray, center: bool) -> np.ndarray:
    """Nonnegative eigenvalues, largest first, of the covariance (or second-moment) matrix of the rows of x."""
    x = np.asarray(x, dtype=np.float64)
    if center:
        x = x - x.mean(axis=0)
    rows, channels = x.shape
    gram = x.T @ x if rows >= channels else x @ x.T
    return np.clip(np.linalg.eigvalsh(gram / rows), 0, None)[::-1]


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


def measures(x: np.ndarray, center: bool) -> np.ndarray:
    """The three measures of x, in MEASURES order."""
    eigs = spectrum(x, center)
    return np.array([participation_ratio(eigs), entropy_rank(eigs), stable_rank(eigs)])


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


def print_table(title: str, point: np.ndarray, replicates: np.ndarray | None, ci: float) -> None:
    """Print a variants x measures table, with basic intervals and a bias warning when replicates are given."""
    print(f"\n{title}")
    print("| variant | " + " | ".join(MEASURES) + " |")
    print("|---" * (len(MEASURES) + 1) + "|")
    biased = []
    for v, variant in enumerate(VARIANTS):
        cells = []
        for m, measure in enumerate(MEASURES):
            if replicates is None:
                cells.append(f"{point[v, m]:.3g}")
                continue
            est = basic_interval(point[v, m], replicates[:, v, m], ci)
            cells.append(f"{est.point:.3g} [{est.low:.3g}, {est.high:.3g}]")
            if abs(replicates[:, v, m].mean() - est.point) > (est.high - est.low) / 2:
                biased.append(f"{measure} ({variant})")
        print(f"| {variant} | " + " | ".join(cells) + " |")
    if biased:
        print(f"resampling shifts the estimate by more than half its interval width for {', '.join(biased)}:")
        print("the estimate is limited by the sample size (check --curve), so compare arms only at equal size")


def describe(
    name: str, x: np.ndarray, center: bool, draws: list[np.ndarray] | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Print an arm's dominant channel and eigenvalue shares; return its measures and their bootstrap replicates."""
    top, share = top_variance_channel(x, center)
    eigs = spectrum(x, center)
    print(f"{name}: highest-variance channel {top} holds {share:.1%} of the total variance")
    print(f"{name}: largest eigenvalue holds {eigs[0] / eigs.sum():.1%} of the total variance")
    variants = make_variants(top, center)
    replicates = None if draws is None else np.stack([all_measures(x[rows], variants, center) for rows in draws])
    return all_measures(x, variants, center), replicates


def subsample_curve(
    x: np.ndarray, clusters: np.ndarray, center: bool, draws: int, seed: int
) -> list[tuple[int, int, float]]:
    """Mean as-given participation ratio over random cluster subsets of growing size: (clusters, rows, PR)."""
    ids, cluster_index = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    sizes = sorted({max(1, len(ids) // 2**k) for k in range(5)})
    curve = []
    for size in sizes:
        prs, rows = [], []
        for _ in range(draws if size < len(ids) else 1):
            keep = np.isin(cluster_index, rng.choice(len(ids), size=size, replace=False))
            prs.append(participation_ratio(spectrum(x[keep], center)))
            rows.append(int(keep.sum()))
        curve.append((size, int(np.mean(rows)), float(np.mean(prs))))
    return curve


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
    print(
        f"{k_wide}-dim cloud from {few_rows} rows: PR {sparse_point:.1f}, basic interval"
        f" [{corrected.low:.1f}, {corrected.high:.1f}] covers {k_wide}"
    )
    curve = subsample_curve(x, clusters, center=True, draws=3, seed=0)
    assert curve[-1][0] == n_docs and curve[0][2] < curve[-1][2], curve
    print(f"subsample curve: PR {curve[0][2]:.2f} on {curve[0][1]} rows, {curve[-1][2]:.2f} on {curve[-1][1]} rows")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the effective-dimensionality tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("vectors", nargs="?", help=".npy or .npz file of activation vectors, rows x channels")
    parser.add_argument("--key", help="array name inside an .npz VECTORS file")
    parser.add_argument("--clusters", help=".npy file with one cluster (document) id per row")
    parser.add_argument("--clusters-key", help="array name of the cluster ids inside the .npz VECTORS file")
    parser.add_argument("--compare", help="second array over the same rows; prints the paired difference")
    parser.add_argument("--compare-key", help="array name inside an .npz COMPARE file")
    parser.add_argument("--no-center", action="store_true", help="use the second-moment matrix instead")
    parser.add_argument("--curve", action="store_true", help="print the participation ratio against sample size")
    parser.add_argument("--curve-draws", type=int, default=5, help="random subsets per curve size")
    parser.add_argument("--n", type=int, default=200, help="bootstrap replicates (each costs one eigensolve)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.vectors is None:
        parser.error("give VECTORS or --self-test")
    center = not args.no_center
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

    n_clusters = "no cluster ids" if clusters is None else f"{len(np.unique(clusters))} clusters"
    print(f"{x.shape[0]} rows, {x.shape[1]} channels, {n_clusters}, {'centered' if center else 'uncentered'}")
    draws = None if clusters is None else list(cluster_resamples(clusters, args.n, args.seed))
    interval = "" if draws is None else f", {args.ci:.0%} basic cluster bootstrap interval, n={args.n}"
    point, replicates = describe("VECTORS", x, center, draws)
    print_table(f"VECTORS{interval}", point, replicates, args.ci)
    if other is not None:
        other_point, other_replicates = describe("COMPARE", other, center, draws)
        print_table(f"COMPARE{interval}", other_point, other_replicates, args.ci)
        diff_replicates = None
        if replicates is not None and other_replicates is not None:
            diff_replicates = other_replicates - replicates
        print_table(f"COMPARE - VECTORS, paired{interval}", other_point - point, diff_replicates, args.ci)

    if args.curve:
        curve_clusters = clusters if clusters is not None else np.arange(len(x))
        print("\n| clusters | rows | participation ratio (as given) |\n|---|---|---|")
        for size, rows, pr in subsample_curve(x, curve_clusters, center, args.curve_draws, args.seed):
            print(f"| {size} | {rows} | {pr:.3g} |")


if __name__ == "__main__":
    main()
