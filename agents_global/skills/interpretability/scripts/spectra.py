# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Spectral rank of a weight matrix, geometry of an activation cloud and of a set of rows, and outlier channels.

`weight_spectrum(w)` gives a 2-D weight matrix's singular values (from the eigenvalues of the smaller of `w w^T` and
`w^T w`, so a tall or wide matrix costs one small eigensolve), the participation ratio, entropy rank and stable rank of
the squared singular values, the top singular value's share of the squared Frobenius norm, the ratio `s1 / s2`, and
`random_init_baseline(m, n)`: the participation ratio of an iid Gaussian matrix of the same shape, `mn / (m + n + 1)`
as a ratio of expected traces, about `mn / (m + n)`.

`sweep_stats(w, iters=100)` is the cheap version for sweeps over many matrices or checkpoints: the participation ratio
`tr(G)^2 / ||G||_F^2` of the float32 Gram `G` of the shorter side, and the stable rank and top-1 share from its top
eigenvalue by power iteration, with no eigensolve. Power iteration converges from below, so the stable rank is biased
slightly high when the top eigenvalues are close (about 1% at 50 iterations and 0.3% at 100 on a 1000 x 1000 Gaussian
matrix).

`difference_stats(a, b, frac=0.05)` asks whether `D = a - b` (raw minus a weight average, two checkpoints, two forks)
is isotropic noise: the participation ratio and stable rank of `D` over those of a Gaussian matrix of the same shape
(near 1 for noise; the Gaussian stable rank is about `mn / (sqrt(m) + sqrt(n))^2`), and the share of `||D||^2` inside
the top `k = frac min(m, n)` right and left singular subspaces of `a` beside `k / n` and `k / m`, its values for
isotropic noise; a larger share means `D` rescales or rotates the weight's dominant directions.

For a product of low-rank factors `W = U V^T` (`U` [m, r], `V` [n, r]), `lowrank_spectrum(u, v)` gives the same
statistics without forming `W`: with QR factors `U = Q_u R_u` and `V = Q_v R_v`, the singular values of `W` are those of
the `r x r` core `R_u R_v^T` (`lowrank_singular_values`). `lowrank_pr(u, v)` gives the participation ratio alone as
`tr(AB)^2 / tr(ABAB)` with `A = U^T U` and `B = V^T V`.

`cloud_geometry(x)` describes activation vectors (rows x channels): the participation ratio and the top eigenvalue's
share of the second-moment (raw) and covariance (centered) spectra, the mean pairwise cosine over distinct rows
(computed as `(||sum_n u[n]||^2 - N) / (N (N - 1))` for unit rows `u`, so it costs O(N D)), and the mean vector's norm
as a fraction of the mean row norm. A large raw-centered gap or mean-vector fraction means a shared offset dominates.

`row_pairs(w)` describes the rows of a matrix as a set of directions (router rows, expert embeddings, unembedding
rows): quantiles of the off-diagonal cosines, each row's nearest-neighbour cosine, the norm of the mean unit row, and
the participation ratio of the raw and unit-normalized rows. It forms the full N x N cosine matrix.

`outlier_channels(x, k)` ranks channels by mean square over rows, returns the top-k channels, their share of the total
mean square, each one's DC fraction (squared mean over mean square: near 1 when the channel is a constant offset shared
by every row), the mean per-row excess kurtosis across channels before and after masking them, and `cloud_geometry`
with them masked.

The CLI reads a `.npy` file, or an array of an `.npz` file named by `--key`: `weight` prints `weight_spectrum`,
`weight --fast` prints `sweep_stats` instead, `lowrank` reads U and V (`--factor-key` names V inside an `.npz` FACTOR)
and prints `lowrank_spectrum`, `diff` reads A and B and prints `difference_stats`, `cloud` prints `cloud_geometry` and
`outlier_channels`, `rows` prints `row_pairs`. `--self-test` checks each against synthetic data
with known answers.

Usage:
  uv run --script spectra.py weight W.npy [--fast]
  uv run --script spectra.py diff RAW.npy AVERAGE.npy [--frac 0.05]
  uv run --script spectra.py lowrank U.npy V.npy
  uv run --script spectra.py cloud acts.npy [--top-k 4]
  uv run --script spectra.py rows W.npz --key router
  uv run --script spectra.py --self-test
"""

import argparse
from typing import Any

import numpy as np

from bootstrap import write_json
from effdim import entropy_rank, load, participation_ratio, stable_rank

QUANTILES = (0.5, 0.95, 0.99)


def singular_values(w: np.ndarray) -> np.ndarray:
    """Singular values of a 2-D matrix, largest first, from the eigenvalues of its smaller Gram matrix."""
    w = np.asarray(w, dtype=np.float64)
    gram = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
    return np.sqrt(np.clip(np.linalg.eigvalsh(gram), 0, None))[::-1]


def random_init_baseline(m: int, n: int) -> float:
    """Participation ratio of an m x n iid Gaussian matrix, as the ratio of expected traces mn / (m + n + 1)."""
    return m * n / (m + n + 1)


def spectrum_stats(s: np.ndarray, shape: tuple[int, int]) -> dict[str, Any]:
    """Rank measures of squared singular values, the top energy share, s1 / s2 and the random Gaussian baseline."""
    energy = np.square(s)
    return {
        "shape": shape,
        "frobenius": float(np.sqrt(energy.sum())),
        "s1": float(s[0]),
        "s1/s2": float(s[0] / s[1]) if len(s) > 1 and s[1] > 0 else float("inf"),
        "top-1 energy share": float(energy[0] / energy.sum()),
        "participation ratio": participation_ratio(energy),
        "entropy rank": entropy_rank(energy),
        "stable rank": stable_rank(energy),
        "random Gaussian participation ratio": random_init_baseline(*shape),
        "top singular values": s[:5].tolist(),
    }


def weight_spectrum(w: np.ndarray) -> dict[str, Any]:
    """Spectrum statistics of a 2-D weight matrix."""
    m, n = np.shape(w)
    return spectrum_stats(singular_values(w), (m, n))


def sweep_stats(w: np.ndarray, iters: int = 100, seed: int = 0) -> dict[str, Any]:
    """Participation ratio from traces, and stable rank and top-1 share from power iteration, of a 2-D matrix."""
    w = np.asarray(w, dtype=np.float32)
    gram = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
    trace = float(np.trace(gram, dtype=np.float64))
    vector = np.random.default_rng(seed).normal(size=len(gram)).astype(np.float32)
    for _ in range(iters):
        vector = gram @ vector
        vector /= np.linalg.norm(vector)
    top = float(vector @ gram @ vector)
    return {
        "shape": w.shape,
        "participation ratio": trace**2 / float(np.sum(np.square(gram, dtype=np.float64))),
        "stable rank": trace / top,
        "top-1 energy share": top / trace,
        "random Gaussian participation ratio": random_init_baseline(*w.shape),
    }


def gaussian_stable_rank(m: int, n: int) -> float:
    """Stable rank of an m x n iid Gaussian matrix, mn / (sqrt(m) + sqrt(n))^2 from its largest singular value."""
    return m * n / (np.sqrt(m) + np.sqrt(n)) ** 2


def difference_stats(a: np.ndarray, b: np.ndarray, frac: float = 0.05) -> dict[str, Any]:
    """Rank of D = a - b against a same-shape Gaussian, and D's energy share in a's top singular subspaces."""
    a, d = np.asarray(a, dtype=np.float64), np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m, n = d.shape
    k = max(1, round(frac * min(m, n)))
    left, _, right_t = np.linalg.svd(a, full_matrices=False)
    energy = float(np.square(d).sum())
    stats = weight_spectrum(d)
    return {
        "shape": (m, n),
        "k": k,
        "D / a frobenius": float(np.sqrt(energy / np.square(a).sum())),
        "participation ratio / Gaussian": stats["participation ratio"] / random_init_baseline(m, n),
        "stable rank / Gaussian": stats["stable rank"] / gaussian_stable_rank(m, n),
        "right top-k share": float(np.square(d @ right_t[:k].T).sum() / energy),
        "right top-k share if isotropic": k / n,
        "left top-k share": float(np.square(left[:, :k].T @ d).sum() / energy),
        "left top-k share if isotropic": k / m,
    }


def lowrank_singular_values(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Singular values of W = U V^T, largest first, from the core R_u R_v^T of the QR factors of U and V."""
    _, r_u = np.linalg.qr(np.asarray(u, dtype=np.float64))
    _, r_v = np.linalg.qr(np.asarray(v, dtype=np.float64))
    return np.linalg.svd(r_u @ r_v.T, compute_uv=False)


def lowrank_spectrum(u: np.ndarray, v: np.ndarray) -> dict[str, Any]:
    """Spectrum statistics of W = U V^T without forming W."""
    if u.shape[1] != v.shape[1]:
        raise ValueError(f"factors of shapes {u.shape} and {v.shape} do not share a rank axis")
    return spectrum_stats(lowrank_singular_values(u, v), (len(u), len(v)))


def lowrank_pr(u: np.ndarray, v: np.ndarray) -> float:
    """Participation ratio of W = U V^T, tr(AB)^2 / tr(ABAB) with A = U^T U and B = V^T V."""
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    ab = (u.T @ u) @ (v.T @ v)
    return float(np.trace(ab) ** 2 / np.trace(ab @ ab))


def unit_rows(x: np.ndarray) -> np.ndarray:
    """Rows scaled to unit norm; zero rows stay zero."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms > 0, norms, 1)


def mean_pairwise_cosine(x: np.ndarray) -> float:
    """Mean cosine over ordered pairs of distinct rows, from the norm of the sum of unit rows."""
    u = unit_rows(np.asarray(x, dtype=np.float64))
    n = len(u)
    return float((np.square(u.sum(axis=0)).sum() - n) / (n * (n - 1)))


def cloud_geometry(x: np.ndarray) -> dict[str, float]:
    """Raw vs centered spectra, mean pairwise cosine and mean-vector norm fraction of activation vectors."""
    x = np.asarray(x, dtype=np.float64)
    raw = np.square(singular_values(x))
    centered = np.square(singular_values(x - x.mean(axis=0)))
    return {
        "participation ratio (raw)": participation_ratio(raw),
        "participation ratio (centered)": participation_ratio(centered),
        "top-1 share (raw)": float(raw[0] / raw.sum()),
        "top-1 share (centered)": float(centered[0] / centered.sum()),
        "mean pairwise cosine": mean_pairwise_cosine(x),
        "mean-vector norm fraction": float(np.linalg.norm(x.mean(axis=0)) / np.linalg.norm(x, axis=1).mean()),
    }


def row_pairs(w: np.ndarray, quantiles: tuple[float, ...] = QUANTILES) -> dict[str, float]:
    """Off-diagonal and nearest-neighbour cosines, mean-direction norm and raw vs unit-row PR of a matrix's rows."""
    w = np.asarray(w, dtype=np.float64)
    u = unit_rows(w)
    cos = u @ u.T
    off_diagonal = ~np.eye(len(u), dtype=bool)
    off = cos[off_diagonal]
    nearest = np.where(off_diagonal, cos, -np.inf).max(axis=1)
    stats = {"off-diagonal cosine mean": float(off.mean()), "off-diagonal |cosine| mean": float(np.abs(off).mean())}
    stats |= {f"off-diagonal cosine p{100 * q:g}": float(np.quantile(off, q)) for q in quantiles}
    stats["off-diagonal cosine max"] = float(off.max())
    stats["nearest-neighbour cosine mean"] = float(nearest.mean())
    stats |= {f"nearest-neighbour cosine p{100 * q:g}": float(np.quantile(nearest, q)) for q in quantiles}
    stats["mean unit-row norm"] = float(np.linalg.norm(u.mean(axis=0)))
    stats["participation ratio (raw rows)"] = participation_ratio(np.square(singular_values(w)))
    stats["participation ratio (unit rows)"] = participation_ratio(np.square(singular_values(u)))
    return stats


def excess_kurtosis(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Excess kurtosis along an axis: fourth central moment over squared variance, minus 3."""
    centered = x - x.mean(axis=axis, keepdims=True)
    variance = np.square(centered).mean(axis=axis)
    return np.power(centered, 4).mean(axis=axis) / np.square(variance) - 3


def outlier_channels(x: np.ndarray, k: int = 4) -> dict[str, Any]:
    """Top-k channels by mean square, their share and DC fractions, and kurtosis and geometry with them masked."""
    x = np.asarray(x, dtype=np.float64)
    mean_square = np.square(x).mean(axis=0)
    top = np.argsort(mean_square)[::-1][:k]
    kept = np.delete(x, top, axis=1)
    return {
        "top channels": top.tolist(),
        "top channels' mean-square share": float(mean_square[top].sum() / mean_square.sum()),
        "top channel / median mean square": float(mean_square[top[0]] / np.median(mean_square)),
        "DC fractions": (np.square(x[:, top].mean(axis=0)) / mean_square[top]).tolist(),
        "mean row excess kurtosis": float(excess_kurtosis(x).mean()),
        "mean row excess kurtosis (masked)": float(excess_kurtosis(kept).mean()),
        "masked geometry": cloud_geometry(kept),
    }


def print_stats(title: str, stats: dict[str, Any], indent: str = "  ") -> None:
    """Print a dict as indented lines, nesting dict values one level deeper."""
    print(title)
    for name, value in stats.items():
        if isinstance(value, dict):
            print_stats(f"{indent}{name}:", value, indent + "  ")
        elif isinstance(value, float):
            print(f"{indent}{name}: {value:.4g}")
        elif isinstance(value, list) and value and isinstance(value[0], float):
            print(f"{indent}{name}: " + ", ".join(f"{v:.4g}" for v in value))
        else:
            print(f"{indent}{name}: {value}")


def random_orthonormal(rng: np.random.Generator, d: int, k: int) -> np.ndarray:
    """A d x k matrix with orthonormal columns."""
    q, _ = np.linalg.qr(rng.normal(size=(d, k)))
    return q


def self_test() -> None:
    """Check every function against synthetic data with known answers."""
    rng = np.random.default_rng(0)
    d, k = 64, 8
    left, right = random_orthonormal(rng, 3 * d, k), random_orthonormal(rng, d, k)
    tall = left @ np.diag(np.arange(k, 0, -1.0)) @ right.T
    s = singular_values(tall)
    assert np.allclose(s[:k], np.arange(k, 0, -1.0)) and np.allclose(s[k:], 0, atol=1e-6), s[: k + 1]
    assert np.allclose(singular_values(tall.T), s), "tall and wide Gram paths disagree"
    flat = weight_spectrum(left @ right.T)
    assert abs(flat["participation ratio"] - k) < 1e-6 and abs(flat["stable rank"] - k) < 1e-6, flat
    assert abs(flat["top-1 energy share"] - 1 / k) < 1e-9 and abs(flat["s1/s2"] - 1) < 1e-9, flat
    spiked = weight_spectrum(tall)
    assert abs(spiked["s1/s2"] - k / (k - 1)) < 1e-6, spiked
    print(f"rank-{k} weight with equal singular values: PR {flat['participation ratio']:.3f}, top-1 share 1/{k}")

    u, v = rng.normal(size=(3 * d, k)), rng.normal(size=(d, k))
    product = u @ v.T
    assert np.allclose(lowrank_singular_values(u, v), singular_values(product)[:k]), "QR core disagrees"
    assert abs(lowrank_pr(u, v) - weight_spectrum(product)["participation ratio"]) < 1e-9, "trace form disagrees"
    assert lowrank_spectrum(u, v)["shape"] == product.shape
    print(f"rank-{k} product U V^T: QR-core singular values and PR {lowrank_pr(u, v):.3f} match the formed product")
    gaussian = weight_spectrum(rng.normal(size=(400, 100)))
    ratio = gaussian["participation ratio"] / gaussian["random Gaussian participation ratio"]
    assert abs(ratio - 1) < 0.03, gaussian
    print(f"400 x 100 Gaussian: PR {gaussian['participation ratio']:.1f}, baseline mn/(m+n+1) {400 * 100 / 501:.1f}")
    noise = rng.normal(size=(400, 100))
    for matrix in (tall, noise, rng.normal(size=(300, 300))):
        fast, full = sweep_stats(matrix), weight_spectrum(matrix)
        assert fast["stable rank"] >= full["stable rank"] * (1 - 1e-6), (fast, full)
        for name in ("participation ratio", "stable rank", "top-1 energy share"):
            assert abs(fast[name] / full[name] - 1) < 0.01, (name, fast[name], full[name])
    print("sweep_stats: traces and power iteration match the full eigensolve on a spiked and a Gaussian matrix")

    weight = rng.normal(size=(300, 120)) + 5 * random_orthonormal(rng, 300, 4) @ random_orthonormal(rng, 120, 4).T
    isotropic_diff = difference_stats(weight, weight - 0.1 * rng.normal(size=weight.shape))
    for name in ("participation ratio / Gaussian", "stable rank / Gaussian"):
        assert abs(isotropic_diff[name] - 1) < 0.1, (name, isotropic_diff)
    for side in ("right", "left"):
        expected = isotropic_diff[f"{side} top-k share if isotropic"]
        assert abs(isotropic_diff[f"{side} top-k share"] / expected - 1) < 0.35, (side, isotropic_diff)
    left_top, _, right_top = np.linalg.svd(weight, full_matrices=False)
    rescaled = difference_stats(weight, weight - 0.1 * left_top[:, :2] @ right_top[:2])
    assert rescaled["right top-k share"] > 0.99 and rescaled["participation ratio / Gaussian"] < 0.1, rescaled
    k_share = isotropic_diff["right top-k share if isotropic"]
    print(
        f"difference_stats: Gaussian D has PR / Gaussian {isotropic_diff['participation ratio / Gaussian']:.2f},"
        f" top-k share {isotropic_diff['right top-k share']:.3f} (isotropic {k_share:.3f}); a rescaled top direction"
        " puts all its energy in the top-k subspace"
    )

    rows, offset = 4000, 20.0
    isotropic = rng.normal(size=(rows, d))
    plain = cloud_geometry(isotropic)
    assert abs(plain["mean pairwise cosine"]) < 0.01 and plain["mean-vector norm fraction"] < 0.05, plain
    shifted = cloud_geometry(isotropic + offset * right[:, 0])
    expected_cos = offset**2 / (offset**2 + d)
    assert abs(shifted["mean pairwise cosine"] - expected_cos) < 0.02, (shifted, expected_cos)
    assert shifted["participation ratio (raw)"] < 1.5 and shifted["participation ratio (centered)"] > 0.9 * d, shifted
    small = isotropic[:50] + offset * right[:, 0]
    u = unit_rows(small)
    brute = (u @ u.T)[~np.eye(50, dtype=bool)].mean()
    assert abs(mean_pairwise_cosine(small) - brute) < 1e-12, "norm-of-sum identity disagrees with brute force"
    print(
        f"isotropic cloud plus a shared offset: raw PR {shifted['participation ratio (raw)']:.2f}, centered PR"
        f" {shifted['participation ratio (centered)']:.1f}, mean cosine {shifted['mean pairwise cosine']:.3f}"
        f" (expected {expected_cos:.3f})"
    )

    orthogonal = row_pairs(right.T)
    assert abs(orthogonal["off-diagonal cosine max"]) < 1e-9, orthogonal
    assert abs(orthogonal["participation ratio (unit rows)"] - k) < 1e-6, orthogonal
    twins = np.concatenate([right.T, right.T + 1e-3 * rng.normal(size=(k, d))])
    paired = row_pairs(twins)
    assert paired["nearest-neighbour cosine mean"] > 0.99 and paired["off-diagonal cosine p50"] < 0.01, paired
    print(
        f"{k} orthonormal rows and near copies: nearest-neighbour cosine {paired['nearest-neighbour cosine mean']:.4f}"
    )

    massive = isotropic.copy()
    massive[:, [5, 17]] += [60.0, -40.0]
    massive[:, 30] *= 30
    found = outlier_channels(massive, k=3)
    assert set(found["top channels"]) == {5, 17, 30}, found
    dc = dict(zip(found["top channels"], found["DC fractions"], strict=True))
    assert dc[5] > 0.99 and dc[17] > 0.99 and dc[30] < 0.01, dc
    assert found["mean row excess kurtosis"] > 10 and abs(found["mean row excess kurtosis (masked)"]) < 0.5, found
    assert found["masked geometry"]["participation ratio (raw)"] > 0.9 * (d - 3), found
    print(
        f"two constant offset channels and one high-variance channel: found {sorted(found['top channels'])}, row"
        f" kurtosis {found['mean row excess kurtosis']:.1f} -> {found['mean row excess kurtosis (masked)']:.2f}"
        " masked"
    )
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the requested statistics."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=("weight", "lowrank", "diff", "cloud", "rows"))
    parser.add_argument("array", nargs="?", help=".npy or .npz file holding a 2-D array (U for lowrank, A for diff)")
    parser.add_argument("factor", nargs="?", help="V for lowrank (W = U V^T), B for diff (D = A - B)")
    parser.add_argument("--key", help="array name inside an .npz file")
    parser.add_argument("--factor-key", help="array name inside an .npz FACTOR file")
    parser.add_argument("--top-k", type=int, default=4, help="outlier channels to report and mask (cloud)")
    parser.add_argument("--fast", action="store_true", help="weight: traces and power iteration, no eigensolve")
    parser.add_argument("--frac", type=float, default=0.05, help="diff: top singular subspace as a share of rank")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.mode is None or args.array is None:
        parser.error("give MODE and ARRAY, or --self-test")
    x = load(args.array, args.key)
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {x.shape}: reshape or slice it first")
    results: dict[str, Any] = {"mode": args.mode, "shape": x.shape}
    if args.mode == "weight":
        results["weight"] = sweep_stats(x) if args.fast else weight_spectrum(x)
        print_stats(f"weight {x.shape}", results["weight"])
    elif args.mode == "diff":
        if args.factor is None:
            parser.error("diff needs A and B")
        results["diff"] = difference_stats(x, load(args.factor, args.factor_key), args.frac)
        print_stats(f"D = A - B, {x.shape}", results["diff"])
    elif args.mode == "lowrank":
        if args.factor is None:
            parser.error("lowrank needs U and V")
        v = load(args.factor, args.factor_key)
        results["lowrank"] = lowrank_spectrum(x, v)
        print_stats(f"U V^T with U {x.shape}, V {v.shape}", results["lowrank"])
    elif args.mode == "cloud":
        results["cloud"], results["outliers"] = cloud_geometry(x), outlier_channels(x, args.top_k)
        print_stats(f"cloud of {x.shape[0]} rows x {x.shape[1]} channels", results["cloud"])
        print_stats(f"top {args.top_k} channels by mean square", results["outliers"])
    else:
        results["rows"] = row_pairs(x)
        print_stats(f"{x.shape[0]} rows of {x.shape[1]} channels", results["rows"])
    write_json(args.json, results)


if __name__ == "__main__":
    main()
