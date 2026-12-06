# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Linear CKA between representations of the same rows, a layer-similarity map, and a split of depth into regions.

`linear_cka(x, y)` compares two representations (rows x channels, the same rows in the same order; channel counts may
differ): with column-centered `xc` and `yc`, it is `||xc^T yc||_F^2 / (||xc^T xc||_F ||yc^T yc||_F)`, which equals the
normalized inner product of the two centered row Gram matrices. Each Frobenius norm is computed in whichever of the
channel or row space is smaller, so many rows (N much larger than channels) never form an N x N matrix. CKA is 1 for
representations equal up to rotation and isotropic scaling, and near the channel count over N for independent noise.

`cka_map(reps)` gives the L x L matrix of `linear_cka` over a list of representations (one per layer): from the
normalized centered row Gram matrices when rows are fewer than channels, otherwise pair by pair in channel space.

`depth_regions(cka, n_regions=3)` splits the layer axis into contiguous regions, choosing the boundaries that maximize
the mean CKA between distinct layers of the same region minus the mean CKA between layers of different regions, by
exhaustive search over boundary positions. It returns that contrast and each region's (first, last) layer.

The CLI reads one `.npy` file of shape (layers, rows, channels), several `.npy` files of shape (rows, channels) in layer
order, or an `.npz` file whose arrays are taken in `--keys` order (default: stored order). It prints the map rounded to
two decimals, the CKA between adjacent layers, and the regions. `--save FILE.npy` writes the map. `--self-test` checks
the invariances, the two computation paths and the region split on synthetic data.

Usage:
  uv run --script cka.py layers.npy [--regions 3] [--save cka.npy]
  uv run --script cka.py layer0.npy layer1.npy layer2.npy
  uv run --script cka.py reps.npz --keys embed block0 block1 block2
  uv run --script cka.py --self-test
"""

import argparse
import itertools
from collections.abc import Sequence

import numpy as np

from bootstrap import write_json


def centered(x: np.ndarray) -> np.ndarray:
    """Float64 copy of x with every column centered over the rows."""
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean(axis=0)


def gram_norm(xc: np.ndarray) -> float:
    """||xc xc^T||_F, computed in the smaller of the row and channel spaces."""
    small = xc.T @ xc if xc.shape[0] >= xc.shape[1] else xc @ xc.T
    return float(np.linalg.norm(small))


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA of two representations of the same rows."""
    if len(x) != len(y):
        raise ValueError(f"representations cover different rows: {len(x)} vs {len(y)}")
    xc, yc = centered(x), centered(y)
    if len(xc) <= min(xc.shape[1], yc.shape[1]):
        cross = float(np.sum((xc @ xc.T) * (yc @ yc.T)))
    else:
        cross = float(np.square(xc.T @ yc).sum())
    return cross / (gram_norm(xc) * gram_norm(yc))


def cka_map(reps: Sequence[np.ndarray]) -> np.ndarray:
    """Symmetric matrix of linear CKA between every pair of representations."""
    rows = {len(r) for r in reps}
    if len(rows) != 1:
        raise ValueError(f"representations cover different rows: {sorted(rows)}")
    n = len(reps)
    if rows.pop() <= min(r.shape[1] for r in reps):
        grams = []
        for r in reps:
            xc = centered(r)
            gram = xc @ xc.T
            grams.append((gram / np.linalg.norm(gram)).ravel())
        flat = np.stack(grams)
        return flat @ flat.T
    out = np.eye(n)
    for a, b in itertools.combinations(range(n), 2):
        out[a, b] = out[b, a] = linear_cka(reps[a], reps[b])
    return out


def region_contrast(cka: np.ndarray, labels: np.ndarray) -> float:
    """Mean CKA within regions minus mean CKA between regions, over distinct layer pairs."""
    upper = np.triu_indices(len(cka), 1)
    same = labels[upper[0]] == labels[upper[1]]
    if not same.any() or same.all():
        return -np.inf
    values = cka[upper]
    return float(values[same].mean() - values[~same].mean())


def depth_regions(cka: np.ndarray, n_regions: int = 3) -> tuple[float, list[tuple[int, int]]]:
    """Contiguous regions of the layer axis maximizing within-minus-between CKA: (contrast, [(first, last), ...])."""
    n = len(cka)
    if not 2 <= n_regions < n:
        raise ValueError(f"need 2 <= n_regions < {n} so some region holds two layers, got {n_regions}")
    best_contrast = -np.inf
    best_cuts: tuple[int, ...] = ()
    for cuts in itertools.combinations(range(1, n), n_regions - 1):
        labels = np.zeros(n, dtype=int)
        for cut in cuts:
            labels[cut:] += 1
        contrast = region_contrast(cka, labels)
        if contrast > best_contrast:
            best_contrast, best_cuts = contrast, cuts
    bounds = (0, *best_cuts, n)
    return best_contrast, [(bounds[i], bounds[i + 1] - 1) for i in range(n_regions)]


def load_reps(paths: list[str], keys: list[str] | None) -> tuple[list[str], list[np.ndarray]]:
    """Representations and their names from one 3-D .npy, several 2-D .npy files, or one .npz file."""
    if len(paths) == 1 and paths[0].endswith(".npz"):
        data = np.load(paths[0])
        names = keys if keys else list(data.keys())
        return names, [data[name] for name in names]
    if len(paths) == 1:
        stacked = np.load(paths[0])
        if stacked.ndim != 3:
            raise ValueError(f"one .npy file must be (layers, rows, channels), got shape {stacked.shape}")
        return [str(i) for i in range(len(stacked))], list(stacked)
    return paths, [np.load(p) for p in paths]


def self_test() -> None:
    """Check invariances, the two computation paths and the region split on synthetic data."""
    rng = np.random.default_rng(0)
    rows, d = 2000, 16
    x = rng.normal(size=(rows, d)) @ rng.normal(size=(d, d))
    rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
    assert abs(linear_cka(x, 3.0 * x @ rotation + 5.0) - 1) < 1e-9, "not invariant to rotation, scale and shift"
    noise = linear_cka(x, rng.normal(size=(rows, d)))
    assert noise < 3 * d / rows, noise
    wide = rng.normal(size=(40, 100))
    paired = wide @ rng.normal(size=(100, 60))
    xc, yc = centered(wide), centered(paired)
    gram_path = linear_cka(wide, paired)
    feature_path = float(np.square(xc.T @ yc).sum()) / (gram_norm(xc) * gram_norm(yc))
    assert abs(gram_path - feature_path) < 1e-9, (gram_path, feature_path)
    reps = [wide, paired, rng.normal(size=(40, 50))]
    by_gram = cka_map(reps)
    by_pair = np.array([[linear_cka(a, b) for b in reps] for a in reps])
    assert np.allclose(by_gram, by_pair), "Gram-matrix map disagrees with pairwise CKA"
    print(f"CKA 1 under rotation and scaling, {noise:.4f} for independent noise; both paths agree")

    bases = [rng.normal(size=(rows, d)) for _ in range(3)]
    sizes = (4, 7, 5)
    layers = [
        base + 0.3 * rng.normal(size=(rows, d)) for base, size in zip(bases, sizes, strict=True) for _ in range(size)
    ]
    contrast, regions = depth_regions(cka_map(layers), 3)
    expected = [(0, 3), (4, 10), (11, 15)]
    assert regions == expected, (regions, expected)
    print(f"three blocks of {sizes} layers recovered as {regions}, contrast {contrast:.2f}")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the CKA map, adjacent-layer CKA and depth regions."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arrays", nargs="*", help="one (layers, rows, channels) .npy, several .npy, or one .npz")
    parser.add_argument("--keys", nargs="+", help="array names, in layer order, inside an .npz file")
    parser.add_argument("--regions", type=int, default=3, help="number of contiguous depth regions")
    parser.add_argument("--save", help="write the CKA map to this .npy file")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.arrays:
        parser.error("give ARRAYS or --self-test")
    names, reps = load_reps(args.arrays, args.keys)
    cka = cka_map(reps)
    if args.save:
        np.save(args.save, cka)
    print(f"{len(reps)} representations of {len(reps[0])} rows\n")
    print("| layer | " + " | ".join(str(i) for i in range(len(reps))) + " |")
    print("|---" * (len(reps) + 1) + "|")
    for i, row in enumerate(cka):
        print(f"| {i} | " + " | ".join(f"{v:.2f}" for v in row) + " |")
    print("\nadjacent-layer CKA:")
    for i in range(len(reps) - 1):
        print(f"  {names[i]} -> {names[i + 1]}: {cka[i, i + 1]:.3f}")
    results = {"names": names, "rows": len(reps[0]), "cka": cka, "adjacent": np.diag(cka, 1)}
    if len(reps) > args.regions:
        contrast, regions = depth_regions(cka, args.regions)
        spans = ", ".join(f"{names[a]}..{names[b]}" for a, b in regions)
        print(f"\n{args.regions} regions (within minus between CKA {contrast:.3f}): {spans}")
        results |= {"regions": regions, "contrast": contrast}
    write_json(args.json, results)


if __name__ == "__main__":
    main()
