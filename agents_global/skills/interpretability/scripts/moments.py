# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Streaming per-cluster first and second moments of activation vectors, for covariance spectra over more rows than
fit in memory.

`MomentAccumulator(channels, reference=None)` keeps, per integer cluster key (a document id, or a bucket of whole
documents), the row count `n`, the channel sum `S1[c] = sum_t y[t,c]` and the Gram `S2[c,c'] = sum_t y[t,c] y[t,c']`,
all in float64, where `y = x - reference` (the reference is zero unless given). `add(x, clusters)` folds in a chunk of
rows x channels (anything numpy converts; move torch tensors to the CPU first), `add_sums(key, n, s1, s2)` folds in
one cluster's sums computed elsewhere (for example in float64 on the GPU, relative to the same reference), and
`merge(other)` adds another accumulator's sums, so ranks that saw different rows combine by addition. `save(path)`
writes an `.npz` with `keys` [K], `n` [K], `S1` [K, C], `S2` [K, C, C] and, when set, `reference` [C], the input of
`effdim.py --moments`; `MomentAccumulator.load(path)` reads it back. The `.npz` holds `K C^2` float64 values.

`second_moment(n, s1, s2, reference, center)` turns summed (or bootstrap-weighted) sums into the covariance
`S2/n - outer(mu, mu)` with `mu = S1/n` or, with `center=False`, the uncentered second moment of `x`, adding the
reference back. The covariance formula cancels when `|mu|` is much larger than the spread: give the accumulator a
fixed reference near the mean, the same vector on every rank (for example the mean of a small pilot batch).

`bucket_ids(doc_ids, n_buckets, seed=0)` assigns whole documents to pseudo-random buckets by hashing their ids, the
same on every rank, for when one Gram per document is too large to keep.

Usage:
  sys.path.insert(0, "<skill>/scripts"); from moments import MomentAccumulator, bucket_ids
  acc = MomentAccumulator(channels, reference=pilot_mean)
  acc.add(acts.double().cpu().numpy(), bucket_ids(doc_ids, 100))  # per chunk, e.g. in a capture hook
  acc.save(f"moments_rank{rank}.npz")  # offline: MomentAccumulator.load(a).merge(MomentAccumulator.load(b))
  uv run --script moments.py --self-test
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

GOLDEN_GAMMA = 0x9E3779B97F4A7C15


class MomentAccumulator:
    """Per-cluster row count, channel sum and Gram in float64, relative to a fixed reference, mergeable by addition."""

    def __init__(self, channels: int, reference: np.ndarray | None = None) -> None:
        self.channels = channels
        self.reference = None if reference is None else np.asarray(reference, dtype=np.float64)
        if self.reference is not None and self.reference.shape != (channels,):
            raise ValueError(f"reference has shape {self.reference.shape}, expected ({channels},)")
        self.count: dict[int, float] = {}
        self.s1: dict[int, np.ndarray] = {}
        self.s2: dict[int, np.ndarray] = {}

    def add_sums(self, key: int, n: float, s1: np.ndarray, s2: np.ndarray) -> None:
        """Add one cluster's row count, channel sum and Gram, each taken relative to the reference."""
        key = int(key)
        s1, s2 = np.asarray(s1, dtype=np.float64), np.asarray(s2, dtype=np.float64)
        if s1.shape != (self.channels,) or s2.shape != (self.channels, self.channels):
            raise ValueError(f"sums of shape {s1.shape} and {s2.shape} for {self.channels} channels")
        if key in self.count:
            self.count[key] += float(n)
            self.s1[key] += s1
            self.s2[key] += s2
        else:
            self.count[key], self.s1[key], self.s2[key] = float(n), s1.copy(), s2.copy()

    def add(self, x: np.ndarray, clusters: np.ndarray | None = None) -> None:
        """Add a chunk of rows x channels, one cluster key per row (every row in cluster 0 when omitted)."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.channels:
            raise ValueError(f"expected rows x {self.channels} channels, got shape {x.shape}")
        keys = np.zeros(len(x), dtype=np.int64) if clusters is None else np.asarray(clusters)
        if len(keys) != len(x):
            raise ValueError(f"{len(x)} rows but {len(keys)} cluster ids")
        if self.reference is not None:
            x = x - self.reference
        ids, index = np.unique(keys, return_inverse=True)
        for i, key in enumerate(ids):
            rows = x[index == i]
            self.add_sums(key, len(rows), rows.sum(axis=0), rows.T @ rows)

    def merge(self, other: "MomentAccumulator") -> "MomentAccumulator":
        """Add another accumulator's sums into this one; both must share the channel count and reference."""
        same_reference = (self.reference is None and other.reference is None) or (
            self.reference is not None
            and other.reference is not None
            and np.array_equal(self.reference, other.reference)
        )
        if other.channels != self.channels or not same_reference:
            raise ValueError("accumulators differ in channel count or reference vector")
        for key in other.count:
            self.add_sums(key, other.count[key], other.s1[key], other.s2[key])
        return self

    def stacked(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sorted keys [K], row counts [K], channel sums [K, C] and Grams [K, C, C]."""
        if not self.count:
            raise ValueError("no rows accumulated")
        keys = np.array(sorted(self.count))
        return (
            keys,
            np.array([self.count[k] for k in keys]),
            np.stack([self.s1[k] for k in keys]),
            np.stack([self.s2[k] for k in keys]),
        )

    def save(self, path: str | Path) -> None:
        """Write the stacked sums (and the reference, when set) to an .npz file."""
        keys, n, s1, s2 = self.stacked()
        arrays = {"keys": keys, "n": n, "S1": s1, "S2": s2}
        if self.reference is not None:
            arrays["reference"] = self.reference
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "MomentAccumulator":
        """Read an accumulator written by save."""
        data = np.load(path)
        acc = cls(data["S1"].shape[1], data.get("reference"))
        for key, n, s1, s2 in zip(data["keys"], data["n"], data["S1"], data["S2"], strict=True):
            acc.add_sums(key, n, s1, s2)
        return acc


def second_moment(
    n: float, s1: np.ndarray, s2: np.ndarray, reference: np.ndarray | None = None, center: bool = True
) -> np.ndarray:
    """Covariance of x (or, uncentered, its second moment) from sums of y = x - reference over n rows."""
    mean = s1 / n
    if center:
        return s2 / n - np.outer(mean, mean)
    if reference is None:
        return s2 / n
    return s2 / n + np.outer(mean, reference) + np.outer(reference, mean) + np.outer(reference, reference)


def bucket_ids(doc_ids: np.ndarray, n_buckets: int, seed: int = 0) -> np.ndarray:
    """Pseudo-random bucket in [0, n_buckets) per document id, from a splitmix64 hash of the id and seed."""
    z = np.asarray(doc_ids).astype(np.uint64) + np.uint64((seed + 1) * GOLDEN_GAMMA % 2**64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z % np.uint64(n_buckets)).astype(np.int64)


def self_test() -> None:
    """Check merged chunked sums against direct moments, the reference's cancellation fix and the bucketing."""
    rng = np.random.default_rng(0)
    rows, channels = 3000, 6
    docs = rng.integers(0, 40, size=rows)
    x = rng.normal(size=(rows, channels)) @ rng.normal(size=(channels, channels)) + 5.0
    reference = x[:10].mean(axis=0)
    ranks = [MomentAccumulator(channels, reference) for _ in range(2)]
    for r, chunk in enumerate(np.array_split(np.arange(rows), 6)):
        ranks[r % 2].add(x[chunk], docs[chunk])
    merged = ranks[0].merge(ranks[1])
    keys, n, s1, s2 = merged.stacked()
    assert np.array_equal(keys, np.unique(docs)) and n.sum() == rows, (keys, n.sum())
    cov = second_moment(n.sum(), s1.sum(axis=0), s2.sum(axis=0), reference)
    assert np.allclose(cov, np.cov(x, rowvar=False, bias=True)), "pooled covariance disagrees"
    raw = second_moment(n.sum(), s1.sum(axis=0), s2.sum(axis=0), reference, center=False)
    assert np.allclose(raw, x.T @ x / rows), "uncentered second moment disagrees"
    k = int(np.flatnonzero(keys == 7)[0])
    assert np.allclose(second_moment(n[k], s1[k], s2[k], reference), np.cov(x[docs == 7], rowvar=False, bias=True))
    print(f"chunked sums over 2 ranks, {len(keys)} clusters: pooled and per-cluster covariances match")

    with tempfile.TemporaryDirectory() as tmp:
        merged.save(Path(tmp) / "m.npz")
        loaded = MomentAccumulator.load(Path(tmp) / "m.npz")
    assert loaded.reference is not None and np.array_equal(loaded.reference, reference)
    assert all(np.array_equal(a, b) for a, b in zip(loaded.stacked(), merged.stacked(), strict=True))
    print("save and load round trip exactly")

    offset = 1e6 + 1e-2 * rng.normal(size=(1000, 3))
    exact = offset.var(axis=0)
    naive, shifted = MomentAccumulator(3), MomentAccumulator(3, offset[0])
    naive.add(offset)
    shifted.add(offset)
    errors = []
    for acc in (naive, shifted):
        _, n1, a, b = acc.stacked()
        errors.append(float(np.max(np.abs(np.diag(second_moment(n1[0], a[0], b[0])) / exact - 1))))
    assert errors[1] < 1e-6 and errors[0] > 100 * errors[1], errors
    print(f"mean 1e6, spread 1e-2: variance relative error {errors[0]:.1e} without a reference, {errors[1]:.1e} with")

    buckets = bucket_ids(np.arange(10_000), 100)
    counts = np.bincount(buckets, minlength=100)
    assert buckets.min() >= 0 and buckets.max() < 100 and 50 < counts.min() and counts.max() < 150, counts
    assert np.array_equal(buckets, bucket_ids(np.arange(10_000), 100))
    assert np.mean(buckets != bucket_ids(np.arange(10_000), 100, seed=1)) > 0.9
    print(f"10000 documents in 100 buckets: {counts.min()} to {counts.max()} per bucket, deterministic per seed")
    print("self-test passed")


def main() -> None:
    """Run the self-test; the module is meant to be imported."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("import this module, or pass --self-test")
    self_test()


if __name__ == "__main__":
    main()
