# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Events in many units' training trajectories, and the model's trajectory in function space, with nulls.

Input is a `(units, checkpoints)` array of one value per unit and checkpoint (a document's mean loss at each
checkpoint), the checkpoint steps, and optional unit weights (token counts).

Events. `smooth_residual(values, steps, degree=3, weights=None, leave_one_out=False)` removes each unit's polynomial
trend in log step and a common mode (the weighted mean residual, fitted per unit as one more regressor), so a shift
shared by every unit is not counted as an event; with `leave_one_out` each unit's common mode excludes the unit itself,
for units that hold a large share of the weight. `jumps(residuals, k)` flags single-interval drops and rises beyond `k`
robust standard deviations of each unit's first differences (1.4826 times their median absolute deviation, so one step
does not inflate its own threshold). `asymmetry(drops, rises)` gives the drop and rise rates per unit and interval,
their difference with a unit-bootstrap interval, and the one-sided white-noise rate `P(z > k)`: any noise symmetric in
time gives equal drop and rise rates, so the difference needs no noise model. `ar1_surrogate(residuals)` draws per-unit
AR(1) series with each unit's own lag-1 autocorrelation and standard deviation, a second null for jump counts that is
conservative when events exist (events raise the autocorrelation), while a white null is too liberal when residuals are
autocorrelated. `persistence(values, steps, events, pre, post)` measures what remains of each event later: the unit's
values after the event minus a line in log step fitted to the `pre` checkpoints before it, minus the same profile of
control units at the same interval (which removes the bias of extrapolating a curved trend), divided by the event's
depth; 0 means the event reverted, 1 that it lasted.

Trajectory. `function_space(values, weights)` turns each checkpoint into the vector `sqrt(w[u] / sum w) value[u, c]`, so
squared distances are weighted mean squared changes. `speed_split(values, steps, weights, degree)` gives the speed per
interval and the share of its square along the overall direction (first to last checkpoint) and along each unit's own
smooth fit (both from `values`, `steps` and `weights`): how much of the motion is net drift rather than churn that is
walked back. `turn_scores(vectors, w)` gives `1 - cos(v[c] - v[c-w], v[c+w] - v[c])` per checkpoint and the 99th
percentile of the same score after permuting the window's `2 w` per-interval displacements (sizes and endpoints kept).
Permutations that keep the before/after split tie with the observed score, so the smallest attainable p-value is `2 /
C(2w, w)`; it raises when that exceeds the threshold (a 99% threshold needs `w >= 5`). `pca_explained(vectors)` gives
the explained-variance shares of the centered trajectory; a random walk alone puts about 61% (`6 / pi^2`) in the first
component, with cosine-shaped components.

The CLI reads an `.npz` with `values` (units x checkpoints), `steps` and optional `weights`, and prints both parts;
`--json OUT` saves them; `--self-test` checks every function on synthetic trajectories with planted events and turns.

Usage:
  uv run --script trajectories.py curves.npz [--k 5] [--pre 4] [--post 6] [--window 3]
  uv run --script trajectories.py --self-test
"""

import argparse
import math
from typing import Any

import numpy as np

from bootstrap import write_json


def _trend_design(steps: np.ndarray, degree: int) -> np.ndarray:
    """Polynomial design in standardized log step, one column per power."""
    x = np.log(np.asarray(steps, dtype=np.float64))
    return np.vander((x - x.mean()) / x.std(), degree + 1)


def _project_out(values: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Residual of each row of values after least squares on the columns of design."""
    return values - values @ (design @ np.linalg.pinv(design)).T


def smooth_residual(
    values: np.ndarray,
    steps: np.ndarray,
    degree: int = 3,
    weights: np.ndarray | None = None,
    leave_one_out: bool = False,
) -> np.ndarray:
    """Per-unit residual after a polynomial in log step and the weighted common mode of the (other units') residuals."""
    values = np.asarray(values, dtype=np.float64)
    design = _trend_design(steps, degree)
    first = _project_out(values, design)
    w = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=np.float64)
    total = (first * w[:, None]).sum(axis=0)
    if not leave_one_out:
        return _project_out(values, np.column_stack([design, total / w.sum()]))
    out = np.empty_like(values)
    for unit in range(len(values)):
        common = (total - w[unit] * first[unit]) / (w.sum() - w[unit])
        out[unit] = _project_out(values[unit : unit + 1], np.column_stack([design, common]))[0]
    return out


def robust_sd(residuals: np.ndarray) -> np.ndarray:
    """Per-unit 1.4826 times the median absolute deviation of first differences."""
    d = np.diff(residuals, axis=1)
    return 1.4826 * np.median(np.abs(d - np.median(d, axis=1, keepdims=True)), axis=1)


def jumps(residuals: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Boolean (units, intervals) masks of first differences below -k and above +k robust sds."""
    z = np.diff(residuals, axis=1) / robust_sd(residuals)[:, None]
    return z < -k, z > k


def asymmetry(drops: np.ndarray, rises: np.ndarray, k: float, n: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Drop and rise rates per unit-interval, their difference with a unit-bootstrap interval, and the noise rate."""
    per_unit = drops.mean(axis=1) - rises.mean(axis=1)
    rng = np.random.default_rng(seed)
    draws = np.array([per_unit[rng.integers(len(per_unit), size=len(per_unit))].mean() for _ in range(n)])
    return {
        "drop rate": float(drops.mean()),
        "rise rate": float(rises.mean()),
        "difference": float(per_unit.mean()),
        "difference 95%": (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))),
        "white-noise rate per side": 0.5 * math.erfc(k / math.sqrt(2)),
    }


def ar1_surrogate(residuals: np.ndarray, seed: int = 0) -> np.ndarray:
    """Per-unit AR(1) series with each unit's lag-1 autocorrelation and standard deviation."""
    r = residuals - residuals.mean(axis=1, keepdims=True)
    phi = np.clip(np.sum(r[:, 1:] * r[:, :-1], axis=1) / np.sum(r * r, axis=1), -0.99, 0.99)
    sd = r.std(axis=1)
    rng = np.random.default_rng(seed)
    out = np.empty_like(r)
    out[:, 0] = rng.normal(size=len(r)) * sd
    for t in range(1, r.shape[1]):
        out[:, t] = phi * out[:, t - 1] + rng.normal(size=len(r)) * sd * np.sqrt(1 - phi**2)
    return out


def _profiles(values: np.ndarray, logs: np.ndarray, units: np.ndarray, before: int, pre: int, post: int) -> np.ndarray:
    """Rows of values after checkpoint `before` minus a line in log step fitted to the `pre` checkpoints up to it."""
    window, later = slice(before - pre + 1, before + 1), slice(before + 1, before + 1 + post)
    design = np.column_stack([logs[window], np.ones(pre)])
    coef = np.linalg.lstsq(design, values[units, window].T, rcond=None)[0]
    return values[units, later] - (np.column_stack([logs[later], np.ones(post)]) @ coef).T


def persistence(
    values: np.ndarray, steps: np.ndarray, events: np.ndarray, controls: np.ndarray, pre: int = 4, post: int = 6
) -> dict[str, Any]:
    """Mean normalized after-event profile (lag 0 is the first checkpoint after the event) net of matched controls."""
    values = np.asarray(values, dtype=np.float64)
    logs = np.log(np.asarray(steps, dtype=np.float64))
    control_units = np.flatnonzero(controls)
    baselines: dict[int, np.ndarray] = {}
    rows = []
    for unit, interval in zip(*np.nonzero(events)):
        if interval - pre + 1 < 0 or interval + post >= values.shape[1]:
            continue
        if interval not in baselines:
            baselines[interval] = _profiles(values, logs, control_units, interval, pre, post).mean(axis=0)
        net = _profiles(values, logs, np.array([unit]), interval, pre, post)[0] - baselines[interval]
        rows.append(net / net[0])
    profiles = np.array(rows) if rows else np.full((1, post), np.nan)
    return {
        "events": len(rows),
        "mean profile": profiles.mean(axis=0),
        "median profile": np.median(profiles, axis=0),
    }


def function_space(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(checkpoints, units) vectors sqrt(w / sum w) * value, so squared distance is a weighted mean squared change."""
    values = np.asarray(values, dtype=np.float64)
    w = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=np.float64)
    return (values * np.sqrt(w / w.sum())[:, None]).T


def speed_split(
    values: np.ndarray, steps: np.ndarray, weights: np.ndarray | None = None, degree: int = 3
) -> dict[str, np.ndarray]:
    """Speed per interval, and the share of its square along the overall direction and along each unit's smooth fit."""
    vectors = function_space(values, weights)
    deltas = np.diff(vectors, axis=0)
    overall = (vectors[-1] - vectors[0]) / np.linalg.norm(vectors[-1] - vectors[0])
    fitted = function_space(values - _project_out(values, _trend_design(steps, degree)), weights)
    squared = np.sum(deltas**2, axis=1)
    return {
        "speed": np.sqrt(squared),
        "drift share": (deltas @ overall) ** 2 / squared,
        "smooth-fit share": np.sum(np.diff(fitted, axis=0) ** 2, axis=1) / squared,
    }


def _turn(a: np.ndarray, b: np.ndarray) -> float:
    """One minus the cosine between two displacements."""
    return float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def turn_scores(
    vectors: np.ndarray, w: int = 6, n: int = 1000, seed: int = 0, level: float = 0.99
) -> dict[str, np.ndarray]:
    """Direction change at each checkpoint with w on each side, and the `level` quantile of its permutation null."""
    smallest_p = 2 / math.comb(2 * w, w)
    if smallest_p > 1 - level:
        raise ValueError(
            f"w={w}: permutations keeping the before/after split tie with the observed score, so p >= {smallest_p:.3f}"
            f" and a {level:.0%} threshold can never be exceeded; use a larger w"
        )
    rng = np.random.default_rng(seed)
    deltas = np.diff(vectors, axis=0)
    scores, null99 = np.full(len(vectors), np.nan), np.full(len(vectors), np.nan)
    for c in range(w, len(vectors) - w):
        local = deltas[c - w : c + w]
        scores[c] = _turn(local[:w].sum(axis=0), local[w:].sum(axis=0))
        null = []
        for _ in range(n):
            shuffled = local[rng.permutation(2 * w)]
            null.append(_turn(shuffled[:w].sum(axis=0), shuffled[w:].sum(axis=0)))
        null99[c] = np.quantile(null, level)
    return {"turn": scores, "null quantile": null99}


def pca_explained(vectors: np.ndarray) -> np.ndarray:
    """Explained-variance shares of the trajectory centered over checkpoints."""
    centered = vectors - vectors.mean(axis=0)
    s = np.linalg.svd(centered, compute_uv=False)
    return s**2 / np.sum(s**2)


def self_test() -> None:
    """Check events, persistence, speed split, turns and the random-walk PCA on synthetic trajectories."""
    rng = np.random.default_rng(0)
    units, checkpoints = 3000, 40
    steps = np.arange(1, checkpoints + 1) * 1000
    smooth = 3 + 2 * (steps / 1000.0) ** -0.3
    noise = 0.01 * rng.normal(size=(units, checkpoints))
    values = smooth + rng.normal(0, 0.2, size=(units, 1)) + noise
    planted = rng.random(units) < 0.2
    planted[0] = True
    when = rng.integers(8, checkpoints - 8, size=units)
    depth = 0.1
    for u in np.flatnonzero(planted):
        after = np.arange(checkpoints) > when[u]
        lags = np.arange(checkpoints) - when[u] - 1
        values[u, after] -= depth * (0.5 + 0.5 * np.exp(-lags[after] / 2.0))
    residuals = smooth_residual(values, steps)
    heavy = np.ones(units)
    heavy[0] = units
    loo = smooth_residual(values[:50], steps, weights=heavy[:50], leave_one_out=True)
    pooled = smooth_residual(values[:50], steps, weights=heavy[:50])
    assert np.abs(np.diff(loo[0])).max() > 2 * np.abs(np.diff(pooled[0])).max(), "pooled common mode kept the step"
    print("smooth_residual: a unit holding most of the weight keeps its step only with a leave-one-out common mode")
    drops, rises = jumps(residuals, 5)
    found = asymmetry(drops, rises, 5)
    assert found["difference 95%"][0] > 0 and drops[planted].any(axis=1).mean() > 0.7, found
    symmetric_drops, symmetric_rises = jumps(smooth_residual(smooth + noise, steps), 5)
    null = asymmetry(symmetric_drops, symmetric_rises, 5)
    assert null["difference 95%"][0] <= 0 <= null["difference 95%"][1], null
    print(
        f"asymmetry: planted drops {found['drop rate']:.4f} vs rises {found['rise rate']:.4f};"
        f" symmetric noise {null['drop rate']:.5f} vs {null['rise rate']:.5f}"
    )

    surrogate = ar1_surrogate(residuals)
    r = residuals - residuals.mean(axis=1, keepdims=True)
    lag1 = np.sum(r[:, 1:] * r[:, :-1], axis=1) / np.sum(r * r, axis=1)
    s = surrogate
    lag1_s = np.sum(s[:, 1:] * s[:, :-1], axis=1) / np.sum(s * s, axis=1)
    assert abs(np.median(lag1) - np.median(lag1_s)) < 0.1, (np.median(lag1), np.median(lag1_s))

    events = np.zeros_like(drops)
    events[planted, when[planted]] = True
    kept = persistence(values, steps, events, ~planted, pre=4, post=8)
    assert abs(kept["mean profile"][-1] - 0.5) < 0.1 and kept["mean profile"][0] == 1, kept
    print(f"persistence: planted lasting share 0.5 recovered as {kept['mean profile'][-1]:.2f} after 8 checkpoints")

    split = speed_split(values, steps)
    assert split["drift share"][0] > 0.9 and split["drift share"][-1] < 0.5, split["drift share"]
    print(f"speed split: drift share {split['drift share'][0]:.2f} early, {split['drift share'][-1]:.2f} late")

    walk = np.cumsum(rng.normal(size=(200, 5000)), axis=0)
    shares = pca_explained(walk)
    assert abs(shares[0] - 6 / np.pi**2) < 0.1, shares[:3]
    path = np.cumsum(rng.normal(0, 0.05, size=(30, 400)), axis=0)
    path[:15] += np.arange(15)[:, None] * np.eye(400)[0]
    path[15:] += 14 * np.eye(400)[0] + np.arange(15)[:, None] * np.eye(400)[1]
    turns = turn_scores(path, w=6, n=1000)
    flagged = np.flatnonzero(turns["turn"] > turns["null quantile"])
    assert 15 in flagged and set(flagged) <= set(range(10, 21)), flagged
    try:
        turn_scores(path, w=3)
    except ValueError as err:
        assert "never be exceeded" in str(err)
    else:
        raise AssertionError("w=3 with a 99% threshold did not raise")
    print(f"pca: random walk puts {shares[0]:.2f} in its first component; turn_scores flags the planted turn {flagged}")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the events and trajectory statistics."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("curves", nargs="?", help=".npz with values (units x checkpoints), steps, optional weights")
    parser.add_argument("--k", type=float, default=5.0, help="jump threshold in robust standard deviations")
    parser.add_argument("--degree", type=int, default=3, help="polynomial degree of the trend in log step")
    parser.add_argument("--pre", type=int, default=4, help="checkpoints before an event for its baseline line")
    parser.add_argument("--post", type=int, default=6, help="checkpoints after an event in its profile")
    parser.add_argument("--window", type=int, default=6, help="intervals on each side of a turn (at least 5 for 99%%)")
    parser.add_argument("--leave-one-out", action="store_true", help="exclude each unit from its own common mode")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.curves is None:
        parser.error("give CURVES.npz or --self-test")
    with np.load(args.curves) as archive:
        values, steps = archive["values"].astype(np.float64), archive["steps"]
        weights = archive["weights"] if "weights" in archive.files else None
    residuals = smooth_residual(values, steps, args.degree, weights, args.leave_one_out)
    drops, rises = jumps(residuals, args.k)
    surrogate_drops, surrogate_rises = jumps(ar1_surrogate(residuals), args.k)
    first_drop = np.zeros_like(drops)
    has_drop = drops.any(axis=1)
    first_drop[np.flatnonzero(has_drop), drops[has_drop].argmax(axis=1)] = True
    quiet = ~(np.abs(np.diff(residuals, axis=1)) > 4 * robust_sd(residuals)[:, None]).any(axis=1)
    vectors = function_space(values, weights)
    results: dict[str, Any] = {
        "units": len(values),
        "checkpoints": len(steps),
        "asymmetry": asymmetry(drops, rises, args.k),
        "AR(1) surrogate": {"drop rate": surrogate_drops.mean(), "rise rate": surrogate_rises.mean()},
        "persistence of first drops": persistence(values, steps, first_drop, quiet, args.pre, args.post),
        "speed split": speed_split(values, steps, weights, args.degree),
        "turns": turn_scores(vectors, args.window),
        "pca explained": pca_explained(vectors)[:5],
    }
    for name, value in results.items():
        print(f"{name}: {value}")
    write_json(args.json, results)


if __name__ == "__main__":
    main()
