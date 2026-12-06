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
robust standard deviations of each unit's first differences (1.4826 times the median absolute deviation of the unit's
other differences, leaving out the interval and its two neighbours: a scale that includes the neighbours makes selected
drops prefer small neighbouring changes, which biases the levels just before and after the event). `asymmetry(drops,
rises)` gives the drop and rise rates per unit and interval, their difference with a unit-bootstrap interval, and the
one-sided Gaussian tail rate `P(z > k)`: any noise symmetric in time gives equal drop and rise rates, so the difference
needs no noise model, while the rates themselves have no model-free null (heavy-tailed noise exceeds the Gaussian rate).
`persistence(values, steps, events, controls, pre, post)` measures what remains of the selected events later: each
unit's values after its event minus a line in log step fitted to the `pre` checkpoints before the event's first
checkpoint (never the checkpoints that selected it), minus the same profile of control units at the same interval (which
removes the bias of extrapolating a curved trend), averaged over events and divided by its value at lag 0; 0 means the
events reverted, 1 that they lasted. `drop_persistence(values, steps, k, pre, post)` runs that on every drop beyond `k`
(quiet units, with no jump of either sign, as controls) and runs the identical selection and baseline on surrogates that
keep each unit's residual power spectrum, hence its autocorrelation (`phase_surrogate`: random Fourier phases, added
back to the fitted trend). Autocorrelated noise with no events reads as a lasting step (residual lag-1 autocorrelation
0.45 gave a profile near 0.8 in the self-test), so report the residuals' lag-1 autocorrelation and the profile minus
that null. The correction is approximate: noise with no events read up to about 0.1 after it in tests (Gaussian,
heavy-tailed and autocorrelated). Events inflate the residuals' autocorrelation, so the null grows with event depth and
large events are understated; with residual autocorrelation well above 0, a corrected profile near or below 0 means not
distinguishable from noise drops, never events that reverted.

Trajectory. `function_space(values, weights)` turns each checkpoint into the vector `sqrt(w[u] / sum w) value[u, c]`, so
squared distances are weighted mean squared changes. `speed_split(values, steps, weights, degree)` gives the speed per
interval, the share of its square along the overall direction (first to last checkpoint), and the squared speed of each
unit's own smooth fit over the squared speed (a ratio that can exceed 1 where the fit moves more than the data), both
directions estimated without the interval and its two neighbours, since a direction that contains the measured interval
projects it onto itself: how much of the motion is net drift rather than churn that is walked back. `group_steps(values,
steps, groups, weights, degree)` pools each group's units (a data source, a length bin) into one weighted curve, removes
a polynomial in log step, and gives each interval's change in robust standard deviations of that group's changes: a
shared, sudden change of rate shows as a large value in one interval, and the largest value a known event (a schedule
change, a restart) reaches is the positive control. `pca_explained(vectors)` gives the explained-variance shares of the
centered trajectory; a random walk alone puts about 61% (`6 / pi^2`) in the first component, with cosine-shaped
components.

The CLI reads an `.npz` with `values` (units x checkpoints), `steps`, optional `weights` and optional `groups` (one
label per unit), and prints both parts; `--json OUT` saves them; `--self-test` checks every function on synthetic
trajectories with planted events and a shared step.

Usage:
  uv run --script trajectories.py curves.npz [--k 5] [--pre 4] [--post 6]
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
    """Boolean (units, intervals) masks of first differences below -k and above +k robust sds, each interval's sd
    taken from the unit's other first differences, leaving out the interval and its two neighbours."""
    d = np.diff(np.asarray(residuals, dtype=np.float64), axis=1)
    scale = np.empty_like(d)
    for i in range(d.shape[1]):
        others = np.delete(d, np.arange(max(i - 1, 0), min(i + 2, d.shape[1])), axis=1)
        scale[:, i] = 1.4826 * np.median(np.abs(others - np.median(others, axis=1, keepdims=True)), axis=1)
    z = d / scale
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


def _profiles(values: np.ndarray, logs: np.ndarray, units: np.ndarray, before: int, pre: int, post: int) -> np.ndarray:
    """Rows of values after checkpoint `before` minus a line in log step fitted to the `pre` checkpoints before it."""
    window, later = slice(before - pre, before), slice(before + 1, before + 1 + post)
    design = np.column_stack([logs[window], np.ones(pre)])
    coef = np.linalg.lstsq(design, values[units, window].T, rcond=None)[0]
    return values[units, later] - (np.column_stack([logs[later], np.ones(post)]) @ coef).T


def persistence(
    values: np.ndarray, steps: np.ndarray, events: np.ndarray, controls: np.ndarray, pre: int = 4, post: int = 6
) -> dict[str, Any]:
    """Mean after-event profile net of matched controls (lag 0 is the first checkpoint after the event), and that
    profile over its lag-0 value."""
    values = np.asarray(values, dtype=np.float64)
    logs = np.log(np.asarray(steps, dtype=np.float64))
    control_units = np.flatnonzero(controls)
    baselines: dict[int, np.ndarray] = {}
    rows = []
    for unit, interval in zip(*np.nonzero(events)):
        if interval - pre < 0 or interval + post >= values.shape[1]:
            continue
        if interval not in baselines:
            baselines[interval] = _profiles(values, logs, control_units, interval, pre, post).mean(axis=0)
        rows.append(_profiles(values, logs, np.array([unit]), interval, pre, post)[0] - baselines[interval])
    net = np.array(rows) if rows else np.full((1, post), np.nan)
    mean = net.mean(axis=0)
    return {"events": len(rows), "mean net profile": mean, "profile": mean / mean[0]}


def lag1_autocorr(residuals: np.ndarray) -> np.ndarray:
    """Per-unit lag-1 autocorrelation of residuals."""
    r = residuals - residuals.mean(axis=1, keepdims=True)
    return np.sum(r[:, 1:] * r[:, :-1], axis=1) / np.sum(r * r, axis=1)


def phase_surrogate(residuals: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each unit's residual with random Fourier phases: the same power spectrum, so the same autocorrelation."""
    spectrum = np.fft.rfft(residuals, axis=1)
    phases = np.exp(2j * np.pi * rng.random(spectrum.shape))
    phases[:, 0] = 1
    if residuals.shape[1] % 2 == 0:
        phases[:, -1] = 1
    return np.fft.irfft(spectrum * phases, n=residuals.shape[1], axis=1)


def drop_persistence(
    values: np.ndarray,
    steps: np.ndarray,
    k: float = 5.0,
    pre: int = 4,
    post: int = 6,
    degree: int = 3,
    weights: np.ndarray | None = None,
    null_draws: int = 4,
    seed: int = 0,
    leave_one_out: bool = False,
) -> dict[str, Any]:
    """Persistence of every drop beyond k, beside the same pipeline run on phase surrogates of the residuals.

    With residual lag-1 autocorrelation well above 0, events less persistent than the noise's own apparent persistence
    (the raw surrogate profile) cannot be told apart from noise drops, and the corrected profile can go negative; read
    a corrected profile near or below 0 as not distinguishable, never as events that reverted."""
    values = np.asarray(values, dtype=np.float64)

    def pipeline(curves: np.ndarray) -> dict[str, Any]:
        drops, rises = jumps(smooth_residual(curves, steps, degree, weights, leave_one_out), k)
        return persistence(curves, steps, drops, ~(drops | rises).any(axis=1), pre, post)

    residuals = smooth_residual(values, steps, degree, weights, leave_one_out)
    trend = values - residuals
    rng = np.random.default_rng(seed)
    observed = pipeline(values)
    null = np.mean([pipeline(trend + phase_surrogate(residuals, rng))["profile"] for _ in range(null_draws)], axis=0)
    return {
        "events": observed["events"],
        "median lag-1 autocorrelation": float(np.median(lag1_autocorr(residuals))),
        "profile": observed["profile"],
        "surrogate null profile": null,
        "corrected profile": observed["profile"] - null,
    }


def function_space(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(checkpoints, units) vectors sqrt(w / sum w) * value, so squared distance is a weighted mean squared change."""
    values = np.asarray(values, dtype=np.float64)
    w = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=np.float64)
    return (values * np.sqrt(w / w.sum())[:, None]).T


def speed_split(
    values: np.ndarray, steps: np.ndarray, weights: np.ndarray | None = None, degree: int = 3
) -> dict[str, np.ndarray]:
    """Speed per interval, and the share of its square along the overall direction and along each unit's smooth fit,
    both directions estimated without the interval and its neighbours."""
    values = np.asarray(values, dtype=np.float64)
    vectors = function_space(values, weights)
    deltas = np.diff(vectors, axis=0)
    total = vectors[-1] - vectors[0]
    design = _trend_design(steps, degree)
    n = len(deltas)
    drift, smooth = np.empty(n), np.empty(n)
    for c in range(n):
        nearby = slice(max(c - 1, 0), min(c + 2, n))
        direction = total - deltas[nearby].sum(axis=0)
        drift[c] = (deltas[c] @ direction) ** 2 / (deltas[c] @ deltas[c] * (direction @ direction))
        keep = np.ones(len(steps), dtype=bool)
        keep[max(c - 1, 0) : c + 3] = False
        coef = np.linalg.lstsq(design[keep], values[:, keep].T, rcond=None)[0]
        fitted = function_space((design[[c, c + 1]] @ coef).T, weights)
        smooth[c] = np.sum((fitted[1] - fitted[0]) ** 2) / (deltas[c] @ deltas[c])
    return {"speed": np.sqrt(np.sum(deltas**2, axis=1)), "drift share": drift, "smooth-fit ratio": smooth}


def group_steps(
    values: np.ndarray,
    steps: np.ndarray,
    groups: np.ndarray,
    weights: np.ndarray | None = None,
    degree: int = 3,
) -> dict[str, np.ndarray]:
    """Per group, each interval's change of the pooled curve beyond a log-step trend, in robust sds of those changes."""
    values = np.asarray(values, dtype=np.float64)
    w = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=np.float64)
    labels = np.asarray(groups)
    out = {}
    for label in np.unique(labels):
        member = labels == label
        pooled = (values[member] * w[member, None]).sum(axis=0, keepdims=True) / w[member].sum()
        residual = _project_out(pooled, _trend_design(steps, degree))
        out[str(label)] = (np.diff(residual, axis=1) / robust_sd(residual)[:, None])[0]
    return out


def pca_explained(vectors: np.ndarray) -> np.ndarray:
    """Explained-variance shares of the trajectory centered over checkpoints."""
    centered = vectors - vectors.mean(axis=0)
    s = np.linalg.svd(centered, compute_uv=False)
    return s**2 / np.sum(s**2)


def self_test() -> None:
    """Check events, persistence, speed split, group steps and the random-walk PCA on synthetic trajectories."""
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

    noise_values = smooth[None] + 0.01 * rng.normal(size=(units, checkpoints))
    noise_values = smooth[None] + 0.01 * rng.normal(size=(10000, checkpoints))
    noise_drops, _ = jumps(smooth_residual(noise_values, steps), 3)
    noise_profile = persistence(noise_values, steps, noise_drops, ~noise_drops.any(axis=1), pre=4, post=6)["profile"]
    assert np.abs(noise_profile[1:]).max() < 0.06, noise_profile
    print(f"persistence of pure-noise drops: {np.round(noise_profile, 2)} (0 after lag 0 is no persistence)")
    ar = np.zeros((5000, checkpoints))
    ar[:, 0] = rng.normal(size=5000)
    for t in range(1, checkpoints):
        ar[:, t] = 0.7 * ar[:, t - 1] + np.sqrt(1 - 0.7**2) * rng.normal(size=5000)
    autocorrelated = drop_persistence(smooth[None] + 0.01 * ar, steps, k=3)
    assert autocorrelated["profile"][1:].min() > 0.5, autocorrelated
    assert np.abs(autocorrelated["corrected profile"][1:]).max() < 0.1, autocorrelated
    white = drop_persistence(noise_values, steps, k=3)
    assert np.abs(white["corrected profile"][1:]).max() < 0.1, white
    print(
        f"AR(1) noise, no events: raw profile {autocorrelated['profile'][1:].mean():.2f} after lag 0, corrected by the"
        f" surrogate null {autocorrelated['corrected profile'][1:].mean():+.2f} (residual lag-1"
        f" {autocorrelated['median lag-1 autocorrelation']:.2f})"
    )

    events = np.zeros_like(drops)
    events[planted, when[planted]] = True
    kept = persistence(values, steps, events, ~planted, pre=4, post=8)
    assert abs(kept["profile"][-1] - 0.5) < 0.1 and kept["profile"][0] == 1, kept
    print(f"persistence: planted lasting share 0.5 recovered as {kept['profile'][-1]:.2f} after 8 checkpoints")

    split = speed_split(values, steps)
    churn = np.cumsum(rng.normal(size=(400, checkpoints)), axis=1)
    churn_drift = speed_split(churn, steps)["drift share"]
    deltas = np.diff(function_space(churn), axis=0)
    total = deltas.sum(axis=0)
    in_sample = (deltas @ total) ** 2 / (np.sum(deltas**2, axis=1) * (total @ total))
    assert churn_drift.mean() < 0.01 < in_sample.mean(), (churn_drift.mean(), in_sample.mean())
    kicks = rng.normal(size=(400, checkpoints + 1))
    correlated = np.cumsum(kicks[:, 1:] + kicks[:, :-1], axis=1)
    correlated_drift = speed_split(correlated, steps)["drift share"]
    deltas = np.diff(function_space(correlated), axis=0)
    total = deltas.sum(axis=0)
    own_only = [
        (deltas[c] @ (total - deltas[c])) ** 2 / (deltas[c] @ deltas[c] * np.sum((total - deltas[c]) ** 2))
        for c in range(len(deltas))
    ]
    assert correlated_drift.mean() < 0.01 < np.mean(own_only), (correlated_drift.mean(), np.mean(own_only))
    print(
        f"speed split on a driftless random walk: drift share {churn_drift.mean():.4f} with the interval left out of"
        f" the direction, {in_sample.mean():.3f} when the direction includes it"
    )
    assert split["drift share"][0] > 0.9 and split["drift share"][-1] < 0.5, split["drift share"]
    print(f"speed split: drift share {split['drift share'][0]:.2f} early, {split['drift share'][-1]:.2f} late")

    walk = np.cumsum(rng.normal(size=(200, 5000)), axis=0)
    shares = pca_explained(walk)
    assert abs(shares[0] - 6 / np.pi**2) < 0.1, shares[:3]
    labels = np.where(np.arange(units) < units // 2, "early", "late")
    stepped = values.copy()
    stepped[labels == "late", 25:] -= 0.02
    z = group_steps(stepped, steps, labels)
    assert np.argmin(z["late"]) == 24 and z["late"][24] < -10 < -2 * np.abs(z["early"]).max(), z
    print(
        f"pca: random walk puts {shares[0]:.2f} in its first component; group_steps finds a shared step of one group"
        f" at {z['late'][24]:.0f} robust sd, the other group's largest is {np.abs(z['early']).max():.1f}"
    )
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the events and trajectory statistics."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("curves", nargs="?", help=".npz with values (units x checkpoints), steps, optional weights")
    parser.add_argument("--k", type=float, default=5.0, help="jump threshold in robust standard deviations")
    parser.add_argument("--degree", type=int, default=3, help="polynomial degree of the trend in log step")
    parser.add_argument("--pre", type=int, default=4, help="checkpoints before an event for its baseline line")
    parser.add_argument("--post", type=int, default=6, help="checkpoints after an event in its profile")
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
        groups = archive["groups"] if "groups" in archive.files else np.zeros(len(values), dtype=int)
    residuals = smooth_residual(values, steps, args.degree, weights, args.leave_one_out)
    drops, rises = jumps(residuals, args.k)
    vectors = function_space(values, weights)
    results: dict[str, Any] = {
        "units": len(values),
        "checkpoints": len(steps),
        "asymmetry": asymmetry(drops, rises, args.k),
        "persistence of drops": drop_persistence(
            values, steps, args.k, args.pre, args.post, args.degree, weights, leave_one_out=args.leave_one_out
        ),
        "speed split": speed_split(values, steps, weights, args.degree),
        "group steps": group_steps(values, steps, groups, weights, args.degree),
        "pca explained": pca_explained(vectors)[:5],
    }
    for name, value in results.items():
        print(f"{name}: {value}")
    write_json(args.json, results)


if __name__ == "__main__":
    main()
