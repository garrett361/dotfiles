# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Forks of a resumed training run as paired experiments: split the attempts, align them, and split their variance.

When a run is resumed from a checkpoint with a change (a fix, a new option), the abandoned attempt and its replacement
start from the same state and see the same batches. `split_attempts(steps, values)` splits a log written in order at
every step that does not increase (the start of a new attempt), and `align(a_steps, a_values, b_steps, b_values,
skip)` keeps the steps both attempts logged, from `skip` steps after the later start.

`variance_split(a, b)` splits the variance of two aligned residual series (per-step residuals, per-unit changes
between checkpoints, or second differences) into the part the attempts share, `mean(a b)`, and the part each has alone,
`var(a - b) / 2`, and returns the shared share, the correlation and both standard deviations. A fluctuation driven by
the data is shared; one driven by the optimizer state is not. `agreement_by_window(a, b, window)` gives the correlation
in consecutive windows from the fork: a state-driven signal starts shared (same starting state) and decorrelates.
`paired_noise(a, b)` gives each attempt's residual RMS and the RMS of their difference, which is what a paired effect
between the attempts is measured against.

`residual(x, kind)` prepares a series: `alternation` (period-2 residual), `detrend:W` (minus a centered moving average
of odd width `W`) or `second-difference` (along the first axis, for per-unit values at equally spaced checkpoints:
the change over one interval minus the change over the previous one, which removes each unit's smooth trend). A 2-D
array is treated as steps x units and pooled over units.

The CLI `split` prints the attempts in a logged `steps` / `values` pair; `compare` prints the variance split (with a
block-bootstrap interval on the shared share), the agreement by window and the paired noise of two attempts; `--json
OUT` saves them; `--self-test` checks every function on synthetic forks with a known shared and state-driven part.

Usage:
  uv run --script forks.py split STEPS.npy VALUES.npy
  uv run --script forks.py compare A.npy A_STEPS.npy B.npy B_STEPS.npy [--residual detrend:51] [--skip 200]
  uv run --script forks.py --self-test
"""

import argparse
import itertools
from typing import Any

import numpy as np

from bootstrap import block_bootstrap, json_parent, write_json


def split_attempts(steps: np.ndarray, values: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a log written in order into attempts at every step that does not increase."""
    steps, values = np.asarray(steps), np.asarray(values)
    starts = np.concatenate([[0], np.flatnonzero(np.diff(steps) <= 0) + 1, [len(steps)]])
    return [(steps[a:b], values[a:b]) for a, b in itertools.pairwise(starts)]


def align(
    a_steps: np.ndarray, a_values: np.ndarray, b_steps: np.ndarray, b_values: np.ndarray, skip: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps logged by both attempts from `skip` steps after the later start, and both attempts' values there."""
    start = max(a_steps.min(), b_steps.min()) + skip
    common = np.intersect1d(a_steps[a_steps >= start], b_steps[b_steps >= start])
    pick_a, pick_b = np.searchsorted(a_steps, common), np.searchsorted(b_steps, common)
    return common, np.asarray(a_values)[pick_a], np.asarray(b_values)[pick_b]


def residual(x: np.ndarray, kind: str) -> np.ndarray:
    """Alternation residual, centered moving-average residual (`detrend:W`) or second difference along axis 0."""
    x = np.asarray(x, dtype=np.float64)
    if kind == "alternation":
        out = np.full(x.shape, np.nan)
        out[1:-1] = x[1:-1] - 0.5 * (x[:-2] + x[2:])
        return out
    if kind == "second-difference":
        return np.diff(x, n=2, axis=0)
    if kind.startswith("detrend:"):
        width = int(kind.split(":")[1])
        if width % 2 == 0:
            raise ValueError(f"detrend width {width} must be odd")
        kernel = np.ones(width) / width
        smooth = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, x)
        out = x - smooth
        out[: width // 2], out[len(x) - width // 2 :] = np.nan, np.nan
        return out
    raise ValueError(f"unknown residual {kind!r}: alternation, detrend:W or second-difference")


def _finite_pairs(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flattened entries finite in both arrays."""
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


def variance_split(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Shared variance mean(a b), independent variance var(a - b) / 2, the shared share and the correlation."""
    a, b = _finite_pairs(a, b)
    a, b = a - a.mean(), b - b.mean()
    shared, independent = float(np.mean(a * b)), float(np.var(a - b) / 2)
    return {
        "shared share": shared / (shared + independent),
        "correlation": float(np.corrcoef(a, b)[0, 1]),
        "sd shared": float(np.sqrt(max(shared, 0.0))),
        "sd independent": float(np.sqrt(independent)),
        "pairs": len(a),
    }


def agreement_by_window(a: np.ndarray, b: np.ndarray, window: int) -> np.ndarray:
    """Correlation of the two attempts in consecutive windows of `window` steps from the fork."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    out = []
    for start in range(0, len(a) - window + 1, window):
        x, y = _finite_pairs(a[start : start + window], b[start : start + window])
        out.append(float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else float("nan"))
    return np.array(out)


def paired_noise(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Residual RMS of each attempt and of their difference."""
    x, y = _finite_pairs(a, b)
    return {"rms a": float(np.std(x)), "rms b": float(np.std(y)), "rms a - b": float(np.std(x - y))}


def compare(
    a: np.ndarray, b: np.ndarray, kind: str, window: int, block: int, n: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """Variance split with a block-bootstrap interval on the shared share, agreement by window and paired noise."""
    ra, rb = residual(a, kind), residual(b, kind)
    rows = np.isfinite(ra).reshape(len(ra), -1).all(axis=1) & np.isfinite(rb).reshape(len(rb), -1).all(axis=1)
    stacked = np.stack([ra[rows].reshape(rows.sum(), -1), rb[rows].reshape(rows.sum(), -1)], axis=1)
    share = block_bootstrap(
        stacked, min(block, len(stacked)), lambda s: variance_split(s[:, 0], s[:, 1])["shared share"], n, seed
    )
    pooled_a, pooled_b = ra.reshape(len(ra), -1), rb.reshape(len(rb), -1)
    return {
        "residual": kind,
        "split": variance_split(ra, rb),
        "shared share interval": share,
        "agreement by window": agreement_by_window(pooled_a.mean(axis=1), pooled_b.mean(axis=1), window),
        "paired noise": paired_noise(ra, rb),
    }


def self_test() -> None:
    """Check every function on synthetic forks whose shared and state-driven parts are known."""
    rng = np.random.default_rng(0)
    n, fork = 3000, 1000
    data = rng.normal(size=n)
    amplitude = np.zeros((2, n))
    for t in range(1, n):
        kicks = rng.normal(size=2) if t > fork else np.repeat(rng.normal(), 2)
        amplitude[:, t] = 0.995 * amplitude[:, t - 1] + 0.05 * kicks
    state = np.where(np.arange(n) % 2 == 0, 1.0, -1.0) * amplitude
    trend = 3 * np.exp(-np.arange(n) / 2000)
    a = trend + data + state[0]
    b = trend + data + state[1] + 0.01

    steps_a, steps_b = np.arange(n), np.arange(fork, n)
    log_steps = np.concatenate([steps_a, steps_b])
    attempts = split_attempts(log_steps, np.concatenate([a, b[fork:]]))
    assert len(attempts) == 2 and attempts[1][0][0] == fork, [x[0][:2] for x in attempts]
    common, va, vb = align(attempts[0][0], attempts[0][1], attempts[1][0], attempts[1][1], skip=200)
    assert common[0] == fork + 200 and np.array_equal(va, a[fork + 200 :]) and np.array_equal(vb, b[fork + 200 :])
    print(f"split_attempts, align: 2 attempts, {len(common)} common steps from the fork plus 200")

    data_part = variance_split(
        residual(va - state[0, fork + 200 :], "alternation"), residual(vb - state[1, fork + 200 :], "alternation")
    )
    assert data_part["shared share"] > 0.99, data_part
    state_part = variance_split(
        residual(state[0, fork + 200 :], "alternation"), residual(state[1, fork + 200 :], "alternation")
    )
    assert abs(state_part["shared share"]) < 0.3, state_part
    curve = agreement_by_window(residual(state[0, fork:], "alternation"), residual(state[1, fork:], "alternation"), 100)
    assert curve[:3].min() > 0.6 and abs(curve[-10:].mean()) < 0.4, curve
    print(
        f"variance_split: data part shared {data_part['shared share']:.2f}, state-driven oscillation"
        f" {state_part['shared share']:.2f}; its agreement by window {curve[:3].mean():.2f} -> {curve[-10:].mean():.2f}"
    )

    common_part, own = rng.normal(size=20000), 0.5 * rng.normal(size=(2, 20000))
    planted = variance_split(common_part + own[0], common_part + own[1])
    assert abs(planted["sd independent"] - 0.5) < 0.01 and abs(planted["shared share"] - 0.8) < 0.01, planted
    print(f"variance_split: shared sd 1, own sd 0.5 recovered as shared share {planted['shared share']:.3f}")
    noise = paired_noise(residual(va, "detrend:51"), residual(vb, "detrend:51"))
    assert noise["rms a - b"] < 0.5 * noise["rms a"], noise
    result = compare(va, vb, "detrend:51", window=200, block=50, n=200)
    assert (
        0 < result["shared share interval"].low < result["split"]["shared share"] < result["shared share interval"].high
    )
    print(f"paired_noise: difference RMS {noise['rms a - b']:.2f} vs one attempt {noise['rms a']:.2f}")

    checkpoints, units = 12, 400
    unit_data = rng.normal(size=(checkpoints, units))
    curves = [
        np.cumsum(-0.01 + 0.05 * unit_data + 0.01 * rng.normal(size=(checkpoints, units)), axis=0) for _ in range(2)
    ]
    per_unit = variance_split(residual(curves[0], "second-difference"), residual(curves[1], "second-difference"))
    assert per_unit["shared share"] > 0.9, per_unit
    print(f"second differences of per-unit checkpoint curves: shared share {per_unit['shared share']:.2f}")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the requested comparison."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    sub = parser.add_subparsers(dest="command")
    common = json_parent()
    split_cmd = sub.add_parser("split", parents=[common])
    split_cmd.add_argument("steps", help=".npy steps in logging order, attempts concatenated")
    split_cmd.add_argument("values", help=".npy values, same length")
    compare_cmd = sub.add_parser("compare", parents=[common])
    for name in ("a", "a_steps", "b", "b_steps"):
        compare_cmd.add_argument(name, help=f".npy {name.replace('_', ' ')} (values may be steps x units)")
    compare_cmd.add_argument("--residual", default="detrend:51", help="alternation, detrend:W or second-difference")
    compare_cmd.add_argument("--skip", type=int, default=0, help="steps after the fork to drop")
    compare_cmd.add_argument("--window", type=int, default=200, help="window of the agreement curve, in entries")
    compare_cmd.add_argument("--block", type=int, default=50, help="block length of the bootstrap, in entries")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.command is None:
        parser.error("give a command or --self-test")
    if args.command == "split":
        attempts = split_attempts(np.load(args.steps), np.load(args.values))
        results: dict[str, Any] = {
            "attempts": [{"first step": s[0], "last step": s[-1], "entries": len(s)} for s, _ in attempts]
        }
    else:
        common, a, b = align(np.load(args.a_steps), np.load(args.a), np.load(args.b_steps), np.load(args.b), args.skip)
        results = {"common steps": [common[0], common[-1], len(common)]}
        results |= compare(a, b, args.residual, args.window, args.block)
    for name, value in results.items():
        print(f"{name}: {value}")
    write_json(args.json, results)


if __name__ == "__main__":
    main()
