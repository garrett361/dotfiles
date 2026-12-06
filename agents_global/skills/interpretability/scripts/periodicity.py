# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Periodic oscillations in a logged training series: statistics, an order-destroying null, phase and cadence checks.

`alternation_residual(x)` is `x[t] - (x[t-1] + x[t+1]) / 2`, which removes any trend smooth over three steps and keeps a
period-2 alternation; `detrend(x, window)` subtracts a centered moving average of `window` steps (several periods long)
for longer periods. `diff_autocorr(x)` is the lag-1 autocorrelation of first differences: -0.5 when the values are white
noise around a smooth trend, near 0 for a random walk, -1 for a pure up-down alternation. `power_ratio(x, period)` is
the periodogram power at frequency `1 / period` over the median periodogram power at neighbouring frequencies (0.05 to
0.15 cycles per step away); the target power comes from an exact discrete Fourier transform, so periods that do not fall
on a bin are allowed.

`within_block_null(x, stat, block)` recomputes `stat` on copies of `x` whose values are permuted within non-overlapping
blocks of `block` steps: it keeps the slow trend and the marginal distribution and destroys step order. A
moving-block bootstrap is the wrong null for a short period, since every block keeps the oscillation inside it.

`parity_amplitudes(r, steps, window)` gives, per non-overlapping window, the mean of `(-1)^step r` for a period-2
residual `r`; `phase_summary(amplitudes)` gives the share of windows with a positive amplitude and the share of sign
flips between consecutive windows. A phase locked to step parity (share near 0 or 1, no flips) points to a
deterministic every-other-step artifact (logging, data interleaving); a wandering phase (flips in about half the
windows) to a free-running dynamic. `local_phase(r, half)` is the oscillation's phase at each step, `s[t] = mean_{|j|
<= half} (-1)^j r[t + j]`, which has the sign of the alternation at `t`.

`carrier_correlation(phase, phase_steps, values, value_steps, offsets)` finds which sparsely logged quantities carry an
oscillation seen in an every-step series: the correlation of each quantity's detrended values with `phase` at its logged
steps, and correlations at the given far offsets (beyond the phase's coherence time) as the null. Reading the phase one
step later flips every correlation's sign automatically (the phase is an alternating filter), so it is no check; use the
far-offset null and a bystander quantity expected not to carry the oscillation. `cadence(steps, period)` gives a
metric's logging stride and how many of its samples fall on each residue modulo `period`; a stride that the period
divides sees one phase only.

The CLI `scan` prints the statistics, nulls and cadence of one series, and the phase summary only when a statistic falls
outside its null; `carrier` prints the carrier correlations of the columns of a sparse array; `--json OUT` saves them;
`--self-test` checks every function on synthetic series with a planted oscillation.

Usage:
  uv run --script periodicity.py scan SERIES.npy --steps STEPS.npy [--period 2] [--block 10] [--window 200]
  uv run --script periodicity.py carrier DENSE.npy DENSE_STEPS.npy SPARSE.npy SPARSE_STEPS.npy [--half 10]
  uv run --script periodicity.py --self-test
"""

import argparse
from collections.abc import Callable
from typing import Any

import numpy as np

from bootstrap import json_parent, write_json


def alternation_residual(x: np.ndarray) -> np.ndarray:
    """x[t] minus the mean of its two neighbours (NaN at the ends): the period-2 part with smooth trends removed."""
    x = np.asarray(x, dtype=np.float64)
    r = np.full(len(x), np.nan)
    r[1:-1] = x[1:-1] - 0.5 * (x[:-2] + x[2:])
    return r


def detrend(x: np.ndarray, window: int) -> np.ndarray:
    """x minus its centered moving average over an odd window (NaN where the window does not fit)."""
    if window % 2 == 0:
        raise ValueError(f"window {window} must be odd to be centered")
    x = np.asarray(x, dtype=np.float64)
    out = np.full(len(x), np.nan)
    half = window // 2
    out[half : len(x) - half] = x[half : len(x) - half] - np.convolve(x, np.ones(window) / window, mode="valid")
    return out


def diff_autocorr(x: np.ndarray) -> float:
    """Lag-1 autocorrelation of the finite first differences."""
    d = np.diff(np.asarray(x, dtype=np.float64))
    d = d[np.isfinite(d)] - np.nanmean(d)
    return float(np.sum(d[1:] * d[:-1]) / np.sum(d * d))


def dft_power(x: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Periodogram power |sum_t x[t] exp(-2 pi i f t)|^2 / n at the given frequencies (cycles per step)."""
    t = np.arange(len(x))
    return np.abs(np.exp(-2j * np.pi * np.outer(freqs, t)) @ x) ** 2 / len(x)


def power_ratio(x: np.ndarray, period: float, near: float = 0.05, far: float = 0.15) -> float:
    """Power at 1 / period over the median power at frequencies between near and far cycles per step away."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)] - np.nanmean(x)
    f0 = 1 / period
    grid = np.fft.rfftfreq(len(x))
    power = np.abs(np.fft.rfft(x)) ** 2 / len(x)
    neighbours = (np.abs(grid - f0) >= near) & (np.abs(grid - f0) <= far) & (grid > 0)
    return float(dft_power(x, np.array([f0]))[0] / np.median(power[neighbours]))


def within_block_null(
    x: np.ndarray, stat: Callable[[np.ndarray], float], block: int, n: int = 200, seed: int = 0
) -> np.ndarray:
    """stat on copies of x with values permuted within non-overlapping blocks (a partial last block is kept)."""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    full = len(x) // block * block
    out = np.empty(n)
    for i in range(n):
        y = x.copy()
        head = y[:full].reshape(-1, block)
        y[:full] = rng.permuted(head, axis=1).ravel()
        out[i] = stat(y)
    return out


def parity_amplitudes(r: np.ndarray, steps: np.ndarray, window: int) -> np.ndarray:
    """Mean of (-1)^step r over each non-overlapping window of `window` entries."""
    signed = np.where(np.asarray(steps) % 2 == 0, 1.0, -1.0) * np.asarray(r, dtype=np.float64)
    full = len(signed) // window * window
    return np.nanmean(signed[:full].reshape(-1, window), axis=1)


def phase_summary(amplitudes: np.ndarray) -> dict[str, float]:
    """Share of windows with a positive parity-signed amplitude and share of sign flips between consecutive windows."""
    signs = np.sign(amplitudes)
    return {"positive share": float(np.mean(signs > 0)), "flip share": float(np.mean(signs[1:] != signs[:-1]))}


def local_phase(r: np.ndarray, half: int) -> np.ndarray:
    """s[t] = mean over |j| <= half of (-1)^j r[t + j]: the alternation's signed amplitude at each step."""
    r = np.asarray(r, dtype=np.float64)
    kernel = np.where(np.arange(-half, half + 1) % 2 == 0, 1.0, -1.0) / (2 * half + 1)
    filled = np.nan_to_num(r)
    out = np.full(len(r), np.nan)
    out[half : len(r) - half] = np.correlate(filled, kernel, mode="valid")
    return out


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation over entries finite in both."""
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan")


def carrier_correlation(
    phase: np.ndarray,
    phase_steps: np.ndarray,
    values: np.ndarray,
    value_steps: np.ndarray,
    offsets: np.ndarray,
    trend: int = 9,
) -> dict[str, np.ndarray]:
    """Correlation of each detrended column of values with the phase at its steps, and at far offsets as the null."""
    lookup = dict(zip(np.asarray(phase_steps).tolist(), np.asarray(phase, dtype=np.float64).tolist()))
    columns = np.asarray(values, dtype=np.float64).reshape(len(value_steps), -1)
    detrended = np.stack([detrend(columns[:, c], trend) for c in range(columns.shape[1])], axis=1)

    def at(offset: int) -> np.ndarray:
        phase_at = np.array([lookup.get(s + offset, np.nan) for s in np.asarray(value_steps).tolist()])
        return np.array([_corr(detrended[:, c], phase_at) for c in range(columns.shape[1])])

    return {"corr": at(0), "null": np.stack([at(int(o)) for o in offsets])}


def cadence(steps: np.ndarray, period: int = 2) -> dict[str, Any]:
    """Logging stride (gcd of step differences) and sample counts per residue modulo period."""
    steps = np.asarray(steps, dtype=np.int64)
    residues = np.bincount(steps % period, minlength=period)
    return {
        "stride": int(np.gcd.reduce(np.diff(steps))),
        "samples per residue": residues,
        "one phase": bool((residues > 0).sum() == 1),
    }


def scan(x: np.ndarray, steps: np.ndarray, period: int, block: int, window: int, trend: int, n: int) -> dict[str, Any]:
    """Statistics, within-block nulls, phase summary and cadence of one series."""

    def residual(y: np.ndarray) -> np.ndarray:
        return alternation_residual(y) if period == 2 else detrend(y, trend)

    stats: dict[str, Callable[[np.ndarray], float]] = {"power ratio": lambda y: power_ratio(residual(y), period)}
    if period == 2:
        stats["diff autocorr"] = diff_autocorr
    results: dict[str, Any] = {"period": period, "steps": len(x), "cadence": cadence(steps, period)}
    for name, stat in stats.items():
        null = within_block_null(x, stat, block, n)
        results[name] = {
            "observed": stat(x),
            "null 2.5%": np.quantile(null, 0.025),
            "null 97.5%": np.quantile(null, 0.975),
        }
    rejected = results["power ratio"]["observed"] > results["power ratio"]["null 97.5%"]
    if period == 2:
        rejected |= results["diff autocorr"]["observed"] < results["diff autocorr"]["null 2.5%"]
    results["oscillation beyond null"] = bool(rejected)
    if period == 2 and rejected:
        results["phase"] = phase_summary(parity_amplitudes(residual(x), steps, window))
    return results


def self_test() -> None:
    """Check every function on synthetic series with a planted period-2 oscillation of wandering or locked phase."""
    rng = np.random.default_rng(0)
    n = 20000
    steps = np.arange(n)
    trend = 5 * np.exp(-steps / 5000)
    sign = np.repeat(rng.choice([-1.0, 1.0], size=n // 300 + 1), 300)[:n]
    wandering = sign * np.where(steps % 2 == 0, 1.0, -1.0)
    x = trend + 0.3 * wandering + 0.1 * rng.normal(size=n)
    white = trend + 0.1 * rng.normal(size=n)
    assert abs(diff_autocorr(white) + 0.5) < 0.03 and diff_autocorr(x) < -0.9, (diff_autocorr(white), diff_autocorr(x))
    assert power_ratio(alternation_residual(x), 2) > 50 and power_ratio(alternation_residual(white), 2) < 3
    print(
        f"diff autocorr: white {diff_autocorr(white):.2f}, planted {diff_autocorr(x):.2f}; power ratio of the planted"
        f" series {power_ratio(alternation_residual(x), 2):.0f}"
    )

    null = within_block_null(x, diff_autocorr, block=10, n=50)
    assert abs(null.mean() + 0.5) < 0.05 and null.min() > diff_autocorr(x), null.mean()
    starts = rng.integers(0, n - 10, size=n // 10)
    moving_block = np.concatenate([(x - trend)[s : s + 10] for s in starts])
    assert diff_autocorr(moving_block) < -0.8, diff_autocorr(moving_block)
    print(
        f"within-block null {null.mean():.2f} destroys the alternation; a moving-block resample keeps it"
        f" ({diff_autocorr(moving_block):.2f})"
    )

    r = alternation_residual(x)
    free = phase_summary(parity_amplitudes(r, steps, 200))
    locked = phase_summary(
        parity_amplitudes(alternation_residual(trend + 0.3 * np.where(steps % 2 == 0, 1, -1)), steps, 200)
    )
    assert (
        0.15 < free["flip share"]
        and 0.2 < free["positive share"] < 0.8
        and locked["positive share"] == 1
        and locked["flip share"] == 0
    ), (
        free,
        locked,
    )
    print(f"phase: wandering oscillation flips in {free['flip share']:.0%} of windows, locked one in 0%")

    phase = local_phase(r, 10)
    sparse_steps = steps[200:-200:100]
    carrier = 2 + 0.5 * phase[sparse_steps] + 0.1 * rng.normal(size=len(sparse_steps))
    bystander = 2 + 0.1 * rng.normal(size=len(sparse_steps))
    found = carrier_correlation(
        phase, steps, np.stack([carrier, bystander], 1), sparse_steps, np.arange(1000, 3000, 200)
    )
    assert found["corr"][0] > 0.5 and abs(found["corr"][1]) < 0.3, found
    assert np.abs(found["null"]).max() < found["corr"][0] / 2, found["null"]
    print(
        f"carrier correlation {found['corr'][0]:.2f}, bystander"
        f" {found['corr'][1]:.2f}, null max |r| {np.abs(found['null']).max():.2f}"
    )

    sampled = cadence(sparse_steps)
    assert sampled["stride"] == 100 and sampled["one phase"]
    assert diff_autocorr(x[sparse_steps]) > -0.7
    print(
        f"cadence: stride 100 sees one parity; the sampled series' diff autocorr is"
        f" {diff_autocorr(x[sparse_steps]):.2f}"
    )

    period = 7
    seven = trend + 0.2 * np.sin(2 * np.pi * steps / period) + 0.1 * rng.normal(size=n)
    assert power_ratio(detrend(seven, 71), period) > 50 and power_ratio(detrend(white, 71), period) < 5
    results = scan(x, steps, 2, 10, 200, 51, 20)
    assert results["diff autocorr"]["observed"] < results["diff autocorr"]["null 2.5%"]
    assert results["power ratio"]["observed"] > results["power ratio"]["null 97.5%"] and "phase" in results
    assert "phase" not in scan(white, steps, 2, 10, 200, 51, 20)
    print("power_ratio finds a period-7 sine off the frequency grid; scan puts both statistics outside their nulls")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the requested scan."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    sub = parser.add_subparsers(dest="command")
    common = json_parent()
    scan_cmd = sub.add_parser("scan", parents=[common])
    scan_cmd.add_argument("series", help=".npy file, one value per logged step")
    scan_cmd.add_argument("--steps", required=True, help=".npy file of the step of each value (deduplicated, sorted)")
    scan_cmd.add_argument("--period", type=int, default=2)
    scan_cmd.add_argument("--block", type=int, default=10, help="permutation block for the null, a few periods")
    scan_cmd.add_argument("--window", type=int, default=200, help="window of the parity phase check, in steps")
    scan_cmd.add_argument("--trend", type=int, default=51, help="odd moving-average window for periods above 2")
    scan_cmd.add_argument("--n", type=int, default=200, help="null draws")
    carrier_cmd = sub.add_parser("carrier", parents=[common])
    carrier_cmd.add_argument("dense", help=".npy every-step series that shows the oscillation")
    carrier_cmd.add_argument("dense_steps", help=".npy steps of DENSE (consecutive)")
    carrier_cmd.add_argument("sparse", help=".npy sparsely logged quantities, steps x quantities")
    carrier_cmd.add_argument("sparse_steps", help=".npy steps of SPARSE")
    carrier_cmd.add_argument("--half", type=int, default=10, help="half-width of the local phase window")
    carrier_cmd.add_argument("--offsets", type=int, nargs="+", default=list(range(200, 2001, 200)))
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.command is None:
        parser.error("give a command or --self-test")
    if args.command == "scan":
        x, steps = np.load(args.series).astype(np.float64), np.load(args.steps)
        if np.any(np.diff(steps) != 1):
            raise ValueError("scan needs one value per consecutive step: dedupe and check the cadence first")
        results = scan(x, steps, args.period, args.block, args.window, args.trend, args.n)
    else:
        dense, dense_steps = np.load(args.dense).astype(np.float64), np.load(args.dense_steps)
        phase = local_phase(alternation_residual(dense), args.half)
        sparse_steps = np.load(args.sparse_steps)
        results = carrier_correlation(phase, dense_steps, np.load(args.sparse), sparse_steps, np.array(args.offsets))
        results = {"cadence": cadence(sparse_steps), **results, "null sd": np.nanstd(results["null"], axis=0)}
    for name, value in results.items():
        print(f"{name}: {value}")
    write_json(args.json, results)


if __name__ == "__main__":
    main()
