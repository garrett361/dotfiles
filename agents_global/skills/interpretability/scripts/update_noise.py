# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Signal vs noise in one parameter family's optimizer updates, from logged optimizer statistics and checkpoints.

Model: the gradient a family's optimizer consumes is `g[t] = s + n[t]`, a signal `s` constant over the momentum horizon
plus noise `n[t]` with lag-1 correlation `c` (`E<n[t], n[t-1]> = c E|n|^2`, zero beyond), and the momentum buffer is
`m[t] = g[t] + beta m[t-1]` (no dampening; with dampening `1 - beta` the cosines are unchanged, `<m, g> / |g|^2` gains a
factor `1 - beta` and `|m|^2 / |g|^2` a factor `(1 - beta)^2`; with Nesterov, use the statistics of the buffer `m`, not
of the applied direction). With `a = 1 / (1 - beta)`, `b = 1 / (1 - beta^2)` and the signal share `rho = |s|^2 /
E|g|^2`, `predicted(beta, rho, c)` gives the stationary inner-product ratio `<m, g> / |g|^2 = 1 + rho (a - 1) + (1 -
rho) beta c`, the norm ratio `|m|^2 / |g|^2 = rho a^2 + (1 - rho) b (1 + 2 beta c)` and their cosine. Pure noise (`rho =
0`, `c = 0`) gives cosine `1 / sqrt(b)` and norm ratio `b` (`noise_values`). The cosine has no first-order term in `rho`
(`(a^2 / b - 1) / 2 = a - 1`), so it is blind to a small signal; the norm ratio is linear in `rho` with slope `a^2 - b`.
Both depend on `rho` and `c` only through `rho (a - 1) + (1 - rho) beta c`, so a negative `c` (an oscillation) can
cancel a signal in the norm ratio exactly: `masking_lag1(beta, rho)` is the `c` that does. The two statistics carry the
same information: with `X = rho (a - 1) + (1 - rho) beta c`, the norm ratio is `b (1 + 2 X)` and `b cos^2 = (1 + X)^2 /
(1 + 2 X) >= 1`, so the cosine never falls below its noise value under this model and rises for a signal and for
anticorrelated noise alike. A logged cosine below `1 / sqrt(b)` points to measurement noise or a different momentum or
logging convention; the norm ratio rises for a signal and falls for anticorrelated noise.

`signal_share(norm_ratio, beta, lag1_cos=None)` inverts the norm ratio: with the lag-1 cosine of consecutive gradients
`cos(g[t], g[t-1]) = rho + (1 - rho) c` it solves for both, `rho = (R - b (1 + 2 beta lag1_cos)) / (a^2 - b (1 + 2
beta))`; without it, it assumes `c = 0` and the result is only a lower bound when consecutive gradients anticorrelate.
With `dampened=True` the norm ratio is first divided by `(1 - beta)^2`, for buffers `m = (1 - beta) g + beta m` (an Adam
first moment, an interpolating momentum). `noise_scale(rho, batch)` converts `rho` to the simple gradient noise scale of
McCandlish et al. 2018, `B_simple = tr(Sigma) / |G|^2`, through `rho = 1 / (1 + B_simple / batch)`, where `batch` is the
family's effective batch (for a routed expert, the tokens routed to it per step).

`coherence_ratio(updates)` is `|sum_k u[k]|^2 / sum_k |u[k]|^2` over `K` consecutive updates: about `K` for directed
steps, `coherence_null(beta, K) = 1 + (2 / K) sum_{j<K} (K - j) beta^j` for momentum-filtered noise (it tends to `(1 +
beta) / (1 - beta)`; 1 without momentum), below that for oscillating or restored steps.

Across checkpoints of one timeline, `pair_distances(steps, flats)` gives every pair's gap and Frobenius distance,
`displacement_exponent(gaps, distances)` the log-log slope (0.5 random walk, 1 directed, below 0.5 confined),
`consecutive_cosines(steps, flats)` the cosine between consecutive non-overlapping deltas (0 random walk plus
`momentum_overlap_cosine(beta, K) = beta (1 - beta^K)^2 / ((1 - beta)^2 K C_K)` from momentum overlap at a gap of `K`
steps, `C_K = coherence_null(beta, K)`, about `beta b / K` for large `K`; 1 directed; negative restored),
`restoring_time(cos, gap)` inverts it under one restoring timescale `tau` (`cos = -(1 - exp(-gap / tau)) / 2`), and
`restoring_fit(gaps, distances, norm)` fits `D^2 = 2 s (1 - exp(-gap / tau)) |W|^2`, whose `s` is the stationary noise
share of the weight's squared norm (`tau` is reported as infinite and `s` as NaN when the best `tau` exceeds three times
the longest gap, where no restoring is identified; `s` is capped at 1). `displacement_report(steps, flats, beta)` gives
the restoring time from consecutive cosines at the checkpoint gap and at twice it, after subtracting the momentum
overlap when `beta` is given (needed when the gap is not much longer than `1 / (1 - beta)`): a single restoring
timescale predicts the same value from both, so disagreement means the one-timescale model does not hold.

`noise_norm(r0, lrs, wd, update_rms, c)` iterates `r^2[t+1] = (1 - lr wd)^2 r^2[t] + c (update_rms lr)^2`, the weight
RMS of a random walk of fixed-size steps (`update_rms` per unit lr) correlated through momentum (`c = (1 + beta) / (1 -
beta)` for white-noise gradients) under decoupled weight decay; aligned steps instead approach `update_rms / wd`.

`simulate(shape, steps, beta, rho, lag1, ...)` runs the same optimizer on synthetic gradient matrices of known `rho` and
`c` (optionally orthogonalizing each update, Nesterov, weight decay) and returns the weights and logged statistics: the
null for any of the statistics above under the optimizer's own update rule.

The CLI prints `stats` (noise values, `rho` and noise scale from a logged cosine and norm ratio), `displacement` (from
an `.npz` of flattened checkpoints keyed `step_<N>`) and `null` (statistics of a simulated pure-noise run); `--json OUT`
saves them; `--self-test` checks every function on synthetic sequences of known `rho`, `beta` and `c`.

Usage:
  uv run --script update_noise.py stats --beta 0.95 --cos 0.312 --ratio 10.1 [--lag1 -0.05] [--batch 4096] [--dampened]
  uv run --script update_noise.py displacement family.npz [--json out.json]
  uv run --script update_noise.py null --beta 0.95 --shape 64 64 --steps 4000 [--orthogonalize]
  uv run --script update_noise.py --self-test
"""

import argparse
import itertools
from typing import Any

import numpy as np

from bootstrap import json_parent, write_json


def momentum_constants(beta: float) -> tuple[float, float]:
    """a = 1 / (1 - beta), the signal gain, and b = 1 / (1 - beta^2), the noise power gain, of m = g + beta m."""
    return 1 / (1 - beta), 1 / (1 - beta**2)


def predicted(beta: float, rho: float, lag1: float = 0.0) -> dict[str, float]:
    """Stationary <m, g> / |g|^2, |m|^2 / |g|^2 and cos(m, g) for signal share rho and noise lag-1 correlation."""
    a, b = momentum_constants(beta)
    inner = 1 + rho * (a - 1) + (1 - rho) * beta * lag1
    ratio = rho * a**2 + (1 - rho) * b * (1 + 2 * beta * lag1)
    return {"inner ratio": inner, "norm ratio": ratio, "cos": inner / np.sqrt(ratio)}


def noise_values(beta: float) -> dict[str, float]:
    """cos(m, g) and |m|^2 / |g|^2 for independent step-to-step gradients."""
    return predicted(beta, 0.0)


def masking_lag1(beta: float, rho: float) -> float:
    """Noise lag-1 correlation that makes signal share rho look exactly like pure noise."""
    a, _ = momentum_constants(beta)
    return -rho * (a - 1) / ((1 - rho) * beta)


def signal_share(
    norm_ratio: float, beta: float, lag1_cos: float | None = None, dampened: bool = False
) -> dict[str, float]:
    """Signal share from |m|^2 / |g|^2, and the noise lag-1 correlation when cos(g[t], g[t-1]) is given."""
    a, b = momentum_constants(beta)
    if dampened:
        norm_ratio /= (1 - beta) ** 2
    if lag1_cos is None:
        return {"rho": (norm_ratio - b) / (a**2 - b), "lag1": 0.0}
    rho = (norm_ratio - b * (1 + 2 * beta * lag1_cos)) / (a**2 - b * (1 + 2 * beta))
    return {"rho": rho, "lag1": (lag1_cos - rho) / (1 - rho)}


def noise_scale(rho: float, batch: float) -> float:
    """McCandlish et al. 2018 simple noise scale tr(Sigma) / |G|^2 from rho = 1 / (1 + B_simple / batch)."""
    return batch * (1 / rho - 1) if rho > 0 else float("inf")


def coherence_ratio(updates: np.ndarray) -> float:
    """|sum_k u[k]|^2 / sum_k |u[k]|^2 over the first axis of K consecutive updates."""
    flat = np.asarray(updates, dtype=np.float64).reshape(len(updates), -1)
    return float(np.square(flat.sum(axis=0)).sum() / np.square(flat).sum())


def coherence_null(beta: float, k: int) -> float:
    """Expected coherence ratio of K consecutive momentum-filtered white-noise updates."""
    lags = np.arange(1, k)
    return float(1 + 2 / k * np.sum((k - lags) * beta**lags))


def momentum_overlap_cosine(beta: float, k: int) -> float:
    """Cosine of consecutive K-step sums of momentum-filtered white-noise updates."""
    return float(beta * (1 - beta**k) ** 2 / ((1 - beta) ** 2 * k * coherence_null(beta, k)))


def pair_distances(steps: np.ndarray, flats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gap and Frobenius distance of every checkpoint pair (rows of flats, in steps order)."""
    pairs = list(itertools.combinations(range(len(steps)), 2))
    gaps = np.array([steps[j] - steps[i] for i, j in pairs], dtype=np.float64)
    distances = np.array([np.linalg.norm(flats[j] - flats[i]) for i, j in pairs])
    return gaps, distances


def displacement_exponent(gaps: np.ndarray, distances: np.ndarray) -> float:
    """Least-squares slope of log distance on log gap."""
    return float(np.polyfit(np.log(gaps), np.log(distances), 1)[0])


def consecutive_cosines(steps: np.ndarray, flats: np.ndarray) -> np.ndarray:
    """Cosine between each delta and the next one, for checkpoints at equal spacing."""
    if len(set(np.diff(steps).tolist())) != 1:
        raise ValueError(f"consecutive cosines need equally spaced checkpoints, got gaps {np.diff(steps).tolist()}")
    deltas = np.diff(np.asarray(flats, dtype=np.float64), axis=0)
    norms = np.linalg.norm(deltas, axis=1)
    return np.sum(deltas[1:] * deltas[:-1], axis=1) / (norms[1:] * norms[:-1])


def restoring_time(cos: float, gap: float) -> float:
    """Restoring timescale from the consecutive-delta cosine under cos = -(1 - exp(-gap / tau)) / 2."""
    if not -0.5 < cos < 0:
        return float("inf") if cos >= 0 else 0.0
    return float(-gap / np.log(1 + 2 * cos))


def restoring_fit(gaps: np.ndarray, distances: np.ndarray, norm: float) -> dict[str, float]:
    """Least-squares fit of D^2 / |W|^2 = 2 s (1 - exp(-gap / tau)) over a grid of tau."""
    target = np.square(distances / norm)
    best = (np.inf, 0.0, 0.0)
    grid = np.geomspace(gaps.min() / 10, gaps.max() * 100, 400)
    for tau in grid:
        shape = 2 * (1 - np.exp(-gaps / tau))
        share = float(shape @ target / (shape @ shape))
        error = float(np.sum(np.square(target - share * shape)))
        best = min(best, (error, tau, share))
    residual = float(np.sqrt(best[0] / np.sum(target**2)))
    if best[1] > 3 * gaps.max():
        return {"tau": float("inf"), "noise share": float("nan"), "relative residual": residual}
    return {"tau": float(best[1]), "noise share": min(best[2], 1.0), "relative residual": residual}


def noise_norm(r0: float, lrs: np.ndarray, wd: float, update_rms: float, c: float) -> np.ndarray:
    """Weight RMS after each step of a decayed random walk with fixed-size, momentum-correlated steps."""
    r2 = np.empty(len(lrs) + 1)
    r2[0] = r0**2
    for t, lr in enumerate(lrs):
        r2[t + 1] = (1 - lr * wd) ** 2 * r2[t] + c * (update_rms * lr) ** 2
    return np.sqrt(r2)


def orthogonalize(m: np.ndarray) -> np.ndarray:
    """U V^T of a matrix's thin SVD, scaled to unit RMS."""
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    q = u @ vt
    return q / np.sqrt(np.mean(np.square(q)))


def simulate(
    shape: tuple[int, int],
    steps: int,
    beta: float,
    rho: float = 0.0,
    lag1: float = 0.0,
    orthogonal: bool = False,
    nesterov: bool = False,
    lr: float = 1e-3,
    wd: float = 0.0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Weights and logged statistics of momentum on g = s + n with signal share rho and noise lag-1 correlation."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=shape)
    signal *= np.sqrt(rho / np.mean(np.square(signal)))
    theta = 0.0 if lag1 == 0 else (1 - np.sqrt(1 - 4 * lag1**2)) / (2 * lag1)
    previous = rng.normal(size=shape)
    m, w = np.zeros(shape), rng.normal(size=shape) * 0.02
    weights, cos, ratio, grads = [w.copy()], [], [], []
    for _ in range(steps):
        fresh = rng.normal(size=shape)
        noise = (fresh + theta * previous) / np.sqrt(1 + theta**2) * np.sqrt(1 - rho)
        previous = fresh
        g = signal + noise
        m = g + beta * m
        direction = g + beta * m if nesterov else m
        update = orthogonalize(direction) if orthogonal else direction / np.sqrt(np.mean(np.square(direction)))
        w = (1 - lr * wd) * w - lr * update
        weights.append(w.copy())
        cos.append(np.sum(m * g) / np.sqrt(np.sum(m * m) * np.sum(g * g)))
        ratio.append(np.sum(m * m) / np.sum(g * g))
        grads.append(g)
    flat_grads = np.array(grads).reshape(steps, -1)
    norms = np.linalg.norm(flat_grads, axis=1)
    return {
        "weights": np.array(weights),
        "cos": np.array(cos),
        "norm ratio": np.array(ratio),
        "lag1 cos": np.sum(flat_grads[1:] * flat_grads[:-1], axis=1) / (norms[1:] * norms[:-1]),
    }


def displacement_report(steps: np.ndarray, flats: np.ndarray, beta: float | None = None) -> dict[str, Any]:
    """Exponent, restoring fit and consecutive cosines for checkpoints of one family; with beta, the momentum overlap
    is subtracted from each consecutive cosine before it is inverted to a restoring time."""
    gaps, distances = pair_distances(steps, flats)
    report: dict[str, Any] = {
        "checkpoints": len(steps),
        "pairs": len(gaps),
        "exponent": displacement_exponent(gaps, distances),
        "restoring fit": restoring_fit(gaps, distances, float(np.sqrt(np.mean(np.sum(np.square(flats), axis=1))))),
    }
    if len(steps) > 2 and len(set(np.diff(steps).tolist())) == 1:
        span = 3 * (steps[-1] - steps[0])
        for stride, name in ((1, ""), (2, " at twice the gap")):
            if len(steps[::stride]) < 3:
                continue
            gap = int(steps[stride] - steps[0])
            cosine = float(consecutive_cosines(steps[::stride], flats[::stride]).mean())
            overlap = 0.0 if beta is None else momentum_overlap_cosine(beta, gap)
            tau = restoring_time(cosine - overlap, float(gap))
            report[f"consecutive cosine{name}"] = cosine
            report[f"restoring time from cosine{name}"] = tau if tau <= span else float("inf")
    return report


def self_test() -> None:
    """Check every estimator on synthetic signal-plus-noise sequences of known rho, beta and lag-1 correlation."""
    beta = 0.9
    a, b = momentum_constants(beta)
    for rho, lag1 in ((0.0, 0.0), (0.05, 0.0), (0.0, -0.3), (0.05, -0.2)):
        run = simulate((48, 48), 3000, beta, rho, lag1, seed=1)
        expected = predicted(beta, rho, lag1)
        burn = slice(200, None)
        assert abs(run["norm ratio"][burn].mean() / expected["norm ratio"] - 1) < 0.03, (rho, lag1, expected)
        assert abs(run["cos"][burn].mean() - expected["cos"]) < 0.01, (rho, lag1, expected)
        measured_lag1 = float(run["lag1 cos"][burn].mean())
        assert abs(measured_lag1 - (rho + (1 - rho) * lag1)) < 0.01, (rho, lag1, measured_lag1)
        solved = signal_share(float(run["norm ratio"][burn].mean()), beta, measured_lag1)
        assert abs(solved["rho"] - rho) < 0.01 and abs(solved["lag1"] - lag1) < 0.03, (rho, lag1, solved)
    print(f"predicted ratios and cosines match simulated momentum at beta {beta}; rho and lag-1 recovered jointly")

    first_order = (a**2 / b - 1) / 2
    assert abs(first_order - (a - 1)) < 1e-12
    small = predicted(beta, 0.01)
    cos_change, ratio_change = small["cos"] / noise_values(beta)["cos"] - 1, small["norm ratio"] / b - 1
    assert 0 < cos_change < 0.05 * ratio_change, (cos_change, ratio_change)
    print(
        f"rho 0.01: cosine moves {cos_change:+.1%}, norm ratio {ratio_change:+.1%} (no first-order term in the cosine)"
    )
    anticorrelated = predicted(beta, 0.0, -0.3)
    assert anticorrelated["cos"] > noise_values(beta)["cos"] and anticorrelated["norm ratio"] < b, anticorrelated
    for x in np.linspace(-0.45, 2, 50):
        assert predicted(beta, 0.0, x / beta)["cos"] >= noise_values(beta)["cos"] - 1e-12
    dampened = signal_share((1 - beta) ** 2 * predicted(beta, 0.05)["norm ratio"], beta, dampened=True)
    assert abs(dampened["rho"] - 0.05) < 1e-12, dampened
    masked = predicted(beta, 0.02, masking_lag1(beta, 0.02))
    assert abs(masked["norm ratio"] - b) < 1e-9 and abs(masked["cos"] - noise_values(beta)["cos"]) < 1e-9
    assert signal_share(masked["norm ratio"], beta)["rho"] < 1e-9
    print(f"lag-1 correlation {masking_lag1(beta, 0.02):.3f} hides rho 0.02 completely when lag1_cos is not used")
    assert abs(noise_scale(0.2, 1000) - 4000) < 1e-9

    rng = np.random.default_rng(0)
    noise_run = simulate((32, 32), 4000, beta, seed=2)
    updates = np.diff(noise_run["weights"], axis=0)
    k = 400
    ratios = [coherence_ratio(updates[i : i + k]) for i in range(0, len(updates) - k + 1, k)]
    assert abs(np.mean(ratios) / coherence_null(beta, k) - 1) < 0.15, (np.mean(ratios), coherence_null(beta, k))
    assert abs(coherence_ratio(np.ones((k, 5))) - k) < 1e-9 and coherence_null(0.0, k) == 1
    lag = np.abs(np.subtract.outer(np.arange(20), np.arange(20)))
    autocov = beta**lag
    assert (
        abs(coherence_null(beta, 10) - autocov[:10, :10].sum() / 10) < 1e-12
        and abs(coherence_null(0.9, 10) - 7.276) < 1e-3
    )
    overlap = autocov[:10, 10:].sum() / autocov[:10, :10].sum()
    assert abs(momentum_overlap_cosine(beta, 10) - overlap) < 1e-12
    print(f"coherence ratio over {k} noise updates {np.mean(ratios):.1f} vs null {coherence_null(beta, k):.1f}")

    steps = np.arange(0, 3001, 250)
    walk = np.cumsum(rng.normal(size=(3001, 2000)), axis=0)[steps]
    drift = np.outer(steps, rng.normal(size=2000)) + 0.01 * walk
    walk_fit = restoring_fit(*pair_distances(steps, walk), float(np.linalg.norm(walk[-1])))
    assert walk_fit["tau"] == float("inf") and np.isnan(walk_fit["noise share"]), walk_fit
    tau = 800.0
    restored = np.zeros((3001, 2000))
    restored[0] = rng.normal(size=2000) / np.sqrt(1 - np.exp(-2 / tau))
    for t in range(1, 3001):
        restored[t] = np.exp(-1 / tau) * restored[t - 1] + rng.normal(size=2000)
    restored = restored[steps]
    exponents = {
        name: displacement_exponent(*pair_distances(steps, x)) for name, x in (("walk", walk), ("drift", drift))
    }
    assert abs(exponents["walk"] - 0.5) < 0.05 and abs(exponents["drift"] - 1) < 0.05, exponents
    fit = restoring_fit(*pair_distances(steps, restored), float(np.linalg.norm(restored[-1])))
    assert abs(fit["tau"] / tau - 1) < 0.2 and displacement_exponent(*pair_distances(steps, restored)) < 0.4, fit
    cos_tau = restoring_time(float(consecutive_cosines(steps, restored).mean()), 250)
    assert abs(cos_tau / tau - 1) < 0.25 and abs(consecutive_cosines(steps, walk).mean()) < 0.05, cos_tau
    momentum_tau, momentum_beta = 200.0, 0.95
    kicks = np.zeros(2000)
    pulled = np.zeros((4001, 2000))
    for t in range(1, 4001):
        kicks = momentum_beta * kicks + rng.normal(size=2000)
        pulled[t] = np.exp(-1 / momentum_tau) * pulled[t - 1] + kicks
    close = np.arange(1000, 4001, 50)
    corrected = displacement_report(close, pulled[close], beta=momentum_beta)
    ratio = corrected["restoring time from cosine at twice the gap"] / corrected["restoring time from cosine"]
    assert abs(ratio - 1) < 0.35, corrected
    report = displacement_report(steps, restored)
    one_timescale = report["restoring time from cosine at twice the gap"] / report["restoring time from cosine"]
    assert abs(one_timescale - 1) < 0.3, report
    print(
        f"exponents: walk {exponents['walk']:.2f}, drift {exponents['drift']:.2f}; restored walk tau {tau:.0f}"
        f" recovered as {fit['tau']:.0f} (distance fit) and {cos_tau:.0f} (consecutive cosines)"
    )

    lr, wd, steps_n = 1e-2, 0.1, 6000
    decayed = simulate((64, 64), steps_n, beta, lr=lr, wd=wd, seed=3)
    rms = np.sqrt(np.mean(np.square(decayed["weights"].reshape(steps_n + 1, -1)), axis=1))
    model = noise_norm(rms[0], np.full(steps_n, lr), wd, 1.0, (1 + beta) / (1 - beta))
    assert abs(rms[-1] / model[-1] - 1) < 0.1, (rms[-1], model[-1])
    print(f"noise_norm: decayed momentum walk RMS {rms[-1]:.3f} vs model {model[-1]:.3f} (aligned steps: {1 / wd:.0f})")

    orth = simulate((32, 32), 1500, beta, orthogonal=True, seed=4)
    flats = orth["weights"][::100].reshape(-1, 32 * 32)
    report = displacement_report(np.arange(0, 1501, 100), flats)
    assert 0.4 < report["exponent"] < 0.6, report
    print(f"orthogonalized pure-noise updates: displacement exponent {report['exponent']:.2f}")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the requested statistics."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    sub = parser.add_subparsers(dest="command")
    common = json_parent()
    stats_cmd = sub.add_parser("stats", parents=[common])
    stats_cmd.add_argument("--beta", type=float, required=True, help="momentum coefficient of m = g + beta m")
    stats_cmd.add_argument("--cos", type=float, help="logged mean cos(m, g)")
    stats_cmd.add_argument("--ratio", type=float, help="logged mean |m|^2 / |g|^2")
    stats_cmd.add_argument("--lag1", type=float, help="mean cos(g[t], g[t-1]) of consecutive gradients")
    stats_cmd.add_argument("--batch", type=float, help="the family's effective batch per step, for the noise scale")
    stats_cmd.add_argument("--dampened", action="store_true", help="the buffer is m = (1 - beta) g + beta m")
    disp_cmd = sub.add_parser("displacement", parents=[common])
    disp_cmd.add_argument("checkpoints", help=".npz of flattened weights of one family, keyed step_<N>")
    disp_cmd.add_argument("--beta", type=float, help="momentum coefficient, to remove its overlap from the cosines")
    null_cmd = sub.add_parser("null", parents=[common])
    null_cmd.add_argument("--beta", type=float, required=True)
    null_cmd.add_argument("--shape", type=int, nargs=2, default=(64, 64))
    null_cmd.add_argument("--steps", type=int, default=4000)
    null_cmd.add_argument("--every", type=int, default=250, help="checkpoint spacing for the displacement statistics")
    null_cmd.add_argument("--orthogonalize", action="store_true")
    null_cmd.add_argument("--nesterov", action="store_true")
    null_cmd.add_argument("--lr", type=float, default=1e-3)
    null_cmd.add_argument("--wd", type=float, default=0.0)
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.command is None:
        parser.error("give a command or --self-test")
    results: dict[str, Any]
    if args.command == "stats":
        results = {"beta": args.beta, "noise": noise_values(args.beta)}
        noise = results["noise"]
        ratio_noise = noise["norm ratio"] * ((1 - args.beta) ** 2 if args.dampened else 1)
        print(f"pure noise at beta {args.beta}: cos {noise['cos']:.4f}, logged norm ratio {ratio_noise:.4g}")
        if args.ratio is not None:
            results["signal"] = signal_share(args.ratio, args.beta, args.lag1, args.dampened)
            note = (
                "" if args.lag1 is not None else " (assumes uncorrelated noise: a lower bound if gradients alternate)"
            )
            print(f"rho {results['signal']['rho']:.4g}, noise lag-1 {results['signal']['lag1']:.3g}{note}")
            if args.batch is not None:
                results["noise scale"] = noise_scale(results["signal"]["rho"], args.batch)
                print(f"simple noise scale tr(Sigma) / |G|^2: {results['noise scale']:.4g} (batch {args.batch:g})")
            fit = predicted(args.beta, max(results["signal"]["rho"], 0.0), results["signal"]["lag1"])
            results["predicted cos"] = fit["cos"]
            print(
                f"cosine predicted from that fit {fit['cos']:.4f}"
                + ("" if args.cos is None else f", logged {args.cos:.4f}")
            )
        results["logged cos"] = args.cos
    elif args.command == "displacement":
        with np.load(args.checkpoints) as archive:
            keyed = sorted((int(name.removeprefix("step_")), archive[name].ravel()) for name in archive.files)
        steps, flats = np.array([s for s, _ in keyed]), np.stack([f for _, f in keyed])
        results = displacement_report(steps, flats, args.beta)
        for name, value in results.items():
            print(f"{name}: {value}")
    else:
        run = simulate(
            tuple(args.shape), args.steps, args.beta, 0.0, 0.0, args.orthogonalize, args.nesterov, args.lr, args.wd
        )
        flats = run["weights"][:: args.every].reshape(-1, int(np.prod(args.shape)))
        results = {"cos": float(run["cos"][200:].mean()), "norm ratio": float(run["norm ratio"][200:].mean())}
        results |= displacement_report(np.arange(0, args.steps + 1, args.every), flats)
        updates = np.diff(run["weights"], axis=0)
        results["coherence ratio"] = {k: coherence_ratio(updates[-k:]) for k in (10, 100, 1000) if k <= args.steps}
        for name, value in results.items():
            print(f"{name}: {value}")
    write_json(args.json, results)


if __name__ == "__main__":
    main()
