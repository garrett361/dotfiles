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

The model-free form of the same statistic is the momentum-weighted lag correlation `S = sum_{k>=1} beta^k rho_k` of
steady gradients with lag-k correlation `rho_k = E<g[t], g[t-k]> / E|g|^2`: `|m|^2 / |g|^2 = (1 + 2 S) ratio_noise`,
with `ratio_noise = noise_ratio(beta, buffer)` (`1 / (1 - beta^2)` for `buffer="heavy_ball"`, `m = beta m + g`, and `(1
- beta) / (1 + beta)` for `buffer="ema"`, `m = beta m + (1 - beta) g`), and `cos(m, g) = cos_from_s(S, beta) = sqrt(1 -
beta^2) (1 + S) / sqrt(1 + 2 S)` (the signal-plus-noise model above is `S = rho (a - 1) + (1 - rho) beta c`).
`s_from_ratio(ratio, beta, buffer)` inverts the ratio; `lag_corr_from_ratio(ratio, beta, buffer)` gives the per-reading
`lag_corr = ln(ratio / ratio_noise) / ln((1 + beta) / (1 - beta))`, which is +1 for identical gradients, 0 for
independent ones and -1 for perfect alternation (`lag_corr_from_s` from `S`). The ratio of expectations is what the
identity holds for, so `pooled_lag_corr(m_sq, g_sq, beta, buffer)` takes it as `sum m_sq / sum g_sq` over a window's
readings and one group's tensors (one named parameter across layers), and raises unless those tensors share one beta and
one buffer (either may be given per tensor); the mean of per-reading values is biased whenever per-step gradient norms
fluctuate.
`pullback_cos(m_norm, g_norm, cos, beta, buffer)` gives the pull-back cosine `cos(m[t-1], g[t])` per reading from the
logged `|m[t]|`, `|g[t]|` and `cos(m[t], g[t])`, through `beta m[t-1] = m[t] - c g[t]` (`c = 1` heavy ball, `1 - beta`
EMA; `buffer_gain(beta, buffer)` returns `c`): `(q cos - c) / sqrt(q^2 - 2 c q cos + c^2)` with `q = |m[t]| / |g[t]|`.
Its expectation over steady statistics has the sign of `S`, and `E[m[t-1] . g[t]] = 0` for uncorrelated gradients of
any sizes.
`s_direct(grads, beta, max_lag)` sums `beta^k rho_k` directly from a gradient sequence. `gradient_stream(steps, dim,
lag1, growth)` draws an AR(1) gradient stream with lag-k correlation `lag1^k` (1 identical, 0 independent, -1
alternating; `S = beta lag1 / (1 - beta lag1)`) whose norm changes by a factor `exp(growth)` per step, and
`momentum_ratios(grads, beta, buffer)` runs the buffer over it and returns each step's ratio and cosine.
`displacement_null_exponent(beta, lag1, lag2)` is the two-lag displacement exponent of linear momentum on independent
gradients, `0.5 ln(T2 C_T2 / (T1 C_T1)) / ln(T2 / T1)` with `C_T = coherence_null(beta, T)`: above 0.5 until both lags
are many times `1 / (1 - beta)`.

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

`two_batch_noise(small_sq, small_tokens, big_sq)` estimates `|G|^2` and `tr(Sigma)` per reading from the squared norms
of `n` small batches' per-token mean gradients (last axis, `b_i` tokens each, 0 for a batch without tokens) and of their
token-weighted mean over `B = sum b_i` tokens: with `E|g_b|^2 = |G|^2 + tr(Sigma) / b`, `tr(Sigma) = (mean_i |g_i|^2 -
|g_B|^2) / (mean_i 1 / b_i - 1 / B)` and `|G|^2 = |g_B|^2 - tr(Sigma) / B` (McCandlish et al. 2018, App. A).
Readings with fewer than two small batches holding tokens are NaN. `pooled_noise_scale(grad_sq, trace)` is `B_simple =
sum tr(Sigma) / sum |G|^2` over readings and rows.
`pair_distance_shares(grads, tokens)` gives each pair of small batches' pooled `|g_i - g_j|^2 / (1 / b_i + 1 / b_j)`
over its mean across pairs (every token count positive): about 1 for every pair when the small batches are random
samples of the data.

`simulate(shape, steps, beta, rho, lag1, ...)` runs the same optimizer on synthetic gradient matrices of known `rho` and
`c` (optionally orthogonalizing each update, Nesterov, weight decay) and returns the weights and logged statistics: the
null for any of the statistics above under the optimizer's own update rule.

The CLI prints `stats` (noise values, `rho` and noise scale from a logged cosine and norm ratio), `lagcorr` (the pooled
lag correlation of one group's squared norms in an `.npz` with arrays `m_sq` and `g_sq` of shape `(readings,)` or
`(readings, tensors)`, or the mean per-reading value of logged ratios, with a block bootstrap interval), `noisescale`
(the pooled `B_simple` of an `.npz` with `small_sq` and `small_tokens` of shape `(readings, [rows,] n)` and `big_sq` of
shape `(readings, [rows])`, with a block bootstrap interval), `displacement`
(from an `.npz` of flattened checkpoints keyed `step_<N>`) and `null` (statistics of a simulated pure-noise run);
`--json OUT` saves them; `--self-test` checks every function on synthetic sequences of known `rho`, `beta` and `c`.

Usage:
  uv run --script update_noise.py stats --beta 0.95 --cos 0.312 --ratio 10.1 [--lag1 -0.05] [--batch 4096] [--dampened]
  uv run --script update_noise.py lagcorr --beta 0.95 (--norms norms.npz | --ratio 9.6 10.4 ...) [--every 1]
  uv run --script update_noise.py noisescale sums.npz [--block 10]
  uv run --script update_noise.py displacement family.npz [--json out.json]
  uv run --script update_noise.py null --beta 0.95 --shape 64 64 --steps 4000 [--orthogonalize]
  uv run --script update_noise.py --self-test
"""

import argparse
import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from bootstrap import block_bootstrap, json_parent, write_json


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


def noise_ratio(beta: float, buffer: str = "heavy_ball") -> float:
    """|m|^2 / |g|^2 of independent gradients: for m = beta m + g ("heavy_ball"), m = beta m + (1 - beta) g ("ema")."""
    if buffer == "heavy_ball":
        return 1 / (1 - beta**2)
    if buffer == "ema":
        return (1 - beta) / (1 + beta)
    raise ValueError(f"buffer must be 'heavy_ball' or 'ema', got {buffer!r}")


def s_from_ratio(ratio: np.ndarray | float, beta: float, buffer: str = "heavy_ball") -> np.ndarray:
    """Momentum-weighted lag correlation S = sum_{k>=1} beta^k rho_k from |m|^2 / |g|^2 = (1 + 2 S) ratio_noise."""
    return (np.asarray(ratio, dtype=np.float64) / noise_ratio(beta, buffer) - 1) / 2


def lag_corr_from_s(s: np.ndarray | float, beta: float) -> np.ndarray:
    """ln(1 + 2 S) / ln((1 + beta) / (1 - beta)): +1 identical, 0 independent, -1 alternating gradients."""
    return np.log1p(2 * np.asarray(s, dtype=np.float64)) / np.log((1 + beta) / (1 - beta))


def lag_corr_from_ratio(ratio: np.ndarray | float, beta: float, buffer: str = "heavy_ball") -> np.ndarray:
    """Per-reading lag correlation ln(ratio / ratio_noise) / ln((1 + beta) / (1 - beta)) from |m|^2 / |g|^2."""
    return np.log(np.asarray(ratio, dtype=np.float64) / noise_ratio(beta, buffer)) / np.log((1 + beta) / (1 - beta))


def pooled_lag_corr(
    m_sq: np.ndarray, g_sq: np.ndarray, beta: float | Sequence[float], buffer: str | Sequence[str] = "heavy_ball"
) -> float:
    """Lag correlation from sum m_sq / sum g_sq over one group's (readings,) or (readings, tensors) norms."""
    m_sq, g_sq = np.asarray(m_sq, dtype=np.float64), np.asarray(g_sq, dtype=np.float64)
    if m_sq.shape != g_sq.shape or m_sq.ndim not in (1, 2):
        raise ValueError(
            f"m_sq and g_sq need one shape, (readings,) or (readings, tensors): {m_sq.shape}, {g_sq.shape}"
        )
    betas = np.atleast_1d(np.asarray(beta, dtype=np.float64)).tolist()
    buffers = [buffer] if isinstance(buffer, str) else list(buffer)
    tensors = 1 if m_sq.ndim == 1 else m_sq.shape[1]
    if len(set(betas)) != 1 or len(set(buffers)) != 1 or {len(betas), len(buffers)} - {1, tensors}:
        raise ValueError(
            f"a group of {tensors} tensors needs one beta and one buffer, once or per tensor: {betas}, {buffers}"
        )
    return float(lag_corr_from_ratio(m_sq.sum() / g_sq.sum(), betas[0], buffers[0]))


def cos_from_s(s: np.ndarray | float, beta: float) -> np.ndarray:
    """Steady-state cos(m, g) = sqrt(1 - beta^2) (1 + S) / sqrt(1 + 2 S), the same for either buffer."""
    s = np.asarray(s, dtype=np.float64)
    return np.sqrt(1 - beta**2) * (1 + s) / np.sqrt(1 + 2 * s)


def s_direct(grads: np.ndarray, beta: float, max_lag: int) -> float:
    """sum_{k<=max_lag} beta^k rho_k of gradients (first axis steps), rho_k = mean <g[t], g[t-k]> / mean |g|^2."""
    flat = np.asarray(grads, dtype=np.float64).reshape(len(grads), -1)
    power = np.mean(np.sum(np.square(flat), axis=1))
    lags = np.arange(1, max_lag + 1)
    rho = np.array([np.mean(np.sum(flat[k:] * flat[:-k], axis=1)) for k in lags]) / power
    return float(np.sum(beta**lags * rho))


def gradient_stream(steps: int, dim: int, lag1: float, growth: float = 0.0, seed: int = 0) -> np.ndarray:
    """AR(1) gradients, lag-k correlation lag1^k (1 identical, 0 independent, -1 alternating), scaled exp(growth t)."""
    rng = np.random.default_rng(seed)
    grads = np.empty((steps, dim))
    grads[0] = rng.normal(size=dim)
    for t in range(1, steps):
        grads[t] = lag1 * grads[t - 1] + np.sqrt(1 - lag1**2) * rng.normal(size=dim)
    return grads * np.exp(growth * np.arange(steps))[:, None]


def buffer_gain(beta: float, buffer: str) -> float:
    """The gradient's weight c in m = beta m + c g: 1 for "heavy_ball", 1 - beta for "ema"."""
    if buffer not in ("heavy_ball", "ema"):
        raise ValueError(f"buffer must be 'heavy_ball' or 'ema', got {buffer!r}")
    return 1.0 if buffer == "heavy_ball" else 1 - beta


def pullback_cos(
    m_norm: np.ndarray | float,
    g_norm: np.ndarray | float,
    cos: np.ndarray | float,
    beta: float,
    buffer: str = "heavy_ball",
) -> np.ndarray:
    """cos(m[t-1], g[t]) from the logged |m[t]|, |g[t]| and cos(m[t], g[t]), through beta m[t-1] = m[t] - c g[t]."""
    gain = buffer_gain(beta, buffer)
    q = np.asarray(m_norm, dtype=np.float64) / np.asarray(g_norm, dtype=np.float64)
    cos = np.asarray(cos, dtype=np.float64)
    return (q * cos - gain) / np.sqrt(q**2 - 2 * gain * q * cos + gain**2)


def momentum_ratios(grads: np.ndarray, beta: float, buffer: str = "heavy_ball") -> dict[str, np.ndarray]:
    """Per-step |m|^2 / |g|^2 and cos(m, g) of a momentum buffer run over a gradient sequence (first axis steps)."""
    gain = buffer_gain(beta, buffer)
    flat = np.asarray(grads, dtype=np.float64).reshape(len(grads), -1)
    m = np.zeros(flat.shape[1])
    ratio, cos = np.empty(len(flat)), np.empty(len(flat))
    for t, g in enumerate(flat):
        m = beta * m + gain * g
        ratio[t] = (m @ m) / (g @ g)
        cos[t] = (m @ g) / np.sqrt((m @ m) * (g @ g))
    return {"ratio": ratio, "cos": cos}


def displacement_null_exponent(beta: float, lag1: int, lag2: int) -> float:
    """ln(D(T2) / D(T1)) / ln(T2 / T1) of linear momentum on independent gradients, D^2(T) proportional to T C_T."""
    return float(
        0.5 * np.log(lag2 * coherence_null(beta, lag2) / (lag1 * coherence_null(beta, lag1))) / np.log(lag2 / lag1)
    )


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


def two_batch_noise(
    small_sq: np.ndarray, small_tokens: np.ndarray, big_sq: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Unbiased |G|^2 and tr(Sigma) per reading from small batches (last axis) and their token-weighted mean."""
    small_sq, small_tokens = np.asarray(small_sq, dtype=np.float64), np.asarray(small_tokens, dtype=np.float64)
    big_sq = np.asarray(big_sq, dtype=np.float64)
    has = small_tokens > 0
    count, big_tokens = has.sum(axis=-1), np.where(has, small_tokens, 0).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_sq = np.where(has, small_sq, 0).sum(axis=-1) / count
        mean_inv = np.where(has, 1 / np.where(has, small_tokens, 1), 0).sum(axis=-1) / count
        trace = (mean_sq - big_sq) / (mean_inv - 1 / big_tokens)
        grad_sq = big_sq - trace / big_tokens
    valid = count >= 2
    return np.where(valid, grad_sq, np.nan), np.where(valid, trace, np.nan)


def pooled_noise_scale(grad_sq: np.ndarray, trace: np.ndarray) -> float:
    """B_simple = sum tr(Sigma) / sum |G|^2 over every finite entry, NaN unless the summed |G|^2 is positive."""
    grad_sq, trace = np.asarray(grad_sq, dtype=np.float64), np.asarray(trace, dtype=np.float64)
    ok = np.isfinite(grad_sq) & np.isfinite(trace)
    signal = grad_sq[ok].sum()
    return float(trace[ok].sum() / signal) if signal > 0 else float("nan")


def pair_distance_shares(grads: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """(n, n) pooled |g_i - g_j|^2 / (1 / b_i + 1 / b_j) over its mean across pairs, from (readings, n, elements)
    per-token mean gradients (or a fixed sample of their elements) and (readings, n) token counts."""
    grads, tokens = np.asarray(grads, dtype=np.float64), np.asarray(tokens, dtype=np.float64)
    n = grads.shape[1]
    shares = np.full((n, n), np.nan)
    for i, j in itertools.combinations(range(n), 2):
        distance = np.sum(np.square(grads[:, i] - grads[:, j]))
        shares[i, j] = shares[j, i] = distance / np.sum(1 / tokens[:, i] + 1 / tokens[:, j])
    return shares / np.nanmean(shares)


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


def lag_corr_self_test() -> None:
    """Check the lag correlation, its closed forms and biases on AR(1) streams and a noisy quadratic valley."""
    beta, steps, dim = 0.9, 3000, 256
    burn = slice(int(10 / (1 - beta)), None)
    log_r_max = np.log((1 + beta) / (1 - beta))
    for lag1, expected in ((1.0, 1.0), (0.0, 0.0), (-1.0, -1.0)):
        grads = gradient_stream(steps, dim, lag1, seed=5)
        for buffer in ("heavy_ball", "ema"):
            value = float(lag_corr_from_ratio(momentum_ratios(grads, beta, buffer)["ratio"][burn], beta, buffer).mean())
            assert abs(value - expected) < 0.02, (lag1, buffer, value)
    assert abs(lag_corr_from_s(beta / (1 - beta), beta) - 1) < 1e-12
    assert abs(lag_corr_from_s(-beta / (1 + beta), beta) + 1) < 1e-12
    print(f"lag correlation at beta {beta}: identical +1, independent 0, alternating -1, for both buffers")

    for lag1 in (0.5, -0.5):
        grads = gradient_stream(steps, dim, lag1, seed=6)
        run = momentum_ratios(grads, beta)
        s_closed = beta * lag1 / (1 - beta * lag1)
        ratio_closed = (1 + 2 * s_closed) * noise_ratio(beta)
        assert abs(run["ratio"][burn].mean() / ratio_closed - 1) < 0.03, (lag1, run["ratio"][burn].mean())
        s_ratio = float(s_from_ratio(run["ratio"][burn].mean(), beta))
        s_lags = s_direct(grads[burn], beta, int(10 / (1 - beta)))
        assert abs(s_ratio - s_closed) < 0.03 and abs(s_lags - s_closed) < 0.03, (lag1, s_ratio, s_lags, s_closed)
        assert abs(run["cos"][burn].mean() - cos_from_s(s_closed, beta)) < 0.01, (lag1, run["cos"][burn].mean())
        buffers = np.zeros((steps + 1, dim))
        for t, g in enumerate(grads):
            buffers[t + 1] = beta * buffers[t] + g
        previous, g_norm = buffers[:-1][burn], np.linalg.norm(grads, axis=1)[burn]
        m_norm = np.linalg.norm(buffers[1:][burn], axis=1)
        direct = np.sum(previous * grads[burn], axis=1) / (np.linalg.norm(previous, axis=1) * g_norm)
        assert np.allclose(pullback_cos(m_norm, g_norm, run["cos"][burn], beta), direct, atol=1e-9)
        ema = pullback_cos((1 - beta) * m_norm, g_norm, run["cos"][burn], beta, "ema")
        assert np.allclose(ema, direct, atol=1e-9)
        pull = np.sum(previous * grads[burn]) / np.sqrt(np.sum(np.square(previous)) * np.sum(np.square(grads[burn])))
        pull_closed = np.sqrt(1 - beta**2) * s_closed / (beta * np.sqrt(1 + 2 * s_closed))
        assert abs(pull - pull_closed) < 0.02 and np.sign(pull) == np.sign(lag1), (lag1, pull, pull_closed)
        print(
            f"AR(1) lag-1 {lag1:+.1f}: S closed form {s_closed:+.3f}, from ratio {s_ratio:+.3f}, direct {s_lags:+.3f};"
            f" pull-back cosine {pull:+.3f} (closed form {pull_closed:+.3f}), rebuilt exactly from logged values"
        )

    a, _ = momentum_constants(beta)
    for rho, c in ((0.05, 0.0), (0.0, -0.3), (0.05, -0.2)):
        model = predicted(beta, rho, c)
        s_model = rho * (a - 1) + (1 - rho) * beta * c
        assert abs(s_from_ratio(model["norm ratio"], beta) - s_model) < 1e-12
        assert abs(cos_from_s(s_model, beta) - model["cos"]) < 1e-12
    s_grid = np.linspace(-beta / (1 + beta), beta / (1 - beta), 50)
    cos_gain = np.square(cos_from_s(s_grid, beta) / cos_from_s(0.0, beta))
    assert np.allclose(cos_gain, 1 + s_grid**2 / (1 + 2 * s_grid))

    noise_grads = gradient_stream(4000, 8, 0.0, seed=7)[burn]
    noise_run = momentum_ratios(noise_grads, beta)
    m_sq = noise_run["ratio"] * np.sum(np.square(noise_grads), axis=1)
    pooled = pooled_lag_corr(m_sq, np.sum(np.square(noise_grads), axis=1), beta)
    ratio_mean = float(lag_corr_from_ratio(noise_run["ratio"].mean(), beta))
    assert abs(pooled) < 0.03 < ratio_mean, (pooled, ratio_mean)
    print(f"8-element independent stream: pooled lag_corr {pooled:+.3f}, metric of the mean ratio {ratio_mean:+.3f}")

    group_m_sq = np.column_stack([m_sq, 2 * m_sq])
    group_g_sq = np.column_stack([np.sum(np.square(noise_grads), axis=1)] * 2)
    assert pooled_lag_corr(group_m_sq, group_g_sq, [beta, beta], ["heavy_ball"] * 2) == pooled_lag_corr(
        group_m_sq, group_g_sq, beta
    )
    for betas, buffers in (([beta, 0.95], "heavy_ball"), (beta, ["heavy_ball", "ema"]), ([beta] * 3, "heavy_ball")):
        try:
            pooled_lag_corr(group_m_sq, group_g_sq, betas, buffers)
        except ValueError:
            continue
        raise AssertionError(f"a group with betas {betas} and buffers {buffers} did not raise")
    print("a group of tensors with mixed betas or buffers, or a per-tensor list of the wrong length, raises")

    sigma = 1.0
    scales = np.exp(sigma * np.random.default_rng(11).normal(size=20000))
    fixed = scales[:, None] * np.ones((1, 4))
    fixed_run = momentum_ratios(fixed, beta)
    g_sq = np.sum(np.square(fixed), axis=1)
    pooled = pooled_lag_corr((fixed_run["ratio"] * g_sq)[burn], g_sq[burn], beta)
    closed = float(lag_corr_from_s(np.exp(-(sigma**2)) * beta / (1 - beta), beta))
    log_mean = float(lag_corr_from_ratio(fixed_run["ratio"][burn], beta).mean())
    assert abs(pooled - closed) < 0.05 and log_mean > closed + 0.3, (pooled, closed, log_mean)
    print(
        f"fixed direction, lognormal norms (sigma {sigma}): closed form {closed:+.3f}, pooled {pooled:+.3f},"
        f" mean of per-step lag_corr {log_mean:+.3f}"
    )

    growth = 0.01
    for sign in (1, -1):
        drifting = momentum_ratios(gradient_stream(1500, dim, 0.0, sign * growth, seed=8), beta)
        expected_ratio = 1 / (1 - beta**2 * np.exp(-2 * sign * growth))
        assert abs(drifting["ratio"][burn].mean() / expected_ratio - 1) < 0.03
        value = float(lag_corr_from_ratio(drifting["ratio"][burn], beta).mean())
        assert sign * value < -0.01, (sign, value)
        print(f"independent gradients, norm growing {sign * growth:+.3f} per step: lag_corr {value:+.3f}")

    grads = gradient_stream(400, dim, 0.0, seed=9)
    spike, factor = 300, 30.0
    grads[spike] *= factor
    spiked_run = momentum_ratios(grads, beta)
    spiked = lag_corr_from_ratio(spiked_run["ratio"], beta)
    spike_value = np.log((1 + beta**2 * noise_ratio(beta) / factor**2) * (1 - beta**2)) / log_r_max
    assert abs(spiked[spike] - spike_value) < 0.02 and spiked[spike + 1] > 1, (spiked[spike], spiked[spike + 1])
    after = slice(spike + 1, spike + 6)
    g_norm = np.linalg.norm(grads[after], axis=1)
    pulls = pullback_cos(np.sqrt(spiked_run["ratio"][after]) * g_norm, g_norm, spiked_run["cos"][after], beta)
    assert np.all(spiked[after] > 0) and np.all(np.abs(pulls) < 0.25), (spiked[after], pulls)
    print(
        f"one-step {factor:.0f}x gradient spike: that step {spiked[spike]:+.2f}, the next {spiked[spike + 1]:+.2f},"
        f" pull-back cosines of the next 5 steps within {np.abs(pulls).max():.2f} of 0"
    )

    rng = np.random.default_rng(12)
    valley = {}
    for eta_h in (0.1 * (1 - beta) ** 2, 4 * (1 - beta) ** 2, 1.8 * (1 + beta)):
        w, m, m_sq, g_sq = np.zeros(128), np.zeros(128), 0.0, 0.0
        for t in range(6000):
            g = eta_h * w + rng.normal(size=128)
            m = beta * m + g
            w -= m
            if t >= 1000:
                m_sq, g_sq = m_sq + m @ m, g_sq + g @ g
        valley[eta_h] = pooled_lag_corr(np.array([m_sq]), np.array([g_sq]), beta)
    for eta_h in list(valley)[:2]:
        linear = -beta * eta_h / ((1 - beta**2) * log_r_max)
        assert abs(valley[eta_h] - linear) < 0.01, (eta_h, valley[eta_h], linear)
    edge = list(valley.values())[2]
    assert edge < -0.9, valley
    print(
        "noisy quadratic valley: lag_corr "
        + ", ".join(f"{v:+.3f} at eta h {k:.3g}" for k, v in valley.items())
        + " (linear in eta h when small, toward -1 at the limit 2 (1 + beta))"
    )

    rng = np.random.default_rng(10)
    m, weights = np.zeros(512), np.zeros((20001, 512))
    for t in range(20000):
        m = beta * m + rng.normal(size=512)
        weights[t + 1] = weights[t] + m
    for lag1, lag2 in ((20, 40), (400, 800)):
        starts = np.arange(0, 20001 - lag2, 10)
        rms = [
            np.sqrt(np.mean(np.sum(np.square(weights[starts + lag] - weights[starts]), axis=1))) for lag in (lag1, lag2)
        ]
        measured = float(np.log(rms[1] / rms[0]) / np.log(lag2 / lag1))
        null = displacement_null_exponent(beta, lag1, lag2)
        assert abs(measured - null) < 0.03, (lag1, lag2, measured, null)
        print(f"momentum walk exponent at lags {lag1}-{lag2}: simulated {measured:.3f}, closed form {null:.3f}")
    assert displacement_null_exponent(beta, 20, 40) > 0.6 and displacement_null_exponent(beta, 400, 800) < 0.52


def noise_scale_self_test() -> None:
    """Check the two-batch noise scale on small batches of unequal size, and the pair test on random and strata."""
    assert np.allclose(two_batch_noise([[5.0, 3.0]], [[10.0, 10.0]], [3.0]), [[2.0], [20.0]])
    assert np.allclose(two_batch_noise([[5.0, 3.0, 7.0]], [[10.0, 10.0, 0.0]], [3.0]), [[2.0], [20.0]])
    assert np.isnan(two_batch_noise([[5.0, 3.0]], [[10.0, 0.0]], [3.0])).all()
    rng = np.random.default_rng(13)
    readings, n, dim, token_sd = 400, 8, 64, 3.0
    mean = 0.5 * rng.normal(size=dim)
    tokens = rng.integers(10, 80, size=(readings, n)).astype(np.float64)
    true_scale = token_sd**2 * dim / np.sum(mean**2)

    def estimate(offsets: np.ndarray) -> tuple[float, np.ndarray]:
        small = mean + offsets + token_sd * rng.normal(size=(readings, n, dim)) / np.sqrt(tokens)[..., None]
        big = np.sum(tokens[..., None] * small, axis=1) / tokens.sum(axis=1, keepdims=True)
        grad_sq, trace = two_batch_noise(np.sum(small**2, axis=-1), tokens, np.sum(big**2, axis=-1))
        return pooled_noise_scale(grad_sq, trace), pair_distance_shares(small, tokens)

    random_scale, random_pairs = estimate(np.zeros((readings, n, dim)))
    assert abs(random_scale / true_scale - 1) < 0.1 and np.nanmax(np.abs(random_pairs - 1)) < 0.1, random_scale
    strata = 0.6 * rng.normal(size=(n, dim))
    centered = strata - np.sum(tokens[..., None] * strata, axis=1, keepdims=True) / tokens.sum(axis=1)[:, None, None]
    strata_scale, strata_pairs = estimate(centered)
    assert strata_scale > 1.3 * true_scale and np.nanmax(strata_pairs) > 1.3 * np.nanmin(strata_pairs), strata_scale
    print(
        f"two-batch noise scale, unequal small batches: {random_scale:.1f} tokens vs true {true_scale:.1f}, pair shares"
        f" {np.nanmin(random_pairs):.2f} to {np.nanmax(random_pairs):.2f}; small batches drawn from strata:"
        f" {strata_scale:.1f}, pair shares {np.nanmin(strata_pairs):.2f} to {np.nanmax(strata_pairs):.2f}"
    )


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
    lag_corr_self_test()
    noise_scale_self_test()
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
    lag_cmd = sub.add_parser("lagcorr", parents=[common])
    lag_cmd.add_argument("--beta", type=float, required=True, help="momentum coefficient of the buffer")
    lag_source = lag_cmd.add_mutually_exclusive_group(required=True)
    lag_source.add_argument("--ratio", type=float, nargs="+", help="logged |m|^2 / |g|^2, one per reading")
    lag_source.add_argument(
        "--norms", help=".npz with one group's m_sq and g_sq, shape (readings,) or (readings, tensors)"
    )
    lag_cmd.add_argument("--every", type=int, default=1, help="optimizer steps between consecutive readings")
    lag_cmd.add_argument("--dampened", action="store_true", help="the buffer is m = (1 - beta) g + beta m")
    noise_cmd = sub.add_parser("noisescale", parents=[common])
    noise_cmd.add_argument(
        "sums", help=".npz with small_sq, small_tokens (readings, [rows,] n) and big_sq (readings, [rows])"
    )
    noise_cmd.add_argument("--block", type=int, default=1, help="readings per block of the bootstrap")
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
    elif args.command == "lagcorr":
        buffer = "ema" if args.dampened else "heavy_ball"
        if args.every < 1:
            parser.error("--every must be at least 1")
        if args.norms is not None:
            with np.load(args.norms) as archive:
                m_sq, g_sq = archive["m_sq"], archive["g_sq"]
            if m_sq.ndim == 2:
                m_sq, g_sq = m_sq.sum(axis=1), g_sq.sum(axis=1)
            series = np.column_stack([m_sq, g_sq]).astype(np.float64)

            def stat(rows: np.ndarray) -> float:
                return pooled_lag_corr(rows[:, 0], rows[:, 1], args.beta, buffer)

            name = "pooled lag_corr (sum m_sq / sum g_sq)"
        else:
            series = np.array(args.ratio, dtype=np.float64)

            def stat(rows: np.ndarray) -> float:
                return float(lag_corr_from_ratio(rows, args.beta, buffer).mean())

            name = "mean per-reading lag_corr (biased if per-step gradient norms fluctuate; prefer --norms)"
        if not np.all(series > 0):
            parser.error("ratios and squared norms must be positive")
        value = stat(series)
        s = float((((1 + args.beta) / (1 - args.beta)) ** value - 1) / 2)
        block = max(1, math.ceil(3 / (1 - args.beta) / args.every))
        results = {"readings": len(series), "lag_corr": value, "estimator": name, "S": s, "block": block}
        results["predicted cos"] = float(cos_from_s(s, args.beta))
        results["noise cos"] = float(cos_from_s(0.0, args.beta))
        print(f"{name} over {len(series)} readings: {value:+.4f} (S {s:+.4g})")
        if len(series) >= 2 * block:
            interval = block_bootstrap(series, block, stat)
            results["interval"] = [interval.low, interval.high]
            print(
                f"95% percentile interval [{interval.low:+.4f}, {interval.high:+.4f}], block bootstrap, block {block}"
            )
        else:
            print(f"no interval: {len(series)} readings, fewer than two blocks of {block}")
        print(
            f"cos(m, g) predicted from S {results['predicted cos']:.4f}, independent noise {results['noise cos']:.4f}"
        )
    elif args.command == "noisescale":
        with np.load(args.sums) as archive:
            grad_sq, trace = two_batch_noise(archive["small_sq"], archive["small_tokens"], archive["big_sq"])
        readings = len(grad_sq)
        ok = np.isfinite(grad_sq) & np.isfinite(trace)
        series = np.column_stack([np.where(ok, part, 0).reshape(readings, -1).sum(axis=1) for part in (trace, grad_sq)])
        value = pooled_noise_scale(grad_sq, trace)
        results = {"readings": readings, "trace": float(series[:, 0].sum()), "grad_sq": float(series[:, 1].sum())}
        results["B_simple"] = value if np.isfinite(value) else None
        print(f"sum tr(Sigma) {results['trace']:.6g}, sum |G|^2 {results['grad_sq']:.6g} over {readings} readings")
        if results["B_simple"] is None:
            print("summed |G|^2 is not positive: no noise scale")
        else:
            print(f"B_simple = sum tr(Sigma) / sum |G|^2: {value:.6g} tokens")
            if readings >= 2 * args.block:

                def stat(rows: np.ndarray) -> float:
                    return float(rows[:, 0].sum() / rows[:, 1].sum())

                interval = block_bootstrap(series, args.block, stat)
                results["interval"] = [interval.low, interval.high]
                print(
                    f"95% percentile interval [{interval.low:.6g}, {interval.high:.6g}], block bootstrap,"
                    f" block {args.block}"
                )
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
