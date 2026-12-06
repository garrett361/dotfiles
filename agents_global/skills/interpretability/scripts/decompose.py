# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Exact decomposition of a residual channel into per-component writes, first-order attribution through a gated MLP,
and activation-weighted writer rankings.

`decompose(components, total, mask=None)` takes each writer's contribution to one residual channel (the embedding and
every sublayer output at that channel, each times its gate when the residual has gated streams), all of `total`'s
shape, and returns the closure error (`max|sum_k c_k - total|` and `sum|sum_k c_k - total| / sum|total|`) and each
component's signed share `sum sign(total) c_k / sum|total|`. The shares sum to 1 when the decomposition closes; a
negative share opposes the channel's value.

`preactivation_parts(writes, w_row, scale=None, gain=None)` splits a neuron's gate (or up) preactivation into the part
each upstream write contributes, `W[d] gain[d] scale x_k[d]` summed over the hidden axis `d`, with the input norm's
per-token `scale` held fixed. `gated_mlp_attribution(g, u, g_parts, u_parts, act="silu")` then gives each part's
first-order effect on `h = act(g) u`, `act'(g) u g_k + act(g) u_k`, beside the exact effect of removing that part,
`act(g) u - act(g - g_k) (u - u_k)`.

`writer_ranking(acts, w_out, direction=None, k=10)` ranks the units writing into one channel by their mean signed
write `acts[t, f] w_out[f]` (signed by `direction[t]`, usually the channel's sign at token `t`) and by weight alone
(`|w_out[f]|`), and reports the overlap of the two top-k sets.

The CLI reads an `.npz` of component arrays (one per writer, named by the array key) and a `.npy` of the captured
channel, and prints the closure error and the shares, largest first. `--self-test` checks every function on synthetic
data with known answers.

Usage:
  uv run --script decompose.py COMPONENTS.npz TOTAL.npy [--mask MASK.npy] [--top N]
  uv run --script decompose.py --self-test
"""

import argparse
from collections.abc import Callable, Mapping
from typing import NamedTuple

import numpy as np

from bootstrap import write_json

Activation = tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function."""
    return 1 / (1 + np.exp(-x))


ACTIVATIONS: dict[str, Activation] = {
    "silu": (lambda x: x * _sigmoid(x), lambda x: _sigmoid(x) * (1 + x * (1 - _sigmoid(x)))),
    "relu": (lambda x: np.maximum(x, 0), lambda x: (x > 0).astype(x.dtype)),
    "identity": (lambda x: x, np.ones_like),
}


class Decomposition(NamedTuple):
    shares: dict[str, float]
    closure_max_abs: float
    closure_relative: float


class MLPAttribution(NamedTuple):
    first_order: np.ndarray
    exact_removal: np.ndarray


class WriterRanking(NamedTuple):
    by_write: np.ndarray
    by_weight: np.ndarray
    mean_write: np.ndarray
    overlap: float


def decompose(components: Mapping[str, np.ndarray], total: np.ndarray, mask: np.ndarray | None = None) -> Decomposition:
    """Signed share of each component in a channel's magnitude, and how well the components sum to the channel."""
    total = np.asarray(total, dtype=np.float64)
    for name, component in components.items():
        if np.shape(component) != total.shape:
            raise ValueError(f"component {name!r} has shape {np.shape(component)}, the channel {total.shape}")
    keep = np.ones(total.shape, dtype=bool) if mask is None else np.broadcast_to(np.asarray(mask, bool), total.shape)
    parts = {name: np.asarray(c, dtype=np.float64)[keep] for name, c in components.items()}
    target = total[keep]
    gap = sum(parts.values()) - target
    magnitude = np.abs(target).sum()
    sign = np.sign(target)
    shares = {name: float((sign * part).sum() / magnitude) for name, part in parts.items()}
    return Decomposition(shares, float(np.abs(gap).max()), float(np.abs(gap).sum() / magnitude))


def preactivation_parts(
    writes: np.ndarray, w_row: np.ndarray, scale: np.ndarray | None = None, gain: np.ndarray | None = None
) -> np.ndarray:
    """Each upstream write's part of a preactivation: writes [K, T, D] through gain [D], scale [T] and w_row [D]."""
    weight = np.asarray(w_row, dtype=np.float64) * (1.0 if gain is None else np.asarray(gain, dtype=np.float64))
    parts = np.asarray(writes, dtype=np.float64) @ weight
    return parts if scale is None else parts * np.asarray(scale, dtype=np.float64).reshape(1, -1)


def gated_mlp_attribution(
    g: np.ndarray, u: np.ndarray, g_parts: np.ndarray, u_parts: np.ndarray, act: str | Activation = "silu"
) -> MLPAttribution:
    """First-order and exact-removal effect of each preactivation part [K, T] on h = act(g) u."""
    fn, derivative = ACTIVATIONS[act] if isinstance(act, str) else act
    g, u = np.asarray(g, dtype=np.float64), np.asarray(u, dtype=np.float64)
    g_parts, u_parts = np.asarray(g_parts, dtype=np.float64), np.asarray(u_parts, dtype=np.float64)
    first_order = derivative(g) * u * g_parts + fn(g) * u_parts
    exact = fn(g) * u - fn(g - g_parts) * (u - u_parts)
    return MLPAttribution(first_order, exact)


def writer_ranking(
    acts: np.ndarray, w_out: np.ndarray, direction: np.ndarray | None = None, k: int = 10
) -> WriterRanking:
    """Units ranked by mean signed write acts[t, f] w_out[f] and by |w_out[f]|, with the top-k overlap."""
    acts = np.asarray(acts, dtype=np.float64)
    sign = np.ones(len(acts)) if direction is None else np.sign(np.asarray(direction, dtype=np.float64))
    mean_write = (sign[:, None] * acts * np.asarray(w_out, dtype=np.float64)).mean(axis=0)
    by_write = np.argsort(-mean_write, kind="stable")
    by_weight = np.argsort(-np.abs(w_out), kind="stable")
    overlap = len(set(by_write[:k].tolist()) & set(by_weight[:k].tolist())) / k
    return WriterRanking(by_write, by_weight, mean_write, overlap)


def self_test() -> None:
    """Check closure, shares, attribution and rankings on synthetic data with known answers."""
    rng = np.random.default_rng(0)
    tokens = 200
    big, small, opposing = rng.normal(5, 1, tokens), rng.normal(1, 0.1, tokens), rng.normal(-1, 0.1, tokens)
    total = big + small + opposing
    exact = decompose({"big": big, "small": small, "opposing": opposing}, total)
    assert exact.closure_max_abs < 1e-12 and abs(sum(exact.shares.values()) - 1) < 1e-12
    assert exact.shares["big"] > 0.9 and exact.shares["opposing"] < 0, exact.shares
    gated = rng.uniform(0, 1, (tokens, 4))
    streams = decompose(
        {"big": big[:, None] * gated, "rest": (small + opposing)[:, None] * gated}, total[:, None] * gated
    )
    assert streams.closure_relative < 1e-12
    leaky = decompose({"big": big, "small": small}, total)
    assert abs(leaky.closure_relative - np.abs(opposing).sum() / np.abs(total).sum()) < 1e-12
    print(f"decompose: closes exactly, shares {', '.join(f'{n} {s:+.2f}' for n, s in exact.shares.items())}")

    hidden, upstream = 8, 3
    writes = rng.normal(0, 1, (upstream, tokens, hidden))
    w_gate, w_up, gain = rng.normal(0, 1, hidden), rng.normal(0, 1, hidden), rng.uniform(0.5, 1.5, hidden)
    scale = rng.uniform(0.5, 2, tokens)
    g_parts = preactivation_parts(writes, w_gate, scale, gain)
    u_parts = preactivation_parts(writes, w_up, scale, gain)
    assert np.allclose(g_parts.sum(axis=0), (writes.sum(axis=0) * gain * scale[:, None]) @ w_gate)
    small_parts = 1e-3 * g_parts, 1e-3 * u_parts
    g, u = g_parts.sum(axis=0), u_parts.sum(axis=0)
    attribution = gated_mlp_attribution(g, u, *small_parts)
    relative = (
        np.abs(attribution.first_order - attribution.exact_removal).max() / np.abs(attribution.exact_removal).max()
    )
    assert relative < 1e-2, relative
    linear = gated_mlp_attribution(g, u, g_parts, u_parts, act="identity")
    assert np.allclose(linear.exact_removal - linear.first_order, -g_parts * u_parts)
    print(f"gated_mlp_attribution: first order within {relative:.1e} of exact removal for small parts")

    units = 50
    acts = rng.normal(0, 1, (tokens, units))
    acts[:, 7] = np.abs(acts[:, 7]) * 10
    w_out = rng.normal(0, 1, units)
    w_out[7] = 0.2
    acts[:, 3] -= acts[:, 3].mean()
    w_out[3] = 20.0
    ranking = writer_ranking(acts, w_out, k=1)
    assert ranking.by_write[0] == 7 and ranking.by_weight[0] == 3 and ranking.overlap == 0
    print("writer_ranking: a large activation behind a small weight leads, weight-only ranking misses it")

    try:
        decompose({"bad": np.zeros(3)}, np.zeros(4))
    except ValueError:
        pass
    else:
        raise AssertionError("a misshapen component was accepted")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the decomposition."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("components", nargs="?", help=".npz file, one array per writer, each the channel's shape")
    parser.add_argument("total", nargs="?", help=".npy file of the captured channel")
    parser.add_argument("--mask", help=".npy boolean file selecting tokens (e.g. the loss mask)")
    parser.add_argument("--top", type=int, default=20, help="print the N largest shares by magnitude")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.components is None or args.total is None:
        parser.error("give COMPONENTS.npz TOTAL.npy or --self-test")
    with np.load(args.components) as archive:
        components = {name: archive[name] for name in archive.files}
    result = decompose(components, np.load(args.total), None if args.mask is None else np.load(args.mask))
    print(f"closure: max |sum - channel| {result.closure_max_abs:.3g}, relative {result.closure_relative:.3g}")
    order = sorted(result.shares, key=lambda name: -abs(result.shares[name]))
    for name in order[: args.top]:
        print(f"{name}: {result.shares[name]:+.4f}")
    print(f"sum of all {len(order)} shares: {sum(result.shares.values()):.4f}")
    write_json(args.json, result._asdict())


if __name__ == "__main__":
    main()
