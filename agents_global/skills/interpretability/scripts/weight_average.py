# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Attribute a weight average's loss gain over the raw checkpoint to parameter families, from per-token losses of arms.

Arms are passes over the same tokens, each with a hybrid model: `fwd:FAMILY` is the raw checkpoint with one family
taken from the average, `rev:FAMILY` the average with one family taken back from the raw checkpoint, `lerp:T:FAMILY`
the raw checkpoint with one family moved the fraction `T` of the way to the average (`T > 1` extrapolates past it),
and `rand:FAMILY` the raw checkpoint with one family moved by a random direction of the same norm per matrix as the
real move (a control of matched size). `full` is the average itself and `base` the raw checkpoint.

`arm_effects(base, arms, doc_ids, mask, n, seed)` gives every arm's pooled per-token change from `base` with shared
Poisson document weights (`bootstrap.py` `PoissonBootstrap`), so differences and ratios of arms keep their pairing.
`attribution(effects, full)` gives, per family, the forward share `fwd / full` and the reverse share `(rev - full) /
(base - full)`, the effect of removing the family from the average; with pairwise interactions only, the two bracket the
family's part; with three or more families interacting jointly they need not (both can sit far from the exact split),
and exact Shapley values over families need all `2^k` hybrids (`routes.py` `subset_values`, `shapley`).
`additivity(effects, full, families)` is the sum of the forward effects minus the full effect, with its interval: near 0
when family gains add up. `lerp_fit(ts, deltas)` fits `delta(T) = a T + b T^2` to an interpolation sweep and gives the
best fraction `-a / (2 b)`; a pure-noise difference gives a parabola with its minimum near 1.

The CLI reads an `.npz` with `base`, `full`, `doc_ids`, optional `mask` and one array per arm named as above, and prints
effects, shares, additivity and interpolation fits; `--json OUT` saves them; `--self-test` checks every function on
synthetic arms with known family shares, an interaction and a noise-like interpolation curve.

Usage:
  uv run --script weight_average.py arms.npz [--n 2000] [--json out.json]
  uv run --script weight_average.py --self-test
"""

import argparse
from typing import Any

import numpy as np

from bootstrap import Estimate, PoissonBootstrap, percentile_interval, write_json


def arm_effects(
    base: np.ndarray,
    arms: dict[str, np.ndarray],
    doc_ids: np.ndarray,
    mask: np.ndarray | None = None,
    n: int = 2000,
    seed: int = 0,
) -> dict[str, tuple[float, np.ndarray]]:
    """Pooled per-token change of each arm from base and its Poisson replicates over documents, shared by all arms."""
    keep = np.ones(len(base), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    boot = PoissonBootstrap(np.asarray(doc_ids)[keep], n, seed)
    out = {}
    for name, values in arms.items():
        delta = (np.asarray(values, dtype=np.float64) - np.asarray(base, dtype=np.float64))[keep]
        out[name] = (float(delta.mean()), boot.replicates(delta))
    return out


def _interval(point: float, replicates: np.ndarray) -> Estimate:
    """95% percentile interval."""
    return percentile_interval(point, replicates, 0.95)


def attribution(effects: dict[str, tuple[float, np.ndarray]], full: str = "full") -> dict[str, dict[str, Estimate]]:
    """Forward share fwd / full and reverse share (rev - full) / (0 - full) per family, replicate-wise."""
    full_point, full_reps = effects[full]
    families = {name.split(":", 1)[1] for name in effects if name.startswith(("fwd:", "rev:"))}
    out: dict[str, dict[str, Estimate]] = {}
    for family in sorted(families):
        out[family] = {}
        if f"fwd:{family}" in effects:
            point, reps = effects[f"fwd:{family}"]
            out[family]["forward share"] = _interval(point / full_point, reps / full_reps)
        if f"rev:{family}" in effects:
            point, reps = effects[f"rev:{family}"]
            out[family]["reverse share"] = _interval(
                (point - full_point) / -full_point, (reps - full_reps) / -full_reps
            )
    return out


def additivity(effects: dict[str, tuple[float, np.ndarray]], families: list[str], full: str = "full") -> Estimate:
    """Sum of the families' forward effects minus the full effect."""
    point = sum(effects[f"fwd:{f}"][0] for f in families) - effects[full][0]
    reps = np.sum([effects[f"fwd:{f}"][1] for f in families], axis=0) - effects[full][1]
    return _interval(point, reps)


def lerp_fit(ts: np.ndarray, deltas: np.ndarray) -> dict[str, float]:
    """Least-squares fit delta(T) = a T + b T^2 through the origin and its stationary fraction -a / (2 b)."""
    ts, deltas = np.asarray(ts, dtype=np.float64), np.asarray(deltas, dtype=np.float64)
    (a, b), *_ = np.linalg.lstsq(np.column_stack([ts, ts**2]), deltas, rcond=None)
    return {"linear": float(a), "quadratic": float(b), "best fraction": float(-a / (2 * b)) if b > 0 else float("inf")}


def self_test() -> None:
    """Check effects, shares, additivity and the interpolation fit on synthetic arms with known structure."""
    rng = np.random.default_rng(0)
    docs, per_doc = 300, 40
    doc_ids = np.repeat(np.arange(docs), per_doc)
    base = rng.normal(2.0, 1.0, len(doc_ids))
    gains = {"a": -0.012, "b": -0.006, "c": -0.002}

    def arm(gain: float) -> np.ndarray:
        doc_effect = np.repeat(rng.normal(1.0, 0.3, docs), per_doc)
        return base + gain * doc_effect + 0.001 * rng.normal(size=len(base))

    full_gain = sum(gains.values())
    arms = {"full": arm(full_gain)} | {f"fwd:{f}": arm(g) for f, g in gains.items()}
    arms |= {f"rev:{f}": arm(full_gain - g) for f, g in gains.items()}
    effects = arm_effects(base, arms, doc_ids)
    shares = attribution(effects)
    for family, gain in gains.items():
        for kind in ("forward share", "reverse share"):
            est = shares[family][kind]
            assert est.low < gain / full_gain < est.high, (family, kind, est)
    adds = additivity(effects, list(gains))
    assert adds.low < 0 < adds.high, adds
    measured = ", ".join(f"{f} {shares[f]['forward share'].point:.2f}" for f in gains)
    planted = ", ".join(f"{g / full_gain:.2f}" for g in gains.values())
    print(f"attribution: shares {measured} (planted {planted}); additivity gap {adds.point:+.5f}")

    interacting = arms | {"fwd:a": arm(+0.004)}
    clash = additivity(arm_effects(base, interacting, doc_ids), list(gains))
    bracket = attribution(arm_effects(base, interacting, doc_ids))["a"]
    assert clash.low > 0 and bracket["forward share"].point < 0 < bracket["reverse share"].point, (clash, bracket)
    print(
        f"interaction: a family that hurts alone (forward share {bracket['forward share'].point:.2f}) still carries"
        f" {bracket['reverse share'].point:.2f} by the reverse swap; additivity gap {clash.point:+.4f}"
    )

    ts = np.array([0.5, 1.0, 1.5, 2.0])
    noise_like = -0.02 * (2 * ts - ts**2) + 0.0002 * rng.normal(size=4)
    fit = lerp_fit(ts, noise_like)
    assert abs(fit["best fraction"] - 1) < 0.05, fit
    print(f"lerp_fit: a parabola with its minimum at the average gives best fraction {fit['best fraction']:.2f}")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the attribution."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arms", nargs="?", help=".npz with base, full, doc_ids, optional mask and one array per arm")
    parser.add_argument("--n", type=int, default=2000, help="Poisson bootstrap replicates")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.arms is None:
        parser.error("give ARMS.npz or --self-test")
    with np.load(args.arms) as archive:
        data = {name: archive[name] for name in archive.files}
    mask = data.pop("mask", None)
    base, doc_ids = data.pop("base"), data.pop("doc_ids")
    effects = arm_effects(base, data, doc_ids, mask, args.n, args.seed)
    results: dict[str, Any] = {"effects": {name: _interval(p, r) for name, (p, r) in effects.items()}}
    if "full" in effects:
        results["attribution"] = attribution(effects)
        forward = sorted(name.split(":", 1)[1] for name in effects if name.startswith("fwd:"))
        if forward:
            results["additivity gap"] = additivity(effects, forward)
    lerps: dict[str, list[tuple[float, float]]] = {}
    for name, (point, _) in effects.items():
        if name.startswith("lerp:"):
            _, t, family = name.split(":", 2)
            lerps.setdefault(family, []).append((float(t), point))
    results["lerp fits"] = {f: lerp_fit(*np.array(sorted(pairs)).T) for f, pairs in lerps.items() if len(pairs) >= 2}
    for name, value in results.items():
        print(f"{name}: {value}")
    write_json(args.json, results)


if __name__ == "__main__":
    main()
