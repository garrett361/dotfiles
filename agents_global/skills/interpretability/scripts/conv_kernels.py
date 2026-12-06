# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Classify the per-channel kernels of a short causal depthwise convolution by tap shape and frequency response.

The kernel array is `[C, k]` (a depthwise `Conv1d` weight `[C, 1, k]` is squeezed), taps ordered oldest to newest as a
causal `Conv1d` with `k - 1` left padding applies them: tap `j` multiplies the input `k - 1 - j` steps back, so the last
tap is the current token. Pass `--newest-first` when the last axis is ordered the other way.

Per channel `c`, with energy shares `e[c, j] = w[c, j]^2 / sum_j w[c, j]^2`:
- energy-weighted lag `sum_j e[c, j] (k - 1 - j)`: 0 for the current token only, `k - 1` for the oldest tap only;
- effective taps `1 / sum_j e[c, j]^2`, from 1 (one tap) to `k` (equal energy on every tap);
- DC gain `sum_j w[c, j]` and sign coherence `|sum_j w[c, j]| / sum_j |w[c, j]|`;
- band power from the DFT `W[c, m]` at frequencies `2 pi m / k`, divided by `k sum_j w[c, j]^2` so the k bins sum to 1
  (Parseval): DC share (bin 0, which equals `(sum_j w)^2 / (k sum_j w^2)`; a single tap gives `1 / k`), Nyquist share
  (bin `k / 2`, for even `k`), and mid-band share (the rest).

Each channel gets exactly one class: `identity` when the current tap holds at least `--single` of the energy, `shift`
when the previous tap does, `delay` when an older tap does; otherwise `difference` when the DC share is below
`--difference` times a single tap's (strong sign cancellation) or the top two taps have opposite signs and hold at
least 0.65 of the energy, `smoother` when the top two taps share a sign, and `mixed` for the rest.

The CLI prints the class counts with their share of the channels, the share of all kernel energy on each tap, the
fraction of channels whose largest tap is each tap, and the mean of each per-channel metric per class. `--save FILE.npz`
writes the per-channel metrics and classes. `--self-test` checks hand-built kernels of every class.

Usage:
  uv run --script conv_kernels.py conv_weight.npy [--newest-first] [--single 0.7] [--save metrics.npz]
  uv run --script conv_kernels.py weights.npz --key conv [--save metrics.npz]
  uv run --script conv_kernels.py --self-test
"""

import argparse
from typing import Any

import numpy as np

from bootstrap import write_json
from effdim import load

CLASSES = ("identity", "shift", "delay", "difference", "smoother", "mixed")
METRICS = ("lag", "effective taps", "DC gain", "sign coherence", "DC share", "Nyquist share", "mid-band share")


def band_shares(w: np.ndarray) -> np.ndarray:
    """Parseval-normalized DFT power [C, k] of each channel's kernel; each row sums to 1."""
    power = np.square(np.abs(np.fft.fft(w, axis=1)))
    return power / (w.shape[1] * np.square(w).sum(axis=1, keepdims=True))


def kernel_metrics(w: np.ndarray) -> dict[str, np.ndarray]:
    """Per-channel tap-shape and frequency metrics of kernels [C, k] ordered oldest to newest."""
    w = np.asarray(w, dtype=np.float64)
    taps = w.shape[1]
    energy = np.square(w) / np.square(w).sum(axis=1, keepdims=True)
    bands = band_shares(w)
    nyquist = bands[:, taps // 2] if taps % 2 == 0 else np.zeros(len(w))
    return {
        "energy shares": energy,
        "lag": energy @ np.arange(taps - 1, -1, -1.0),
        "effective taps": 1 / np.square(energy).sum(axis=1),
        "DC gain": w.sum(axis=1),
        "sign coherence": np.abs(w.sum(axis=1)) / np.abs(w).sum(axis=1),
        "DC share": bands[:, 0],
        "Nyquist share": nyquist,
        "mid-band share": 1 - bands[:, 0] - nyquist,
    }


def classify(w: np.ndarray, single: float = 0.7, difference: float = 0.8) -> np.ndarray:
    """One class name per channel of kernels [C, k] ordered oldest to newest."""
    w = np.asarray(w, dtype=np.float64)
    if w.shape[1] < 2:
        raise ValueError(f"kernels need at least 2 taps to classify, got {w.shape[1]}")
    metrics = kernel_metrics(w)
    energy, taps = metrics["energy shares"], w.shape[1]
    order = np.argsort(-energy, axis=1)
    rows = np.arange(len(w))
    top1, top2 = w[rows, order[:, 0]], w[rows, order[:, 1]]
    top2_energy = energy[rows, order[:, 0]] + energy[rows, order[:, 1]]
    labels = np.full(len(w), "mixed", dtype=object)
    labels[(top1 * top2 > 0)] = "smoother"
    cancels = metrics["DC share"] * taps < difference
    labels[cancels | ((top1 * top2 < 0) & (top2_energy >= 0.65))] = "difference"
    labels[(energy[:, : taps - 2] >= single).any(axis=1)] = "delay"
    labels[energy[:, taps - 2] >= single] = "shift"
    labels[energy[:, taps - 1] >= single] = "identity"
    return labels.astype(str)


def self_test() -> None:
    """Check classes and metrics on hand-built kernels of known shape."""
    kernels = np.array(
        [
            [0.0, 0.0, 0.1, 1.0],
            [0.0, 0.1, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.1],
            [0.0, 0.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [0.5, 0.5, 0.5, 0.5],
            [0.0, 0.6, 0.8, 0.9],
            [0.7, -0.75, 0.7, 0.7],
        ]
    )
    expected = ["identity", "shift", "delay", "difference", "difference", "smoother", "smoother", "mixed"]
    labels = classify(kernels)
    assert labels.tolist() == expected, labels
    metrics = kernel_metrics(kernels)
    assert np.allclose(band_shares(kernels).sum(axis=1), 1), "band shares do not sum to 1"
    assert np.allclose(metrics["DC share"], np.square(kernels.sum(axis=1)) / (4 * np.square(kernels).sum(axis=1)))
    assert abs(metrics["DC share"][5] - 1) < 1e-12 and abs(metrics["effective taps"][5] - 4) < 1e-12
    assert abs(metrics["Nyquist share"][4] - 1) < 1e-12 and abs(metrics["DC share"][3]) < 1e-12
    assert abs(metrics["lag"][1] - (1 + 0.01 * 2) / 1.01) < 1e-12, metrics["lag"][1]
    odd = classify(np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, -1.0, 1.0]]))
    assert odd.tolist() == ["identity", "smoother", "difference"], odd
    print(f"hand-built kernels classified as {labels.tolist()}; band shares sum to 1")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the class table and per-class metric means."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kernels", nargs="?", help=".npy or .npz file of kernels, [C, k] or [C, 1, k]")
    parser.add_argument("--key", help="array name inside an .npz file")
    parser.add_argument("--newest-first", action="store_true", help="the last axis starts at the current token")
    parser.add_argument("--single", type=float, default=0.7, help="energy share that makes one tap dominant")
    parser.add_argument(
        "--difference",
        type=float,
        default=0.8,
        help="DC share, in single-tap units, below which a kernel is a difference filter",
    )
    parser.add_argument("--save", help="write per-channel metrics and classes to this .npz file")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.kernels is None:
        parser.error("give KERNELS or --self-test")
    w = np.asarray(load(args.kernels, args.key), dtype=np.float64)
    w = w.reshape(len(w), -1)
    if args.newest_first:
        w = w[:, ::-1]
    zero = np.square(w).sum(axis=1) == 0
    if zero.any():
        print(f"dropping {int(zero.sum())} all-zero channels")
        w = w[~zero]
    taps = w.shape[1]
    labels = classify(w, args.single, args.difference)
    metrics = kernel_metrics(w)
    if args.save:
        arrays: dict[str, Any] = {name.replace(" ", "_"): v for name, v in metrics.items()} | {"classes": labels}
        np.savez(args.save, **arrays)

    print(f"{len(w)} channels, {taps} taps (lag {taps - 1} .. 0)\n")
    print("| class | channels | share | " + " | ".join(METRICS) + " |")
    print("|---" * (len(METRICS) + 3) + "|")
    classes: dict[str, Any] = {}
    for name in CLASSES:
        members = labels == name
        if not members.any():
            continue
        classes[name] = {"channels": int(members.sum()), "share": members.mean()}
        classes[name] |= {m: metrics[m][members].mean() for m in METRICS}
        means = " | ".join(f"{metrics[m][members].mean():.3g}" for m in METRICS)
        print(f"| {name} | {int(members.sum())} | {members.mean():.1%} | {means} |")
    tap_energy = np.square(w).sum(axis=0) / np.square(w).sum()
    argmax_share = np.bincount(np.argmax(np.square(w), axis=1), minlength=taps) / len(w)
    print("\n| lag | share of all kernel energy | share of channels with their largest tap here |\n|---|---|---|")
    for j in range(taps):
        print(f"| {taps - 1 - j} | {tap_energy[j]:.3f} | {argmax_share[j]:.3f} |")
    lags = {"lag": np.arange(taps)[::-1], "energy share": tap_energy, "largest-tap share": argmax_share}
    write_json(
        args.json, {"channels": len(w), "taps": taps, "dropped zero": int(zero.sum()), "classes": classes} | lags
    )


if __name__ == "__main__":
    main()
