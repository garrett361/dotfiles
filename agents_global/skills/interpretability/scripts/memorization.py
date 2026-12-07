# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""How much a model has memorized rows it trained on, and how fast that fades, from paired checkpoint comparisons.

`paired_gap(rows_now, rows_base, ctrl_now, ctrl_base, n, seed)` is the difference-in-differences gap `[L_c(rows) -
L_base(rows)] - [L_c(ctrl) - L_base(ctrl)]` from per-document mean losses of the trained rows and of never-seen control
rows of the same mix at a checkpoint `c` and at a base checkpoint before the rows were trained. Each row set's own
difficulty cancels in its change since the base, and the control removes the change every document shared; documents
are resampled independently within each set for the interval. For a checkpoint before the rows' step the gap must be
zero (a built-in null).

`momentum_applied_share(beta, lags, nesterov=False)` is the share of one batch's gradient that momentum `m = g + beta m`
has applied by each lag (lag 0 is the batch's own step): `1 - beta^(lag + 1)`, or with Nesterov `1 - beta^(lag + 2)`
from lag 0. It assumes updates linear in the buffer; orthogonalized or normalized updates apply a batch's gradient
nonlinearly, so read the curve as a guide there. A memorization gap that builds up over lags like this share is the
momentum tail of that batch.

For exposure events found in eval histories (a held-out document's loss dropping in one interval,
`eval-contamination.md`), `ngram_share(document, segment, n)` is the share of the document's distinct `n`-grams of token
ids that a training segment contains, `best_share(document, segments, n)` its maximum over segments, and `sign_test(a,
b)` the two-sided binomial p-value that paired values `a` exceed `b` no more often than chance (ties dropped): best
shares in the drop interval against a control interval, one pair per document.

The CLI `gap` reads four `.npy` files of per-document mean losses and prints the paired gap; `--json OUT` saves it;
`--self-test` checks every function on synthetic data with a planted memorization effect and a near-duplicate.

Usage:
  uv run --script memorization.py gap ROWS_NOW.npy ROWS_BASE.npy CTRL_NOW.npy CTRL_BASE.npy [--n 2000]
  uv run --script memorization.py --self-test
"""

import argparse
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from bootstrap import Estimate, json_parent, percentile_interval, write_json


def paired_gap(
    rows_now: np.ndarray,
    rows_base: np.ndarray,
    ctrl_now: np.ndarray,
    ctrl_base: np.ndarray,
    n: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> Estimate:
    """Difference-in-differences gap of trained rows against control rows, documents resampled within each set."""
    rows = np.asarray(rows_now, dtype=np.float64) - np.asarray(rows_base, dtype=np.float64)
    ctrl = np.asarray(ctrl_now, dtype=np.float64) - np.asarray(ctrl_base, dtype=np.float64)
    rng = np.random.default_rng(seed)
    replicates = np.array(
        [
            rows[rng.integers(len(rows), size=len(rows))].mean() - ctrl[rng.integers(len(ctrl), size=len(ctrl))].mean()
            for _ in range(n)
        ]
    )
    return percentile_interval(float(rows.mean() - ctrl.mean()), replicates, ci)


def momentum_applied_share(beta: float, lags: np.ndarray, nesterov: bool = False) -> np.ndarray:
    """Share of one batch's gradient applied by momentum by each lag after its own step."""
    return 1 - beta ** (np.asarray(lags, dtype=np.float64) + (2 if nesterov else 1))


def _ngrams(tokens: Sequence[int], n: int) -> set[tuple[int, ...]]:
    """Distinct n-grams of a token sequence."""
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def ngram_share(document: Sequence[int], segment: Sequence[int], n: int = 13) -> float:
    """Share of the document's distinct n-grams that the segment contains."""
    wanted = _ngrams(list(document), n)
    return len(wanted & _ngrams(list(segment), n)) / len(wanted) if wanted else 0.0


def best_share(document: Sequence[int], segments: Sequence[Sequence[int]], n: int = 13) -> float:
    """Largest ngram_share of the document over the segments."""
    wanted = _ngrams(list(document), n)
    if not wanted:
        return 0.0
    return max((len(wanted & _ngrams(list(s), n)) / len(wanted) for s in segments), default=0.0)


def sign_test(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two-sided binomial sign test that paired values a exceed b no more often than b exceed a (ties dropped)."""
    wins, losses = int(np.sum(np.asarray(a) > np.asarray(b))), int(np.sum(np.asarray(a) < np.asarray(b)))
    total = wins + losses
    tail = sum(math.comb(total, k) for k in range(max(wins, losses), total + 1)) / 2**total
    return {"wins": wins, "losses": losses, "p": min(1.0, 2 * tail)}


def self_test() -> None:
    """Check the paired gap, its null, the momentum share, n-gram shares and the sign test on synthetic data."""
    rng = np.random.default_rng(0)
    docs = 400
    difficulty_rows, difficulty_ctrl = rng.normal(3.0, 0.5, docs), rng.normal(2.6, 0.5, docs)
    base_rows = difficulty_rows + 0.02 * rng.normal(size=docs)
    base_ctrl = difficulty_ctrl + 0.02 * rng.normal(size=docs)
    shared_progress = -0.03
    before_rows = base_rows + shared_progress + 0.02 * rng.normal(size=docs)
    before_ctrl = base_ctrl + shared_progress + 0.02 * rng.normal(size=docs)
    after_rows = before_rows - 0.1 + 0.02 * rng.normal(size=docs)
    after_ctrl = before_ctrl + 0.02 * rng.normal(size=docs)
    null = paired_gap(before_rows, base_rows, before_ctrl, base_ctrl)
    planted = paired_gap(after_rows, base_rows, after_ctrl, base_ctrl)
    assert null.low < 0 < null.high and planted.high < -0.08 and planted.low > -0.12, (null, planted)
    level = float(after_rows.mean() - after_ctrl.mean())
    assert level > 0.2, level
    print(
        f"paired_gap: null {null.point:+.4f} [{null.low:+.4f}, {null.high:+.4f}], planted -0.1 measured"
        f" {planted.point:+.4f}; the unpaired level gap is {level:+.3f} from composition alone"
    )

    share = momentum_applied_share(0.9, np.array([0, 9, 99]))
    assert np.allclose(share, [0.1, 1 - 0.9**10, 1 - 0.9**100])
    assert np.allclose(momentum_applied_share(0.9, np.array([0, 9]), nesterov=True), [1 - 0.9**2, 1 - 0.9**11])

    document = rng.integers(0, 50000, size=400).tolist()
    duplicate = (
        rng.integers(0, 50000, size=300).tolist() + document[100:300] + rng.integers(0, 50000, size=100).tolist()
    )
    unrelated = rng.integers(0, 50000, size=600).tolist()
    expected = (200 - 13 + 1) / (400 - 13 + 1)
    assert abs(ngram_share(document, duplicate) - expected) < 1e-9 and ngram_share(document, unrelated) == 0
    assert best_share(document, [unrelated, duplicate]) == ngram_share(document, duplicate)
    print(f"ngram_share: a segment holding half the document shares {expected:.3f} of its 13-grams, unrelated 0")

    test = sign_test(np.full(11, 0.4), np.full(11, 0.01))
    assert test["wins"] == 11 and abs(test["p"] - 2 / 2**11) < 1e-12
    assert sign_test(np.array([1.0, 0.0]), np.array([0.0, 1.0]))["p"] == 1.0
    print(f"sign_test: 11 of 11 pairs gives p {test['p']:.4f}")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the paired gap."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    sub = parser.add_subparsers(dest="command")
    common = json_parent()
    gap_cmd = sub.add_parser("gap", parents=[common])
    for name in ("rows_now", "rows_base", "ctrl_now", "ctrl_base"):
        gap_cmd.add_argument(name, help=f".npy per-document mean losses, {name.replace('_', ' at ')}")
    gap_cmd.add_argument("--n", type=int, default=2000)
    gap_cmd.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.command is None:
        parser.error("give a command or --self-test")
    arrays = [np.load(getattr(args, name)) for name in ("rows_now", "rows_base", "ctrl_now", "ctrl_base")]
    gap = paired_gap(*arrays, n=args.n, seed=args.seed)
    results: dict[str, Any] = {"rows": len(arrays[0]), "controls": len(arrays[2]), "gap": gap, "replicates": args.n}
    print(
        f"{len(arrays[0])} trained rows, {len(arrays[2])} controls:"
        f" gap {gap.point:+.5g} [{gap.low:+.5g}, {gap.high:+.5g}]"
    )
    write_json(args.json, results)


if __name__ == "__main__":
    main()
