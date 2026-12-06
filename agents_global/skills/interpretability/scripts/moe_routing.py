# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Routing statistics of one mixture-of-experts layer from its top-k expert indices, scores and token labels.

`indices` is `[N, k]`: the experts each of `N` tokens was routed to (distinct within a row). `scores` is the matching
`[N, k]` routing weights; the top-1 expert is the column with the largest score, or column 0 without scores.

`load_stats(indices, n_experts, scores=None)` gives the effective number of experts `exp(H)` of the assignment counts
and of the summed routing weights, the dead experts (no tokens), the coefficient of variation of the counts, and the
busiest expert's load over the mean. `router_entropy(probs)` gives the mean per-token entropy of routing probabilities
normalized by the log of their last axis: pass full router probabilities `[N, E]` (normalized by `log E`) or the top-k
weights (normalized by `log k`).

`label_stats(indices, labels, n_experts)` takes one label per token (data domain, language, token class) and gives the
normalized mutual information `I / sqrt(H_label H_expert)` between label and expert over all assignments, and the
Jensen-Shannon divergence (nats, at most `log 2`) between every pair of labels' expert distributions.

`split_half_predictability(indices, tokens, scores=None, docs=None, min_count=5, seed=0)` asks how much of routing a
token's identity explains: on one half of the documents (or of the rows, without `docs`) it finds each token id's most
frequent top-1 expert among ids seen at least `min_count` times, then predicts the top-1 expert on the other half. It
returns that accuracy, the share of held-out tokens it could predict, and a baseline that always predicts the most
frequent expert.

`coactivation_pmi(indices, n_experts)` counts how often each pair of experts is chosen for the same token and returns
the pointwise mutual information matrix `log(C[e, f] N / (C[e, e] C[f, f]))`, with `C[e, e]` the expert's own count,
plus summary statistics over pairs that co-occur, the share of pairs that never do, and the value independent top-k
routing would give, `log((k - 1) E / (k (E - 1)))` (negative, since one token cannot pick an expert twice).

The CLI reads `.npy` files and prints every statistic the given inputs allow. `--self-test` checks each one on
synthetic routing with known answers.

Usage:
  uv run --script moe_routing.py indices.npy --n-experts E [--scores s.npy] [--probs p.npy] [--labels l.npy]
      [--label-names names.txt] [--tokens t.npy] [--docs d.npy] [--min-count 5] [--top-pairs 5]
  uv run --script moe_routing.py --self-test
"""

import argparse
import itertools
from typing import Any

import numpy as np

from bootstrap import write_json


def entropy(p: np.ndarray) -> float:
    """Shannon entropy in nats of a nonnegative vector, normalized to sum to 1."""
    p = np.asarray(p, dtype=np.float64).ravel()
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum())


def top1(indices: np.ndarray, scores: np.ndarray | None) -> np.ndarray:
    """Each token's highest-scoring expert, or its first listed expert without scores."""
    if scores is None:
        return indices[:, 0]
    return indices[np.arange(len(indices)), np.argmax(scores, axis=1)]


def load_stats(indices: np.ndarray, n_experts: int, scores: np.ndarray | None = None) -> dict[str, Any]:
    """Effective experts by tokens and by weight, dead experts, load coefficient of variation and peak load."""
    counts = np.bincount(indices.ravel(), minlength=n_experts).astype(np.float64)
    stats: dict[str, Any] = {
        "effective experts (tokens)": float(np.exp(entropy(counts))),
        "dead experts": np.flatnonzero(counts == 0).tolist(),
        "load CV": float(counts.std() / counts.mean()),
        "max load / mean": float(counts.max() / counts.mean()),
    }
    if scores is not None:
        weights = np.bincount(
            indices.ravel(), weights=np.asarray(scores, dtype=np.float64).ravel(), minlength=n_experts
        )
        stats["effective experts (weight)"] = float(np.exp(entropy(weights)))
    return stats


def router_entropy(probs: np.ndarray) -> float:
    """Mean per-token entropy of routing probabilities over the log of their count."""
    p = np.asarray(probs, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    per_token = -(p * np.log(np.where(p > 0, p, 1))).sum(axis=1)
    return float(per_token.mean() / np.log(p.shape[1]))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in nats between two nonnegative vectors, each normalized to sum to 1."""
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a: np.ndarray) -> float:
        support = a > 0
        return float((a[support] * np.log(a[support] / m[support])).sum())

    return (kl(p) + kl(q)) / 2


def label_stats(indices: np.ndarray, labels: np.ndarray, n_experts: int) -> dict[str, Any]:
    """NMI between label and expert over all assignments, and pairwise JS divergence between label groups."""
    names, label_index = np.unique(labels, return_inverse=True)
    joint = np.zeros((len(names), n_experts))
    np.add.at(joint, (np.repeat(label_index, indices.shape[1]), indices.ravel()), 1)
    h_label, h_expert = entropy(joint.sum(axis=1)), entropy(joint.sum(axis=0))
    mutual = max(0.0, h_label + h_expert - entropy(joint))
    js = np.zeros((len(names), len(names)))
    for a, b in itertools.combinations(range(len(names)), 2):
        js[a, b] = js[b, a] = js_divergence(joint[a], joint[b])
    return {"labels": names.tolist(), "NMI": mutual / np.sqrt(h_label * h_expert), "JS divergence": js}


def split_half_predictability(
    indices: np.ndarray,
    tokens: np.ndarray,
    scores: np.ndarray | None = None,
    docs: np.ndarray | None = None,
    min_count: int = 5,
    seed: int = 0,
) -> dict[str, float]:
    """Held-out accuracy of predicting the top-1 expert from the token id, its coverage and a majority baseline."""
    expert = top1(indices, scores)
    if docs is None:
        train = np.arange(len(tokens)) < len(tokens) // 2
    else:
        ids = np.unique(docs)
        train = np.isin(docs, np.random.default_rng(seed).permutation(ids)[: len(ids) // 2])
    n_experts = int(indices.max()) + 1
    pairs, pair_counts = np.unique(tokens[train].astype(np.int64) * n_experts + expert[train], return_counts=True)
    pair_token, pair_expert = pairs // n_experts, pairs % n_experts
    order = np.lexsort((-pair_counts, pair_token))
    known, first = np.unique(pair_token[order], return_index=True)
    mode = pair_expert[order][first]
    frequent = np.bincount(np.searchsorted(known, pair_token), weights=pair_counts, minlength=len(known)) >= min_count
    known, mode = known[frequent], mode[frequent]
    test_tokens, test_expert = tokens[~train], expert[~train]
    slot = np.clip(np.searchsorted(known, test_tokens), 0, max(len(known) - 1, 0))
    covered = (known[slot] == test_tokens) if len(known) else np.zeros(len(test_tokens), dtype=bool)
    majority = np.bincount(expert[train]).argmax()
    return {
        "accuracy": float((mode[slot][covered] == test_expert[covered]).mean()) if covered.any() else float("nan"),
        "coverage": float(covered.mean()),
        "majority-expert baseline": float((test_expert[covered] == majority).mean()) if covered.any() else float("nan"),
    }


def coactivation_pmi(indices: np.ndarray, n_experts: int, top_pairs: int = 5) -> dict[str, Any]:
    """PMI of expert pairs chosen for the same token, its summary over co-occurring pairs and the independent value."""
    tokens, k = indices.shape
    counts = np.zeros((n_experts, n_experts))
    for a in range(k):
        for b in range(k):
            np.add.at(counts, (indices[:, a], indices[:, b]), 1)
    own = np.diag(counts)
    upper = np.triu_indices(n_experts, 1)
    together = counts[upper]
    seen = together > 0
    expected = np.outer(own, own)[upper][seen] / tokens
    pmi_values = np.log(together[seen] / expected)
    pmi = np.full((n_experts, n_experts), -np.inf)
    pmi[upper[0][seen], upper[1][seen]] = pmi[upper[1][seen], upper[0][seen]] = pmi_values
    best = np.argsort(pmi_values)[::-1][:top_pairs]
    pairs = [(int(upper[0][seen][i]), int(upper[1][seen][i]), float(pmi_values[i])) for i in best]
    return {
        "PMI": pmi,
        "PMI mean": float(pmi_values.mean()),
        "PMI p95": float(np.quantile(pmi_values, 0.95)),
        "PMI p99": float(np.quantile(pmi_values, 0.99)),
        "PMI max": float(pmi_values.max()),
        "pairs never co-activated": float(1 - seen.mean()),
        "independent-routing PMI": float(np.log((k - 1) * n_experts / (k * (n_experts - 1)))),
        "top pairs": pairs,
    }


def self_test() -> None:
    """Check every statistic on synthetic routing with known answers."""
    rng = np.random.default_rng(0)
    n, experts, k, groups = 40_000, 16, 2, 4
    uniform = np.stack([rng.choice(experts, size=k, replace=False) for _ in range(n)])
    labels = rng.integers(groups, size=n)
    load = load_stats(uniform, experts, scores=np.full((n, k), 0.5))
    assert load["effective experts (tokens)"] > experts - 0.05 and load["load CV"] < 0.05, load
    assert (
        not load["dead experts"] and abs(load["effective experts (weight)"] - load["effective experts (tokens)"]) < 1e-9
    )
    assert label_stats(uniform, labels, experts)["NMI"] < 0.01
    co = coactivation_pmi(uniform, experts)
    assert abs(co["PMI mean"] - co["independent-routing PMI"]) < 0.05, co
    print(f"uniform routing: {load['effective experts (tokens)']:.2f} effective experts, PMI {co['PMI mean']:.3f}")

    per_group = experts // groups
    by_label = labels[:, None] * per_group + np.stack([rng.choice(per_group, size=k, replace=False) for _ in range(n)])
    stats = label_stats(by_label, labels, experts)
    expected_nmi = np.sqrt(np.log(groups) / np.log(experts))
    off = stats["JS divergence"][~np.eye(groups, dtype=bool)]
    assert abs(stats["NMI"] - expected_nmi) < 0.01 and np.allclose(off, np.log(2)), (stats["NMI"], expected_nmi)
    print(f"label-partitioned routing: NMI {stats['NMI']:.3f} (expected {expected_nmi:.3f}), JS log 2 between labels")

    half = uniform % (experts // 2)
    half[:, 1] = np.where(half[:, 1] == half[:, 0], (half[:, 0] + 1) % (experts // 2), half[:, 1])
    assert len(load_stats(half, experts)["dead experts"]) == experts // 2
    paired = np.stack([2 * (uniform[:, 0] // 2), 2 * (uniform[:, 0] // 2) + 1], axis=1)
    top = coactivation_pmi(paired, experts)["top pairs"][0]
    assert top[1] == top[0] + 1 and top[0] % 2 == 0 and abs(top[2] - np.log(experts / 2)) < 0.05, top
    print(f"experts always paired: top pair PMI {top[2]:.2f} (expected log {experts // 2} = {np.log(experts / 2):.2f})")

    vocab = 200
    tokens = rng.integers(vocab, size=n)
    determined = np.stack([tokens % experts, (tokens + 1) % experts], axis=1)
    exact = split_half_predictability(determined, tokens, docs=np.arange(n) // 50)
    noise = split_half_predictability(uniform, tokens)
    assert exact["accuracy"] == 1.0 and exact["coverage"] == 1.0, exact
    assert noise["accuracy"] < 0.15, noise
    probs = np.full((n, experts), 1 / experts)
    assert abs(router_entropy(probs) - 1) < 1e-12 and router_entropy(np.eye(experts)) == 0
    print(f"token-determined routing: split-half accuracy {exact['accuracy']:.2f}; random: {noise['accuracy']:.3f}")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print every statistic the inputs allow."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("indices", nargs="?", help=".npy file of routed expert indices [N, k]")
    parser.add_argument("--n-experts", type=int, help="number of experts (default: largest index + 1)")
    parser.add_argument("--scores", help=".npy file of routing weights [N, k]")
    parser.add_argument("--probs", help=".npy file of full router probabilities [N, E]")
    parser.add_argument("--labels", help=".npy file with one label per token")
    parser.add_argument("--tokens", help=".npy file with one token id per token")
    parser.add_argument("--docs", help=".npy file with one document id per token, for the split-half test")
    parser.add_argument("--min-count", type=int, default=5, help="training occurrences a token id needs")
    parser.add_argument("--top-pairs", type=int, default=5, help="expert pairs with the highest PMI to print")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.indices is None:
        parser.error("give INDICES or --self-test")
    indices = np.load(args.indices).astype(np.int64)
    if indices.ndim != 2:
        raise ValueError(f"expected indices [N, k], got shape {indices.shape}")
    n_experts = args.n_experts or int(indices.max()) + 1
    scores = np.load(args.scores) if args.scores else None

    print(f"{len(indices)} tokens, top-{indices.shape[1]} of {n_experts} experts")
    load = load_stats(indices, n_experts, scores)
    results: dict[str, Any] = {"tokens": len(indices), "k": indices.shape[1], "experts": n_experts, "load": load}
    for name, value in load.items():
        print(f"  {name}: {value:.4g}" if isinstance(value, float) else f"  {name}: {value}")
    if scores is not None:
        results["top-k weight entropy / log k"] = router_entropy(scores)
        print(f"  top-k weight entropy / log k: {results['top-k weight entropy / log k']:.4g}")
    if args.probs:
        results["router entropy / log E"] = router_entropy(np.load(args.probs))
        print(f"  router entropy / log E: {results['router entropy / log E']:.4g}")
    if args.labels:
        stats = label_stats(indices, np.load(args.labels), n_experts)
        results["labels"] = stats
        print(
            f"\nlabel vs expert: NMI {stats['NMI']:.4g}\n| JS (nats) | " + " | ".join(map(str, stats["labels"])) + " |"
        )
        print("|---" * (len(stats["labels"]) + 1) + "|")
        for name, row in zip(stats["labels"], stats["JS divergence"], strict=True):
            print(f"| {name} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    if args.tokens:
        docs = np.load(args.docs) if args.docs else None
        split = split_half_predictability(indices, np.load(args.tokens), scores, docs, args.min_count, args.seed)
        results["split half"] = split
        print("\ntoken id -> top-1 expert, held-out half:")
        for name, value in split.items():
            print(f"  {name}: {value:.4g}")
    if indices.shape[1] > 1:
        co = coactivation_pmi(indices, n_experts, args.top_pairs)
        results["co-activation"] = {name: value for name, value in co.items() if name != "PMI"}
        print("\nco-activation:")
        for name, value in co.items():
            if name == "top pairs":
                print("  top pairs: " + ", ".join(f"({a}, {b}) {v:.3g}" for a, b, v in value))
            elif name != "PMI":
                print(f"  {name}: {value:.4g}")
    write_json(args.json, results)


if __name__ == "__main__":
    main()
