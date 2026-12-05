"""Per-head attention-pattern statistics at sampled query positions, and an induction (copy) evaluator.

All functions take one sequence (one document) at a time; loop over the documents of a packed or batched input.

`causal_logits(q, k, positions, scale=None)` computes the attention logits `[H, Q, T]` of the queries at `positions`
against every key, with keys after the query masked to `-inf`; `q` is `[T, H, Dh]` and `k` is `[T, H_kv, Dh]` (grouped
query attention repeats each key head `H // H_kv` times), and `scale` defaults to `Dh ** -0.5`. Pass the q and k the
kernel actually uses (after rotary embedding and any q/k normalization). `pattern_stats(probs, positions, local=16,
far=512, logits=None)` reduces attention probabilities `[H, Q, T]` (from `causal_logits` or recorded directly) to one
mean per head over the queries: entropy (nats), entropy normalized by the log of the visible key count, mean distance
to the attended key, mass on the query itself, on the previous token, within `local` tokens, beyond `far` tokens, and
on position 0 (the sink); with `logits`, also the mean and maximum of each query's largest logit and of its
log-sum-exp. `head_stats(q, k, positions=None, ...)` does both, at `sample_positions(T, n, skip)` by default.

`repeated_span_batch(batch, span, distance, vocab, prefix=(), seed=0)` builds token rows `[prefix, A, filler, A]`
with random spans `A` of length `span` repeated `distance` tokens later, tokens drawn uniformly from the half-open
range `vocab`; it returns the tokens and the position where the repeat starts. At a query `t` inside the repeat the
next token sits at `t - distance + 1` in the first copy. `repeat_positions(start, span, skip=4)` gives the query
positions to score, skipping the first `skip` tokens of the repeat, where a head cannot yet know it is in a copy.
`induction_scores(probs, positions, distance)` gives each head's mean mass on that key (induction), on `t - distance`
(the earlier copy of the current token) and the uniform baseline `1 / (t + 1)`. `copy_scores(logits, tokens,
positions)` gives the model's greedy next-token accuracy and mean negative log-likelihood at those positions.

Import it with this directory on `sys.path` from any Python environment that has torch. `--self-test` checks every
statistic on hand-built heads on the CPU.

Usage:
  from attention import head_stats, induction_scores, repeated_span_batch, repeat_positions, causal_logits
  stats = head_stats(q, k)
  tokens, start = repeated_span_batch(8, span=64, distance=256, vocab=(1000, 30000), prefix=(bos,))
  python attention.py --self-test
"""

import argparse
import math
from collections.abc import Sequence

import torch


def sample_positions(length: int, n: int = 128, skip: int = 16, device: torch.device | None = None) -> torch.Tensor:
    """Up to n evenly spaced query positions from skip to length - 1."""
    if length <= skip:
        raise ValueError(f"sequence of {length} tokens is not longer than skip={skip}")
    return torch.linspace(skip, length - 1, min(n, length - skip), device=device).long().unique()


def causal_logits(
    q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, scale: float | None = None
) -> torch.Tensor:
    """Attention logits [H, Q, T] of the queries at positions, with future keys masked to -inf."""
    heads, kv_heads = q.shape[1], k.shape[1]
    if heads % kv_heads:
        raise ValueError(f"{heads} query heads is not a multiple of {kv_heads} key heads")
    keys = k.float().repeat_interleave(heads // kv_heads, dim=1)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    logits = torch.einsum("qhd,thd->hqt", q.float()[positions], keys) * scale
    future = torch.arange(k.shape[0], device=k.device)[None, :] > positions[:, None]
    return logits.masked_fill(future[None], float("-inf"))


def pattern_stats(
    probs: torch.Tensor,
    positions: torch.Tensor,
    local: int = 16,
    far: int = 512,
    logits: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Mean over queries, per head, of entropy, distance and positional masses of attention probabilities."""
    probs = probs.float()
    distance = positions[:, None] - torch.arange(probs.shape[-1], device=probs.device)[None, :]
    visible = distance >= 0
    entropy = torch.special.entr(probs).sum(dim=-1)
    stats = {
        "entropy": entropy,
        "normalized entropy": entropy / visible.sum(dim=-1).clamp_min(2).float().log(),
        "mean distance": (probs * distance.clamp_min(0)).sum(dim=-1),
        "self mass": (probs * (distance == 0)).sum(dim=-1),
        "previous-token mass": (probs * (distance == 1)).sum(dim=-1),
        f"mass within {local}": (probs * (visible & (distance <= local))).sum(dim=-1),
        f"mass beyond {far}": (probs * (distance > far)).sum(dim=-1),
        "sink mass": probs[..., 0],
    }
    means = {name: value.mean(dim=-1) for name, value in stats.items()}
    if logits is not None:
        top = logits.float().amax(dim=-1)
        lse = torch.logsumexp(logits.float(), dim=-1)
        means |= {
            "max logit (mean)": top.mean(dim=-1),
            "max logit (max)": top.amax(dim=-1),
            "log-sum-exp (mean)": lse.mean(dim=-1),
            "log-sum-exp (max)": lse.amax(dim=-1),
        }
    return means


def head_stats(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor | None = None,
    n: int = 128,
    skip: int = 16,
    scale: float | None = None,
    local: int = 16,
    far: int = 512,
) -> dict[str, torch.Tensor]:
    """Pattern statistics per head from one sequence's q [T, H, Dh] and k [T, H_kv, Dh]."""
    if positions is None:
        positions = sample_positions(q.shape[0], n, skip, device=q.device)
    logits = causal_logits(q, k, positions, scale)
    return pattern_stats(torch.softmax(logits, dim=-1), positions, local, far, logits)


def repeated_span_batch(
    batch: int,
    span: int,
    distance: int,
    vocab: tuple[int, int],
    prefix: Sequence[int] = (),
    seed: int = 0,
) -> tuple[torch.Tensor, int]:
    """Token rows [prefix, A, filler, A] with random spans A repeated distance tokens later; returns (tokens, start)."""
    if distance < span:
        raise ValueError(f"distance {distance} is shorter than span {span}: the copies would overlap")
    generator = torch.Generator().manual_seed(seed)
    body = torch.randint(*vocab, (batch, distance + span), generator=generator)
    body[:, distance:] = body[:, :span]
    head = torch.tensor(list(prefix), dtype=torch.long).expand(batch, len(prefix))
    return torch.cat([head, body], dim=1), len(prefix) + distance


def repeat_positions(start: int, span: int, skip: int = 4) -> torch.Tensor:
    """Query positions inside the repeat whose next token is also inside it, skipping the first skip tokens."""
    return torch.arange(start + skip, start + span - 1)


def induction_scores(probs: torch.Tensor, positions: torch.Tensor, distance: int) -> dict[str, torch.Tensor]:
    """Mean mass per head on the token after the earlier copy, on the earlier copy itself, and the uniform baseline."""
    probs = probs.float()
    heads = probs.shape[0]

    def mass_at(keys: torch.Tensor) -> torch.Tensor:
        return probs.gather(-1, keys.view(1, -1, 1).expand(heads, -1, 1)).squeeze(-1).mean(dim=-1)

    return {
        "induction mass": mass_at(positions - distance + 1),
        "earlier-copy mass": mass_at(positions - distance),
        "uniform baseline": (1.0 / (positions + 1).float()).mean().expand(heads),
    }


def copy_scores(logits: torch.Tensor, tokens: torch.Tensor, positions: torch.Tensor) -> dict[str, float]:
    """Greedy next-token accuracy and mean NLL at positions, from logits [B, T, V] and tokens [B, T]."""
    picked = logits[:, positions].float()
    targets = tokens[:, positions + 1]
    nll = torch.nn.functional.cross_entropy(picked.flatten(0, 1), targets.flatten(), reduction="mean")
    return {"accuracy": float((picked.argmax(dim=-1) == targets).float().mean()), "NLL": float(nll)}


def self_test() -> None:
    """Check pattern statistics and the induction evaluator on hand-built heads."""
    length, sharp = 64, 50.0
    position = torch.arange(length)
    onehot = torch.eye(length)
    q = torch.stack(
        [sharp * onehot[(position - 1).clamp_min(0)], sharp * onehot[[0] * length], 0 * onehot, sharp * onehot], dim=1
    )
    k = onehot[:, None, :]
    stats = head_stats(q, k, scale=1.0, local=4, far=32)
    positions = sample_positions(length)
    expected: dict[str, list[float | torch.Tensor | None]] = {
        "previous-token mass": [1, 0, None, 0],
        "sink mass": [0, 1, None, 0],
        "self mass": [0, 0, None, 1],
        "normalized entropy": [0, 0, 1, 0],
        "mean distance": [1, None, positions.float().mean() / 2, 0],
    }
    for name, values in expected.items():
        for head, value in enumerate(values):
            if value is not None:
                assert abs(float(stats[name][head]) - float(value)) < 1e-3, (name, head, stats[name])
    far_share = (positions - 32).clamp_min(0).float() / (positions + 1).float()
    assert abs(float(stats["mass beyond 32"][2]) - float(far_share.mean())) < 1e-5, stats["mass beyond 32"]
    assert abs(float(stats["log-sum-exp (max)"][2]) - math.log(length)) < 1e-5, stats["log-sum-exp (max)"]
    print("hand-built previous-token, sink, uniform and self heads: masses, distances and entropies as expected")

    span, distance = 20, 30
    tokens, start = repeated_span_batch(2, span, distance, vocab=(10, 50_000), prefix=(1,))
    assert tokens.shape == (2, 1 + distance + span) and torch.equal(tokens[:, start:], tokens[:, 1 : 1 + span])
    queries = repeat_positions(start, span)
    row = tokens[0]
    oracle = torch.zeros(2, len(queries), tokens.shape[1])
    logits = torch.zeros(1, tokens.shape[1], 50_000)
    for i, t in enumerate(queries.tolist()):
        earlier = max(j for j in range(t) if row[j] == row[t])
        oracle[0, i, earlier + 1] = 1
        oracle[1, i, : t + 1] = 1 / (t + 1)
        logits[0, t, row[earlier + 1]] = 10
    scores = induction_scores(oracle, queries, distance)
    assert abs(float(scores["induction mass"][0]) - 1) < 1e-6, scores
    assert abs(float(scores["induction mass"][1] - scores["uniform baseline"][1])) < 1e-6, scores
    copy = copy_scores(logits, tokens[:1], queries)
    assert copy["accuracy"] == 1.0, copy
    print(
        f"oracle induction head: mass {float(scores['induction mass'][0]):.2f} vs uniform"
        f" {float(scores['uniform baseline'][0]):.3f}; oracle copier accuracy {copy['accuracy']:.2f}"
    )
    print("self-test passed")


def main() -> None:
    """Run the self-test."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("this module is imported; run it only with --self-test")
    self_test()


if __name__ == "__main__":
    main()
