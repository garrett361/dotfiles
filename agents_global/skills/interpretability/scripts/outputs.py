"""Output-side metrics for interventions: fp32 logits, per-token NLL, entropy and top-1 changes, a temperature test on
centered logits, the share of a direction in the unembedding's null space, logit variance and unigram alignment.

`fp32_logits(h, weight, softcap=None)` rounds the final hidden state to the head weight's dtype (as the model feeds
it), then computes the logits in fp32, optionally softcapped as `softcap * tanh(z / softcap)`. A low-precision matmul
quantizes logits coarsely near the cap and creates argmax ties. `token_metrics(logits, target)` gives per-token NLL
(NaN at `ignore_index`), entropy and top-1; `compare(base, alt, target)` gives per-token changes and `KL(base||alt)`.

`centered_logit_fit(z0, z1, weights=None)` tests whether an intervention acts as a temperature change: per token, the
cosine between the centered logits of the two passes and the least-squares slope `a` in `z0 ~ a z1` (a pure
temperature change gives cosine 1 and `a` away from 1), plus the residual fraction. Unweighted, every vocabulary entry
counts equally; with `weights=mean_probability(z0, z1)` the entries that carry probability dominate. The two can
disagree, even on which side of 1 the slope falls, so report the entropy change as the summary.

`heldout_temperature(logits, target, doc_ids, temperatures)` asks whether one model's loss can be cut by an output
temperature: it scores the NLL of `logits / T` for each `T`, picks the best `T` on even-numbered documents and returns
the saving over `T = 1` on the odd-numbered ones, pooled per token and per held-out document (for an interval). The
best `T` always saves something on the documents that chose it, so only the held-out saving is evidence.

`null_space_basis(weight, k)` returns the bottom-k right singular vectors `V0` ([D, k]) of an unembedding `W` ([V, D]),
or of an effective unembedding the caller builds (e.g. `W` times a final norm's gain); `null_share(V0, v)` is
`rho = ||V0^T v|| / ||v||` per vector, near 1 for a direction the head barely reads. `logit_variance(weight, v)` is the
variance over the vocabulary of `W v / (||W_row|| ||v||)`, small for directions that move every logit alike.
`unigram_correlation(values, log_unigram)` correlates per-token logits (or a logit change) with log unigram
frequency over the vocabulary, and `kl_to_unigram(logits, log_unigram)` gives `KL(p||unigram)` and `KL(unigram||p)`.

Import it with this directory on `sys.path` from any Python environment that has torch. `--self-test` checks every
function on synthetic heads with known answers on CPU.

Usage:
  from outputs import compare, fp32_logits, token_metrics
  base, alt = fp32_logits(h_base, lm_head.weight, softcap=c), fp32_logits(h_ablated, lm_head.weight, softcap=c)
  changes = compare(base, alt, targets)
  python outputs.py --self-test
"""

import argparse
import math

import torch
import torch.nn.functional as F


def fp32_logits(h: torch.Tensor, weight: torch.Tensor, softcap: float | None = None) -> torch.Tensor:
    """Logits in fp32 from the hidden state rounded to the weight's dtype, optionally softcapped."""
    logits = F.linear(h.to(weight.dtype).float(), weight.float())
    return logits if softcap is None else softcap * torch.tanh(logits / softcap)


def token_metrics(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = -100) -> dict[str, torch.Tensor]:
    """Per-token NLL (NaN where target is ignore_index), entropy and top-1 token from [..., V] logits."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    nll = -logp.gather(-1, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    nll = torch.where(target == ignore_index, torch.full_like(nll, math.nan), nll)
    entropy = -(logp.exp() * logp).sum(dim=-1)
    return {"nll": nll, "entropy": entropy, "top1": logits.argmax(dim=-1)}


def compare(
    base: torch.Tensor, alt: torch.Tensor, target: torch.Tensor, ignore_index: int = -100
) -> dict[str, torch.Tensor]:
    """Per-token alt-minus-base NLL and entropy, whether top-1 changed, and KL(base || alt)."""
    before, after = token_metrics(base, target, ignore_index), token_metrics(alt, target, ignore_index)
    logp_base, logp_alt = torch.log_softmax(base.float(), dim=-1), torch.log_softmax(alt.float(), dim=-1)
    return {
        "dnll": after["nll"] - before["nll"],
        "dentropy": after["entropy"] - before["entropy"],
        "top1_changed": after["top1"] != before["top1"],
        "kl": (logp_base.exp() * (logp_base - logp_alt)).sum(dim=-1),
    }


def heldout_temperature(
    logits: torch.Tensor,
    target: torch.Tensor,
    doc_ids: torch.Tensor,
    temperatures: torch.Tensor,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    """Best output temperature on even documents and its NLL saving over T = 1 on odd documents."""
    if not (temperatures == 1).any():
        raise ValueError("temperatures must include 1, the baseline")
    keep = target != ignore_index
    logits, target, doc_ids = logits[keep].float(), target[keep], doc_ids[keep]
    _, doc_index = torch.unique(doc_ids, return_inverse=True)
    held_out = doc_index % 2 == 1
    nll = torch.stack([token_metrics(logits / t, target)["nll"] for t in temperatures])
    best = int(nll[:, ~held_out].mean(dim=1).argmin())
    saving = nll[int((temperatures == 1).nonzero()[0])] - nll[best]
    per_doc = torch.zeros(int(doc_index.max()) + 1).index_add_(0, doc_index, saving)
    counts = torch.bincount(doc_index, minlength=len(per_doc)).float()
    odd_docs = torch.arange(len(per_doc)) % 2 == 1
    return {
        "select nll": nll[:, ~held_out].mean(dim=1),
        "best temperature": temperatures[best],
        "held-out saving per token": saving[held_out].mean(),
        "held-out saving per document": per_doc[odd_docs] / counts[odd_docs],
        "held-out tokens per document": counts[odd_docs],
    }


def mean_probability(z0: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
    """Average of the two passes' output distributions, the weights for a probability-weighted fit."""
    return 0.5 * (torch.softmax(z0.float(), dim=-1) + torch.softmax(z1.float(), dim=-1))


def centered_logit_fit(
    z0: torch.Tensor, z1: torch.Tensor, weights: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """Per-token cosine, slope a in z0 ~ a z1 and residual fraction of the (weighted) centered logits."""
    z0, z1 = z0.float(), z1.float()
    w = torch.full_like(z0, 1 / z0.shape[-1]) if weights is None else weights.float()
    y0 = z0 - (w * z0).sum(dim=-1, keepdim=True) / w.sum(dim=-1, keepdim=True)
    y1 = z1 - (w * z1).sum(dim=-1, keepdim=True) / w.sum(dim=-1, keepdim=True)
    cross, norm0, norm1 = (w * y0 * y1).sum(dim=-1), (w * y0 * y0).sum(dim=-1), (w * y1 * y1).sum(dim=-1)
    slope = cross / norm1
    residual = (w * (y0 - slope.unsqueeze(-1) * y1).square()).sum(dim=-1).sqrt() / norm0.sqrt()
    return {"cosine": cross / (norm0 * norm1).sqrt(), "slope": slope, "residual": residual}


def null_space_basis(weight: torch.Tensor, k: int) -> torch.Tensor:
    """Bottom-k right singular vectors [D, k] of a [V, D] unembedding, from its fp64 Gram matrix."""
    w = weight.double()
    _, vectors = torch.linalg.eigh(w.T @ w)
    return vectors[:, :k]


def null_share(basis: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """rho = ||V0^T v|| / ||v|| for each vector along v's last axis."""
    v = v.double()
    return (v @ basis.double()).norm(dim=-1) / v.norm(dim=-1)


def logit_variance(weight: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Variance over the vocabulary of W v / (||W_row|| ||v||) for each vector along v's last axis."""
    w, v = weight.float(), v.float()
    cosines = (v @ w.T) / (w.norm(dim=-1) * v.norm(dim=-1, keepdim=True))
    return cosines.var(dim=-1)


def unigram_correlation(values: torch.Tensor, log_unigram: torch.Tensor) -> torch.Tensor:
    """Pearson correlation over the vocabulary between each token's values [..., V] and log unigram frequency [V]."""
    x = values.double() - values.double().mean(dim=-1, keepdim=True)
    y = log_unigram.double() - log_unigram.double().mean()
    return (x * y).sum(dim=-1) / (x.norm(dim=-1) * y.norm())


def kl_to_unigram(logits: torch.Tensor, log_unigram: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-token KL(p || unigram) and KL(unigram || p), with log_unigram normalized here."""
    logp = torch.log_softmax(logits.double(), dim=-1)
    logq = torch.log_softmax(log_unigram.double(), dim=-1).expand_as(logp)
    return {
        "kl_model_to_unigram": (logp.exp() * (logp - logq)).sum(dim=-1),
        "kl_unigram_to_model": (logq.exp() * (logq - logp)).sum(dim=-1),
    }


def self_test() -> None:
    """Check every metric on synthetic logits and heads with known answers."""
    torch.manual_seed(0)
    vocab, width, tokens = 50, 8, 6
    weight = torch.randn(vocab, width).to(torch.bfloat16)
    h = torch.randn(tokens, width)
    logits = fp32_logits(h, weight, softcap=3.0)
    expected = 3.0 * torch.tanh((h.to(torch.bfloat16).float() @ weight.float().T) / 3.0)
    assert logits.dtype == torch.float32 and torch.equal(logits, expected) and logits.abs().max() < 3.0
    print("fp32_logits: fp32 from bf16-rounded inputs, softcap bounds the logits")

    target = torch.tensor([0, 1, 2, -100, 4, 5])
    flat = token_metrics(torch.zeros(tokens, vocab), target)
    assert torch.allclose(flat["entropy"], torch.full((tokens,), math.log(vocab)))
    assert torch.isnan(flat["nll"][3]) and torch.allclose(flat["nll"][[0, 1, 2, 4, 5]], torch.tensor(math.log(vocab)))
    same = compare(logits, logits, target)
    assert torch.equal(same["kl"], torch.zeros(tokens)) and not same["top1_changed"].any()
    print("token_metrics, compare: uniform logits give log V; ignored targets are NaN; identical passes give 0")

    docs = torch.arange(4000).repeat_interleave(8)
    true_logits = 2 * torch.randn(len(docs), vocab)
    sampled = torch.distributions.Categorical(logits=true_logits).sample()
    grid = torch.linspace(0.6, 1.6, 21)
    overconfident = heldout_temperature(1.25 * true_logits, sampled, docs, grid)
    calibrated = heldout_temperature(true_logits, sampled, docs, grid)
    assert abs(float(overconfident["best temperature"]) - 1.25) < 0.1, overconfident["best temperature"]
    assert overconfident["held-out saving per token"] > 0.01 and abs(calibrated["best temperature"] - 1) < 0.1
    assert abs(float(calibrated["held-out saving per token"])) < 2e-3, calibrated["held-out saving per token"]
    print(
        f"heldout_temperature: logits 1.25x too sharp pick T {float(overconfident['best temperature']):.2f} and save"
        f" {float(overconfident['held-out saving per token']):.3f} nats on held-out documents; calibrated ones save"
        f" {float(calibrated['held-out saving per token']):.4f}"
    )

    hotter = logits / 2.0
    for weights in (None, mean_probability(logits, hotter)):
        fit = centered_logit_fit(logits, hotter, weights)
        assert torch.allclose(fit["cosine"], torch.ones(tokens), atol=1e-5)
        assert torch.allclose(fit["slope"], torch.full((tokens,), 2.0), atol=1e-4)
        assert fit["residual"].max() < 1e-3
    shifted = logits.clone()
    shifted[:, :5] += 4.0
    unweighted = centered_logit_fit(logits, shifted)["slope"]
    weighted = centered_logit_fit(logits, shifted, mean_probability(logits, shifted))["slope"]
    assert not torch.allclose(unweighted, weighted, atol=1e-2)
    print("centered_logit_fit: a temperature change gives cosine 1 and slope 2 weighted or not; weighting matters")

    rotation, _ = torch.linalg.qr(torch.randn(width, width))
    singular = torch.tensor([5.0, 4, 3, 2, 1, 1, 1e-4, 1e-4])
    left, _ = torch.linalg.qr(torch.randn(vocab, width))
    head = (left * singular) @ rotation.T
    basis = null_space_basis(head, 2)
    hidden_direction, read_direction = rotation[:, 6], rotation[:, 0]
    assert torch.allclose(null_share(basis, hidden_direction), torch.tensor(1.0, dtype=torch.float64), atol=1e-6)
    assert null_share(basis, read_direction) < 1e-6
    assert logit_variance(head, hidden_direction) < 1e-6 < logit_variance(head, read_direction)
    print("null_space_basis, null_share, logit_variance: a near-null direction has rho 1 and tiny logit variance")

    log_unigram = torch.log_softmax(torch.randn(vocab), dim=-1)
    aligned = log_unigram.expand(tokens, vocab) + torch.randn(tokens, 1)
    assert torch.allclose(unigram_correlation(aligned, log_unigram), torch.ones(tokens, dtype=torch.float64))
    kl = kl_to_unigram(aligned, log_unigram)
    assert kl["kl_model_to_unigram"].abs().max() < 1e-10 and kl["kl_unigram_to_model"].abs().max() < 1e-10
    assert (kl_to_unigram(logits, log_unigram)["kl_model_to_unigram"] > 0).all()
    print("unigram_correlation, kl_to_unigram: logits equal to log unigram plus a constant give 1 and 0")
    print("self-test passed")


def main() -> None:
    """Parse arguments and run the self-test."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    if not parser.parse_args().self_test:
        parser.error("this module is imported; run it only with --self-test")
    self_test()


if __name__ == "__main__":
    main()
