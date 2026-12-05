"""Logit lens and Jacobian lens: read an intermediate residual stream through the model's own output head.

`readout` is a user-supplied callable mapping a residual vector `[..., D]` to logits `[..., V]`, usually the final
normalization followed by the unembedding (compute it in fp32). The logit lens is `readout(h)` for a layer's residual
`h`. `lens_scores(lens_logits, final_logits, targets=None)` scores any lens against the model's final logits: top-1
agreement with the final prediction, mean `KL(final || lens)` in nats, and top-1 accuracy against `targets` if given.

The Jacobian lens first maps `h` to the final residual with the average Jacobian `J[l]` of the final residual with
respect to layer `l`'s residual, then applies `readout`. `cotangent_basis(unembed, k, rows=None)` returns the top-`k`
right singular vectors `U[k, D]` of the unembedding (optionally restricted to `rows`, e.g. frequent tokens) and the
share of its squared Frobenius norm they hold. Since logits only see `W_U J[l]`, and `W_U ~= W_U U^T U`, fitting
`U J[l]` (k vector-Jacobian products) instead of all of `J[l]` (D of them) reproduces `W_U J[l]` up to the error of
replacing `W_U` with its best rank-k approximation (exact once `k` reaches its rank).
`fit_jacobian_lens(forward, batches, basis, positions=None)` runs `forward(batch)`, which must return the list of layer
residuals (tensors still in the autograd graph, sharing the final residual's leading axes) and the final residual; for
each basis vector `u[k]` it backpropagates `u[k]` from every kept position of the final residual and averages each
layer's gradient over the kept positions. It returns `J[l] = U^T (U J[l])`, each `[D, D_l]`.
`jacobian_lens(h, J, readout)` applies it. With sequence mixing (attention), the gradient at position `p` also
collects paths through later positions, so the fitted map is a position-averaged total sensitivity, not the
same-position Jacobian.

Import it with this directory on `sys.path` from any Python environment that has torch. `--self-test` checks the
lenses on a toy residual MLP stack on the CPU.

Usage:
  from lens import cotangent_basis, fit_jacobian_lens, jacobian_lens, lens_scores
  basis, captured = cotangent_basis(model_head_weight, k=256)
  J = fit_jacobian_lens(forward, fit_batches, basis, positions=lambda b: b["mask"])
  scores = lens_scores(jacobian_lens(h[l], J[l], readout), final_logits, targets)
  python lens.py --self-test
"""

import argparse
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

Readout = Callable[[torch.Tensor], torch.Tensor]
Forward = Callable[[Any], tuple[Sequence[torch.Tensor], torch.Tensor]]


def logit_lens(h: torch.Tensor, readout: Readout) -> torch.Tensor:
    """Logits of an intermediate residual read through the final readout."""
    return readout(h)


def lens_scores(
    lens_logits: torch.Tensor, final_logits: torch.Tensor, targets: torch.Tensor | None = None
) -> dict[str, float]:
    """Top-1 agreement with the final prediction, mean KL(final || lens), and optional top-1 accuracy."""
    lens_logp = torch.log_softmax(lens_logits.float(), dim=-1)
    final_logp = torch.log_softmax(final_logits.float(), dim=-1)
    kl = (final_logp.exp() * (final_logp - lens_logp)).sum(dim=-1)
    top = lens_logits.argmax(dim=-1)
    scores = {
        "top-1 agreement": float((top == final_logits.argmax(dim=-1)).float().mean()),
        "KL(final || lens)": float(kl.mean()),
    }
    if targets is not None:
        scores["top-1 accuracy"] = float((top == targets).float().mean())
        scores["final top-1 accuracy"] = float((final_logits.argmax(dim=-1) == targets).float().mean())
    return scores


def cotangent_basis(unembed: torch.Tensor, k: int, rows: torch.Tensor | None = None) -> tuple[torch.Tensor, float]:
    """Top-k right singular vectors [k, D] of the unembedding (or its rows subset) and their energy share."""
    w = (unembed if rows is None else unembed[rows]).double()
    eigvals, eigvecs = torch.linalg.eigh(w.T @ w)
    eigvals, eigvecs = eigvals.clamp_min(0).flip(0), eigvecs.flip(1)
    return eigvecs[:, :k].T.float().contiguous(), float(eigvals[:k].sum() / eigvals.sum())


def fit_jacobian_lens(
    forward: Forward,
    batches: Iterable[Any],
    basis: torch.Tensor,
    positions: Callable[[Any], torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """Average Jacobian [D, D_l] of the final residual w.r.t. each layer's residual, projected onto the basis."""
    sums: list[torch.Tensor] = []
    count = 0
    for batch in batches:
        with torch.enable_grad():
            residuals, final = forward(batch)
            width = final.shape[-1]
            keep = torch.ones(final.shape[:-1], dtype=torch.bool, device=final.device)
            if positions is not None:
                keep = positions(batch).to(device=final.device, dtype=torch.bool)
            keep = keep.reshape(-1)
            if not sums:
                sums = [torch.zeros(len(basis), r.shape[-1], dtype=torch.float64) for r in residuals]
            cotangent = torch.zeros(keep.numel(), width, dtype=final.dtype, device=final.device)
            for i, u in enumerate(basis):
                cotangent[keep] = u.to(device=final.device, dtype=final.dtype)
                grads = torch.autograd.grad(
                    final, residuals, grad_outputs=cotangent.view_as(final), retain_graph=i < len(basis) - 1
                )
                for total, grad in zip(sums, grads, strict=True):
                    total[i] += grad.reshape(keep.numel(), -1)[keep].double().sum(dim=0).cpu()
        count += int(keep.sum())
    if count == 0:
        raise ValueError("no positions were kept: check the batches and the positions mask")
    projector = basis.double().cpu().T
    return [(projector @ (total / count)).float() for total in sums]


def jacobian_lens(h: torch.Tensor, jacobian: torch.Tensor, readout: Readout) -> torch.Tensor:
    """Logits of a layer's residual mapped to the final residual by its fitted Jacobian."""
    return readout(h.float() @ jacobian.to(h.device).T)


class ToyResidualStack(nn.Module):
    """Residual blocks x <- x + w_out act(w_in x), a final RMS norm and an unembedding, returning every residual."""

    def __init__(self, width: int, vocab: int, depth: int, linear: bool, unembed: torch.Tensor | None = None) -> None:
        super().__init__()
        self.act: nn.Module = nn.Identity() if linear else nn.GELU()
        self.w_in = nn.Parameter(torch.randn(depth, 2 * width, width) / width**0.5)
        self.w_out = nn.Parameter(torch.randn(depth, width, 2 * width) * 0.3 / width**0.5)
        self.unembed = nn.Parameter(unembed if unembed is not None else torch.randn(vocab, width))

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        """Final RMS norm and unembedding in fp32."""
        return F.linear(F.rms_norm(h.float(), (h.shape[-1],)), self.unembed.float())

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Return the residual entering each block and the final residual."""
        residuals = []
        x = x.detach().requires_grad_(torch.is_grad_enabled())
        for w_in, w_out in zip(self.w_in, self.w_out, strict=True):
            residuals.append(x)
            x = x + F.linear(self.act(F.linear(x, w_in)), w_out)
        return residuals, x


def self_test() -> None:
    """Check both lenses on toy residual stacks with known exact answers."""
    torch.manual_seed(0)
    width, vocab, depth, rank = 16, 50, 4, 6
    batches = [torch.randn(8, 5, width) for _ in range(3)]
    linear = ToyResidualStack(width, vocab, depth, linear=True)
    with torch.no_grad():
        residuals, final = linear(batches[0])
        final_logits = linear.readout(final)
        assert torch.equal(logit_lens(final, linear.readout), final_logits)

        product = torch.eye(width)
        for w_in, w_out in zip(reversed(linear.w_in), reversed(linear.w_out), strict=True):
            product = product @ (torch.eye(width) + w_out @ w_in)
    full_basis, captured = cotangent_basis(linear.unembed.detach(), width)
    assert abs(captured - 1) < 1e-6, captured
    jacobians = fit_jacobian_lens(linear, batches, full_basis)
    assert torch.allclose(jacobians[0], product, atol=1e-4), (jacobians[0] - product).abs().max()
    with torch.no_grad():
        for layer, h in enumerate(residuals):
            scores = lens_scores(jacobian_lens(h, jacobians[layer], linear.readout), final_logits)
            assert scores["top-1 agreement"] == 1.0 and scores["KL(final || lens)"] < 1e-6, (layer, scores)
    print(f"linear stack: Jacobian lens with a full basis matches the final logits at all {depth} layers")

    low_rank = torch.randn(vocab, rank) @ torch.randn(rank, width)
    stack = ToyResidualStack(width, vocab, depth, linear=True, unembed=low_rank)
    basis, captured = cotangent_basis(low_rank, rank)
    assert abs(captured - 1) < 1e-6, captured
    jacobians = fit_jacobian_lens(stack, batches, basis, positions=lambda b: torch.arange(5).expand(8, 5) >= 1)
    with torch.no_grad():
        residuals, final = stack(batches[0])
        final_logits = stack.readout(final)
        projected = F.linear(jacobian_lens(residuals[0], jacobians[0], lambda h: h), low_rank)
        assert torch.allclose(projected, F.linear(final, low_rank), atol=1e-3), "rank-k basis lost logit directions"
    print(f"rank-{rank} unembedding: {rank} cotangents reproduce the logit-space map of the full Jacobian")

    nonlinear = ToyResidualStack(width, vocab, depth, linear=False)
    jacobians = fit_jacobian_lens(nonlinear, batches, cotangent_basis(nonlinear.unembed.detach(), width)[0])
    with torch.no_grad():
        residuals, final = nonlinear(batches[0])
        final_logits = nonlinear.readout(final)
        for layer, h in enumerate(residuals):
            logit = lens_scores(logit_lens(h, nonlinear.readout), final_logits)
            jac = lens_scores(jacobian_lens(h, jacobians[layer], nonlinear.readout), final_logits)
            assert 0 <= jac["top-1 agreement"] <= 1 and jac["KL(final || lens)"] >= 0, jac
            print(
                f"nonlinear stack, layer {layer}: top-1 agreement logit lens {logit['top-1 agreement']:.2f},"
                f" Jacobian lens {jac['top-1 agreement']:.2f}"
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
