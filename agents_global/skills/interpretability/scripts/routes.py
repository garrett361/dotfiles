"""Route sizes for an intervention's effect: direct vs total effect through a frozen norm scale, exact Shapley values
over factor combinations, integrated gradients along a scale path, and scale-path traces.

`freeze_norm_scale(norm, recorded, scale_fn=rms_scale, bias=None)` replays a norm's per-token scale: the i-th call's
output `y` becomes `bias + (y - bias) * recorded[i] / scale_fn(x)`, where `x` is the norm's input and `recorded[i]` its
scale in a baseline pass (record it with `hooks.capture(norm, fn=scale_fn, inputs=True)`). `rms_scale` is
`rsqrt(mean_d x[d]^2 + eps)` (RMSNorm) and `layer_norm_scale` is `rsqrt(var_d x[d] + eps)` (LayerNorm, whose `bias`
must then be passed). Running the ablation with the scale frozen gives the direct effect; freely, the total effect.
`mediated_share(total, direct)` is `1 - sum|direct| / sum|total|`; a negative share means the norm was compensating.

`shapley(values_by_subset)` takes `v(S)` for every subset `S` of `k` factors, keyed by 0/1 tuples (1 = that factor taken
from the intervened pass), and returns the exact Shapley value of each factor; values may be floats, arrays or tensors
(per-token effects). `interaction`, `singles` and `leave_one_out` read the same table, and `subset_values(evaluate, k)`
builds it by calling `evaluate(combo)` for all `2^k` combinations.

`integrated_gradients(path, loss, steps=16)` attributes `loss(*path(1)) - loss(*path(0))` to the factors returned by
`path(alpha)`: term `i` is the integral over `alpha` in [0, 1] of `dL/dx_i . dx_i/dalpha`, with `dx_i/dalpha` from
`torch.func.jvp` and `dL/dx_i` from autograd, by the midpoint rule. `loss` returns one value per token (the first axis
of every factor) or a scalar; per-token terms need tokens that do not interact inside `loss`. The result carries the
exact difference and the completeness residual `sum|sum_i term_i - exact| / sum|exact|`.

`scale_path(evaluate, alphas)` evaluates an effect along a grid of scale factors (including values above 1), and
`midpoint_nonlinearity(trace)` measures how far the midpoint sits from the straight line between alpha 0 and 1.

Import it with this directory on `sys.path` from any Python environment that has torch. `--self-test` checks every
function on toy problems with known answers on CPU.

Usage:
  from routes import freeze_norm_scale, integrated_gradients, shapley, subset_values
  with capture(norm, fn=partial(rms_scale, eps=norm.eps), inputs=True) as scales: model(batch)
  with ablate_units(mlp.down, [u]), freeze_norm_scale(norm, scales, partial(rms_scale, eps=norm.eps)): model(batch)
  python routes.py --self-test
"""

import argparse
import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import nn

from hooks import capture

Combo = tuple[int, ...]


def rms_scale(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-token RMSNorm scale rsqrt(mean_d x^2 + eps), in float32, with a kept last axis."""
    return torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)


def layer_norm_scale(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Per-token LayerNorm scale rsqrt(var_d x + eps), in float32, with a kept last axis."""
    return torch.rsqrt(x.float().var(dim=-1, unbiased=False, keepdim=True) + eps)


@contextmanager
def freeze_norm_scale(
    norm: nn.Module,
    recorded: Sequence[torch.Tensor],
    scale_fn: Callable[[torch.Tensor], torch.Tensor] = rms_scale,
    bias: torch.Tensor | None = None,
) -> Iterator[None]:
    """Rescale the norm's i-th output so its per-token scale equals recorded[i] instead of the live one."""
    calls = 0

    def rescale(_: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        if calls >= len(recorded):
            raise RuntimeError(f"freeze_norm_scale: call {calls + 1} but {len(recorded)} recorded")
        frozen = recorded[calls].to(output.device)
        calls += 1
        offset = torch.zeros((), device=output.device) if bias is None else bias.to(output.device).float()
        ratio = frozen / scale_fn(args[0])
        return (offset + (output.float() - offset) * ratio).to(output.dtype)

    handle = norm.register_forward_hook(rescale)
    try:
        yield
    finally:
        handle.remove()
    if calls != len(recorded):
        raise RuntimeError(f"freeze_norm_scale on {type(norm).__name__}: {calls} calls but {len(recorded)} recorded")


def mediated_share(total: torch.Tensor | np.ndarray, direct: torch.Tensor | np.ndarray) -> float:
    """1 - sum|direct| / sum|total| over tokens: the part of the total effect that runs through the frozen quantity."""
    return float(1 - np.abs(np.asarray(direct, dtype=np.float64)).sum() / np.abs(np.asarray(total, np.float64)).sum())


def subset_values(evaluate: Callable[[Combo], Any], players: int) -> dict[Combo, Any]:
    """v(combo) for every 0/1 combination of `players` factors."""
    return {combo: evaluate(combo) for combo in itertools.product((0, 1), repeat=players)}


def _players(values: Mapping[Combo, Any]) -> int:
    """Number of factors in a complete subset table, raising if any combination is missing."""
    players = len(next(iter(values)))
    missing = [c for c in itertools.product((0, 1), repeat=players) if c not in values]
    if missing:
        raise ValueError(f"subset table lacks {len(missing)} of {2**players} combinations, e.g. {missing[0]}")
    return players


def _with(combo: Combo, player: int, bit: int) -> Combo:
    """The combination with one factor's bit set."""
    return combo[:player] + (bit,) + combo[player + 1 :]


def shapley(values_by_subset: Mapping[Combo, Any]) -> list[Any]:
    """Exact Shapley value of each factor from v(S) over all 2^k subsets."""
    players = _players(values_by_subset)
    phi = []
    for player in range(players):
        total: Any = 0.0
        for combo in itertools.product((0, 1), repeat=players):
            if combo[player]:
                continue
            size = sum(combo)
            weight = math.factorial(size) * math.factorial(players - size - 1) / math.factorial(players)
            gain: Any = values_by_subset[_with(combo, player, 1)] - values_by_subset[combo]
            total = total + weight * gain
        phi.append(total)
    return phi


def singles(values_by_subset: Mapping[Combo, Any]) -> list[Any]:
    """v({i}) - v(empty) for each factor: its effect when it alone is intervened on."""
    players = _players(values_by_subset)
    empty = (0,) * players
    return [values_by_subset[_with(empty, i, 1)] - values_by_subset[empty] for i in range(players)]


def leave_one_out(values_by_subset: Mapping[Combo, Any]) -> list[Any]:
    """v(all) - v(all without i) for each factor: what reverting that factor alone removes."""
    players = _players(values_by_subset)
    full = (1,) * players
    return [values_by_subset[full] - values_by_subset[_with(full, i, 0)] for i in range(players)]


def interaction(values_by_subset: Mapping[Combo, Any]) -> Any:
    """v(all) - v(empty) - sum_i (v({i}) - v(empty)): the part of the total no single factor carries alone."""
    players = _players(values_by_subset)
    total: Any = values_by_subset[(1,) * players] - values_by_subset[(0,) * players]
    for single in singles(values_by_subset):
        total = total - single
    return total


class Attribution(NamedTuple):
    terms: list[torch.Tensor]
    exact: torch.Tensor
    residual: float


def integrated_gradients(
    path: Callable[[torch.Tensor], Sequence[torch.Tensor]],
    loss: Callable[..., torch.Tensor],
    steps: int = 16,
) -> Attribution:
    """Midpoint-rule integrated gradients of loss(*path(alpha)) over alpha in [0, 1], one term per factor."""
    terms: list[torch.Tensor] | None = None
    for k in range(steps):
        alpha = torch.tensor((k + 0.5) / steps)
        pushed = torch.func.jvp(lambda a: tuple(path(a)), (alpha,), (torch.ones_like(alpha),))
        factors, tangents = pushed[0], pushed[1]
        leaves = [f.detach().requires_grad_() for f in factors]
        with torch.enable_grad():
            out = loss(*leaves)
            grads = torch.autograd.grad(out.sum(), leaves, allow_unused=True)
        step_terms = []
        for grad, tangent in zip(grads, tangents):
            product = torch.zeros_like(tangent) if grad is None else grad * tangent
            step_terms.append(product.sum() if out.ndim == 0 else product.reshape(out.shape[0], -1).sum(dim=1))
        terms = step_terms if terms is None else [t + s for t, s in zip(terms, step_terms)]
    assert terms is not None
    terms = [t.detach() / steps for t in terms]
    with torch.no_grad():
        exact = loss(*path(torch.tensor(1.0))) - loss(*path(torch.tensor(0.0)))
    residual = float((sum(terms) - exact).abs().sum() / exact.abs().sum())
    return Attribution(terms, exact, residual)


def scale_path(
    evaluate: Callable[[float], Any], alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
) -> dict[float, Any]:
    """evaluate(alpha) on a grid of scale factors, where alpha 1 is unmodified and 0 fully removed."""
    return {alpha: evaluate(alpha) for alpha in alphas}


def midpoint_nonlinearity(trace: Mapping[float, Any]) -> float:
    """|v(0.5) - (v(0) + v(1)) / 2| / |v(1) - v(0)|, summed over tokens: 0 for an effect linear in alpha."""
    v0, half, v1 = (np.asarray(trace[a], dtype=np.float64) for a in (0.0, 0.5, 1.0))
    return float(np.abs(half - (v0 + v1) / 2).sum() / np.abs(v1 - v0).sum())


def self_test() -> None:
    """Check the norm freeze, Shapley values, integrated gradients and path traces on toy problems."""
    torch.manual_seed(0)
    width = 6
    norm = nn.RMSNorm(width, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(width) + 0.5)
    head = nn.Linear(width, 3)
    x = torch.randn(5, width)
    push = torch.zeros(width)
    push[2] = 3.0
    scale_fn = partial(rms_scale, eps=1e-6)
    with torch.no_grad():
        with capture(norm, fn=scale_fn, inputs=True) as scales:
            base = head(norm(x))
        with freeze_norm_scale(norm, scales, scale_fn):
            assert torch.allclose(head(norm(x)), base, atol=1e-6), "freezing the live scale changed the output"
        with freeze_norm_scale(norm, scales, scale_fn):
            direct = head(norm(x + push))
        assert torch.allclose(direct, head((x + push) * scales[0] * norm.weight), atol=1e-5)
        total = head(norm(x + push))
    share = mediated_share(total - base, direct - base)
    assert share < 0, f"the norm should compensate for a pushed channel, share {share:.2f}"

    layer_norm = nn.LayerNorm(width)
    with torch.no_grad():
        layer_norm.bias.copy_(torch.randn(width))
        with capture(layer_norm, fn=layer_norm_scale, inputs=True) as ln_scales:
            ln_base = layer_norm(x)
        with freeze_norm_scale(layer_norm, ln_scales, layer_norm_scale, bias=layer_norm.bias):
            assert torch.allclose(layer_norm(x), ln_base, atol=1e-5)
    print(f"freeze_norm_scale: live scale reproduces the output, frozen matches by hand; mediated share {share:.2f}")

    game: dict[Combo, float] = {(0, 0): 0.0, (1, 0): 1.0, (0, 1): 2.0, (1, 1): 5.0}
    assert shapley(game) == [2.0, 3.0] and interaction(game) == 2.0
    assert singles(game) == [1.0, 2.0] and leave_one_out(game) == [3.0, 4.0]
    gains = torch.randn(3, 4)
    additive = subset_values(lambda c: sum(b * g for b, g in zip(c, gains)) + 7.0, 3)
    assert all(torch.allclose(p, g) for p, g in zip(shapley(additive), gains))
    assert torch.allclose(interaction(additive), torch.zeros(4), atol=1e-6)
    random_game = subset_values(lambda c: torch.randn(4), 3)
    efficiency = sum(shapley(random_game)) - (random_game[(1, 1, 1)] - random_game[(0, 0, 0)])
    assert torch.allclose(efficiency, torch.zeros(4), atol=1e-6)
    try:
        shapley({(0, 0): 0.0, (1, 1): 1.0})
    except ValueError:
        pass
    else:
        raise AssertionError("an incomplete subset table was accepted")
    print("shapley: known 2-factor game, additive game, efficiency, incomplete table rejected")

    a_end, b_end = torch.randn(5, width), torch.randn(5, width)
    symmetric = integrated_gradients(lambda t: (t * a_end, t * b_end), lambda a, b: (a * b).sum(dim=-1))
    assert torch.allclose(symmetric.terms[0], symmetric.terms[1], atol=1e-6) and symmetric.residual < 1e-6
    weight = torch.randn(width)
    curved = integrated_gradients(
        lambda t: (a_end + t * b_end, torch.sigmoid(t * a_end)),
        lambda a, b: nn.functional.softplus((a * b) @ weight),
        steps=32,
    )
    assert curved.residual < 1e-3, curved.residual
    unused = integrated_gradients(lambda t: (t * a_end, t * b_end), lambda a, b: a.sum(dim=-1))
    assert torch.equal(unused.terms[1], torch.zeros(5)) and unused.residual < 1e-6
    print(f"integrated_gradients: symmetric split exact, curved path residual {curved.residual:.1e}")

    trace = scale_path(lambda alpha: np.array([2.0 * alpha, alpha**2]))
    assert trace[2.0].tolist() == [4.0, 4.0]
    assert math.isclose(midpoint_nonlinearity(trace), 0.25 / 3)
    print("scale_path: grid includes alpha > 1; midpoint nonlinearity of a linear plus a quadratic effect")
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
