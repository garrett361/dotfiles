"""Context managers that capture, ablate and replay activations with PyTorch module hooks.

`capture(module, fn=None, inputs=False)` yields a list that receives `fn(t)` for every call of `module`, where `t` is
the detached output (or, with `inputs=True`, the first positional input); `fn` defaults to a clone. Pass an `fn` that
reduces the tensor (move to CPU, keep a unit's slice, keep sparse events above a threshold) to bound memory.

`ablate_units(linear, idx, mode="zero"|"mean"|"scale", value=None)` edits the input of a projection (an MLP's down
projection, an attention output projection) along its last axis at the unit indices `idx`: `zero` sets them to 0,
`mean` to `value` (one value per unit, e.g. means captured on a reference set), `scale` multiplies them by `value`.

`replay(module, recorded, inputs=False, idx=None)` replaces the output (or first input) of the i-th call with
`recorded[i]`, optionally only at the last-axis indices `idx`: record a quantity in a baseline pass with `capture`,
then freeze it in the intervention pass.

Every context manager removes its hook on exit, including on an exception, and on a normal exit raises if its hook
never fired (the module was bypassed, e.g. by a fused kernel); `replay` also raises if the number of calls differs
from the number of recorded tensors.

Import it with this directory on `sys.path` from any Python environment that has torch; it assumes nothing about the
model beyond `torch.nn.Module` calls. Running the file runs a CPU self-test on a toy MLP.

Usage:
  from hooks import ablate_units, capture, replay
  with capture(mlp.down, inputs=True) as acts: model(batch)
  python hooks.py
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Literal

import torch
from torch import nn


def _check_fired(calls: int, what: str, module: nn.Module) -> None:
    """Raise if a hook never fired."""
    if calls == 0:
        raise RuntimeError(f"{what} hook on {type(module).__name__} never fired: is the module bypassed?")


@contextmanager
def capture(
    module: nn.Module, fn: Callable[[torch.Tensor], Any] | None = None, inputs: bool = False
) -> Iterator[list[Any]]:
    """Collect fn(tensor) of the module's output, or first positional input, for every call."""
    store = fn if fn is not None else torch.clone
    records: list[Any] = []

    def on_input(_: nn.Module, args: tuple[Any, ...]) -> None:
        records.append(store(args[0].detach()))

    def on_output(_: nn.Module, __: tuple[Any, ...], output: torch.Tensor) -> None:
        records.append(store(output.detach()))

    handle = module.register_forward_pre_hook(on_input) if inputs else module.register_forward_hook(on_output)
    try:
        yield records
    finally:
        handle.remove()
    _check_fired(len(records), "capture", module)


@contextmanager
def ablate_units(
    linear: nn.Module,
    idx: Sequence[int] | torch.Tensor,
    mode: Literal["zero", "mean", "scale"] = "zero",
    value: float | torch.Tensor | None = None,
) -> Iterator[None]:
    """Zero, mean-replace or scale the projection's input at unit indices idx along its last axis."""
    if mode in ("mean", "scale") and value is None:
        raise ValueError(f"mode {mode!r} needs a value")
    index = torch.as_tensor(idx, dtype=torch.long)
    calls = 0

    def edit(_: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        nonlocal calls
        calls += 1
        x = args[0].clone()
        units = index.to(x.device)
        if mode == "zero":
            x[..., units] = 0
        elif mode == "mean":
            x[..., units] = torch.as_tensor(value, dtype=x.dtype, device=x.device)
        else:
            x[..., units] = x[..., units] * torch.as_tensor(value, dtype=x.dtype, device=x.device)
        return (x, *args[1:])

    handle = linear.register_forward_pre_hook(edit)
    try:
        yield
    finally:
        handle.remove()
    _check_fired(calls, "ablate_units", linear)


@contextmanager
def replay(
    module: nn.Module,
    recorded: Sequence[torch.Tensor],
    inputs: bool = False,
    idx: Sequence[int] | torch.Tensor | None = None,
) -> Iterator[None]:
    """Replace the i-th call's output, or first input, with recorded[i], optionally only at last-axis indices idx."""
    index = None if idx is None else torch.as_tensor(idx, dtype=torch.long)
    calls = 0

    def substitute(live: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        if calls >= len(recorded):
            raise RuntimeError(f"replay on {type(module).__name__}: call {calls + 1} but {len(recorded)} recorded")
        frozen = recorded[calls].to(device=live.device, dtype=live.dtype)
        calls += 1
        if frozen.shape != live.shape:
            raise RuntimeError(f"replay on {type(module).__name__}: recorded {frozen.shape}, live {live.shape}")
        if index is None:
            return frozen
        out = live.clone()
        units = index.to(live.device)
        out[..., units] = frozen[..., units]
        return out

    def on_input(_: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        return (substitute(args[0]), *args[1:])

    def on_output(_: nn.Module, __: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        return substitute(output)

    handle = module.register_forward_pre_hook(on_input) if inputs else module.register_forward_hook(on_output)
    try:
        yield
    finally:
        handle.remove()
    _check_fired(calls, "replay", module)
    if calls != len(recorded):
        raise RuntimeError(f"replay on {type(module).__name__}: {calls} calls but {len(recorded)} recorded")


class ToyMLP(nn.Module):
    """Two-layer MLP with named up and down projections, for the self-test."""

    def __init__(self, width: int = 4, hidden: int = 8) -> None:
        super().__init__()
        self.up = nn.Linear(width, hidden)
        self.act = nn.GELU()
        self.down = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.act(self.up(x)))


def _no_hooks(module: nn.Module) -> bool:
    """True when the module holds no forward hooks or pre-hooks."""
    return not module._forward_hooks and not module._forward_pre_hooks


def self_test() -> None:
    """Check capture shapes, ablation effects, replay and hook removal on a toy MLP."""
    torch.manual_seed(0)
    model = ToyMLP()
    x = torch.randn(3, 4)
    with torch.no_grad():
        baseline = model(x)
        with capture(model.down, inputs=True) as hidden, capture(model.down) as out:
            model(x)
        assert hidden[0].shape == (3, 8) and out[0].shape == (3, 4)
        assert torch.equal(out[0], baseline)

        with ablate_units(model.down, [0, 1]):
            ablated = model(x)
        assert not torch.allclose(ablated, baseline), "zero-ablation left the output unchanged"
        with ablate_units(model.down, range(8)):
            assert torch.allclose(model(x), model.down.bias.expand(3, 4))
        with ablate_units(model.down, [0, 1], mode="scale", value=1.0):
            assert torch.equal(model(x), baseline)
        unit_means = hidden[0][:, [2, 5]].mean(dim=0)
        with ablate_units(model.down, [2, 5], mode="mean", value=unit_means), capture(model.down, inputs=True) as seen:
            model(x)
        assert torch.equal(seen[0][:, [2, 5]], unit_means.expand(3, 2))

        with replay(model.down, hidden, inputs=True):
            assert torch.equal(model(x + 1), baseline), "replayed input did not freeze the output"
        with replay(model.down, hidden, inputs=True, idx=[3]), capture(model.down, inputs=True) as partial:
            model(x + 1)
        assert torch.equal(partial[0][:, 3], hidden[0][:, 3]) and not torch.equal(partial[0], hidden[0])

        try:
            with ablate_units(model.down, [0]):
                model.up(x)
        except RuntimeError as err:
            assert "never fired" in str(err)
        else:
            raise AssertionError("a bypassed ablation did not raise")
        try:
            with ablate_units(model.down, [0]):
                raise KeyError("body failure")
        except KeyError:
            pass
        assert _no_hooks(model.up) and _no_hooks(model.down), "hooks left behind"
    print("self-test passed: capture shapes, ablation and replay effects, bypass detection, hook removal")


if __name__ == "__main__":
    self_test()
