"""Context managers that capture, ablate and replay activations with PyTorch module hooks.

`capture(module, fn=None, inputs=False)` yields a list that receives `fn(t)` for every call of `module`, where `t` is
the output (or, with `inputs=True`, the first positional input) as the module returns it, a tensor or nested tuples,
lists, dicts and dataclasses of tensors, with every tensor detached (without `fn`, any other object type raises; with
`fn`, other objects reach `fn` unchanged, so a layer returning `(x, None, cache)` can be captured with `fn=lambda out:
out[0]`); `fn` defaults to a clone. Pass an `fn` that reduces it (pick the indices out of a router's tuple, move to CPU,
keep a unit's slice, keep sparse events above a threshold) to bound memory.

`ablate_units(linear, idx, mode="zero", value=None, positions=None)` edits the input of a projection (an MLP's down
projection, an attention output projection) along its last axis at the unit indices `idx`: `zero` sets them to 0,
`mean`, `median` and `constant` set them to `value` (a scalar or one value per unit), `scale` multiplies them by
`value`. `positions`, a boolean mask over the input's leading axes (e.g. batch x sequence), restricts the edit to the
positions where it is True, e.g. only the query positions under study.

`AblationSpec.parse("zero"|"mean"|"median"|"constant=V"|"scale=V")` reads an ablation from a string (a CLI flag or a
sweep list), and `spec.resolve(reference, idx, mask)` returns the matching `value`: the per-unit mean or median of
reference activations (captured with `capture(linear, inputs=True)`) over their leading axes, optionally only where
`mask` is True (e.g. the loss mask), or the constant or scale factor itself.

`replay(module, recorded, inputs=False, idx=None)` replaces the output (or first input) of the i-th call with
`recorded[i]`, optionally only at the last-axis indices `idx`: record a quantity in a baseline pass with `capture`,
then freeze it in the intervention pass.

`donor_patch(module, donor, positions, inputs=False, idx=None)` overwrites the output (or first input) at the positions
where the boolean mask `positions` is True with the rows of `donor`, optionally only at the last-axis indices `idx`:
record the activation at another token, or on another input, with `capture`, then write it in at the target tokens.

Every context manager removes its hook on exit, including on an exception, and on a normal exit raises if its hook
never fired (the module was bypassed, e.g. by a fused kernel); `replay` also raises if the number of calls differs
from the number of recorded tensors. A `positions` mask whose shape differs from the tensor's leading axes raises
(e.g. a mixture-of-experts layer that permutes tokens).

Import it with this directory on `sys.path` from any Python environment that has torch; it assumes nothing about the
model beyond `torch.nn.Module` calls. `--self-test` checks every context manager on a toy MLP on the CPU.

Usage:
  from hooks import AblationSpec, ablate_units, capture, donor_patch, replay
  with capture(mlp.down, inputs=True) as acts: model(batch)
  spec = AblationSpec.parse("median")
  with ablate_units(mlp.down, [u], spec.mode, spec.resolve(torch.cat(acts), [u]), positions=query_mask): model(batch)
  python hooks.py --self-test
"""

import argparse
import copy
import dataclasses
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args

import torch
from torch import nn

Mode = Literal["zero", "mean", "median", "constant", "scale"]


def _check_fired(calls: int, what: str, module: nn.Module) -> None:
    """Raise if a hook never fired."""
    if calls == 0:
        raise RuntimeError(f"{what} hook on {type(module).__name__} never fired: is the module bypassed?")


def _map_tensors(fn: Callable[[torch.Tensor], Any], obj: Any, strict: bool = True) -> Any:
    """Apply fn to a tensor or to every tensor inside nested tuples, lists, dicts and dataclasses, keeping types."""
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, dict):
        mapped = copy.copy(obj)
        for key, value in obj.items():
            mapped[key] = _map_tensors(fn, value, strict)
        return mapped
    if isinstance(obj, (tuple, list)):
        items = [_map_tensors(fn, item, strict) for item in obj]
        return obj._make(items) if hasattr(obj, "_make") else type(obj)(items)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        fields = {f.name: _map_tensors(fn, getattr(obj, f.name), strict) for f in dataclasses.fields(obj) if f.init}
        return dataclasses.replace(obj, **fields)
    if not strict or obj is None or isinstance(obj, (bool, int, float, complex, str, bytes, torch.dtype, torch.device)):
        return obj
    raise TypeError(f"capture cannot detach a {type(obj).__name__}: write a forward hook that picks its tensors out")


@contextmanager
def capture(module: nn.Module, fn: Callable[[Any], Any] | None = None, inputs: bool = False) -> Iterator[list[Any]]:
    """Collect fn(detached output), or fn(detached first positional input), for every call of the module."""
    store = fn if fn is not None else lambda obj: _map_tensors(torch.clone, obj)
    records: list[Any] = []

    def on_input(_: nn.Module, args: tuple[Any, ...]) -> None:
        records.append(store(_map_tensors(torch.Tensor.detach, args[0], strict=fn is None)))

    def on_output(_: nn.Module, __: tuple[Any, ...], output: Any) -> None:
        records.append(store(_map_tensors(torch.Tensor.detach, output, strict=fn is None)))

    handle = module.register_forward_pre_hook(on_input) if inputs else module.register_forward_hook(on_output)
    try:
        yield records
    finally:
        handle.remove()
    _check_fired(len(records), "capture", module)


def _position_mask(positions: torch.Tensor, live: torch.Tensor, module: nn.Module) -> torch.Tensor:
    """Move a boolean position mask to the tensor's device and check it covers the tensor's leading axes."""
    where = positions.to(device=live.device, dtype=torch.bool)
    if where.shape != live.shape[:-1]:
        raise RuntimeError(f"positions {tuple(where.shape)} do not match {type(module).__name__}'s {tuple(live.shape)}")
    return where


@dataclass(frozen=True)
class AblationSpec:
    """An ablation mode plus the constant or scale factor it needs; mean and median come from reference activations."""

    mode: Mode = "zero"
    value: float | None = None

    @classmethod
    def parse(cls, text: str) -> "AblationSpec":
        """Read `zero`, `mean`, `median`, `constant=V` or `scale=V`."""
        name, _, number = text.partition("=")
        if name not in get_args(Mode):
            raise ValueError(f"unknown ablation {text!r}: expected one of {get_args(Mode)}")
        if (name in ("constant", "scale")) != bool(number):
            raise ValueError(f"ablation {text!r}: constant and scale take =V, the others take no value")
        return cls(cast(Mode, name), float(number) if number else None)

    def resolve(
        self,
        reference: torch.Tensor | None,
        idx: Sequence[int] | torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> float | torch.Tensor | None:
        """The `value` for `ablate_units`: per-unit mean or median of reference rows (where mask is True), or V."""
        if self.mode not in ("mean", "median"):
            return self.value
        if reference is None:
            raise ValueError(f"ablation {self.mode!r} needs reference activations")
        units = reference[..., torch.as_tensor(idx, dtype=torch.long)].float()
        rows = units.reshape(-1, units.shape[-1])
        if mask is not None:
            rows = rows[mask.reshape(-1).to(torch.bool)]
        if self.mode == "mean":
            return rows.mean(dim=0)
        ordered = rows.sort(dim=0).values
        return (ordered[(len(rows) - 1) // 2] + ordered[len(rows) // 2]) / 2


@contextmanager
def ablate_units(
    linear: nn.Module,
    idx: Sequence[int] | torch.Tensor,
    mode: Mode = "zero",
    value: float | torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> Iterator[None]:
    """Zero, replace or scale the projection's input at unit indices idx (last axis), optionally only at positions."""
    if mode != "zero" and value is None:
        raise ValueError(f"mode {mode!r} needs a value")
    index = torch.as_tensor(idx, dtype=torch.long)
    calls = 0

    def edit(_: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        nonlocal calls
        calls += 1
        live = args[0]
        x = live.clone()
        units = index.to(x.device)
        if mode == "zero":
            x[..., units] = 0
        elif mode == "scale":
            x[..., units] = x[..., units] * torch.as_tensor(value, dtype=x.dtype, device=x.device)
        else:
            x[..., units] = torch.as_tensor(value, dtype=x.dtype, device=x.device)
        if positions is not None:
            x = torch.where(_position_mask(positions, live, linear)[..., None], x, live)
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

    handle = _register_substitution(module, substitute, inputs)
    try:
        yield
    finally:
        handle.remove()
    _check_fired(calls, "replay", module)
    if calls != len(recorded):
        raise RuntimeError(f"replay on {type(module).__name__}: {calls} calls but {len(recorded)} recorded")


@contextmanager
def donor_patch(
    module: nn.Module,
    donor: torch.Tensor,
    positions: torch.Tensor,
    inputs: bool = False,
    idx: Sequence[int] | torch.Tensor | None = None,
) -> Iterator[None]:
    """Overwrite the output, or first input, where the boolean mask positions is True with donor's rows."""
    index = None if idx is None else torch.as_tensor(idx, dtype=torch.long)
    calls = 0

    def substitute(live: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        where = _position_mask(positions, live, module)
        rows = donor.to(device=live.device, dtype=live.dtype).expand(int(where.sum()), live.shape[-1])
        out = live.clone()
        if index is None:
            out[where] = rows
        else:
            units = index.to(live.device)
            picked = out[where]
            picked[:, units] = rows[:, units]
            out[where] = picked
        return out

    handle = _register_substitution(module, substitute, inputs)
    try:
        yield
    finally:
        handle.remove()
    _check_fired(calls, "donor_patch", module)


def _register_substitution(
    module: nn.Module, substitute: Callable[[torch.Tensor], torch.Tensor], inputs: bool
) -> torch.utils.hooks.RemovableHandle:
    """Register a hook that passes the first positional input, or the output, through substitute."""

    def on_input(_: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        return (substitute(args[0]), *args[1:])

    def on_output(_: nn.Module, __: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        return substitute(output)

    return module.register_forward_pre_hook(on_input) if inputs else module.register_forward_hook(on_output)


@dataclass
class RouterOutput:
    """A dataclass output, as some modules return."""

    scores: torch.Tensor
    name: str = "router"


class ToyRouter(nn.Module):
    """Returns the top-2 scores and indices, like a mixture-of-experts router, plus a dict of extras."""

    def forward(self, x: torch.Tensor) -> tuple[torch.return_types.topk, dict[str, torch.Tensor]]:
        return x.topk(2, dim=-1), {"scores": x}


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

    router, logits = ToyRouter(), torch.randn(3, 5, requires_grad=True)
    with capture(router) as routed, capture(router, fn=lambda out: out[0].indices) as picked:
        router(logits)
    (top, extras), indices = routed[0], picked[0]
    assert torch.equal(top.indices, logits.topk(2, dim=-1).indices) and torch.equal(indices, top.indices)
    assert not top.values.requires_grad and not extras["scores"].requires_grad
    identity = nn.Identity()
    for wrapped in (RouterOutput(logits), defaultdict(list, scores=logits)):
        with capture(identity) as seen:
            identity(wrapped)
        inner = seen[0].scores if isinstance(wrapped, RouterOutput) else seen[0]["scores"]
        assert type(seen[0]) is type(wrapped) and not inner.requires_grad and inner.data_ptr() != logits.data_ptr()
    cache = object()
    with capture(identity, fn=lambda out: out[0]) as picked_first:
        identity((logits, None, cache))
    assert not picked_first[0].requires_grad and torch.equal(picked_first[0], logits)
    try:
        with capture(identity):
            identity(object())
    except TypeError as err:
        assert "cannot detach" in str(err)
    else:
        raise AssertionError("an unknown output type passed through capture")

    with torch.no_grad():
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

        assert AblationSpec.parse("scale=0.5") == AblationSpec("scale", 0.5)
        for bad in ("scale", "zero=1", "mode"):
            try:
                AblationSpec.parse(bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{bad!r} parsed")
        reference = torch.tensor([[1.0, 0.0], [2.0, 0.0], [4.0, 0.0], [100.0, 0.0]])
        assert torch.equal(torch.as_tensor(AblationSpec("median").resolve(reference, [0])), torch.tensor([3.0]))
        trimmed_mean = AblationSpec("mean").resolve(reference, [0], reference[:, 0] < 50)
        assert torch.equal(torch.as_tensor(trimmed_mean), torch.tensor([7 / 3]))
        median = torch.as_tensor(AblationSpec("median").resolve(hidden[0], [4]))
        query = torch.tensor([False, True, False])
        with ablate_units(model.down, [4], "median", median, positions=query), capture(model.down, inputs=True) as at:
            model(x)
        assert torch.equal(at[0][~query], hidden[0][~query]) and torch.equal(at[0][1, 4], median[0])
        try:
            with ablate_units(model.down, [4], positions=torch.ones(2, dtype=torch.bool)):
                model(x)
        except RuntimeError as err:
            assert "do not match" in str(err)
        else:
            raise AssertionError("a mismatched position mask did not raise")

        source_row, target_rows = hidden[0][0], torch.tensor([False, True, True])
        with donor_patch(model.down, source_row, target_rows, inputs=True):
            patched = model(x)
        assert torch.equal(patched[0], baseline[0]) and torch.allclose(patched[1:], baseline[0].expand(2, 4))
        with (
            donor_patch(model.down, source_row, target_rows, inputs=True, idx=[6]),
            capture(model.down, inputs=True) as d,
        ):
            model(x)
        assert torch.equal(d[0][1:, 6], source_row[6].expand(2)) and torch.equal(d[0][:, :6], hidden[0][:, :6])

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
    print(
        "self-test passed: capture shapes and tuple outputs, ablation specs and position masks, replay and donor "
        "patches, bypass detection, hook removal"
    )


def main() -> None:
    """Run the self-test."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    if not parser.parse_args().self_test:
        parser.error("this module is imported; run it only with --self-test")
    self_test()


if __name__ == "__main__":
    main()
