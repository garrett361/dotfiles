"""Hash, on every rank, the state a named function loaded into its arguments, without editing the project: put this
directory on PYTHONPATH. Answers "did two code versions load bit-identical model, optimizer, dataloader and progress
state from the same checkpoint" (a zero-effect gate for a checkpoint-load change).

STATE_HASHES_TARGETS (comma-separated `module:Qualified.name`, e.g. `prime_rl.trainer.ckpt:CheckpointManager.load`)
are wrapped when their module is first imported. After each call returns, every argument that has a `state_dict()`
(modules, optimizers, stateful dataloaders) or is a dataclass instance, or a list or tuple of those, is walked: each
tensor leaf (a DTensor's local shard) is hashed with BLAKE2b over its bytes, with its dtype and shape; every other leaf
is hashed by its repr. Other arguments (paths, steps, helper objects) are skipped.

STATE_HASHES_CALLS (comma-separated 0-based call indices, default every call) hashes only those calls of each target,
e.g. only the last of several steps when hashing every call would cost too much.

Enabled only when STATE_HASHES_OUT is set and $RANK is set. Output: $STATE_HASHES_OUT/hashes_rank<RANK>_call<N>.json,
`{argument name: {flattened key: "dtype shape hash" or "repr hash"}}`. Compare two runs with ../state_hash_diff.py.
If GIL_PROBE_OUT, HOST_PHASES_OUT or STACK_SAMPLER_OUT is also set, the first of those siblings (gil_probe, host_phases,
stack_sampler) is started too, and it starts the ones after it, since only one sitecustomize is imported per interpreter.
"""

import os
import sys


def _start():
    import dataclasses
    import functools
    import hashlib
    import importlib.abc
    import inspect
    import json
    import threading

    rank = os.environ["RANK"]
    out_dir = os.environ["STATE_HASHES_OUT"]
    calls = [0]
    only_calls = (
        {int(call) for call in os.environ["STATE_HASHES_CALLS"].split(",")} if os.environ.get("STATE_HASHES_CALLS") else None
    )

    def leaf_hash(value):
        import torch

        if isinstance(value, torch.Tensor):
            if hasattr(value, "to_local"):
                value = value.to_local()
            data = value.detach().contiguous().cpu()
            digest = hashlib.blake2b(data.view(torch.uint8).numpy().tobytes() if data.numel() else b"").hexdigest()
            return f"{data.dtype} {tuple(data.shape)} {digest}"
        return f"repr {hashlib.blake2b(repr(value).encode()).hexdigest()}"

    def walk(value, prefix, out):
        if isinstance(value, dict):
            for key in sorted(value, key=str):
                walk(value[key], f"{prefix}.{key}", out)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, f"{prefix}.{index}", out)
        else:
            out[prefix] = leaf_hash(value)

    def state_of(value):
        if callable(getattr(value, "state_dict", None)):
            return value.state_dict()
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return dataclasses.asdict(value)
        if isinstance(value, (list, tuple)) and value and all(state_of(item) is not None for item in value):
            return [state_of(item) for item in value]
        return None

    def wrap(fn, name):
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            result = fn(*args, **kwargs)
            if only_calls is not None and calls[0] not in only_calls:
                calls[0] += 1
                return result
            bound = signature.bind(*args, **kwargs)
            hashes = {}
            for arg_name, value in bound.arguments.items():
                if arg_name == "self":
                    continue
                state = state_of(value)
                if state is not None:
                    hashes[arg_name] = {}
                    walk(state, arg_name, hashes[arg_name])
            path = os.path.join(out_dir, f"hashes_rank{rank}_call{calls[0]}.json")
            calls[0] += 1
            with open(path, "w") as f:
                json.dump({"target": name, "hashes": hashes}, f, indent=0, sort_keys=True)
            return result

        return wrapper

    targets = {}
    for spec in filter(None, (s.strip() for s in os.environ.get("STATE_HASHES_TARGETS", "").split(","))):
        module, qualname = spec.split(":")
        targets.setdefault(module, []).append(qualname)

    def apply(module_name):
        module = sys.modules[module_name]
        for qualname in targets.pop(module_name, []):
            *path, attr = qualname.split(".")
            owner = module
            for part in path:
                owner = getattr(owner, part)
            setattr(owner, attr, wrap(getattr(owner, attr), f"{module_name}:{qualname}"))

    class PatchOnImport(importlib.abc.MetaPathFinder):
        resolving = threading.local()

        def find_spec(self, fullname, path, target=None):
            if fullname not in targets or getattr(self.resolving, "name", None) == fullname:
                return None
            self.resolving.name = fullname
            try:
                return self._find_spec(fullname, path, target)
            finally:
                self.resolving.name = None

        def _find_spec(self, fullname, path, target):
            for finder in sys.meta_path:
                if finder is self:
                    continue
                spec = finder.find_spec(fullname, path, target) if hasattr(finder, "find_spec") else None
                if spec is not None and spec.loader is not None:
                    exec_module = spec.loader.exec_module

                    def exec_and_patch(module, exec_module=exec_module):
                        exec_module(module)
                        apply(fullname)

                    spec.loader.exec_module = exec_and_patch
                    return spec
            return None

    for module_name in [m for m in targets if m in sys.modules]:
        apply(module_name)
    sys.meta_path.insert(0, PatchOnImport())


if os.environ.get("STATE_HASHES_OUT") and os.environ.get("RANK") is not None:
    os.makedirs(os.environ["STATE_HASHES_OUT"], exist_ok=True)
    _start()

for _variable, _sibling in (
    ("GIL_PROBE_OUT", "gil_probe"),
    ("HOST_PHASES_OUT", "host_phases"),
    ("STACK_SAMPLER_OUT", "stack_sampler"),
):
    if os.environ.get(_variable):
        import runpy

        runpy.run_path(
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _sibling, "sitecustomize.py")
        )
        break
