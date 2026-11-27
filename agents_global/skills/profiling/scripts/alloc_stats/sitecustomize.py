"""Log CUDA caching-allocator counters once per training step, per rank, without editing the project: put this
directory on PYTHONPATH.

At each call of ALLOC_STATS_HOOK (default "torch.cuda.reset_peak_memory_stats", which training loops such as prime-rl's
call at the start of every step) after the first, and once at exit, the rank appends one JSON line to
$ALLOC_STATS_OUT/alloc_rank<RANK>.jsonl: `step` (completed steps, counted as earlier hook calls, plus
ALLOC_STATS_STEP_OFFSET, default 0, so with one call per step from step 1 the line written at the start of step k
carries step = k-1), `time`, the cumulative counters `alloc/num_alloc_retries`, `alloc/num_ooms`,
`alloc/num_device_alloc`, `alloc/num_device_free`, `alloc/num_sync_all_streams` from `torch.cuda.memory_stats()`, and
`alloc/reserved_gib`, `alloc/allocated_gib` (current). Set the offset when the hook runs more often or the run resumes
at a later step: prime-rl's RL trainer with warmup calls it twice more in its first step, so pass -2 there. Per-step
counts beside the run's own metrics: `run_metrics.py --step-table
"delta(alloc/num_alloc_retries)@$ALLOC_STATS_OUT/alloc_rank0.jsonl" --run <g>:<v>=<run>`.
Enabled only when ALLOC_STATS_OUT is set, the command line contains ALLOC_STATS_MATCH (default "prime_rl"), and
$RANK is set (torchrun workers) and in ALLOC_STATS_RANKS (comma separated, default every rank).
Python imports only the first sitecustomize on the path, so this cannot run together with `memory_history/`.
"""

import os
import sys

_ranks = os.environ.get("ALLOC_STATS_RANKS")
if (
    os.environ.get("ALLOC_STATS_OUT")
    and os.environ.get("ALLOC_STATS_MATCH", "prime_rl") in " ".join(getattr(sys, "orig_argv", sys.argv))
    and os.environ.get("RANK") is not None
    and (_ranks is None or os.environ["RANK"] in _ranks.split(","))
):
    import atexit
    import importlib
    import json
    import time

    import torch

    _path = os.path.join(os.environ["ALLOC_STATS_OUT"], f"alloc_rank{os.environ['RANK']}.jsonl")
    os.makedirs(os.environ["ALLOC_STATS_OUT"], exist_ok=True)
    _module_name, _attr = os.environ.get("ALLOC_STATS_HOOK", "torch.cuda.reset_peak_memory_stats").rsplit(".", 1)
    _module = importlib.import_module(_module_name)
    _original = getattr(_module, _attr)
    _calls = 0
    _step_offset = int(os.environ.get("ALLOC_STATS_STEP_OFFSET", "0"))
    _keys = ("num_alloc_retries", "num_ooms", "num_device_alloc", "num_device_free", "num_sync_all_streams")

    def _record(step):
        stats = torch.cuda.memory_stats()
        record = {"step": step + _step_offset, "time": time.time()}
        record.update({f"alloc/{key}": stats.get(key, 0) for key in _keys})
        record["alloc/reserved_gib"] = stats.get("reserved_bytes.all.current", 0) / 2**30
        record["alloc/allocated_gib"] = stats.get("allocated_bytes.all.current", 0) / 2**30
        with open(_path, "a") as handle:
            handle.write(json.dumps(record) + "\n")

    def _hooked(*args, **kwargs):
        global _calls
        _calls += 1
        if _calls > 1:
            _record(_calls - 1)
        return _original(*args, **kwargs)

    setattr(_module, _attr, _hooked)

    def _at_exit():
        if _calls and torch.cuda.is_initialized():
            _record(_calls)

    atexit.register(_at_exit)
