"""Record every process-group rename (`ProcessGroup._set_group_name`) per rank, without editing the project: put this
directory on PYTHONPATH.

The torch profiler names a collective's group by the name it had at creation (`Process Group Name`), so after an
application renames its groups (e.g. names derived from a device mesh) a trace shows the old names. Enabled only when
PG_NAMES_OUT is set and the process command line contains PG_NAMES_MATCH (default "prime_rl.trainer"). Each rename
appends one JSON line to $PG_NAMES_OUT/renames_rank<RANK>.jsonl (old name, new name, the group's description and its
global ranks) and rewrites $PG_NAMES_OUT/labels_rank<RANK>.json, the old-name-to-new-name map that
`stream_stalls.py --pg-labels` reads. Groups never renamed keep their creation name in the trace and are not listed.

Shadows the interpreter's own sitecustomize (Ubuntu's only installs apport).
"""

import os
import sys

if os.environ.get("PG_NAMES_OUT") and os.environ.get("PG_NAMES_MATCH", "prime_rl.trainer") in " ".join(
    getattr(sys, "orig_argv", sys.argv)
):
    import importlib.abc
    import importlib.util
    import json

    _TARGET = "torch.distributed.distributed_c10d"
    _out = os.environ["PG_NAMES_OUT"]
    _rank = os.environ.get("RANK", "0")
    _labels: dict[str, str] = {}

    def _patch(c10d) -> None:
        original = c10d.ProcessGroup._set_group_name

        def _set_group_name(group, name):
            old = group.group_name
            ranks = sorted(c10d._world.pg_group_ranks.get(group, {}))
            original(group, name)
            if not old or old == name:
                return
            _labels[old] = name
            os.makedirs(_out, exist_ok=True)
            with open(os.path.join(_out, f"renames_rank{_rank}.jsonl"), "a") as f:
                record = {"old": old, "new": name, "desc": group.group_desc, "size": group.size(), "ranks": ranks}
                f.write(json.dumps(record) + "\n")
            with open(os.path.join(_out, f"labels_rank{_rank}.json"), "w") as f:
                json.dump(_labels, f, indent=1)

        c10d.ProcessGroup._set_group_name = _set_group_name

    class _PatchAfterImport(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            execute = spec.loader.exec_module

            def exec_module(module):
                execute(module)
                _patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _PatchAfterImport())
