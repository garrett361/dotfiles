"""The worker's clean environment, built from an allowlist."""

import os
from collections.abc import Collection, Mapping
from pathlib import Path

from delegate.harnesses.base import WorkerRole
from delegate.model import Thread
from delegate.routes.base import RouteEnv
from delegate.types import TaskId

BASE = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR")
OWN = (
    "DG_CONFIG_DIR",
    "DG_FAKE",
    "DG_STATE_DIR",
    "DG_METRICS_DIR",
    "DG_RUNTIME_DIR",
    "DG_RECORD_DIR",
)


def worker_env(
    role: WorkerRole,
    route: RouteEnv,
    thread: Thread,
    task_id: TaskId,
    environ: Mapping[str, str] | None = None,
    *,
    scratch: Path | None = None,
    config_variables: Collection[str] = (),
) -> dict[str, str]:
    """The allowlist, credentials and route, plus the config's variables if it may delegate."""
    env = os.environ if environ is None else environ
    kept = (*BASE, *role.credential_env)
    if thread.depth < thread.max_depth:
        kept = (*kept, *config_variables)
    clean = {name: env[name] for name in kept if name in env}
    clean |= {name: env[name] for name in OWN if name in env}
    clean |= route.env
    clean |= {
        "DG_TARGET": thread.target.name or "",
        "DG_HARNESS": thread.target.harness,
        "DG_MODEL": thread.target.model,
        "DG_THREAD_ID": thread.id,
        "DG_TASK_ID": task_id,
        "DG_DEPTH": str(thread.depth),
        "DG_MAX_DEPTH": str(thread.max_depth),
    }
    if scratch is not None:
        clean["DG_SCRATCH"] = str(scratch)
    return clean


def probe_env(role: WorkerRole, route: RouteEnv, environ: Mapping[str, str]) -> dict[str, str]:
    """The allowlist and route a worker gets, without the names a thread adds."""
    kept = (*BASE, *role.credential_env)
    clean = {name: environ[name] for name in kept if name in environ}
    clean |= {name: environ[name] for name in OWN if name in environ}
    clean |= route.env
    return clean
