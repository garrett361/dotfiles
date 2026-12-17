import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from delegate.config import Target
from delegate.env import worker_env
from delegate.harnesses.agy import AgyWorker
from delegate.harnesses.base import SessionSpec, end, spawn
from delegate.harnesses.claude import ClaudeWorker, Spawned
from delegate.harnesses.codex import CodexWorker, launch
from delegate.harnesses.prime_agent import PrimeAgentWorker
from delegate.routes.base import RouteEnv
from delegate.types import TaskId
from tests.test_process_parts import thread


@pytest.mark.parametrize("harness", ["claude", "codex", "agy", "prime-agent"])
def test_harness_worker_receives_its_own_attribution(tmp_path: Path, harness: str) -> None:
    roles = {
        "claude": ClaudeWorker(),
        "codex": CodexWorker(),
        "agy": AgyWorker(),
        "prime-agent": PrimeAgentWorker(),
    }
    role = roles[harness]
    target = Target(name="reviewer", harness=harness, model="example-model")
    expected = {"DG_TARGET": target.name, "DG_HARNESS": harness, "DG_MODEL": target.model}
    parent = dict.fromkeys(expected, "parent")
    route = RouteEnv(env=dict.fromkeys(expected, "route"))
    env = worker_env(role, route, replace(thread(), target=target), TaskId("a41c"), parent)
    spec = SessionSpec(
        private_socket=tmp_path / "d.sock" if role.private_daemon else None,
        target=target,
        cwd=tmp_path,
        env=env,
        route=route,
        runtime_mode="full-access",
        interaction_mode="default",
    )
    program = (
        "import json,os; print(json.dumps({k:os.environ.get(k) "
        "for k in ['DG_TARGET','DG_HARNESS','DG_MODEL']}))"
    )

    async def run() -> dict:
        argv = [sys.executable, "-c", program]
        if isinstance(role, ClaudeWorker):
            transport = Spawned(argv, spec)
            await transport.connect()
            process = transport.process
            assert process is not None
        else:
            if isinstance(role, CodexWorker):
                argv, child_env = launch(spec, argv)
            else:
                child_env = role.env(spec)
            process = await spawn(argv, env=child_env, cwd=tmp_path)
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), 5)
            assert process.returncode == 0
            return json.loads(stdout)
        finally:
            await end(process)

    assert asyncio.run(run()) == expected
