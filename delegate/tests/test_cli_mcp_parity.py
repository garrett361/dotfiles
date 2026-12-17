import argparse
import asyncio
from collections.abc import Mapping
from pathlib import Path

import pytest
from mcp import Client
from mcp.types import TextContent
from typing_extensions import override

from delegate.cli import BadArguments, capabilities, load_schema, models
from delegate.config import Config, HarnessDefaults, Target
from delegate.harnesses.base import (
    EffortDiscoveryError,
    Harness,
    ModelInfo,
    OrchestratorCapabilities,
    OrchestratorRole,
    WorkerCapabilities,
    WorkerRole,
)
from delegate.mcp_server import build
from delegate.model import Owner, ProcRef
from delegate.output import Context, Outcome
from delegate.routes.base import Route, RouteDown, RouteEnv
from delegate.store import Store
from delegate.tasks import Services
from delegate.types import Refusal
from delegate.usage import Price


class StubWorker(WorkerRole):
    def __init__(
        self,
        *,
        models_list: tuple[ModelInfo, ...] = (),
        efforts: tuple[str, ...] | None = ("low", "high"),
        effort_error: str | None = None,
    ) -> None:
        self._models = models_list
        self._efforts = efforts
        self._effort_error = effort_error

    @override
    def capabilities(self, version: str) -> WorkerCapabilities:
        return WorkerCapabilities(
            modes=("full-access",),
            can_plan=True,
            can_steer="no",
            can_ask_questions=True,
            can_request_approval=False,
            can_resume=True,
        )

    @override
    def effort_values(self, target: Target, route_env: RouteEnv) -> tuple[str, ...] | None:
        if self._effort_error is not None:
            raise EffortDiscoveryError(self._effort_error)
        return self._efforts

    @override
    def list_models(self, route_env: RouteEnv) -> tuple[ModelInfo, ...]:
        return self._models

    @override
    async def open(self, *args: object, **kwargs: object) -> object:
        raise NotImplementedError

    @override
    def visible_skills(self, cwd: Path, environ: Mapping[str, str]) -> tuple[str, ...]:
        return ()


class StubOrchestrator(OrchestratorRole):
    @override
    def capabilities(self, version: str) -> OrchestratorCapabilities:
        return OrchestratorCapabilities(
            can_receive_push=False,
            runs_background_commands=False,
            shell_timeout_s=None,
            sandboxed_shell=False,
        )

    @override
    def is_me(self, pid: int, cmdline: tuple[str, ...], environ: Mapping[str, str]) -> str | None:
        return None

    @override
    def modes(self, pid: int, session: str | None) -> tuple[None, str]:
        return None, "default"

    @override
    def push(self, owner: Owner, text: str) -> None:
        raise NotImplementedError


class StubHarness(Harness):
    def __init__(self, name: str, worker: WorkerRole) -> None:
        self.name = name
        self.worker = worker
        self.orchestrator = StubOrchestrator()

    @override
    def version(self) -> str:
        return "1.0"


class DownRoute(Route):
    name = "down"

    @override
    def env(self, target: Target) -> RouteEnv:
        raise RouteDown("down")

    @override
    def health(self) -> None:
        return None


def make_env(tmp_path: Path) -> dict[str, str]:
    return {
        "DG_CONFIG_DIR": str(tmp_path / "config"),
        "DG_STATE_DIR": str(tmp_path / "state"),
        "DG_RUNTIME_DIR": str(tmp_path / "runtime"),
    }


def test_capabilities_effort_and_filter_contracts_on_cli_and_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_env(tmp_path)
    store = Store(tmp_path / "state")
    owner = Owner(
        proc=ProcRef(pid=1, start_key="0", host="h", started=0.0),
        harness="ok_h",
        parent_thread=None,
        session="s1",
    )
    ok_h = StubHarness("ok_h", StubWorker(efforts=("low", "high")))
    bad_h = StubHarness("bad_h", StubWorker(effort_error="probe failed"))
    harnesses: Mapping[str, Harness] = {"ok_h": ok_h, "bad_h": bad_h}
    config = Config(
        targets={
            "good": Target(name="good", harness="ok_h", model="m1", effort="bad_default"),
            "broken": Target(name="broken", harness="bad_h", model="m2"),
        }
    )
    from delegate import registry
    from delegate.routes.native import NativeRoute

    routes: Mapping[str, Route] = {"native": NativeRoute()}
    monkeypatch.setattr(registry, "routes", lambda cfg, environ: routes)
    monkeypatch.setattr("delegate.cli.agent_owner", lambda _: owner)
    ctx = Context(config=config, store=store, harnesses=harnesses, environ=env)

    args = argparse.Namespace(target="good", fields=None, verbose=True)
    outcome = capabilities(args, ctx)
    assert isinstance(outcome, Outcome)
    unavailable = outcome.envelope["unavailable"]
    assert isinstance(unavailable, dict)
    assert "targets.good.effort" in unavailable
    assert "targets.broken.effort" in unavailable
    assert [item["name"] for item in outcome.envelope["targets"]] == ["good"]
    assert outcome.envelope["targets"][0]["effort_error"] is None

    all_outcome = capabilities(argparse.Namespace(target=None, fields=None, verbose=True), ctx)
    assert isinstance(all_outcome, Outcome)
    targets_by_name = {item["name"]: item for item in all_outcome.envelope["targets"]}
    assert targets_by_name["broken"]["effort_error"] == "probe failed"

    services = Services(
        store=store,
        config=config,
        harnesses=harnesses,
        routes=routes,
        spawn=lambda _: False,
        environ=env,
    )

    async def call_mcp(target: str | None) -> dict:
        async with Client(build(services, owner)) as client:
            res = await client.call_tool("capabilities", {"target": target, "verbose": True})
            assert not res.is_error
            assert res.structured_content is not None
            return res.structured_content

    mcp_filtered = asyncio.run(call_mcp("good"))
    assert [t["name"] for t in mcp_filtered["targets"]] == ["good"]
    assert mcp_filtered["unavailable"] == []

    mcp_all = asyncio.run(call_mcp(None))
    assert len(mcp_all["unavailable"]) == 1
    assert "targets.broken.effort" in mcp_all["unavailable"][0]


def test_models_contracts_on_cli_and_mcp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = make_env(tmp_path)
    store = Store(tmp_path / "state")
    owner = Owner(
        proc=ProcRef(pid=1, start_key="0", host="h", started=0.0),
        harness="alpha",
        parent_thread=None,
        session="s1",
    )
    price = Price(input=1.0, output=2.0, cache_read=0.1, cache_write=0.2)
    alpha = StubHarness(
        "alpha",
        StubWorker(models_list=(ModelInfo(id="Alpha-1", endpoint="ep", price=price),)),
    )
    beta = StubHarness("beta", StubWorker(models_list=()))
    harnesses: Mapping[str, Harness] = {"alpha": alpha, "beta": beta}
    config = Config(
        harnesses={"alpha": HarnessDefaults(route="down"), "beta": HarnessDefaults(route="down")}
    )
    routes: Mapping[str, Route] = {"down": DownRoute()}
    from delegate import registry

    monkeypatch.setattr(registry, "routes", lambda cfg, environ: routes)
    monkeypatch.setattr("delegate.cli.agent_owner", lambda _: owner)
    ctx = Context(config=config, store=store, harnesses=harnesses, environ=env)

    cli_all = models(argparse.Namespace(harness=None, search="nomatch"), ctx)
    assert isinstance(cli_all, Outcome)
    assert cli_all.envelope["models"] == []
    assert cli_all.envelope["unlisted"] == ["beta"]

    cli_match = models(argparse.Namespace(harness="alpha", search="alpha"), ctx)
    assert isinstance(cli_match, Outcome)
    assert cli_match.envelope["models"] == [
        {
            "harness": "alpha",
            "id": "Alpha-1",
            "endpoint": "ep",
            "price": {"input": 1.0, "output": 2.0},
        }
    ]

    cli_bad = models(argparse.Namespace(harness="missing", search=None), ctx)
    assert isinstance(cli_bad, Refusal)
    assert cli_bad.kind == "bad_arguments"
    assert "alpha" in cli_bad.fields["detail"]

    services = Services(
        store=store,
        config=config,
        harnesses=harnesses,
        routes=routes,
        spawn=lambda _: False,
        environ=env,
    )

    async def mcp_models(harness: str | None, search: str | None) -> tuple[bool, dict | str]:
        async with Client(build(services, owner)) as client:
            res = await client.call_tool("models", {"harness": harness, "search": search})
            if res.is_error:
                msg = "\n".join(b.text for b in res.content if isinstance(b, TextContent))
                return True, msg
            assert res.structured_content is not None
            return False, res.structured_content

    is_err, payload = asyncio.run(mcp_models("alpha", "alpha"))
    assert not is_err
    assert isinstance(payload, dict)
    assert payload["models"][0]["price"] == {
        "input": 1.0,
        "output": 2.0,
        "cache_read": 0.1,
        "cache_write": 0.2,
    }

    is_err, err_text = asyncio.run(mcp_models("missing", None))
    assert is_err
    assert isinstance(err_text, str)
    assert "missing" in err_text
    assert "alpha" not in err_text


def test_load_schema_preserves_validator_diagnostic_for_non_object_json(tmp_path: Path) -> None:
    arr_file = tmp_path / "arr.json"
    arr_file.write_text("[]")
    with pytest.raises(BadArguments) as exc_info:
        load_schema(arr_file)
    assert str(arr_file) in exc_info.value.detail
    assert "[]" in exc_info.value.detail
