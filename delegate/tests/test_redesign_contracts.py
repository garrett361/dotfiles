import asyncio
from pathlib import Path

import pytest

from delegate.config import Limits, Target
from delegate.harnesses.base import Steering, WorkerCapabilities
from delegate.modes import permission_bound, resolve_permissions, resolve_plan
from delegate.targets import DelegateRequest, target_policy
from delegate.tasks import validate_send
from delegate.types import HarnessError, Refusal
from delegate.waiting import wait_seconds


def test_permission_bounds_and_refusals() -> None:
    assert permission_bound(None, "auto", "auto", None) == ("auto", "orchestrator")
    assert permission_bound("full-access", "auto", "auto", None) == ("auto", "max_permissions")
    assert permission_bound("approval-required", "auto", "auto", "auto") == ("auto", "pinned")
    supported = ("approval-required", "auto")
    assert resolve_permissions(None, "auto", "pinned", supported) == "auto"
    assert (
        resolve_permissions("approval-required", "auto", "pinned", supported) == "approval-required"
    )
    assert resolve_permissions("auto", "auto-accept-edits", "pinned", supported) == Refusal(
        kind="permissions_refused",
        fields={"permissions": "auto", "ceiling": "auto-accept-edits", "bound_by": "pinned"},
    )
    assert resolve_permissions(None, "auto", "orchestrator", ("approval-required",)) == Refusal(
        kind="permissions_unsupported",
        fields={"permissions": "auto", "supported": "approval-required"},
    )


def test_inherited_plan_and_send_validation() -> None:
    assert resolve_plan(False, True, True, "worker") is True
    assert resolve_plan(False, False, False, "worker") is False
    assert resolve_plan(True, False, False, "worker") == Refusal(
        kind="plan_unsupported", fields={"target": "worker"}
    )
    assert validate_send("queue", {}) is None
    assert validate_send("steer", None) is None
    assert validate_send("steer", {}).kind == "bad_arguments"


@pytest.mark.parametrize("duration", ["0", "-1", "45.001s", "1m", "nan"])
def test_wait_refuses_out_of_range_instead_of_clamping(duration: str) -> None:
    assert wait_seconds(duration).kind == "bad_arguments"


def test_wait_default_and_inclusive_bounds() -> None:
    assert wait_seconds() == 30
    assert wait_seconds(".001s") == 0.001
    assert wait_seconds(".75m") == 45


def test_policy_keeps_capabilities_when_both_requests_fail() -> None:
    policy = target_policy(
        DelegateRequest(brief="x", title="x", cwd=Path(), permissions="full-access"),
        Target(name="worker", harness="fake", model="model"),
        (None, True),
        Limits(),
        WorkerCapabilities(
            can_ask_questions=False,
            can_request_approval=False,
            can_resume=True,
            modes=("auto",),
            can_plan=False,
            can_steer="session",
        ),
    )
    assert policy.refusal.kind == "permissions_refused"
    assert policy.effective is None and policy.plan
    assert (policy.ceiling, policy.bound_by) == ("auto", "orchestrator")
    assert policy.supported == ("auto",)
    assert policy.can_steer == "session" and policy.can_resume and not policy.can_plan


def test_steering_refuses_by_default() -> None:
    with pytest.raises(HarnessError) as error:
        asyncio.run(Steering().steer_turn("turn", "next"))
    assert error.value.kind == "steer_rejected"
