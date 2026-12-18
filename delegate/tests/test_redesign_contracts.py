import asyncio

import pytest

from delegate.config import Limits, Target
from delegate.harnesses.base import Steering, WorkerCapabilities
from delegate.modes import permission_bound, resolve_permissions
from delegate.targets import target_policy
from delegate.types import HarnessError, Refusal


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


def test_policy_keeps_capabilities_when_permissions_fail() -> None:
    policy = target_policy(
        "full-access",
        Target(name="worker", harness="fake", model="model"),
        None,
        Limits(),
        WorkerCapabilities(
            can_ask_questions=False,
            can_request_approval=False,
            can_resume=True,
            modes=("auto",),
            can_steer="session",
        ),
    )
    assert policy.refusal.kind == "permissions_refused"
    assert policy.effective is None
    assert (policy.ceiling, policy.bound_by) == ("auto", "orchestrator")
    assert policy.supported == ("auto",)
    assert policy.can_steer == "session" and policy.can_resume


def test_steering_refuses_by_default() -> None:
    with pytest.raises(HarnessError) as error:
        asyncio.run(Steering().steer_turn("turn", "next"))
    assert error.value.kind == "steer_rejected"
