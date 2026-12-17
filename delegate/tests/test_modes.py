from delegate.types import RUNTIME_MODES, Refusal, RuntimeMode

APPROVAL: RuntimeMode = "approval-required"
EDITS: RuntimeMode = "auto-accept-edits"
AUTO: RuntimeMode = "auto"
FULL: RuntimeMode = "full-access"


def test_a_pinned_target_runs_at_its_pinned_mode_regardless_of_orchestrator() -> None:
    from pathlib import Path

    from delegate.config import Limits, Target
    from delegate.delegate import DelegateRequest, resolve_modes
    from delegate.harnesses.base import WorkerCapabilities

    req = DelegateRequest(brief="b", title="t", cwd=Path())
    caps = WorkerCapabilities(
        can_ask_questions=False,
        can_request_approval=False,
        can_resume=False,
        modes=(APPROVAL, AUTO, FULL),
        can_plan=False,
    )
    pinned_full = Target(name="pa", harness="pa", model="m", permissions=FULL)
    full_limits = Limits(max_permissions=FULL)
    assert resolve_modes(req, pinned_full, (APPROVAL, "default"), full_limits, caps) == (
        FULL,
        "default",
    )
    pinned_narrow = Target(name="pa", harness="pa", model="m", permissions=APPROVAL)
    assert resolve_modes(req, pinned_narrow, (FULL, "default"), full_limits, caps) == (
        APPROVAL,
        "default",
    )
    narrowed = DelegateRequest(brief="b", title="t", cwd=Path(), permissions=AUTO)
    assert resolve_modes(narrowed, pinned_full, (APPROVAL, "default"), full_limits, caps) == (
        AUTO,
        "default",
    )
    escalated = DelegateRequest(brief="b", title="t", cwd=Path(), permissions=FULL)
    assert resolve_modes(escalated, pinned_narrow, (FULL, "default"), full_limits, caps) == Refusal(
        kind="permissions_refused",
        fields={"permissions": FULL, "ceiling": APPROVAL, "bound_by": "pinned"},
    )
    unsupported = Target(name="pa", harness="pa", model="m", permissions=EDITS)
    assert resolve_modes(req, unsupported, (FULL, "default"), full_limits, caps) == Refusal(
        kind="permissions_unsupported",
        fields={"permissions": EDITS, "supported": "approval-required, auto, full-access"},
    )


def test_mode_refused_names_binding_constraint_and_how_to_lift_it() -> None:
    from pathlib import Path

    from delegate.config import Limits, Target
    from delegate.delegate import DelegateRequest, resolve_modes
    from delegate.harnesses.base import WorkerCapabilities
    from delegate.prompts.render import render_error

    req = DelegateRequest(brief="b", title="t", cwd=Path(), permissions=FULL)
    target = Target(name="astra", harness="h", model="m")
    caps = WorkerCapabilities(
        can_ask_questions=False,
        can_request_approval=False,
        can_resume=False,
        modes=RUNTIME_MODES,
        can_plan=False,
    )
    by_max = resolve_modes(req, target, (FULL, "default"), Limits(max_permissions=AUTO), caps)
    assert isinstance(by_max, Refusal)
    rendered_max = render_error(by_max, audience_harness=None, prompts_dir=None)
    assert "max_permissions" in rendered_max.message
    assert rendered_max.next == "dg capabilities --json"

    by_orch = resolve_modes(req, target, (AUTO, "default"), Limits(max_permissions=FULL), caps)
    assert isinstance(by_orch, Refusal)
    rendered_orch = render_error(by_orch, audience_harness=None, prompts_dir=None)
    assert "orchestrator" in rendered_orch.message
