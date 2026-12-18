from delegate.types import RUNTIME_MODES, Refusal, RuntimeMode

APPROVAL: RuntimeMode = "approval-required"
EDITS: RuntimeMode = "auto-accept-edits"
AUTO: RuntimeMode = "auto"
FULL: RuntimeMode = "full-access"


def test_a_pinned_target_runs_at_its_pinned_mode_regardless_of_orchestrator() -> None:
    from delegate.config import Limits, Target
    from delegate.harnesses.base import WorkerCapabilities
    from delegate.targets import resolve_modes

    caps = WorkerCapabilities(
        can_ask_questions=False,
        can_request_approval=False,
        can_resume=False,
        modes=(APPROVAL, AUTO, FULL),
    )
    pinned_full = Target(name="pa", harness="pa", model="m", permissions=FULL)
    full_limits = Limits(max_permissions=FULL)
    assert resolve_modes(None, pinned_full, APPROVAL, full_limits, caps) == FULL
    pinned_narrow = Target(name="pa", harness="pa", model="m", permissions=APPROVAL)
    assert resolve_modes(None, pinned_narrow, FULL, full_limits, caps) == APPROVAL
    assert resolve_modes(AUTO, pinned_full, APPROVAL, full_limits, caps) == AUTO
    assert resolve_modes(FULL, pinned_narrow, FULL, full_limits, caps) == Refusal(
        kind="permissions_refused",
        fields={"permissions": FULL, "ceiling": APPROVAL, "bound_by": "pinned"},
    )
    unsupported = Target(name="pa", harness="pa", model="m", permissions=EDITS)
    assert resolve_modes(None, unsupported, FULL, full_limits, caps) == Refusal(
        kind="permissions_unsupported",
        fields={"permissions": EDITS, "supported": "approval-required, auto, full-access"},
    )


def test_mode_refused_names_binding_constraint_and_how_to_lift_it() -> None:
    from delegate.config import Limits, Target
    from delegate.harnesses.base import WorkerCapabilities
    from delegate.prompts.render import render_error
    from delegate.targets import resolve_modes

    req = FULL
    target = Target(name="astra", harness="h", model="m")
    caps = WorkerCapabilities(
        can_ask_questions=False,
        can_request_approval=False,
        can_resume=False,
        modes=RUNTIME_MODES,
    )
    by_max = resolve_modes(req, target, FULL, Limits(max_permissions=AUTO), caps)
    assert isinstance(by_max, Refusal)
    rendered_max = render_error(by_max, audience_harness=None)
    assert "max_permissions" in rendered_max.message
    assert rendered_max.next == "dg capabilities"

    by_orch = resolve_modes(req, target, AUTO, Limits(max_permissions=FULL), caps)
    assert isinstance(by_orch, Refusal)
    rendered_orch = render_error(by_orch, audience_harness=None)
    assert "orchestrator" in rendered_orch.message
