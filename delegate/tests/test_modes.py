from typing import get_args

import pytest

from delegate.modes import resolve_interaction_mode, resolve_runtime_mode, runtime_ceiling
from delegate.types import RUNTIME_MODES, InteractionMode, Refusal, RuntimeMode

INTERACTION_MODES: tuple[InteractionMode, ...] = get_args(InteractionMode)

APPROVAL: RuntimeMode = "approval-required"
EDITS: RuntimeMode = "auto-accept-edits"
AUTO: RuntimeMode = "auto"
FULL: RuntimeMode = "full-access"


def escalation(axis: str, mode: str, parent: str, cause: str = "orchestrator") -> Refusal:
    return Refusal(
        kind="mode_refused",
        fields={"axis": axis, "mode": mode, "limit": parent, "cause": cause},
    )


EVERY_RUNTIME_PAIR = [
    (
        parent,
        requested,
        (requested or parent)
        if RUNTIME_MODES.index(requested or parent) <= RUNTIME_MODES.index(parent)
        else escalation("runtime", requested or parent, parent),
    )
    for parent in RUNTIME_MODES
    for requested in (None, *RUNTIME_MODES)
]


@pytest.mark.parametrize(("parent", "requested", "expected"), EVERY_RUNTIME_PAIR)
def test_runtime_mode_inherits_or_narrows_and_refuses_broader(
    parent: RuntimeMode, requested: RuntimeMode | None, expected: RuntimeMode | Refusal
) -> None:
    assert resolve_runtime_mode(parent, requested, supported=()) == expected
    assert resolve_runtime_mode(parent, requested, supported=RUNTIME_MODES) == expected


SUPPORT_CASES = {
    "inherited auto steps down to the broadest narrower mode": (
        AUTO,
        None,
        (APPROVAL, FULL),
        APPROVAL,
    ),
    "inherited full access steps down to auto": (FULL, None, (EDITS, AUTO), AUTO),
    "inherited mode with nothing narrower falls back to approval": (EDITS, None, (FULL,), APPROVAL),
    "inherited supported mode is kept": (AUTO, None, (APPROVAL, AUTO), AUTO),
    "explicit unsupported mode is refused": (
        AUTO,
        EDITS,
        (AUTO, FULL),
        Refusal(kind="mode_unsupported", fields={"mode": EDITS, "supported": "auto, full-access"}),
    ),
    "explicit supported narrower mode is kept": (FULL, AUTO, (AUTO, FULL), AUTO),
    "escalation is refused before support is checked": (
        AUTO,
        FULL,
        (FULL,),
        escalation("runtime", FULL, AUTO),
    ),
}


@pytest.mark.parametrize(
    ("parent", "requested", "supported", "expected"),
    SUPPORT_CASES.values(),
    ids=SUPPORT_CASES.keys(),
)
def test_runtime_mode_follows_the_targets_supported_modes(
    parent: RuntimeMode,
    requested: RuntimeMode | None,
    supported: tuple[RuntimeMode, ...],
    expected: RuntimeMode | Refusal,
) -> None:
    assert resolve_runtime_mode(parent, requested, supported) == expected


INTERACTION_CASES = [
    ("default", None, "default"),
    ("default", "default", "default"),
    ("default", "plan", "plan"),
    ("plan", None, "plan"),
    ("plan", "plan", "plan"),
    ("plan", "default", escalation("interaction", "default", "plan")),
]


def test_interaction_cases_cover_every_combination() -> None:
    covered = {(parent, requested) for parent, requested, _ in INTERACTION_CASES}
    assert covered == {(p, r) for p in INTERACTION_MODES for r in (None, *INTERACTION_MODES)}


@pytest.mark.parametrize(("parent", "requested", "expected"), INTERACTION_CASES)
def test_interaction_mode_inherits_or_narrows_to_plan(
    parent: InteractionMode,
    requested: InteractionMode | None,
    expected: InteractionMode | Refusal,
) -> None:
    assert resolve_interaction_mode(parent, requested) == expected


CEILING_CASES = {
    "the parent's mode when it is narrowest": (EDITS, AUTO, AUTO, FULL, None, EDITS),
    "the default when the parent's mode is unknown": (None, EDITS, FULL, FULL, None, EDITS),
    "max_mode caps a broader parent": (FULL, AUTO, AUTO, FULL, None, AUTO),
    "mode_limit caps a broader parent": (FULL, AUTO, FULL, APPROVAL, None, APPROVAL),
    "pinned mode overrides a narrower parent and max_mode": (
        APPROVAL,
        AUTO,
        AUTO,
        AUTO,
        FULL,
        FULL,
    ),
    "pinned mode overrides a broader parent": (FULL, AUTO, FULL, FULL, APPROVAL, APPROVAL),
}


@pytest.mark.parametrize(
    ("parent", "default", "max_mode", "mode_limit", "pinned", "expected"),
    CEILING_CASES.values(),
    ids=CEILING_CASES.keys(),
)
def test_runtime_ceiling_applies_max_mode_mode_limit_and_pinned_mode(
    parent: RuntimeMode | None,
    default: RuntimeMode,
    max_mode: RuntimeMode,
    mode_limit: RuntimeMode,
    pinned: RuntimeMode | None,
    expected: RuntimeMode,
) -> None:
    ceiling, _ = runtime_ceiling(
        parent, default=default, max_mode=max_mode, mode_limit=mode_limit, pinned=pinned
    )
    assert ceiling == expected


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

    by_plan = resolve_interaction_mode("plan", "default")
    assert isinstance(by_plan, Refusal)
    rendered_plan = render_error(by_plan, audience_harness=None, prompts_dir=None)
    assert "orchestrator" in rendered_plan.message
    assert "config.local.toml" not in rendered_plan.message
    assert rendered_plan.next == "dg capabilities --json"
