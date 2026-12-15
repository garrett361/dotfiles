from typing import get_args

import pytest

from delegate.modes import resolve_interaction_mode, resolve_runtime_mode, runtime_ceiling
from delegate.types import RUNTIME_MODES, InteractionMode, Refusal, RuntimeMode

INTERACTION_MODES: tuple[InteractionMode, ...] = get_args(InteractionMode)

APPROVAL: RuntimeMode = "approval-required"
EDITS: RuntimeMode = "auto-accept-edits"
AUTO: RuntimeMode = "auto"
FULL: RuntimeMode = "full-access"


def escalation(axis: str, mode: str, parent: str) -> Refusal:
    return Refusal(kind="mode_refused", fields={"axis": axis, "mode": mode, "parent": parent})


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
    "the parent's mode when it is narrowest": (EDITS, AUTO, AUTO, FULL, False, EDITS),
    "the default when the parent's mode is unknown": (None, EDITS, FULL, FULL, False, EDITS),
    "max_mode caps a broader parent": (FULL, AUTO, AUTO, FULL, False, AUTO),
    "mode_limit caps a broader parent": (FULL, AUTO, FULL, APPROVAL, False, APPROVAL),
    "ignore_mode_ceiling skips the parent and max_mode": (APPROVAL, AUTO, AUTO, FULL, True, FULL),
    "ignore_mode_ceiling still keeps mode_limit": (APPROVAL, AUTO, AUTO, EDITS, True, EDITS),
}


@pytest.mark.parametrize(
    ("parent", "default", "max_mode", "mode_limit", "ignore", "expected"),
    CEILING_CASES.values(),
    ids=CEILING_CASES.keys(),
)
def test_runtime_ceiling_applies_max_mode_mode_limit_and_the_exception(
    parent: RuntimeMode | None,
    default: RuntimeMode,
    max_mode: RuntimeMode,
    mode_limit: RuntimeMode,
    ignore: bool,
    expected: RuntimeMode,
) -> None:
    ceiling = runtime_ceiling(
        parent, default=default, max_mode=max_mode, mode_limit=mode_limit, ignore_ceiling=ignore
    )
    assert ceiling == expected


def test_an_ignore_ceiling_target_runs_full_access_under_a_supervised_orchestrator() -> None:
    ceiling = runtime_ceiling(
        APPROVAL, default=AUTO, max_mode=AUTO, mode_limit=FULL, ignore_ceiling=True
    )
    assert resolve_runtime_mode(ceiling, None, supported=(FULL,)) == FULL
    capped = runtime_ceiling(
        APPROVAL, default=AUTO, max_mode=AUTO, mode_limit=FULL, ignore_ceiling=False
    )
    assert resolve_runtime_mode(capped, FULL, supported=(FULL,)) == escalation(
        "runtime", FULL, APPROVAL
    )
