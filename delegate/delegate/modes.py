"""Permission and plan resolution."""

from delegate.types import (
    RUNTIME_MODES,
    BoundBy,
    Permissions,
    Refusal,
    RuntimeMode,
)


def runtime_rank(mode: RuntimeMode) -> int:
    """How much a runtime mode allows, narrowest first."""
    return RUNTIME_MODES.index(mode)


def permission_bound(
    parent: Permissions | None,
    unknown_parent_permissions: Permissions,
    max_permissions: Permissions,
    pin: Permissions | None,
) -> tuple[Permissions, BoundBy]:
    bound = pin or parent or unknown_parent_permissions
    if runtime_rank(max_permissions) < runtime_rank(bound):
        return max_permissions, "max_permissions"
    return bound, "pinned" if pin else "orchestrator"


def resolve_permissions(
    requested: Permissions | None,
    ceiling: Permissions,
    bound_by: BoundBy,
    supported: tuple[Permissions, ...],
) -> Permissions | Refusal:
    permissions = requested or ceiling
    if runtime_rank(permissions) > runtime_rank(ceiling):
        return Refusal(
            kind="permissions_refused",
            fields={"permissions": permissions, "ceiling": ceiling, "bound_by": bound_by},
        )
    if permissions not in supported:
        return Refusal(
            kind="permissions_unsupported",
            fields={"permissions": permissions, "supported": ", ".join(supported)},
        )
    return permissions


def resolve_plan(requested: bool, parent_plan: bool, can_plan: bool, target: str) -> bool | Refusal:
    plan = requested or parent_plan
    if plan and not can_plan:
        return Refusal(kind="plan_unsupported", fields={"target": target})
    return plan
