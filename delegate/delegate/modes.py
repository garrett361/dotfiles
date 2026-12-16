"""resolve_runtime_mode() and resolve_interaction_mode(), ported from T3."""

from delegate.types import RUNTIME_MODES, InteractionMode, Refusal, RuntimeMode


def runtime_rank(mode: RuntimeMode) -> int:
    """How much a runtime mode allows, narrowest first."""
    return RUNTIME_MODES.index(mode)


def interaction_rank(mode: InteractionMode) -> int:
    """How much an interaction mode allows: plan, then default."""
    return 0 if mode == "plan" else 1


def runtime_ceiling(
    parent: RuntimeMode | None,
    *,
    default: RuntimeMode,
    max_mode: RuntimeMode,
    mode_limit: RuntimeMode,
    pinned: RuntimeMode | None = None,
) -> tuple[RuntimeMode, str]:
    """The broadest runtime mode allowed and which constraint(s) bind it."""
    if pinned is not None:
        return pinned, "target.mode"
    candidates = (
        (parent, "orchestrator")
        if parent is not None
        else (default, "limits.default_runtime_mode"),
        (max_mode, "limits.max_mode"),
        (mode_limit, "target.mode_limit"),
    )
    ceiling = min((mode for mode, _ in candidates), key=runtime_rank)
    rank = runtime_rank(ceiling)
    return ceiling, ", ".join(name for mode, name in candidates if runtime_rank(mode) == rank)


def resolve_runtime_mode(
    parent: RuntimeMode,
    requested: RuntimeMode | None,
    supported: tuple[RuntimeMode, ...],
    *,
    cause: str = "orchestrator",
) -> RuntimeMode | Refusal:
    """T3's rule: never broader than the parent; an inherited unsupported mode steps down."""
    resolved = parent if requested is None else requested
    if runtime_rank(resolved) > runtime_rank(parent):
        return Refusal(
            kind="mode_refused",
            fields={"axis": "runtime", "mode": resolved, "limit": parent, "cause": cause},
        )
    if not supported or resolved in supported:
        return resolved
    if requested is not None:
        return Refusal(
            kind="mode_unsupported", fields={"mode": resolved, "supported": ", ".join(supported)}
        )
    narrower = [mode for mode in supported if runtime_rank(mode) <= runtime_rank(resolved)]
    return max(narrower, key=runtime_rank, default="approval-required")


def resolve_interaction_mode(
    parent: InteractionMode, requested: InteractionMode | None
) -> InteractionMode | Refusal:
    """The requested mode or the parent's, never broader."""
    resolved = parent if requested is None else requested
    if interaction_rank(resolved) > interaction_rank(parent):
        return Refusal(
            kind="mode_refused",
            fields={
                "axis": "interaction",
                "mode": resolved,
                "limit": parent,
                "cause": "orchestrator",
            },
        )
    return resolved
