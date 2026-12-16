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
) -> RuntimeMode:
    """The broadest runtime mode allowed: pinned, or parent capped by max_mode and mode_limit."""
    if pinned is not None:
        return pinned
    return min(parent or default, max_mode, mode_limit, key=runtime_rank)


def runtime_ceiling_cause(
    ceiling: RuntimeMode,
    parent: RuntimeMode | None,
    *,
    default: RuntimeMode,
    max_mode: RuntimeMode,
    mode_limit: RuntimeMode,
    pinned: RuntimeMode | None = None,
) -> str:
    """Which constraint(s) bind runtime_ceiling."""
    if pinned is not None:
        return "target.mode"
    rank = runtime_rank(ceiling)
    causes: list[str] = []
    if parent is not None and runtime_rank(parent) == rank:
        causes.append("orchestrator")
    elif parent is None and runtime_rank(default) == rank:
        causes.append("limits.default_runtime_mode")
    if runtime_rank(max_mode) == rank:
        causes.append("limits.max_mode")
    if runtime_rank(mode_limit) == rank:
        causes.append("target.mode_limit")
    return ", ".join(causes)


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
