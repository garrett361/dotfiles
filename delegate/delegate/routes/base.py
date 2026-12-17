"""Route and RouteEnv: model access for a target."""

import os
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from delegate.config import Target
from delegate.usage import Price


@dataclass(frozen=True, kw_only=True, slots=True)
class RouteEnv:
    """What a route gives a worker, as meaning; each harness maps it to its own flags."""

    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    env: Mapping[str, str] = field(default_factory=dict, repr=False)


@dataclass(frozen=True, kw_only=True, slots=True)
class RouteProcess:
    """A route's running translator, as dg route start reports it."""

    pid: int
    port: int


class RouteDown(Exception):
    """The route's translator is not running."""

    def __init__(self, route: str) -> None:
        super().__init__(route)
        self.route = route


class RouteBusy(RouteDown):
    def __init__(self, route: str, threads: tuple[str, ...]) -> None:
        super().__init__(route)
        self.threads = threads
        self.args = (route, threads)


class Route(ABC):
    active_threads: Callable[[], tuple[str, ...]] = staticmethod(lambda: ())

    kind: str
    name: str

    @abstractmethod
    def env(self, target: Target) -> RouteEnv: ...

    @abstractmethod
    async def health(self) -> None: ...

    def prices(self) -> dict[str, Price]:
        return {}

    def start(self) -> RouteProcess | None:
        """Start what the route runs, if anything; None when it runs nothing."""
        return None

    def stop(self) -> bool:
        """Stop what the route runs; False when nothing was running."""
        return False


def write_atomic(path: Path, text: str) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as file:
            file.write(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
