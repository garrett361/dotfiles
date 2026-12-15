"""Routes that need no translator: the harness's own login, or an endpoint it speaks directly."""

import os
from collections.abc import Mapping
from pathlib import Path

from typing_extensions import override

from delegate.config import NATIVE_ROUTE, RouteConfig, Target
from delegate.routes.base import Route, RouteEnv
from delegate.routes.pricing import route_prices
from delegate.usage import Price

DIRECT_KIND = "direct"


class NativeRoute(Route):
    kind = NATIVE_ROUTE
    name = NATIVE_ROUTE

    @override
    def env(self, target: Target) -> RouteEnv:
        return RouteEnv()

    @override
    async def health(self) -> None:
        return None


class DirectRoute(Route):
    """An endpoint the harness speaks itself (Codex to Responses, Claude to Messages)."""

    kind = DIRECT_KIND

    def __init__(
        self,
        config: RouteConfig,
        environ: Mapping[str, str] | None = None,
        *,
        state: Path | None = None,
    ) -> None:
        self.state = state
        self.config = config
        self.name = config.name
        self.environ = os.environ if environ is None else environ

    @override
    def prices(self) -> dict[str, Price]:
        if self.state is None:
            return {}
        return route_prices(self.config, self.environ, self.state)

    @override
    def env(self, target: Target) -> RouteEnv:
        key_env = self.config.key_env
        return RouteEnv(
            base_url=self.config.upstream,
            api_key=self.environ.get(key_env) if key_env else None,
            headers=dict(self.config.headers),
        )

    @override
    async def health(self) -> None:
        return None
