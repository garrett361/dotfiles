"""The native route: the harness's own login."""

from typing_extensions import override

from delegate.config import NATIVE_ROUTE, Target
from delegate.routes.base import Route, RouteEnv


class NativeRoute(Route):
    kind = NATIVE_ROUTE
    name = NATIVE_ROUTE
    serves = None

    @override
    def env(self, target: Target) -> RouteEnv:
        return RouteEnv()

    @override
    async def health(self) -> None:
        return None
