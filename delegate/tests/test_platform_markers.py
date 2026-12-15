import sys

import pytest
from conftest import other_platform


class Item:
    def __init__(self, *markers: str) -> None:
        self.markers = markers

    def get_closest_marker(self, name: str) -> object | None:
        return object() if name in self.markers else None


@pytest.mark.parametrize(
    ("markers", "platform", "skipped"),
    [
        (("linux",), "darwin", "linux"),
        (("linux",), "linux", None),
        (("macos",), "linux", "macos"),
        (("macos",), "darwin", None),
        ((), "darwin", None),
    ],
)
def test_a_test_runs_only_on_its_marked_platform(
    markers: tuple[str, ...], platform: str, skipped: str | None
) -> None:
    assert other_platform(Item(*markers), platform) == skipped


@pytest.mark.linux
def test_a_linux_marked_test_does_not_run_on_macos() -> None:
    assert sys.platform.startswith("linux")


@pytest.mark.macos
def test_a_macos_marked_test_does_not_run_on_linux() -> None:
    assert sys.platform == "darwin"
