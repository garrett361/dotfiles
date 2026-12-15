import io
import json
from pathlib import Path

import pytest

from delegate.config import RouteConfig
from delegate.routes.pricing import route_prices


def test_newer_price_cache_is_refetched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fetch(*args: object, **kwargs: object) -> io.BytesIO:
        calls.append(1)
        return io.BytesIO(
            b'{"data": [{"id": "model", "pricing": '
            b'{"prompt": "0.000001", "completion": "0.000002"}}]}'
        )

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    config = RouteConfig(
        name="priced", kind="direct", upstream="https://example.com", prices="upstream"
    )
    expected = route_prices(config, {}, tmp_path)
    path = next((tmp_path / "prices").glob("*.json"))
    record = json.loads(path.read_text())
    record["schema_version"] = 999
    path.write_text(json.dumps(record))
    assert route_prices(config, {}, tmp_path) == expected
    assert len(calls) == 2
    assert json.loads(path.read_text())["schema_version"] == 1
    assert route_prices(config, {}, tmp_path) == expected
    assert len(calls) == 2
