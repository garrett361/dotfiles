"""Local and cached upstream model prices for configured routes."""

import hashlib
import json
import math
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from delegate.config import RouteConfig
from delegate.state_version import UnsupportedVersion, unversioned, versioned
from delegate.usage import PER_TOKENS, Price, load_prices, parse_prices

CACHE_SECONDS = 300
TIMEOUT_SECONDS = 5
PRICE_SCHEMAS = (
    (
        {
            "prompt": "input",
            "completion": "output",
            "input_cache_read": "cache_read",
            "input_cache_write": "cache_write",
        },
        float(PER_TOKENS),
    ),
    (
        {
            "input_usd_per_mtok": "input",
            "output_usd_per_mtok": "output",
            "cache_read_usd_per_mtok": "cache_read",
            "cache_write_usd_per_mtok": "cache_write",
        },
        1.0,
    ),
)


def upstream_prices(payload: object) -> dict[str, Price]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return {}
    prices = {}
    for model in payload["data"]:
        if not isinstance(model, dict) or not isinstance(model.get("id"), str):
            continue
        pricing = model.get("pricing")
        if not isinstance(pricing, dict):
            continue
        for fields, scale in PRICE_SCHEMAS:
            try:
                rates = {
                    field: float(pricing[key]) * scale
                    for key, field in fields.items()
                    if key in pricing and pricing[key] is not None
                }
            except (ValueError, TypeError, OverflowError):
                continue
            if not {"input", "output"} <= rates.keys():
                continue
            if any(not math.isfinite(value) or value < 0 for value in rates.values()):
                continue
            prices[model["id"]] = Price(**rates)
            break
    return prices


def route_prices(config: RouteConfig, environ: Mapping[str, str], state: Path) -> dict[str, Price]:
    source = config.prices
    if source is None:
        return {}
    if source != "upstream":
        return load_prices(Path(source).expanduser())
    if not config.upstream:
        return {}
    headers = dict(config.headers)
    key = environ.get(config.key_env) if config.key_env else None
    if key:
        headers["Authorization"] = f"Bearer {key}"
    url = config.upstream.rstrip("/") + "/models"
    identity = json.dumps((url, sorted(headers.items())))
    digest = hashlib.sha256(identity.encode()).hexdigest()
    folder = state / "prices"
    path = folder / f"{digest}.json"
    try:
        if time.time() - path.stat().st_mtime < CACHE_SECONDS:
            raw = path.read_text()
            record = unversioned(raw)
            return parse_prices(record["prices"])
    except (OSError, ValueError, TypeError, KeyError, UnsupportedVersion):
        pass
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            prices = upstream_prices(json.load(response))
    except (OSError, ValueError, TypeError, urllib.error.URLError):
        prices = {}
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=folder)
    try:
        with os.fdopen(fd, "w") as file:
            file.write(
                versioned(
                    json.dumps({"prices": {name: asdict(price) for name, price in prices.items()}})
                )
            )
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return prices
