"""Version checks shared by persistent state readers and writers."""

import json
from typing import Any

SCHEMA_VERSION = 1
METRICS_VERSION = 1


class UnsupportedVersion(RuntimeError):
    def __init__(
        self, version: object, *, field: str = "schema_version", supported: int = SCHEMA_VERSION
    ) -> None:
        super().__init__(f"{field}={version}; supported={supported}")


def versioned(data: str | bytes) -> str:
    return json.dumps({**json.loads(data), "schema_version": SCHEMA_VERSION})


def unversioned(data: str | bytes) -> dict[str, Any]:
    record = json.loads(data)
    if not isinstance(record, dict):
        raise ValueError("record")
    version = record.pop("schema_version", 0)
    if type(version) is not int or version < 0 or version > SCHEMA_VERSION:
        raise UnsupportedVersion(version)
    return record
