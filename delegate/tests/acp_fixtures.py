"""Turns an ACP recording (DG_RECORD_DIR) into a replay fixture in T3's form, scrubbed.

Run as `python tests/acp_fixtures.py RAW OUT --provider NAME --scenario NAME [--agent-id ID]`.
Uuids become id-N, the working folder <workspace>, the home folder ~, every match of
DG_PRIVATE_PATTERNS <private>; thought chunks, command lists and info updates are dropped.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

DROPPED = frozenset({"agent_thought_chunk", "available_commands_update", "session_info_update"})
TEXT_LIMIT = 2000
INTERNAL = re.compile(r"\binternal/[A-Za-z0-9][A-Za-z0-9._-]*")
UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
PROTOCOL = "acp"


class Scrubber:
    def __init__(self, cwd: str, private: list[re.Pattern[str]]) -> None:
        self.cwd = cwd
        self.private = [*private, INTERNAL]
        self.ids: dict[str, str] = {}

    def renamed(self, found: re.Match[str]) -> str:
        return self.ids.setdefault(found.group(0), f"id-{len(self.ids) + 1}")

    def text(self, value: str) -> str:
        if value == self.cwd:
            return "<workspace>"
        value = value.replace(self.cwd, "<workspace>")
        value = value.replace(os.path.realpath(self.cwd), "<workspace>")
        value = value.replace(str(Path.home()), "~")
        value = UUID.sub(self.renamed, value)
        for pattern in self.private:
            value = pattern.sub("<private>", value)
        return value if len(value) <= TEXT_LIMIT else value[:TEXT_LIMIT] + "..."

    def __call__(self, value: object) -> object:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self(item) for item in value]
        if isinstance(value, dict):
            return {self.text(key): self(item) for key, item in value.items()}
        return value


def private_patterns() -> list[re.Pattern[str]]:
    path = os.environ.get("DG_PRIVATE_PATTERNS")
    if not path:
        return []
    lines = Path(path).read_text().splitlines()
    return [re.compile(line) for line in lines if line.strip() and not line.startswith("#")]


def dropped(message: dict) -> bool:
    if message.get("method") != "session/update":
        return False
    return message["params"]["update"].get("sessionUpdate") in DROPPED


def convert(records: list[dict], provider: str, scenario: str, agent_id: str | None) -> list[dict]:
    messages = [(r["dir"], r["msg"]) for r in records if "msg" in r]
    cwd = next(m["params"]["cwd"] for _, m in messages if m.get("params", {}).get("cwd"))
    scrub = Scrubber(cwd, private_patterns())
    version = next(
        m["result"]["agentInfo"]["version"]
        for d, m in messages
        if d == "incoming" and "agentInfo" in m.get("result", {})
    )
    methods: dict[tuple[str, Any], str] = {}
    entries: list[dict] = []
    for direction, message in messages:
        frame = dict(message)
        if "method" in frame and "id" in frame:
            methods[(direction, frame["id"])] = frame["method"]
        elif "result" in frame or "error" in frame:
            asked = "incoming" if direction == "outgoing" else "outgoing"
            frame["method"] = methods[(asked, frame["id"])]
        if dropped(frame):
            continue
        kind = "expect_outbound" if direction == "outgoing" else "emit_inbound"
        entries.append({"type": kind, "frame": scrub(frame)})
    metadata: dict[str, Any] = {}
    if agent_id is not None:
        metadata["list"] = [{"id": agent_id, "sessionId": "id-1"}]
    header = {
        "type": "transcript_start",
        "provider": provider,
        "protocol": PROTOCOL,
        "version": version,
        "scenario": scenario,
        **({"metadata": metadata} if metadata else {}),
    }
    return [header, *entries]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--agent-id")
    args = parser.parse_args(argv)
    records = [json.loads(line) for line in args.raw.read_text().splitlines() if line.strip()]
    lines = convert(records, args.provider, args.scenario, args.agent_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
