"""Plays one ACP replay fixture as the agent: checks what the client sends, emits what it recorded.

Run as `python acp_replay.py FIXTURE [ARGS...]`. ARGS starting with list, stop, skills or
--version answer as the agent's own command line would; anything else serves ACP on stdio.
Mismatches are appended to the file named by DG_REPLAY_LOG and end the agent with status 3.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

WILDCARDS = ("<any>", "<workspace>", "<private>")
CLI = ("list", "stop", "skills", "--version")


def note(line: str) -> None:
    log = os.environ.get("DG_REPLAY_LOG")
    if log:
        with Path(log).open("a") as file:
            file.write(line + "\n")


def matches(expected: object, actual: object) -> bool:
    if isinstance(expected, str) and expected in WILDCARDS:
        return True
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and matches(value, actual[key]) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(expected) == len(actual)
            and all(matches(e, a) for e, a in zip(expected, actual, strict=True))
        )
    return expected == actual


class Replay:
    def __init__(self, entries: list[dict]) -> None:
        self.entries = entries
        self.held: list[dict] = []
        self.client_ids: dict[str, list[Any]] = {}

    def read(self) -> dict | None:
        line = sys.stdin.readline()
        return json.loads(line) if line else None

    def expect(self, frame: dict) -> None:
        wanted = {key: value for key, value in frame.items() if key not in ("id", "method")}
        is_response = "result" in frame or "error" in frame
        while True:
            found = next((held for held in self.held if self.fits(frame, wanted, held)), None)
            if found is not None:
                self.held.remove(found)
                break
            message = self.read()
            if message is None:
                note(f"eof before {json.dumps(frame)}")
                sys.exit(3)
            self.held.append(message)
        if not is_response and "id" in found:
            self.client_ids.setdefault(frame["method"], []).append(found["id"])

    def fits(self, frame: dict, wanted: dict, message: dict) -> bool:
        if "result" in frame or "error" in frame:
            return message.get("id") == frame.get("id") and matches(wanted, message)
        return message.get("method") == frame.get("method") and matches(wanted, message)

    def emit(self, frame: dict) -> None:
        message = dict(frame)
        if "result" in message or "error" in message:
            method = message.pop("method")
            message["id"] = self.client_ids[method].pop(0)
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()

    def run(self) -> int:
        for entry in self.entries:
            kind = entry["type"]
            if kind == "expect_outbound":
                self.expect(entry["frame"])
            elif kind == "emit_inbound":
                self.emit(entry["frame"])
            elif kind == "runtime_exit":
                return 0 if entry["status"] == "success" else 1
        while (message := self.read()) is not None:
            self.held.append(message)
        return 0


def command_line(header: dict, args: list[str]) -> int:
    metadata = header.get("metadata") or {}
    if args[0] == "--version":
        print(header["version"])
    elif args[0] == "list":
        print(json.dumps({"sessions": metadata.get("list", [])}))
    elif args[0] == "skills":
        print(json.dumps({"skills": metadata.get("skills", [])}))
    elif args[0] == "stop":
        note(f"stop {args[1]}")
    return 0


def main(argv: list[str]) -> int:
    lines = Path(argv[0]).read_text().splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    header, entries = records[0], records[1:]
    if argv[1:] and argv[1] in CLI:
        return command_line(header, argv[1:])
    return Replay(entries).run()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
