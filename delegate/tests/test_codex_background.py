import json
from pathlib import Path
from types import SimpleNamespace

from delegate.harnesses.codex import CodexSession
from delegate.types import Message, NativeSessionId, TurnEnded
from tests.test_codex_replay import SCENARIOS, spec


def test_recorded_background_terminal_does_not_resume_the_native_turn(tmp_path: Path) -> None:
    path = Path(__file__).parent / "fixtures/codex/background.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    session = CodexSession(SimpleNamespace(pid=123), spec(SCENARIOS["start"], tmp_path, {}))
    running = set()
    settled = False
    events = []
    late = []
    for entry in entries[1:]:
        if entry.get("type") != "emit_inbound":
            continue
        frame = entry["frame"]
        method = frame.get("method")
        params = frame.get("params", {})
        if method == "turn/started":
            session.native_id = NativeSessionId(params["threadId"])
        item = params.get("item", {})
        if item.get("type") == "commandExecution":
            if method == "item/started":
                running.add(item["id"])
            elif method == "item/completed":
                assert settled
                running.remove(item["id"])
                assert "CODEX42" in item["aggregatedOutput"]
        if method == "turn/completed":
            assert running
        handler = session.notices.get(method)
        if handler is not None:
            handler(params)
        while not session.queue.empty():
            event = session.queue.get_nowait()
            events.append(event)
            if settled:
                late.append(event)
        if method == "turn/completed":
            settled = True
            assert session.turn is None
    assert settled and not running
    assert sum(isinstance(event, TurnEnded) for event in events) == 1
    assert [event.text for event in events if isinstance(event, Message)][-1] == "STARTED"
    assert late and not any(isinstance(event, Message | TurnEnded) for event in late)
