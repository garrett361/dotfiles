"""Smoke run under a fake orchestrator: delegate, wait, answer, steer, cancel, then owner exit."""

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from conftest import World

from delegate.store import is_running


def check(step: str, ok: bool, detail: object = "") -> None:
    print(f"{'ok' if ok else 'FAIL'} {step} {detail}".rstrip())
    if not ok:
        raise SystemExit(1)


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="dg-smoke-"))
    runtime = Path(tempfile.mkdtemp(dir="/tmp", prefix="dgs-"))
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ["HOME"],
        "TMPDIR": str(root),
        "DG_STATE_DIR": str(root / "state"),
        "DG_CONFIG_DIR": str(root / "config"),
        "DG_RUNTIME_DIR": str(runtime),
        "DG_FAKE": "1",
    }
    world = World(root=root, runtime=runtime, env=env)
    world.configure()
    orchestrator = world.orchestrator()
    try:
        asked = orchestrator.delegate("@ask continue? | yes | no\n@sleep 1\n@say finished")
        waited = orchestrator.dg("wait", asked, "--timeout", "10")
        check("wait returns on a question", waited.code == 3, waited.json["next"])
        answered = orchestrator.dg("answer", asked, "--option", "yes")
        check("answer", answered.json["ok"], answered.json["task"]["status"])
        steered = orchestrator.dg(
            "send", asked, "--delivery", "steer", input="also check the tests"
        )
        check("steer", steered.json.get("outcome") == "steered", steered.json)
        done = orchestrator.dg("wait", asked, "--timeout", "10")
        task = done.json["tasks"][0]
        result = (
            orchestrator.dg("status", asked).json["task"]["result"]
            if task["delivery"] == "pushed"
            else task["result"]
        ) or ""
        check("wait returns the result", done.code == 0 and "steered=" in result, result[:60])
        long = orchestrator.delegate("@sleep 60")
        cancelled = orchestrator.dg("cancel", long)
        check("cancel", cancelled.json["task"]["status"] == "cancelled")
        running = orchestrator.delegate("@child\n@sleep 60")
        deadline = time.monotonic() + 10
        while world.task(running).status != "running":
            check("running", time.monotonic() < deadline)
            time.sleep(0.05)
        recorded = world.recorded()
        check("processes recorded", bool(recorded), len(recorded))
        orchestrator.kill()
        check("owner exit stops every recorded process", world.all_gone())
        check("owner exit interrupts", world.settled(running).status == "interrupted")
        left = [proc.pid for proc in recorded if is_running(proc)]
        check("no recorded pid left", not left, left)
        return 0
    finally:
        orchestrator.kill()
        shutil.rmtree(runtime, ignore_errors=True)
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
