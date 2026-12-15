import os
import subprocess
import sys


def test_fake_process_does_not_load_unselected_harnesses() -> None:
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from delegate.registry import harnesses; "
            'harnesses({"DG_FAKE":"1"}); print("delegate.harnesses.claude" in sys.modules)',
        ],
        env=os.environ,
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "False"
