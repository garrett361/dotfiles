"""A user's plain shell for tests: runs each JSON line's argv, in its own terminal when asked."""

import json
import os
import pty
import subprocess
import sys


def in_terminal(argv: list[str]) -> tuple[int, str]:
    pid, fd = pty.fork()
    if pid == 0:
        os.execv(argv[0], argv)
    chunks = []
    while True:
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    _, status = os.waitpid(pid, 0)
    os.close(fd)
    return os.waitstatus_to_exitcode(status), b"".join(chunks).decode()


def main() -> None:
    for line in sys.stdin:
        request = json.loads(line)
        argv = request["argv"]
        if request.get("terminal"):
            code, stdout = in_terminal(argv)
            reply = {"code": code, "stdout": stdout, "stderr": ""}
        else:
            ran = subprocess.run(
                argv, input=request.get("input"), capture_output=True, text=True, check=False
            )
            reply = {"code": ran.returncode, "stdout": ran.stdout, "stderr": ran.stderr}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
