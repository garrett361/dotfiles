import json
import os
import re
import subprocess
import sys
from pathlib import Path


class CheckError(Exception):
    pass


def git(*args):
    return subprocess.check_output(
        ["git", "--no-pager", *args], stderr=subprocess.PIPE
    ).decode("utf-8", errors="replace")


def pattern_path():
    path = Path(
        os.environ.get("GIT_PRIVATE_PATTERNS", "~/.config/git-private/patterns")
    )
    path = path.expanduser().resolve()
    parent = path.parent
    while not parent.exists():
        parent = parent.parent
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    result = subprocess.run(
        ["git", "-C", str(parent), "rev-parse", "--is-inside-work-tree"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0 and result.stdout.strip() == "true":
        raise CheckError("Private pattern file must be outside every Git work tree")
    return path


def patterns(path):
    values = [
        re.escape(str(Path.home())),
        r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----",
    ]
    if path.exists():
        values.extend(path.read_text().splitlines())
    compiled = []
    for number, value in enumerate(values, 1):
        if not value or value.startswith("#"):
            continue
        try:
            compiled.append((number, re.compile(value)))
        except re.error:
            raise CheckError(f"Invalid private pattern number {number}") from None
    return compiled


def scan(text, label, checks, start=1):
    failed = False
    for line_number, line in enumerate(text.splitlines(), start):
        for number, pattern in checks:
            if pattern.search(line):
                print(
                    f"{label}:{line_number}: private pattern {number}", file=sys.stderr
                )
                failed = True
    return failed


def scan_diff(diff, label, checks):
    failed = False
    filename = "diff"
    line_number = 0
    in_hunk = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
        elif not in_hunk and line.startswith("+++ "):
            filename = line[4:]
            if filename.startswith('"'):
                filename = json.loads(filename)
            filename = filename.removeprefix("b/")
        elif line.startswith("@@ "):
            match = re.search(r"\+(\d+)", line)
            if match:
                line_number = int(match.group(1))
                in_hunk = True
        elif in_hunk and line.startswith("+"):
            failed |= scan(line[1:], f"{label}{filename}", checks, line_number)
            line_number += 1
        elif in_hunk and line.startswith(" "):
            line_number += 1
    return failed


def main():
    path = pattern_path()
    hook = sys.argv[1]
    if hook == "check-path":
        return 0
    checks = patterns(path)
    if hook == "commit-msg":
        return int(scan(Path(sys.argv[2]).read_text(), "commit message", checks))
    diff_args = ["--no-ext-diff", "--no-textconv", "--no-renames", "--unified=0"]
    if hook == "pre-commit":
        return int(scan_diff(git("diff", "--cached", *diff_args), "", checks))
    failed = False
    seen = set()
    for line in sys.stdin:
        _local_ref, local_oid, _remote_ref, remote_oid = line.split()
        if not local_oid.strip("0"):
            continue
        revisions = [local_oid]
        if remote_oid.strip("0"):
            revisions.append("^" + remote_oid)
        else:
            revisions.extend(["--not", "--remotes"])
        for commit in git("rev-list", *revisions).splitlines():
            if commit in seen:
                continue
            seen.add(commit)
            failed |= scan(git("show", "-s", "--format=%B", commit), commit, checks)
            failed |= scan_diff(
                git("diff-tree", "--root", "-m", "-p", *diff_args, commit),
                f"{commit}:",
                checks,
            )
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
    except (OSError, ValueError, subprocess.CalledProcessError):
        print(
            "Private string check failed; check the external pattern file and Git revisions",
            file=sys.stderr,
        )
        sys.exit(1)
