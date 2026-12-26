import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class WiringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.home = self.base / "home"
        self.home.mkdir()
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("GIT_")
        }
        self.env.update(
            HOME=str(self.home), GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0"
        )
        shutil.copytree(ROOT / ".githooks", self.repo / ".githooks")
        self.git("init", "-q")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "core.hooksPath", ".githooks")
        self.pattern = self.home / ".config/git-private/patterns"
        self.pattern.parent.mkdir(parents=True)
        self.pattern.write_text("restricted-[0-9]+\n")

    def run_command(self, args, input=""):
        return subprocess.run(
            args,
            cwd=self.repo,
            check=False,
            env=self.env,
            input=input,
            text=True,
            capture_output=True,
        )

    def git(self, *args, ok=True):
        result = self.run_command(["git", *args])
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def stage(self, content="clean\n"):
        (self.repo / "sample.txt").write_text(content)
        self.git("add", "sample.txt")

    def push_check(self, old="0" * 40):
        oid = self.git("rev-parse", "HEAD").stdout.strip()
        return self.run_command(
            [".githooks/pre-push", "origin", "unused"],
            f"refs/heads/main {oid} refs/heads/main {old}\n",
        )

    def test_tracked_hooks_reject_private_message(self):
        shutil.rmtree(self.repo / ".githooks")
        tracked = subprocess.check_output(
            ["git", "ls-files", ".githooks"], cwd=ROOT, text=True
        ).splitlines()
        for name in tracked:
            destination = self.repo / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)
        self.stage()
        result = self.git("commit", "-qm", str(self.home), ok=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("private pattern 1", result.stderr)

    def test_hook_suite_can_be_committed(self):
        self.pattern.unlink()
        self.stage(Path(__file__).read_text())
        self.git("commit", "-qm", "hook tests")

    def test_clean_commit(self):
        self.stage()
        self.git("commit", "-qm", "clean")
        self.assertEqual(self.push_check().returncode, 0)

    def test_home_in_message(self):
        self.stage()
        result = self.git("commit", "-qm", str(self.home), ok=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("commit message:1: private pattern 1", result.stderr)
        self.assertNotIn(str(self.home), result.stderr)

    def test_private_added_line(self):
        self.stage("clean\nrestricted-123\n")
        result = self.git("commit", "-qm", "clean", ok=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sample.txt:2: private pattern 3", result.stderr)
        self.assertNotIn("restricted", result.stderr)

    def test_private_key(self):
        self.stage("-" * 5 + "BEGIN OPENSSH PRIVATE KEY" + "-" * 5 + "\n")
        result = self.git("commit", "-qm", "clean", ok=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("private pattern 2", result.stderr)

    def test_no_verify_commit_caught_on_new_branch(self):
        self.stage("restricted-123\n")
        self.git("commit", "--no-verify", "-qm", "clean")
        result = self.push_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sample.txt:1: private pattern 3", result.stderr)

    def test_no_verify_message_caught_on_existing_branch(self):
        self.stage()
        self.git("commit", "-qm", "clean")
        old = self.git("rev-parse", "HEAD").stdout.strip()
        self.stage("changed\n")
        self.git("commit", "--no-verify", "-qm", "restricted-42")
        result = self.push_check(old)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(":1: private pattern 3", result.stderr)

    def test_new_branch_excludes_remote_commits(self):
        self.stage("restricted-123\n")
        self.git("commit", "--no-verify", "-qm", "clean")
        self.git("update-ref", "refs/remotes/origin/other", "HEAD")
        self.assertEqual(self.push_check().returncode, 0)

    def test_removed_lines_not_scanned(self):
        self.stage("restricted-123\n")
        self.git("commit", "--no-verify", "-qm", "clean")
        self.stage()
        self.git("commit", "-qm", "removed")

    def test_private_hooks_order_arguments_stdin_and_failure(self):
        self.stage()
        self.git("commit", "-qm", "clean")
        folder = self.home / ".config/git-private/hooks.d/pre-push"
        folder.mkdir(parents=True)
        for name, code in (("20-second", 7), ("10-first", 0), ("30-skipped", 0)):
            script = folder / name
            script.write_text(
                f'#!/bin/sh\nprintf "%s\\n" "{name}:$*" >> "$HOME/order"\ncat >> "$HOME/order"\nexit {code}\n'
            )
            script.chmod(0o755)
        result = self.push_check()
        self.assertEqual(result.returncode, 7)
        lines = (self.home / "order").read_text().splitlines()
        self.assertEqual(lines[0], "10-first:origin unused")
        self.assertEqual(lines[2], "20-second:origin unused")
        self.assertEqual(lines[1], lines[3])
        self.assertEqual(len(lines), 4)

    def test_missing_patterns_retains_generic_checks(self):
        self.pattern.unlink()
        self.stage(str(self.home) + "\n")
        self.assertNotEqual(self.git("commit", "-qm", "clean", ok=False).returncode, 0)

    def test_pattern_path_in_other_worktree_rejected(self):
        other = self.base / "other"
        other.mkdir()
        self.run_command(["git", "init", "-q", str(other)])
        self.env["GIT_PRIVATE_PATTERNS"] = str(other / "missing/patterns")
        self.assertNotEqual(
            self.run_command(
                ["python3", "-I", ".githooks/private_strings.py", "check-path"]
            ).returncode,
            0,
        )

    def prepare_install(self) -> None:
        for name in ("install.sh",):
            shutil.copy2(ROOT / name, self.repo / name)
        for name in (
            ".config",
            ".local",
            "agents_global/skills",
            "claude_global/skills",
            "codex_global",
            "prime_agent_global",
            ".ssh",
        ):
            (self.repo / name).mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / ".config/delegate", self.repo / ".config/delegate")
        (self.repo / ".local/scripts").mkdir()
        (self.base / "git_tree").mkdir()
        (self.base / "delegate").mkdir()
        bins = self.base / "bin"
        bins.mkdir()
        uv = bins / "uv"
        uv.write_text("""#!/bin/sh
printf 'uv:%s\\n' "$*" >> "$HOME/install-log"
mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/git-tree" <<'EOF'
#!/bin/sh
printf 'git-tree:%s:%s\\n' "$#" "$*" >> "$HOME/install-log"
EOF
chmod +x "$HOME/.local/bin/git-tree"
""")
        uv.chmod(0o755)
        uvx = bins / "uvx"
        uvx.write_text("""#!/bin/sh
printf 'uvx:%s:%s\\n' "$(pwd -P)" "$*" >> "$HOME/install-log"
""")
        uvx.chmod(0o755)
        nvim = bins / "nvim"
        nvim.write_text("#!/bin/sh\nexit 0\n")
        nvim.chmod(0o755)
        self.env["PATH"] = str(bins) + os.pathsep + self.env["PATH"]

    def test_install_fresh_home(self) -> None:
        self.prepare_install()
        result = self.run_command(["bash", "install.sh"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.home / ".config/delegate").resolve(), self.repo / ".config/delegate"
        )
        arch = os.uname().machine
        log = (self.home / "install-log").read_text().splitlines()
        self.assertIn(
            f"uvx:{self.base / 'delegate'}:--from . dg install {self.home}/.local/bin/{arch}",
            log,
        )
        self.assertEqual(
            self.git("config", "--local", "core.hooksPath").stdout.strip(), ".githooks"
        )

    def test_install_git_tree_manpage_and_skills(self) -> None:
        self.prepare_install()
        result = self.run_command(["bash", "install.sh"])
        self.assertEqual(result.returncode, 0, result.stderr)
        log = (self.home / "install-log").read_text().splitlines()
        self.assertIn(f"uv:tool install -e {self.base / 'git_tree'} --force", log)
        self.assertIn("git-tree:2:install manpage", log)
        self.assertIn("git-tree:2:install skills", log)
        for skills_dir in (
            self.home / ".claude/skills",
            self.home / ".agents/skills",
        ):
            self.assertTrue(skills_dir.is_dir())
            self.assertFalse(skills_dir.is_symlink())

    def test_install_existing_folder_refused(self):
        self.prepare_install()
        existing = self.home / ".config/delegate"
        existing.mkdir(parents=True)
        (existing / "sentinel").write_text("preserved")
        result = self.run_command(["bash", "install.sh"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Refusing to replace existing directory", result.stderr)
        self.assertEqual((existing / "sentinel").read_text(), "preserved")
        self.assertFalse((self.home / "install-log").exists())

    def test_install_private_patterns_in_repo_refused(self):
        self.prepare_install()
        self.env["GIT_PRIVATE_PATTERNS"] = str(self.repo / "patterns")
        result = self.run_command(["bash", "install.sh"])
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.home / "install-log").exists())
        self.assertIn("outside every Git work tree", result.stderr)


if __name__ == "__main__":
    unittest.main()
