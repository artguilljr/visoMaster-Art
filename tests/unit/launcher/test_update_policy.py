import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("update_policy", Path(__file__).resolve().parents[3] / "app/ui/launcher/update_policy.py")
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class UpdatePolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.remote = self.root / "remote"
        self.local = self.root / "local"
        self.git(self.root, "init", "-b", "perf/test", str(self.remote))
        self.commit(self.remote, "initial")
        self.git(self.root, "clone", str(self.remote), str(self.local))

    def git(self, cwd, *args):
        return subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args], cwd=cwd, text=True, capture_output=True, check=True).stdout.strip()

    def run_git(self, args, capture=True):
        return subprocess.run(["git", *args], cwd=self.local, text=True, capture_output=capture)

    def commit(self, cwd, contents):
        (cwd / "tracked").write_text(contents)
        self.git(cwd, "add", "tracked")
        self.git(cwd, "commit", "-m", contents)

    def test_fast_forward_preserves_branch_and_untracked_files(self):
        self.commit(self.remote, "next")
        (self.local / "untracked").write_text("keep")
        self.assertEqual(policy.origin_status(self.run_git), "behind")
        self.assertEqual(policy.update_active_branch(self.run_git), "perf/test")
        self.assertEqual(policy.origin_status(self.run_git), "up_to_date")
        self.assertEqual((self.local / "untracked").read_text(), "keep")

    def test_local_changes_block_update(self):
        (self.local / "tracked").write_text("local edit")
        with self.assertRaises(RuntimeError):
            policy.update_active_branch(self.run_git)
        self.assertEqual((self.local / "tracked").read_text(), "local edit")

    def test_ahead_and_divergent_commits_not_lost(self):
        self.commit(self.local, "local commit")
        old = self.git(self.local, "rev-parse", "HEAD")
        self.assertEqual(policy.origin_status(self.run_git), "ahead")
        with self.assertRaises(RuntimeError):
            policy.update_active_branch(self.run_git)
        self.commit(self.remote, "remote commit")
        self.assertEqual(policy.origin_status(self.run_git), "diverged")
        with self.assertRaises(RuntimeError):
            policy.update_active_branch(self.run_git)
        self.assertEqual(self.git(self.local, "rev-parse", "HEAD"), old)

    def test_detached_head_refused_and_switch_safe(self):
        self.git(self.local, "branch", "other")
        self.assertEqual(policy.switch_local_branch(self.run_git, "other"), "other")
        self.git(self.local, "checkout", "--detach")
        with self.assertRaises(RuntimeError):
            policy.update_active_branch(self.run_git)


if __name__ == "__main__":
    unittest.main()
