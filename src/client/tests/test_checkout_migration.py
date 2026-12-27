#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Fixture-only tests for an offline checkout rename and its rollback."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "rename-checkouts.py"


class MigrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.parent = Path(self.tmp.name) / "llm"
        self.parent.mkdir()
        self.fake_bin = Path(self.tmp.name) / "bin"
        self.fake_bin.mkdir()
        docker = self.fake_bin / "docker"
        docker.write_text('#!/bin/sh\nif [ "$1" = ps ]; then\n'
                          '  [ -z "$TEST_MOUNT" ] || echo fixture\n'
                          'elif [ "$1" = inspect ]; then\n  echo "$TEST_MOUNT"\nfi\n')
        docker.chmod(0o755)
        self.env = dict(os.environ, PATH=str(self.fake_bin) + ":" + os.environ["PATH"])
        self.env.pop("TEST_MOUNT", None)
        self.old = self.parent / "spear"
        self.private = self.parent / "spear-private"
        self.repo(self.old)
        self.repo(self.private)
        (self.private / "data").write_text("uncommitted private change")
        self.worktree = self.parent / "spearka-dev"
        self.git(self.old, "worktree", "add", "-b", "fixture", str(self.worktree))
        for name in ("spear-state", "spear-images"):
            p = self.parent / name
            p.mkdir()
            (p / "marker").write_text(name)

    def git(self, repo, *args):
        result = subprocess.run(["git", "-C", str(repo), *args], check=True, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return result.stdout.strip()

    def repo(self, path):
        path.mkdir()
        self.git(path, "init")
        self.git(path, "config", "user.name", "fixture")
        self.git(path, "config", "user.email", "fixture@example.invalid")
        (path / "data").write_text("original")
        self.git(path, "add", "data")
        self.git(path, "commit", "-m", "fixture")

    def invoke(self, *args, ok=True, mount=None):
        env = dict(self.env)
        if mount:
            env["TEST_MOUNT"] = str(mount)
        result = subprocess.run([sys.executable, str(SCRIPT), "--parent", str(self.parent), *args],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result.stdout

    def test_plan_apply_rollback(self):
        plan = self.invoke("--include-data")
        self.assertIn("Read-only plan", plan)
        self.assertFalse((self.parent / "spearka").exists())
        self.invoke("--apply", ok=False)
        self.invoke("--apply", "--offline", "--include-data")
        canonical = self.parent / "spearka"
        self.assertTrue(self.old.is_symlink())
        self.assertTrue(canonical.is_dir())
        self.assertEqual((self.parent / "spearka-private" / "data").read_text(),
                         "uncommitted private change")
        self.assertEqual((self.parent / "spearka-state" / "marker").read_text(), "spear-state")
        gitdir = Path(self.git(self.worktree, "rev-parse", "--git-common-dir"))
        self.assertEqual(gitdir.resolve(), (canonical / ".git").resolve())
        # The worktrees outlive the links at the former names.
        self.old.unlink()
        self.git(self.worktree, "status")
        self.old.symlink_to("spearka")
        self.assertIn("0 directories", self.invoke("--apply", "--offline", "--include-data"))
        self.invoke("--rollback", "--offline", "--include-data")
        self.assertFalse(self.old.is_symlink())
        self.assertFalse(canonical.exists())
        self.assertEqual((self.private / "data").read_text(), "uncommitted private change")
        gitdir = Path(self.git(self.worktree, "rev-parse", "--git-common-dir"))
        self.assertEqual(gitdir.resolve(), (self.old / ".git").resolve())

    def test_collision_and_active_mount(self):
        self.invoke("--apply", "--offline", ok=False, mount=self.parent)
        self.assertFalse((self.parent / "spearka").exists())
        dest = self.parent / "spearka-private"
        dest.mkdir()
        self.invoke("--apply", "--offline", ok=False)
        self.assertTrue(self.old.is_dir())
        self.assertFalse(self.old.is_symlink())
        self.assertEqual((self.private / "data").read_text(), "uncommitted private change")

    def test_optional_data(self):
        self.invoke("--apply", "--offline")
        self.assertTrue((self.parent / "spear-state").is_dir())
        self.assertFalse((self.parent / "spear-state").is_symlink())
        self.assertFalse((self.parent / "spearka-state").exists())
        self.invoke("--rollback", "--offline")


if __name__ == "__main__":
    unittest.main()
