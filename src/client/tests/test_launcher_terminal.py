#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""The launcher's terminal across a deployment, on a pseudo-terminal.

The launcher and the container's shell are the real ones; docker, spearka-chat
and the Maintenance Controller are fixtures: no container is started.
"""

import fcntl
import os
import pty
import select
import shutil
import subprocess
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(sys.argv.pop(1) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3])
WAITING = "Waiting to resume"
COMMIT = "b" * 40

# Each terminal session, a run or an exec with -t, is numbered: its arguments
# go to calls/N and what it does is sessions/N. A run has the identifier N.

DOCKER = r"""#!/bin/bash
session() {
    n=$(($(cat "$FAKE/count" 2>/dev/null || echo 0) + 1))
    echo $n > "$FAKE/count"
    printf '%s\n' "$@" > "$FAKE/calls/$n"
    while [ $# -gt 0 ]; do
        [ "$1" != --cidfile ] || printf %064d $n > "$2"
        shift
    done
    . "$FAKE/sessions/$n"
    exit 0
}
case " $* " in
    " run "*" -t "*|" exec "*" -t "*) session "$@" ;;
esac
case "$1" in
    exec) exit 1 ;;
    ps) cat "$FAKE/restored" 2>/dev/null ;;
    inspect)
        case "$*" in
            *State.Running*) [ ! -e "$FAKE/running" ] || echo true ;;
            *Mounts*) cat "$FAKE/mounts" 2>/dev/null ;;
            *WorkingDir*) echo "$FAKE/work" ;;
            *.Id*) printf '%064d\n' 9 ;;
        esac ;;
esac
exit 0
"""


def container(number):
    return "%064d" % number


class Terminal:
    """A program on a pseudo-terminal of its own."""

    def __init__(self, argv, cwd, env):
        self.output = ""
        self.pid, self.fd = pty.fork()

        if self.pid == 0:
            try:
                os.chdir(cwd)
                os.execve(argv[0], argv, env)
            finally:
                os._exit(127)

    def read(self, until=None, count=1, limit=30):
        """Reads until a text was seen count times, or the program ends."""

        end = time.monotonic() + limit

        while until is None or self.output.count(until) < count:
            left = end - time.monotonic()

            if left <= 0:
                os.kill(self.pid, signal.SIGKILL)
                raise AssertionError("no %r in: %s" % (until or "end", self.output))

            if not select.select([self.fd], [], [], left)[0]:
                continue

            try:
                data = os.read(self.fd, 4096)
            except OSError:
                data = b""

            if not data:
                if until is not None:
                    raise AssertionError("ended without %r: %s" % (until, self.output))
                return

            self.output += data.decode(errors="replace")

    def type(self, text):
        os.write(self.fd, text.encode())

    def end(self):
        self.read()
        status = os.waitstatus_to_exitcode(os.waitpid(self.pid, 0)[1])
        os.close(self.fd)

        return status


class Fixture(unittest.TestCase):
    def setUp(self):
        self.top = Path(os.path.realpath(tempfile.mkdtemp()))
        self.addCleanup(shutil.rmtree, self.top, ignore_errors=True)
        self.home = self.top / "home"
        self.work = self.top / "work"
        self.maintenance = self.home / ".local/state/spearka-maintenance"
        self.journal = self.maintenance / COMMIT / "journal"

        for path in (self.home, self.work, self.top / "bin", self.top / "calls",
                     self.top / "sessions", self.top / "tmp", self.journal.parent):
            path.mkdir(parents=True, exist_ok=True)

        self.program("docker", DOCKER)
        self.env = {
            "HOME": str(self.home),
            "PATH": "%s:/usr/bin:/bin" % (self.top / "bin"),
            "TERM": "dumb",
            "TMPDIR": str(self.top / "tmp"),
            "FAKE": str(self.top),
            "SPEARKA_IMAGE": "spearka:t",
            "SPEARKA_SOURCE": "none",
            "SPEARKA_SNR_HOST": "operator@worker.example",
        }
        self.lock = None

    def tearDown(self):
        self.controller_ends()

    def program(self, name, text):
        path = self.top / "bin" / name
        path.write_text(text)
        path.chmod(0o755)

    def session(self, number, text):
        (self.top / "sessions" / str(number)).write_text(text + "\n")

    def call(self, number):
        return (self.top / "calls" / str(number)).read_text().splitlines()

    def count(self):
        return int((self.top / "count").read_text())

    def controller_runs(self):
        self.lock = open(self.maintenance / "lock", "w")
        fcntl.flock(self.lock, fcntl.LOCK_EX)

    def controller_ends(self):
        if self.lock:
            self.lock.close()
            self.lock = None

    def write_journal(self, state="running", step="stop container", stopped=None, host=False):
        text = ("SPEARKA-JOURNAL/2\nparent=/a/parent\ncontainer=%s\ncommit=%s\n"
                % (stopped or container(1), COMMIT))

        if host:
            text += "host_mode=auto\n"

        fresh = self.journal.with_name("journal.new")
        fresh.write_text(text + "state=%s\nstep=%s\n" % (state, step))
        fresh.chmod(0o600)
        fresh.rename(self.journal)

    def restored(self, number, mounts=None):
        (self.top / "restored").write_text(container(number) + "\n")
        (self.top / "mounts").write_text(mounts or "%s|%s\n" % (self.work, self.work))

    def launch(self, *args, **env):
        launcher = str(REPO / "scripts/docker/spearka")

        return Terminal(["/bin/bash", launcher, *args], self.work, {**self.env, **env})

    def assert_joined(self, call, number, command):
        self.assertEqual(call[0], "exec")
        self.assertEqual(call[call.index("-w") + 1:],
                         [str(self.work), container(number), *command])

    def assert_clean(self):
        self.assertEqual(list((self.top / "tmp").iterdir()), [])


class LauncherTest(Fixture):
    def test_version_banner_symlink_and_standalone(self):
        """An installed symlink uses the actual helper; a portable copy agrees with the release."""
        version = subprocess.check_output([str(REPO / "scripts/spearkaversion.sh")], text=True).strip()
        source = self.top / "checkout/scripts/docker/spearka"
        source.parent.mkdir(parents=True)
        shutil.copy2(REPO / "scripts/docker/spearka", source)
        helper = source.parent.parent / "spearkaversion.sh"
        helper.write_text("#!/bin/sh\necho 9.8.7\n")
        helper.chmod(0o755)
        link = self.top / "bin/spearka-link"
        link.symlink_to(source)
        copy = self.top / "bin/spearka-copy"
        shutil.copy2(source, copy)
        for launcher, expected in ((link, "9.8.7"), (copy, version)):
            with self.subTest(launcher=launcher.name):
                (self.top / "count").unlink(missing_ok=True)
                self.session(1, "exit 0")
                image = "spearka:%s-project" % expected
                terminal = Terminal(["/bin/bash", str(launcher)], self.work,
                                    {**self.env, "SPEARKA_IMAGE": image})
                self.assertEqual(terminal.end(), 0, terminal.output)
                self.assertIn("SPEARKA " + expected + " ", terminal.output)
                self.assertTrue(any("HEIG-VD/REDS" in line and image in line
                                    for line in terminal.output.splitlines()), terminal.output)
                self.assert_clean()

    def test_ordinary_ends(self):
        """Exit, Ctrl-D, a crash and a refusal end the launcher, whatever journals say."""

        self.write_journal(stopped=container(5))
        for status in (0, 1, 125, 137, 143):
            with self.subTest(status=status):
                (self.top / "count").unlink(missing_ok=True)
                self.session(1, "exit %d" % status)
                terminal = self.launch("--", "--ask")
                self.assertEqual(terminal.end(), status, terminal.output)
                self.assertNotIn(WAITING, terminal.output)
                self.assertEqual(self.count(), 1)
                self.assert_clean()

    def test_exit_during_a_deployment(self):
        self.controller_runs()
        self.write_journal()
        self.session(1, "exit 0")
        terminal = self.launch("--", "--ask")
        self.assertEqual(terminal.end(), 0)
        self.assertEqual(self.count(), 1)

    def test_journals_that_attest_nothing(self):
        self.session(1, "exit 137")
        for state, step in (("complete", "resume sessions"), ("rolled-back", "stop container"),
                            ("deferred", "suspend sessions"), ("running", "build image"),
                            ("rolling-back", "suspend sessions")):
            with self.subTest(state=state, step=step):
                (self.top / "count").unlink(missing_ok=True)
                self.write_journal(state, step)
                terminal = self.launch("--", "--ask")
                self.assertEqual(terminal.end(), 137)
                self.assertNotIn(WAITING, terminal.output)
                self.assertEqual(self.count(), 1)

    def test_joins_the_restored_container_each_time(self):
        """Two deployments in a row, then an ordinary end: arguments and directory kept."""

        self.controller_runs()
        self.write_journal()
        self.session(1, "exit 143")
        self.session(2, "until grep -q '^container=%s$' '%s'; do sleep 0.1; done; exit 137"
                     % (container(2), self.journal))
        self.session(3, "exit 7")
        terminal = self.launch("--", "--ask", "--session", "a b")
        terminal.read(WAITING)
        terminal.type("typed meanwhile\n")
        self.restored(2)
        self.write_journal("complete", "resume sessions")
        terminal.read("resuming in container")
        self.write_journal(stopped=container(2))
        terminal.read(WAITING, 2)
        self.restored(3)
        self.write_journal("complete", "resume sessions", stopped=container(2))
        self.assertEqual(terminal.end(), 7, terminal.output)
        self.assertEqual(self.count(), 3)

        command = ["spearka-chat", "--ask", "--session", "a b"]
        self.assert_joined(self.call(2), 2, command)
        self.assert_joined(self.call(3), 3, command)
        self.assertIn("SPEARKA_SNR_HOST=operator@worker.example", self.call(2))
        self.assertIn("SPEARKA_LAUNCH_ROOT=%s" % self.work, self.call(2))
        self.assert_clean()

    def test_shell_after_a_rollback(self):
        self.controller_runs()
        self.write_journal()
        self.session(1, "exit 137")
        self.session(2, "exit 0")
        terminal = self.launch()
        terminal.read(WAITING)
        self.restored(2)
        self.write_journal("rolled-back", "build checkout")
        self.assertEqual(terminal.end(), 0, terminal.output)
        self.assertIn("the former version runs again", terminal.output)

        first, second = self.call(1), self.call(2)
        token = [arg for arg in first if arg.startswith("SPEARKA_TERMINAL=")]
        self.assertEqual(len(token), 1)
        self.assertNotIn("SPEARKA_TERMINAL_RESUME=1", first)
        self.assertIn(token[0], second)
        self.assertIn("SPEARKA_TERMINAL_RESUME=1", second)
        self.assert_joined(second, 2, ["spearka-shell"])

    def test_beside_a_bridge_of_the_host(self):
        """The same launch again, once, with its own options and the same note."""

        self.controller_runs()
        self.write_journal(host=True)
        self.session(1, "exit 143")
        self.session(2, "exit 3")
        extra = self.top / "extra"
        extra.mkdir()
        terminal = self.launch("--mount", "%s:x/y" % extra)
        terminal.read(WAITING)
        self.write_journal("complete", "resume sessions", host=True)
        self.assertEqual(terminal.end(), 3, terminal.output)
        self.assertEqual(self.count(), 2)

        first, second = self.call(1), self.call(2)
        self.assertEqual(second[0], "run")
        self.assertIn("%s:/corpora/x/y" % extra, second)
        self.assertEqual([arg for arg in first if arg.startswith("SPEARKA_TERMINAL=")],
                         [arg for arg in second if arg.startswith("SPEARKA_TERMINAL=")])
        self.assertIn("SPEARKA_TERMINAL_RESUME=1", second)
        self.assert_clean()

    def test_attached_terminal(self):
        self.controller_runs()
        self.write_journal(stopped=container(9))
        (self.top / "restored").write_text("cafe\n")
        self.session(1, "exit 1")
        self.session(2, "exit 0")
        terminal = self.launch("--attach")
        terminal.read(WAITING)
        self.restored(2)
        self.write_journal("complete", "resume sessions", stopped=container(9))
        self.assertEqual(terminal.end(), 0, terminal.output)
        self.assert_joined(self.call(2), 2, ["spearka-shell"])

    def test_attached_shell_left_during_a_deployment(self):
        """A failing exit is no cut while the container it was in still runs."""

        self.controller_runs()
        self.write_journal(stopped=container(9))
        (self.top / "restored").write_text("cafe\n")
        (self.top / "running").touch()
        self.session(1, "exit 6")
        terminal = self.launch("--attach")
        self.assertEqual(terminal.end(), 6, terminal.output)
        self.assertNotIn(WAITING, terminal.output)
        self.assertEqual(self.count(), 1)

    def test_container_that_does_not_fit(self):
        """Another tree at the same place, or an option it lacks, is no resumption."""

        extra = self.top / "extra"
        extra.mkdir()
        for args, mounts in (((), "/elsewhere|%s\n" % self.work),
                             (("--mount", "%s:x/y" % extra), None)):
            with self.subTest(args=args):
                (self.top / "count").unlink(missing_ok=True)
                self.controller_runs()
                self.write_journal()
                self.session(1, "exit 143")
                terminal = self.launch(*args)
                terminal.read(WAITING)
                self.restored(2, mounts)
                self.write_journal("complete", "resume sessions")
                self.assertEqual(terminal.end(), 143, terminal.output)
                self.assertIn("Run spearka here again", terminal.output)
                self.assertEqual(self.count(), 1)
                self.controller_ends()

    def test_controller_that_died(self):
        self.write_journal("rolling-back", "build checkout")
        self.session(1, "exit 143")
        terminal = self.launch()
        self.assertEqual(terminal.end(), 143)
        self.assertIn("stopped before its end", terminal.output)
        self.assertEqual(self.count(), 1)

    def test_limit(self):
        self.controller_runs()
        self.write_journal()
        self.session(1, "exit 143")
        terminal = self.launch(SPEARKA_DEPLOY_WAIT="1")
        self.assertEqual(terminal.end(), 143)
        self.assertIn("not done after 1 s", terminal.output)
        self.assertEqual(self.count(), 1)

    def test_interrupt(self):
        self.controller_runs()
        self.write_journal()
        self.session(1, "exit 143")
        terminal = self.launch()
        terminal.read(WAITING)
        terminal.type("\x03")
        self.assertEqual(terminal.end(), 130, terminal.output)
        self.assertEqual(self.count(), 1)
        self.assert_clean()

    def test_what_is_never_resumed(self):
        """A session of the bridge, a command and a recording behave as before."""

        self.controller_runs()
        self.write_journal()
        self.session(1, "exit 143")
        for args, env in ((("--", "--auto"), {"SPEARKA_BRIDGE_SESSION": "abc"}),
                          (("--", "--auto"), {"SPEARKA_DOCKER_ARGS": "--entrypoint /x"}),
                          (("--", "corpus", "list"), {}),
                          (("--provider", "snr", "--", "corpus", "list"), {}),
                          (("--", "--replay", "turns"), {})):
            with self.subTest(args=args, env=env):
                (self.top / "count").unlink(missing_ok=True)
                terminal = self.launch(*args, **env)
                self.assertEqual(terminal.end(), 143, terminal.output)
                self.assertNotIn(WAITING, terminal.output)
                self.assertFalse([arg for arg in self.call(1) if arg.startswith("SPEARKA_TERMINAL")])
                self.assertNotIn("--cidfile", self.call(1))


class ShellTest(Fixture):
    """The shell of the container notes the spearka-chat that is open in it."""

    def setUp(self):
        super().setUp()
        self.record = self.top / "state/terminals/abcdefghij"
        self.env.update({
            "SPEARKA_STATE_DIR": str(self.top / "state"),
            "SPEARKA_SOURCE": "/nonexistent",
            "SPEARKA_TERMINAL": "abcdefghij",
        })
        self.program("spearka-chat", '#!/bin/bash\nprintf "<%s>" "chat in $PWD" "$@"; echo\n'
                     '[ ! -e "$FAKE/cut" ] || kill -9 $PPID\n')
        (self.work / "sub dir").mkdir()

    def shell(self, **env):
        return Terminal(["/bin/bash", str(REPO / "docker/spearka-shell")], self.work,
                        {**self.env, **env})

    def test_chat_cut_then_opened_again(self):
        (self.top / "cut").touch()
        shell = self.shell()
        shell.type("cd 'sub dir'\nspearka-chat --ask --session 'a b'\n")
        self.assertEqual(shell.end(), -signal.SIGKILL, shell.output)
        self.assertEqual(self.record.read_text().split("\0")[:-1],
                         [str(self.work / "sub dir"), "--ask", "--session", "a b"])

        (self.top / "cut").unlink()
        shell = self.shell(SPEARKA_TERMINAL_RESUME="1")
        shell.read("<chat in %s><--ask><--session><a b>" % (self.work / "sub dir"))
        shell.type("exit 5\n")
        self.assertEqual(shell.end(), 5, shell.output)
        self.assertFalse(self.record.exists())

    def test_nothing_open(self):
        """A chat that was left, or a command, is not opened again."""

        shell = self.shell()
        shell.type("spearka-chat --ask\n")
        shell.read("<chat in %s><--ask>" % self.work)
        shell.type("spearka-chat corpus list\n")
        shell.read("<chat in %s><corpus><list>" % self.work)
        shell.type("exit 0\n")
        self.assertEqual(shell.end(), 0)
        self.assertFalse(self.record.exists())

        shell = self.shell(SPEARKA_TERMINAL_RESUME="1")
        shell.type("exit 4\n")
        self.assertEqual(shell.end(), 4)
        self.assertIn("is not restored", shell.output)
        self.assertNotIn("chat in", shell.output)

    def test_ordinary_shell(self):
        """Without a name from the launcher nothing is noted."""

        del self.env["SPEARKA_TERMINAL"]
        shell = self.shell()
        shell.type("spearka-chat --ask\nexit 0\n")
        self.assertEqual(shell.end(), 0)
        self.assertIn("<--ask>", shell.output)
        self.assertFalse(self.record.parent.exists())


if __name__ == "__main__":
    unittest.main()
