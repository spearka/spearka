#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Exercise real subprocess cleanup on loss of the local SNR owner, without SSH."""

import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve()
TRANSPORT = SCRIPT.parent.parent / "snr_ssh.py"


def until(paths, seconds=10):
	"""Wait for all fixture markers, within a fixed deadline."""
	deadline = time.monotonic() + seconds
	while not all(p.exists() for p in paths):
		if time.monotonic() >= deadline:
			raise RuntimeError(f"missing fixture markers: {paths}")
		time.sleep(0.02)


def child(directory, name, ready):
	"""Mock local client or local ssh; exits independently after 15 seconds."""
	def stop(_signal, _frame):
		(directory / (name + ".stopped")).touch()
		raise SystemExit(0)
	signal.signal(signal.SIGTERM, stop)
	(directory / (name + ".started")).touch()
	if ready:
		os.write(1, b"x")
	time.sleep(15)
	return 2


def transport(directory, owner, ready):
	"""Use the actual relay, with both programs replaced by private fixtures."""
	spec = importlib.util.spec_from_file_location("snr_ssh", TRANSPORT)
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	options = SimpleNamespace(mode="generate", host="synthetic@invalid.example", parent_pid=owner)
	os.environ["PATH"] = str(directory) + os.pathsep + os.environ["PATH"]
	os.environ["SNR_OWNER_TEST_DIR"] = str(directory)
	try:
		module.relay(options, ["/synthetic/no-network"],
			     [sys.executable, str(SCRIPT), "child", str(directory), "client", str(int(ready))])
	except module.OwnerLost:
		(directory / "owner-lost").touch()
		return 0
	return 1


def owner(directory, ready):
	"""Start a detached transport, then exit once the chosen stage is reached."""
	with (directory / "transport.log").open("wb") as log:
		proc = subprocess.Popen([sys.executable, str(SCRIPT), "transport", str(directory),
					 str(os.getpid()), str(int(ready))],
					start_new_session=True, stdout=log, stderr=log)
		markers = [directory / "client.started"]
		if ready:
			markers.append(directory / "ssh.started")
		until(markers)
		if proc.poll() is not None:
			raise RuntimeError("transport exited before owner")
	return 0


def check(ready):
	"""Verify the real relay closes both direct children; no real SSH is executed."""
	with tempfile.TemporaryDirectory(prefix="snr-owner-") as root:
		directory = Path(root)
		ssh = directory / "ssh"
		ssh.write_text(f"#!{sys.executable}\n"
			       "import os, runpy\n"
			       f"m = runpy.run_path({str(SCRIPT)!r})\n"
			       "raise SystemExit(m['child'](m['Path'](os.environ['SNR_OWNER_TEST_DIR']), 'ssh', False))\n")
		ssh.chmod(0o700)
		subprocess.run([sys.executable, str(SCRIPT), "owner", root, str(int(ready))],
			       check=True, timeout=12)
		stopped = [directory / "client.stopped", directory / "owner-lost"]
		if ready:
			stopped.append(directory / "ssh.stopped")
		until(stopped)
		if not ready and (directory / "ssh.started").exists():
			raise RuntimeError("SSH started before local validation")
		print(f"PASS: owner loss {'during relay' if ready else 'before hello'}")


if __name__ == "__main__":
	if len(sys.argv) == 1:
		check(False)
		check(True)
	elif sys.argv[1] == "owner":
		raise SystemExit(owner(Path(sys.argv[2]), bool(int(sys.argv[3]))))
	elif sys.argv[1] == "transport":
		raise SystemExit(transport(Path(sys.argv[2]), int(sys.argv[3]), bool(int(sys.argv[4]))))
	elif sys.argv[1] == "child":
		raise SystemExit(child(Path(sys.argv[2]), sys.argv[3], bool(int(sys.argv[4]))))
	else:
		raise SystemExit(2)
