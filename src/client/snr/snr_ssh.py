#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Operator-side persistent QFF1 SSH transport. No network listener or key handling."""

import argparse
import os
import re
import shlex
import socket
import subprocess

ROW_BYTES = 2048 * 4
MAX_ROWS = 4096


def main():
	"""Connect the two process streams; preserve their independent diagnostics."""
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--host", required=True, help="operator-approved USER@HOST")
	parser.add_argument("--client", required=True)
	parser.add_argument("--worker", required=True, help="absolute path on REDS")
	parser.add_argument("--shard", action="append", required=True)
	parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
	parser.add_argument("--rounds", type=int, help="synthetic requests (default: 20)")
	parser.add_argument("--verify", action="store_true")
	parser.add_argument("--input-f32", metavar="FILE", help="local native FP32 rows")
	parser.add_argument("--output-f32", metavar="FILE", help="new local file for the results")
	options = parser.parse_args()
	if (options.input_f32 is None) != (options.output_f32 is None):
		parser.error("--input-f32 and --output-f32 go together")
	if options.input_f32 is not None:
		if options.rounds is not None:
			parser.error("--rounds is incompatible with --input-f32")

		# The client validates the rows completely; these checks only avoid
		# opening an SSH session that is bound to fail.

		if not os.path.isfile(options.input_f32):
			parser.error("the FP32 input is not a regular file")
		size = os.path.getsize(options.input_f32)
		if size % ROW_BYTES or not 1 <= size // ROW_BYTES <= MAX_ROWS:
			parser.error(f"the FP32 input must hold 1 to {MAX_ROWS} rows of {ROW_BYTES} bytes")
		if os.path.lexists(options.output_f32):
			parser.error("the FP32 output already exists")
	elif options.rounds is None:
		options.rounds = 20
	if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*",
			    options.host):
		parser.error("use an explicit USER@HOST")
	if not os.path.isabs(options.worker) or not all(map(os.path.isabs, options.shard)):
		parser.error("worker and shards must use absolute remote paths")
	if (options.rounds is not None and not 1 <= options.rounds <= 10000) or \
	   len(options.shard) > 32:
		parser.error("invalid rounds or shard count")

	worker = [options.worker, "--stdio", "--backend", options.backend]
	for path in options.shard:
		worker.extend(("--shard", path))
	client = [options.client, "--stdio"]
	if options.input_f32 is None:
		client.extend(("--rounds", str(options.rounds)))
	else:
		client.extend(("--input-f32", options.input_f32, "--output-f32", options.output_f32))
	if options.verify:
		worker.append("--verify")
		client.append("--verify")

	# Only the operator invokes this program. No text, token ids or activations
	# are arguments; the actual binary protocol travels via the socketpair.
	ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
	       "-o", "ClearAllForwardings=yes", options.host, shlex.join(worker)]
	left, right = socket.socketpair()
	remote = local = None
	try:
		remote = subprocess.Popen(ssh, stdin=right, stdout=right)
		right.close()
		local = subprocess.Popen(client, stdin=left, stdout=left)
		left.close()
		status = local.wait()
		remote_status = remote.wait(timeout=15)
		return status or remote_status
	finally:
		left.close()
		right.close()
		for child in (local, remote):
			if child is not None and child.poll() is None:
				child.terminate()
				try:
					child.wait(timeout=5)
				except subprocess.TimeoutExpired:
					child.kill()
					child.wait()


if __name__ == "__main__":
	raise SystemExit(main())
