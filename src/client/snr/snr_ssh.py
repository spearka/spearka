#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Operator-side persistent QFF1 or SNBK SSH transport. No network listener or key handling."""

import argparse
import os
import re
import shlex
import socket
import subprocess
import tempfile

ROW_BYTES = 2048 * 4
MAX_ROWS = 4096
MAX_BLOCKS = 40
MAX_CONTEXT = 4096


def named_packages(options):
	"""Return the HC packages of blocks 1 to 3 given by name, None for a missing one."""
	return [options.block1_hc_package, options.block2_hc_package, options.block3_hc_package]


def block_packages(parser, options):
	"""Return the HC packages in block order, from the repeated option or from the names."""
	named = named_packages(options)
	count = sum(path is not None for path in named)
	if count and (len(options.hc_package) != 1 or None in named[:count]):
		parser.error("repeat --hc-package for every block, or give it once and name the packages "
			     "of the next blocks, without a gap")
	return options.hc_package + named[:count]


def check_blocks(parser, options):
	"""Check the blocks of block mode, and that the local packages are exactly theirs.

	The client checks the metadata of each package, hence its place in the list.
	"""
	packages = block_packages(parser, options)
	if (len(packages) > 1) != (options.ple_package is not None):
		parser.error("the HC package of block 1 and --ple-package go together")
	if (options.blocks is None) != (options.context is None):
		parser.error("--blocks and --context go together")
	if options.blocks is None:
		blocks = 1 if options.ple_package is None else 2
	else:
		blocks = options.blocks
		if not 1 <= blocks <= MAX_BLOCKS or not 1 <= options.context <= MAX_CONTEXT:
			parser.error(f"the limits are {MAX_BLOCKS} blocks and a context of {MAX_CONTEXT}")

	if len(packages) != blocks:
		parser.error(f"give the HC packages of the {blocks} blocks to run, and no other")
	for path in (*packages, options.ple_package):
		if path is not None and not os.path.isfile(path):
			parser.error("an HC or PLE package is not a regular file")
	if options.memory_limit is not None and options.memory_limit < 1:
		parser.error("--memory-limit is a positive number of MiB")
	options.packages = packages


def check_input(parser, options):
	"""Refuse local files that the client would refuse.

	The client validates the rows completely; these checks only avoid opening an
	SSH session that is bound to fail.
	"""
	if not os.path.isfile(options.input_f32):
		parser.error("the FP32 input is not a regular file")
	size = os.path.getsize(options.input_f32)
	if size % ROW_BYTES or not 1 <= size // ROW_BYTES <= MAX_ROWS:
		parser.error(f"the FP32 input must hold 1 to {MAX_ROWS} rows of {ROW_BYTES} bytes")
	if os.path.lexists(options.output_f32):
		parser.error("the FP32 output already exists")


def parse_options():
	"""Parse and check the arguments of both modes."""
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--mode", choices=("ffn", "block"), default="ffn",
			    help="ffn: QFF1 shared expert (default); block: SNBK block 0, "
			    "blocks 0 and 1 with the two packages of block 1, or the first "
			    "blocks with --blocks and --context")
	parser.add_argument("--host", required=True, help="operator-approved USER@HOST")
	parser.add_argument("--client", required=True)
	parser.add_argument("--worker", required=True, help="absolute path on REDS")
	parser.add_argument("--shard", action="append", required=True)
	parser.add_argument("--backend", choices=("cpu", "cuda"),
			    help="worker backend (default: cuda for ffn, cpu for block)")
	parser.add_argument("--rounds", type=int, help="ffn: synthetic requests (default: 20)")
	parser.add_argument("--verify", action="store_true", help="ffn only")
	parser.add_argument("--hc-package", metavar="FILE", action="append",
			    help="block: local hyper-connection weights, never sent; repeat it for "
			    "each block, in order")
	parser.add_argument("--block1-hc-package", metavar="FILE",
			    help="block: the package of block 1, if --hc-package is given once; the "
			    "rows are then the PLE fixture")
	parser.add_argument("--block2-hc-package", metavar="FILE",
			    help="block: the same for block 2")
	parser.add_argument("--block3-hc-package", metavar="FILE",
			    help="block: the same for block 3")
	parser.add_argument("--blocks", type=int,
			    help=f"block: run the first 1 to {MAX_BLOCKS} blocks over SNBK version 3")
	parser.add_argument("--context", type=int,
			    help="block: with --blocks, largest number of tokens on the worker")
	parser.add_argument("--memory-limit", type=int, metavar="MIB",
			    help="block: the worker refuses to load blocks that need more memory")
	parser.add_argument("--ple-package", metavar="FILE",
			    help="block: local PLE weights, from two blocks on; never sent")
	parser.add_argument("--input-f32", metavar="FILE", help="local native FP32 rows")
	parser.add_argument("--output-f32", metavar="FILE", help="new local file for the results")
	options = parser.parse_args()

	if (options.input_f32 is None) != (options.output_f32 is None):
		parser.error("--input-f32 and --output-f32 go together")
	if options.mode == "block":
		if options.rounds is not None or options.verify:
			parser.error("--rounds and --verify do not exist in block mode")
		if options.input_f32 is None or options.hc_package is None:
			parser.error("block mode needs --hc-package, --input-f32 and --output-f32")
		check_blocks(parser, options)
		if not os.path.isdir(os.path.dirname(os.path.abspath(options.output_f32))):
			parser.error("the directory of the FP32 output does not exist")
	elif any(value is not None for value in (options.hc_package, *named_packages(options),
						 options.ple_package, options.blocks,
						 options.context, options.memory_limit)):
		parser.error("the HC and PLE packages, --blocks, --context and --memory-limit need "
			     "--mode block")

	if options.backend is None:
		options.backend = "cpu" if options.mode == "block" else "cuda"
	if options.input_f32 is not None:
		if options.rounds is not None:
			parser.error("--rounds is incompatible with --input-f32")
		check_input(parser, options)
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
	return options


def relay(options, worker, client):
	"""Connect the two process streams; return 0 only if both processes succeed."""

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


def run_ffn(options):
	"""Run the QFF1 pair; the client writes its own output."""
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
	return relay(options, worker, client)


def run_block(options):
	"""Run the SNBK pair and publish the result only if both sides succeed.

	The worker or SSH may still fail after the last row, when the client has
	already written its file. That file is therefore private until both statuses
	are known. os.link() refuses an existing name.
	"""
	worker = [options.worker, "--backend", options.backend]
	client = [options.client, "--stdio", "--input-f32", options.input_f32]
	if options.blocks is not None:
		prefix = ("--blocks", str(options.blocks), "--context", str(options.context))
		worker.extend(prefix)
		client.extend(prefix)
	elif options.ple_package is not None:
		worker.extend(("--blocks", "2"))
	if options.memory_limit is not None:
		worker.extend(("--memory-limit", str(options.memory_limit)))
	for path in options.packages:
		client.extend(("--hc-package", path))
	if options.ple_package is not None:
		client.extend(("--ple-package", options.ple_package))
	for path in options.shard:
		worker.extend(("--shard", path))

	parent = os.path.dirname(os.path.abspath(options.output_f32))
	with tempfile.TemporaryDirectory(prefix=".snr-block-", dir=parent) as staging:
		result = os.path.join(staging, "result.f32")
		status = relay(options, worker, [*client, "--output-f32", result])
		if status == 0:
			os.link(result, options.output_f32)
		return status


def main():
	"""Run the selected mode and return the status of the pair."""
	options = parse_options()
	return run_block(options) if options.mode == "block" else run_ffn(options)


if __name__ == "__main__":
	raise SystemExit(main())
