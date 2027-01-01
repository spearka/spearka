#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Operator-side persistent QFF1 or SNBK SSH transport. No network listener or key handling."""

import argparse
import contextlib
import math
import os
import re
import select
import shlex
import socket
import struct
import subprocess
import sys
import tempfile
import time

ROW_BYTES = 2048 * 4
MAX_ROWS = 4096
MAX_BLOCKS = 40
MAX_CONTEXT = 4096
MAX_BATCH_CONTEXT = 8192
MAX_PERSISTENT_CONTEXT = 1048576
MAX_PROMPT_BYTES = 8 * 1024 * 1024
MAX_DEVICE = 63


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
		limit = MAX_CONTEXT
		if options.mode == "generate" and options.prefill_batch is not None:
			limit = MAX_PERSISTENT_CONTEXT if options.checkpoints else MAX_BATCH_CONTEXT
		if not 1 <= blocks <= MAX_BLOCKS or not 1 <= options.context <= limit:
			parser.error(f"the limits are {MAX_BLOCKS} blocks and a context of {limit}")

	if len(packages) != blocks:
		parser.error(f"give the HC packages of the {blocks} blocks to run, and no other")
	for path in (*packages, options.ple_package):
		if path is not None and not os.path.isfile(path):
			parser.error("an HC or PLE package is not a regular file")
	if options.memory_limit is not None and options.memory_limit < 1:
		parser.error("--memory-limit is a positive number of MiB")
	options.packages = packages


def generation_outputs(options):
	"""Return the (client option, final path) pairs of the requested outputs of a generation."""
	return [(name, path) for name, path in (("--output-text", options.output_text),
						("--output-tokens", options.output_tokens),
						("--output-logits", options.output_logits))
		if path is not None]


def has_generation_options(options):
	"""Tell whether an option of the generation was given."""
	return bool(generation_outputs(options)) or options.parse_special or options.chat or options.hc_cuda or \
	       any(value is not None for value in (options.prompt_file, options.client_package,
						       options.head_package, options.sampling,
						       options.max_new_tokens, options.head_backend,
						       options.head_device, options.head_memory_limit,
						       options.progress_file, options.prefill_progress_file,
						       options.temperature, options.seed,
						       options.prefill_batch, options.session,
						       options.session_requests))


def check_devices(parser, options):
	"""Check the devices of the worker and of the local head. Each one needs its cuda backend."""
	if options.device is not None and options.backend not in ("cuda", "auto"):
		parser.error("--device needs --backend cuda or auto")
	if options.head_backend not in ("cuda", "auto") and \
	   (options.head_device is not None or options.head_memory_limit is not None):
		parser.error("--head-device and --head-memory-limit need --head-backend cuda or auto")
	if options.hc_cuda and options.head_backend not in ("cuda", "auto"):
		parser.error("--hc-cuda needs --head-backend cuda or auto")
	for device in (options.device, options.head_device):
		if device is not None and not 0 <= device <= MAX_DEVICE:
			parser.error(f"a device is 0 to {MAX_DEVICE}")
	if options.head_memory_limit is not None and options.head_memory_limit < 1:
		parser.error("--head-memory-limit is a positive number of MiB")


def check_generation(parser, options):
	"""Check the options of generate mode, before SSH is opened.

	The client checks the content of the files and that the packages are of one model.
	"""
	outputs = generation_outputs(options)
	if None in (options.client_package, options.head_package, options.ple_package,
		    options.sampling, options.max_new_tokens, options.context) or \
	   not options.hc_package or (not outputs and options.session is None):
		parser.error("generate mode needs --client-package, --head-package, "
			     "--ple-package, --hc-package for each block, --sampling, --max-new-tokens, "
			     "--context and an output, or --session")
	if options.session is not None and (options.prompt_file is not None or outputs or
					   options.prefill_progress_file is not None):
		parser.error("--session serves its own prompts and writes its own outputs; give no "
			     "--prompt-file, no --output-* and no --prefill-progress-file")
	if options.prompt_file is None and options.session is None:
		parser.error("generate mode needs --prompt-file, or --session")
	if options.input_f32 is not None or options.rounds is not None or options.verify:
		parser.error("--input-f32, --output-f32, --rounds and --verify do not exist in generate mode")
	if options.chat and options.parse_special:
		parser.error("--chat and --parse-special are incompatible")
	max_batch = (512 if options.vectorized_prefill and options.local_block else 128) if options.checkpoints else 8
	if options.prefill_batch is not None and not 2 <= options.prefill_batch <= max_batch:
		parser.error(f"--prefill-batch is 2 to {max_batch} for the configured split")
	if options.prefill_batch is not None and options.backend == "cuda" and not options.checkpoints:
		parser.error("CUDA batched prefill needs --checkpoints (SNBK v5/v6/v7)")
	if options.sampling == "greedy" and (options.temperature is not None or options.seed is not None):
		parser.error("temperature and seed need harness sampling")
	if options.sampling == "harness" and (options.temperature is None or
					       not math.isfinite(options.temperature) or
					       not 0 <= options.temperature <= 2):
		parser.error("harness sampling needs a temperature from 0 to 2")
	if options.seed is not None and not 0 <= options.seed <= 4294967295:
		parser.error("seed must be an unsigned 32-bit integer")
	if options.blocks is None:
		options.blocks = len(options.hc_package)
	check_blocks(parser, options)

	if not 1 <= options.max_new_tokens <= MAX_CONTEXT:
		parser.error(f"--max-new-tokens is 1 to {MAX_CONTEXT}")
	for path in (options.client_package, options.head_package):
		if not os.path.isfile(path):
			parser.error("the client or head file is not a regular file")
	if options.prompt_file is not None:
		if not os.path.isfile(options.prompt_file):
			parser.error("the prompt file is not a regular file")
		if not 1 <= os.path.getsize(options.prompt_file) <= MAX_PROMPT_BYTES:
			parser.error(f"the prompt must hold 1 to {MAX_PROMPT_BYTES} bytes")
	if options.session_requests not in (None, "-") and not os.path.isfile(options.session_requests):
		parser.error("the session request file is not a regular file")
	if options.session is not None and os.path.lexists(options.session):
		parser.error("the session directory already exists")
	paths = [os.path.abspath(path) for _, path in outputs]
	for path in (options.progress_file, options.prefill_progress_file):
		if path is not None:
			paths.append(os.path.abspath(path))
	if len(set(paths)) != len(paths):
		parser.error("the outputs need different names")
	for path in paths:
		if os.path.lexists(path) or not os.path.isdir(os.path.dirname(path)):
			parser.error("an output already exists, or its directory does not")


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
	"""Parse and check the arguments of all the modes."""
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--mode", choices=("ffn", "block", "generate"), default="ffn",
			    help="ffn: QFF1 shared expert (default); block: SNBK block 0, "
			    "blocks 0 and 1 with the two packages of block 1, or the first "
			    "blocks with --blocks and --context; generate: text generation with all "
			    "the main blocks, by snr-generate-client")
	parser.add_argument("--host", required=True, help="operator-approved USER@HOST")
	parser.add_argument("--parent-pid", type=int, help="local harness owner; abort if it exits")
	parser.add_argument("--client", required=True)
	parser.add_argument("--worker", required=True, help="absolute path on REDS")
	parser.add_argument("--shard", action="append", required=True)
	parser.add_argument("--backend", choices=("cpu", "cuda", "auto"),
			    help="worker backend (default: cuda for ffn, cpu for the others); in the "
			    "block and generate modes, the client stops if the worker runs on another one")
	parser.add_argument("--worker-threads", type=int, metavar="N",
			    help="block and generate: explicit CPU worker threads (1 to 8)")
	parser.add_argument("--device", type=int, metavar="N",
			    help="CUDA device of the worker, with the cuda backend (default: 0)")
	parser.add_argument("--rounds", type=int, help="ffn: synthetic requests (default: 20)")
	parser.add_argument("--verify", action="store_true", help="ffn only")
	parser.add_argument("--local-block", metavar="FILE", help="local block 0 GGUF; requires grouped mode")
	parser.add_argument("--speculative", action="store_true", help="verify local prompt continuations (v10)")
	parser.add_argument("--vectorized-prefill", action="store_true", help="experimental batched server prefill")
	parser.add_argument("--remote-hc-dir", metavar="DIR", help="explicit grouped v8 placement: remote HC packages of blocks 1..39")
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
			    help="block, with --blocks, and generate: largest number of tokens on the "
			    "worker")
	parser.add_argument("--memory-limit", type=int, metavar="MIB",
			    help="block and generate: the worker refuses to load blocks that need more "
			    "memory")
	parser.add_argument("--ple-package", metavar="FILE",
			    help="block: local PLE weights, from two blocks on; never sent")
	parser.add_argument("--input-f32", metavar="FILE", help="local native FP32 rows")
	parser.add_argument("--output-f32", metavar="FILE", help="new local file for the results")
	parser.add_argument("--checkpoints", action="store_true",
			    help="generate session: use SNBK v5 prefix checkpoints")
	parser.add_argument("--prefill-batch", type=int, metavar="N",
			    help="generate: explicitly select SNBK v4, 2 to 8 consecutive prompt positions")
	parser.add_argument("--prompt-file", metavar="FILE",
			    help="generate: local UTF-8 text; neither it nor its tokens are sent")
	parser.add_argument("--client-package", metavar="FILE",
			    help="generate: local tokenizer and embedding; never sent")
	parser.add_argument("--head-package", metavar="FILE",
			    help="generate: local output head; never sent")
	parser.add_argument("--hc-cuda", action="store_true",
			    help="generate: run local HC pre-mixers on the head CUDA device")
	parser.add_argument("--head-backend", choices=("cpu", "cuda", "auto"),
			    help="generate: where this machine computes the output projection "
			    "(default: cpu)")
	parser.add_argument("--head-device", type=int, metavar="N",
			    help="generate: local CUDA device of the output projection (default: 0)")
	parser.add_argument("--head-memory-limit", type=int, metavar="MIB",
			    help="generate: the client refuses to use more memory on its device")
	parser.add_argument("--sampling", choices=("greedy", "harness"), help="generate: local sampling")
	parser.add_argument("--temperature", type=float, help="generate: harness temperature, 0 to 2")
	parser.add_argument("--seed", type=int, help="generate: optional local unsigned 32-bit seed")
	parser.add_argument("--max-new-tokens", type=int, help="generate: largest number of new tokens")
	parser.add_argument("--parse-special", action="store_true",
			    help="generate: read control tokens in the text of the prompt")
	parser.add_argument("--chat", action="store_true",
			    help="generate: the prompt file is a JSON conversation, which the client "
			    "renders with the chat template of its package")
	parser.add_argument("--output-text", metavar="FILE", help="generate: new local file")
	parser.add_argument("--output-tokens", metavar="FILE", help="generate: new local file")
	parser.add_argument("--output-logits", metavar="FILE", help="generate: new local file")
	parser.add_argument("--progress-file", metavar="FILE",
			    help="generate: local opaque byte per selected token")
	parser.add_argument("--prefill-progress-file", metavar="FILE",
			    help="generate: local opaque byte per completed input position")
	parser.add_argument("--session", metavar="DIR",
			    help="generate: keep the worker state between the requests of one "
				"session; DIR holds the outputs of each request")
	parser.add_argument("--session-requests", metavar="FILE",
			    help="generate, with --session: one prompt per line, read in order; "
				"its end ends the session")
	parser.add_argument("--prewarm-file", metavar="FILE", help="local pair of startup chat prefix candidates")
	options = parser.parse_args()
	if options.prewarm_file and (not options.checkpoints or not options.chat or
	                             options.session_requests != "-"):
		parser.error("--prewarm-file requires live checkpointed chat")
	if options.speculative and (not options.local_block or options.vectorized_prefill):
		parser.error("--speculative needs --local-block and scalar prefill")
	if (options.local_block or options.vectorized_prefill) and not options.remote_hc_dir:
		parser.error("local block and vectorized prefill require grouped mode")
	if options.remote_hc_dir is not None and (options.mode != "generate" or not options.checkpoints or
	    not os.path.isabs(options.remote_hc_dir)):
		parser.error("--remote-hc-dir needs an absolute path and generate checkpoints")
	if options.checkpoints and (options.mode != "generate" or options.session is None):
		parser.error("--checkpoints needs a generation session")

	if options.parent_pid is not None and options.parent_pid <= 0:
		parser.error("invalid local parent PID")

	if (options.input_f32 is None) != (options.output_f32 is None):
		parser.error("--input-f32 and --output-f32 go together")
	if options.mode == "ffn" and options.backend == "auto":
		parser.error("auto placement needs the native block worker")
	if options.mode != "generate" and has_generation_options(options):
		parser.error("the prompt, its outputs and the client and head packages need --mode generate")
	if options.mode == "generate":
		if options.session is not None and options.session_requests is None:
			parser.error("--session needs --session-requests")
		check_generation(parser, options)
		# The harness omits --blocks. Generation infers it from HC packages.
		if options.remote_hc_dir is not None and options.blocks != MAX_BLOCKS:
			parser.error("grouped SNR needs all 40 blocks")
	elif options.mode == "block":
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
			     "--mode block or generate")

	if options.backend is None:
		options.backend = "cuda" if options.mode == "ffn" else "cpu"
	check_devices(parser, options)
	if options.worker_threads is not None and (options.mode == "ffn" or
						 options.backend == "cuda" or not 1 <= options.worker_threads <= 8):
		parser.error("--worker-threads needs a CPU or auto block or generate worker, 1 to 8")
	if options.input_f32 is not None:
		if options.rounds is not None:
			parser.error("--rounds is incompatible with --input-f32")
		check_input(parser, options)
	elif options.rounds is None and options.mode == "ffn":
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


class OwnerLost(RuntimeError):
	"""The local owning process disappeared; no generation may continue."""


def check_owner(options):
	"""Check the actual parent relationship, not just whether a PID exists."""
	if options.parent_pid is not None and os.getppid() != options.parent_pid:
		raise OwnerLost("SNR: local harness owner exited")


def wait_owned(options, child, timeout=None):
	"""Wait for a direct child, checking its local owner at least four times a second."""
	if options.parent_pid is None:
		return child.wait(timeout=timeout)
	deadline = None if timeout is None else time.monotonic() + timeout
	while True:
		check_owner(options)
		remaining = 0.25 if deadline is None else min(0.25, deadline - time.monotonic())
		if remaining <= 0:
			raise subprocess.TimeoutExpired(child.args, timeout)
		try:
			return child.wait(timeout=remaining)
		except subprocess.TimeoutExpired:
			pass


def client_ready(options, peer, child):
	"""Wait for the first protocol byte without consuming it or connecting to REDS.

	The generation client claims stdout before loading its packages and tokenizes the
	complete local conversation before sending HELLO. EOF without a byte means local
	validation failed; it must not cause an SSH connection.
	"""
	while True:
		check_owner(options)
		if select.select([peer], [], [], 0.25)[0]:
			return bool(peer.recv(1, socket.MSG_PEEK))
		if child.poll() is not None:
			return False


def relay(options, worker, client, prompts=None, live=False):
	"""Connect the two process streams; return 0 only if both processes succeed.

	Session requests travel on a separate pipe.
	"""

	# Only the operator invokes this program. No text, token ids or activations
	# are arguments; the actual binary protocol travels via the socketpair.

	ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
	       "-o", "ClearAllForwardings=yes"]
	# The Docker launcher already exposes the host's known hosts read-only.
	# Reuse that file without copying keys or weakening host verification.
	if os.path.isfile("/run/spearka/known_hosts"):
		ssh.extend(["-o", "GlobalKnownHostsFile=/run/spearka/known_hosts"])
	ssh.extend([options.host, shlex.join(worker)])
	left, right = socket.socketpair()
	control_left = control_right = None
	remote = local = None
	try:
		check_owner(options)
		if options.mode == "generate":
			if live:
				# The harness owns the write end; the client reads the dedicated pipe.
				control_right = os.dup(sys.stdin.fileno())
				client = [*client, "--session-control", str(control_right), "--session-live"]
			elif prompts is not None:
				# The control pipe is separate: the client reads the
				# requests there, and the SNBK stream stays for frames.
				# Each request has a private marker committed last.
				control_right, control_left = os.pipe2(os.O_CLOEXEC)
				client = [*client, "--session-control", str(control_right)]
			local = subprocess.Popen(client, stdin=left, stdout=left,
						 pass_fds=(control_right,)
						 if control_right is not None else ())
			left.close()
			if control_right is not None:
				os.close(control_right)
				control_right = None
			if not client_ready(options, right, local):
				return wait_owned(options, local, timeout=15) or 1
			check_owner(options)
			remote = subprocess.Popen(ssh, stdin=right, stdout=right)
			right.close()
			if control_left is not None:
				os.set_blocking(control_left, False)
				for prompt in prompts:
					data = memoryview(struct.pack(">I", len(prompt)) + prompt)
					while data:
						check_owner(options)
						if local.poll() is not None:
							return local.returncode or 1
						if not select.select([], [control_left], [], 0.25)[1]:
							continue
						try:
							data = data[os.write(control_left, data):]
						except BlockingIOError:
							continue
						except BrokenPipeError:
							return wait_owned(options, local) or 1
				os.close(control_left)
				control_left = None
		else:
			remote = subprocess.Popen(ssh, stdin=right, stdout=right)
			right.close()
			local = subprocess.Popen(client, stdin=left, stdout=left)
			left.close()
		status = wait_owned(options, local)
		remote_status = wait_owned(options, remote, timeout=15)
		check_owner(options)
		return status or remote_status
	finally:
		left.close()
		right.close()
		for descriptor in (control_left, control_right):
			if descriptor is not None:
				os.close(descriptor)
		for child in (local, remote):
			if child is not None and child.poll() is None:
				child.terminate()
				try:
					child.wait(timeout=5)
				except subprocess.TimeoutExpired:
					child.kill()
					child.wait()


def worker_backend(options):
	"""Return the options that select the backend and the device of the worker."""
	device = [] if options.device is None else ["--device", str(options.device)]
	return ["--backend", options.backend, *device]


def head_backend(options):
	"""Return the client options of the output projection. The client uses the CPU without them."""
	selected = [] if options.head_backend is None else ["--head-backend", options.head_backend]
	for name, value in (("--head-device", options.head_device),
			    ("--head-memory-limit", options.head_memory_limit)):
		if value is not None:
			selected += [name, str(value)]
	if options.hc_cuda:
		selected.append("--hc-cuda")
	return selected


def run_ffn(options):
	"""Run the QFF1 pair; the client writes its own output."""
	worker = [options.worker, "--stdio", *worker_backend(options)]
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


def link_all(staged):
	"""Give all the results their final names, or none. os.link() refuses an existing name."""
	done = []
	try:
		for result, path in staged:
			os.link(result, path)
			done.append(path)
	except OSError:
		for path in done:
			os.unlink(path)
		raise


def relay_and_publish(options, worker, client, outputs):
	"""Run the SNBK pair and publish the results only if both sides succeed.

	The worker or SSH may still fail after the last row, when the client has
	already written its files. They are therefore private until both statuses
	are known. Each one waits in the directory of its final name.
	"""
	with contextlib.ExitStack() as stack:
		staged = []
		for name, path in outputs:
			parent = os.path.dirname(os.path.abspath(path))
			staging = stack.enter_context(
				tempfile.TemporaryDirectory(prefix=".snr-block-", dir=parent))
			staged.append((os.path.join(staging, "result"), path))
			client = [*client, name, staged[-1][0]]
		status = relay(options, worker, client)
		if status == 0:
			check_owner(options)
			link_all(staged)
		return status


def run_session(options, worker, client):
	"""Run one persistent generation session over the SNBK pair.

	The client keeps the worker state between the requests: the SNBK stream stays
	open, and the requests travel on a separate pipe as length-prefixed texts, one per line of
	the request file. The session ends at the end of that file, or at the first
	request that diverges from the kept state; the client then closes the stream.
	"""
	worker.extend(("--blocks", str(options.blocks), "--context", str(options.context)))
	client.extend(("--sampling", options.sampling,
		       "--max-new-tokens", str(options.max_new_tokens),
		       "--context", str(options.context),
		       "--client-package", options.client_package,
		       "--head-package", options.head_package, *head_backend(options),
		       "--session", options.session))
	if options.progress_file is not None:
		client.extend(("--session-progress", options.progress_file))
	if options.prewarm_file:
		client.extend(("--prewarm-file", options.prewarm_file))
	if options.remote_hc_dir is not None:
		worker.extend(("--protocol", "11" if options.vectorized_prefill and options.local_block else "10" if options.speculative else "9" if options.local_block else "8", "--hc-dir", options.remote_hc_dir))
		if options.speculative:
			client.append("--speculative")
		if options.local_block:
			client.extend(("--local-block", options.local_block))
		if options.vectorized_prefill:
			worker.extend(("--vectorized-prefill", "1"))
			client.append("--vectorized-prefill")
		client.extend(("--checkpoints", "--grouped"))
	elif options.checkpoints:
		worker.extend(("--protocol", "7" if (options.prefill_batch or 1) > 32 else ("6" if (options.prefill_batch or 1) > 8 else "5")))
		client.append("--checkpoints")
	elif options.prefill_batch is not None:
		worker.extend(("--protocol", "4"))
	if options.prefill_batch is not None:
		client.extend(("--prefill-batch", str(options.prefill_batch)))
	if options.parse_special:
		client.append("--parse-special")
	if options.chat:
		client.append("--chat")
	if options.temperature is not None:
		client.extend(("--temperature", str(options.temperature)))
	if options.seed is not None:
		client.extend(("--seed", str(options.seed)))
	if options.memory_limit is not None:
		worker.extend(("--memory-limit", str(options.memory_limit)))
	for path in options.packages:
		client.extend(("--hc-package", path))
	if options.ple_package is not None:
		client.extend(("--ple-package", options.ple_package))
	for path in options.shard:
		worker.extend(("--shard", path))

	if options.session_requests == "-":
		return relay(options, worker, client, live=True)

	with open(options.session_requests, "rb") as requests:
		prompts = [line for line in requests.read().split(b"\n") if line]
	if not prompts:
		print("SNR: the session request file holds no prompt", file=sys.stderr)
		return 2

	for prompt in prompts:
		if len(prompt) > MAX_PROMPT_BYTES or b"\0" in prompt:
			print("SNR: invalid session request length or NUL", file=sys.stderr)
			return 2
		try:
			prompt.decode("utf-8")
		except UnicodeDecodeError:
			print("SNR: session request is not UTF-8", file=sys.stderr)
			return 2

	return relay(options, worker, client, prompts=prompts)


def run_snbk(options):
	"""Run the block client or the generation client with the block worker."""
	worker = [options.worker, *worker_backend(options)]
	if options.worker_threads is not None:
		worker.extend(("--threads", str(options.worker_threads)))
	client = [options.client, "--stdio", "--worker-backend", options.backend]
	if options.mode == "generate":
		if options.session is not None:
			return run_session(options, worker, client)
		outputs = generation_outputs(options)
		worker.extend(("--blocks", str(options.blocks), "--context", str(options.context)))
		client.extend(("--prompt-file", options.prompt_file, "--sampling", options.sampling,
			       "--max-new-tokens", str(options.max_new_tokens),
			       "--context", str(options.context),
			       "--client-package", options.client_package,
			       "--head-package", options.head_package, *head_backend(options)))
		if options.prefill_batch is not None:
			worker.extend(("--protocol", "4"))
			client.extend(("--prefill-batch", str(options.prefill_batch)))
		if options.parse_special:
			client.append("--parse-special")
		if options.chat:
			client.append("--chat")
		if options.progress_file is not None:
			client.extend(("--progress-file", options.progress_file))
		if options.prefill_progress_file is not None:
			client.extend(("--prefill-progress-file", options.prefill_progress_file))
		if options.temperature is not None:
			client.extend(("--temperature", str(options.temperature)))
		if options.seed is not None:
			client.extend(("--seed", str(options.seed)))
	else:
		outputs = [("--output-f32", options.output_f32)]
		client.extend(("--input-f32", options.input_f32))
		extend_block(options, worker, client)
	if options.memory_limit is not None:
		worker.extend(("--memory-limit", str(options.memory_limit)))
	for path in options.packages:
		client.extend(("--hc-package", path))
	if options.ple_package is not None:
		client.extend(("--ple-package", options.ple_package))
	for path in options.shard:
		worker.extend(("--shard", path))
	return relay_and_publish(options, worker, client, outputs)


def extend_block(options, worker, client):
	"""Add the options that select the version of SNBK in block mode."""
	if options.blocks is not None:
		prefix = ("--blocks", str(options.blocks), "--context", str(options.context))
		worker.extend(prefix)
		client.extend(prefix)
	elif options.ple_package is not None:
		worker.extend(("--blocks", "2"))


def main():
	"""Run the selected mode and return the status of the pair."""
	options = parse_options()
	try:
		check_owner(options)
		return run_ffn(options) if options.mode == "ffn" else run_snbk(options)
	except OwnerLost as error:
		print(error, file=sys.stderr)
		return 1


if __name__ == "__main__":
	raise SystemExit(main())
