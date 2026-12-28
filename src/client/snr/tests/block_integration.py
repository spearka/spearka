#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Local check of snr-block-client and snr_ssh.py against a mock SNBK worker.

The weights, the rows and the worker answers are synthetic. They are chosen so
that every FP32 operation is exact, so requests and results are compared byte
for byte. The gates are constant: snr-hc-test checks the general formulas.
No network, no GPU, no real worker: a local program stands in for ssh.
"""

import json
import math
import os
import shlex
import socket
import stat
import struct
import subprocess
import sys
import tempfile

HIDDEN = 2048
STREAMS = 4
RANK = 2
WIDTH = HIDDEN * STREAMS
EPSILON = 1e-12

MAGIC = 0x534E424B
QFF1_MAGIC = 0x534E5231
VERSION = 1
HELLO, ATTENTION, MOE = 1, 2, 3
RESPONSE = 0x80000000
CAPABILITIES = (0x51424C30, 0, HIDDEN, 1, 1)
HEADER = struct.Struct(">IIIIQ")
WIRE_ROW = struct.Struct(f">{HIDDEN}f")

# One magnitude per row, a power of two: the RMSNorm of such a row is exact.
SCALES = (0.5, 1.0, 4.0)

# Wanted 2*sigmoid(inject) of each stream. Only 0, 1 and 2 are exact.
ATTENTION_SCATTER = (1, 2, 0, 1)
MOE_SCATTER = (2, 0, 1, 1)

HOST = "user@example.invalid"
WORKER = "/remote/snr worker"
SHARD = "/remote/model-1.gguf"
TIMEOUT = 60


def require(condition, message):
	"""Raise ValueError when a check fails; unlike assert, also under python -O."""
	if not condition:
		raise ValueError(message)


# Expected values

ATTENTION_GAMMA = [[(1 + h % 3) * (s + 1) for h in range(HIDDEN)] for s in range(STREAMS)]
MOE_GAMMA = [[(1 + h % 5) * 2 ** s for h in range(HIDDEN)] for s in range(STREAMS)]


def input_row(row):
	"""Values of one magnitude; the first one is positive, as the fixture needs."""
	return [SCALES[row] * (1 if h == 0 or (h * 7 + row * 3 + h // 5) % 5 < 3 else -1)
		for h in range(HIDDEN)]


def attention_answer(row):
	"""Mock token mixer: x + w * answer keeps a power-of-two magnitude for w = 0, 1, 2."""
	return [-1.5 * value for value in input_row(row)]


def moe_answer(row):
	"""Mock mixture of experts: arbitrary multiples of 1/64."""
	return [((h * 31 + row * 17) % 127 - 63) / 64 for h in range(HIDDEN)]


def premix(streams, gamma):
	"""Normalize, scale by gamma and by the gate of 0.5, then take the mean of the streams."""
	return [sum(gamma[s][h] * math.copysign(0.5, streams[s][h]) for s in range(STREAMS)) / STREAMS
		for h in range(HIDDEN)]


def combine(streams, scatter, block):
	"""Add the weighted block output to each stream."""
	return [[value + weight * added for value, added in zip(stream, block)]
		for stream, weight in zip(streams, scatter)]


def expected_run():
	"""Return the exact requests of the client and the bytes of its output file."""
	requests = [(HELLO, 1, b"")]
	output = []
	for row in range(len(SCALES)):
		streams = [input_row(row)] * STREAMS
		requests.append((ATTENTION, len(requests) + 1,
				 WIRE_ROW.pack(*premix(streams, ATTENTION_GAMMA))))
		streams = combine(streams, ATTENTION_SCATTER, attention_answer(row))
		requests.append((MOE, len(requests) + 1, WIRE_ROW.pack(*premix(streams, MOE_GAMMA))))
		for stream in combine(streams, MOE_SCATTER, moe_answer(row)):
			output.extend(stream)
	return requests, struct.pack(f"={len(output)}f", *output)


# HC package

def inject_matrix(scatter, sign):
	"""Read only the first normalized value (+1 or -1) and saturate the sigmoid with it."""
	values = [0.0] * (WIDTH * STREAMS)
	for stream, weight in enumerate(scatter):
		values[stream * WIDTH] = 400.0 * (weight - 1) * sign
	return values


def write_package(path):
	"""Write a GGUF v3 HC package: separate attn weights, merged ffn ones."""
	def string(text):
		return struct.pack("<Q", len(text)) + text.encode("ascii")

	def padded(data):
		return data + bytes(-len(data) % 32)

	# A zero "down" matrix makes every gate sigmoid(0) = 0.5.

	zeros = [0.0] * (WIDTH * RANK)
	attention_first = 1
	moe_first = 1 - 1.5 * ATTENTION_SCATTER[0]
	tensors = (
		("attn_norm", (WIDTH,), sum(ATTENTION_GAMMA, [])),
		("attn_down", (WIDTH, RANK), zeros),
		("attn_up", (RANK, WIDTH), zeros),
		("attn_inject", (WIDTH, STREAMS),
		 inject_matrix(ATTENTION_SCATTER, math.copysign(1, attention_first))),
		("ffn_norm", (HIDDEN, STREAMS), sum(MOE_GAMMA, [])),
		("ffn_down_inject", (WIDTH, RANK + STREAMS),
		 zeros + inject_matrix(MOE_SCATTER, math.copysign(1, moe_first))),
		("ffn_up", (RANK, WIDTH), zeros),
	)

	# GGUF value types: 4 is uint32, 6 is float32, 8 is a string. Tensor type 0 is F32.

	fields = [string("general.architecture") + struct.pack("<I", 8) + string("qwen4exp")]
	for key, value in (("snr.hc_package.version", 1),
			   ("qwen4exp.embedding_length", HIDDEN),
			   ("qwen4exp.hyper_connection.count", STREAMS),
			   ("qwen4exp.hyper_connection.low_rank", RANK)):
		fields.append(string(key) + struct.pack("<II", 4, value))
	fields.append(string("qwen4exp.attention.layer_norm_rms_epsilon") +
		      struct.pack("<If", 6, EPSILON))

	infos = b""
	data = b""
	for name, shape, values in tensors:
		infos += string(f"blk.0.hc_{name}.weight")
		infos += struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, 0, len(data))
		data += padded(struct.pack(f"<{len(values)}f", *values))

	head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(fields))
	with open(path, "wb") as package:
		package.write(padded(head + b"".join(fields) + infos) + data)


# Mock worker

def receive(peer, size, allow_eof=False):
	"""Read exactly size bytes, or return None on an allowed clean end of stream."""
	data = b""
	while len(data) < size:
		part = peer.recv(size - len(data))
		if not part:
			require(allow_eof and not data, "the client truncated a frame")
			return None
		data += part
	return data


def answer(operation, number):
	"""Return the correct answer to a request as [magic, version, op, size, id, body]."""
	if operation == HELLO:
		body = struct.pack(">5I", *CAPABILITIES)
	else:
		values = attention_answer if operation == ATTENTION else moe_answer
		body = WIRE_ROW.pack(*values((number - 2) // 2))
	return [MAGIC, VERSION, operation | RESPONSE, len(body), number, body]


def spoil(frame, fault):
	"""Apply one defect to an answer and return its bytes."""
	if fault == "magic":
		frame[0] = QFF1_MAGIC
	elif fault == "version":
		frame[1] += 1
	elif fault == "operation":
		frame[2] ^= ATTENTION ^ MOE
	elif fault == "size":
		frame[3] -= 4
	elif fault == "id":
		frame[4] += 1
	elif fault == "nan":
		frame[5] = struct.pack(">f", math.nan) + frame[5][4:]
	elif fault == "capabilities":
		frame[5] = struct.pack(">I", QFF1_MAGIC) + frame[5][4:]
	data = HEADER.pack(*frame[:5]) + frame[5]
	if fault == "truncated":
		return data[:HEADER.size + 100]
	return b"" if fault == "disconnect" else data


def serve(peer, fault=None, faulty=0):
	"""Answer until the client ends the stream; return its requests as (op, id, body).

	The answer to the request of rank faulty gets the defect named by fault.
	"""
	requests = []
	while True:
		try:
			header = receive(peer, HEADER.size, allow_eof=True)
		except ConnectionResetError:
			# The client left without reading the whole refused answer.

			require(fault is not None and len(requests) == faulty, "unexpected reset")
			return requests
		if header is None:
			return requests

		magic, version, operation, size, number = HEADER.unpack(header)
		require((magic, version) == (MAGIC, VERSION), "wrong magic or version in a request")
		require(operation in (HELLO, ATTENTION, MOE), f"unknown request {operation}")
		require(size == (0 if operation == HELLO else WIRE_ROW.size), "wrong request size")
		requests.append((operation, number, receive(peer, size)))
		require(len(requests) <= 1 + 2 * len(SCALES), "too many requests")

		frame = answer(operation, len(requests))
		peer.sendall(spoil(frame, fault if len(requests) == faulty else None))
		if len(requests) == faulty and fault in ("disconnect", "truncated"):
			return requests


def fake_ssh(log, status, arguments):
	"""Stand in for ssh: record the arguments, serve the socket, exit with the status."""
	with open(log, "w", encoding="utf-8") as file:
		json.dump(arguments, file)
	with socket.socket(fileno=os.dup(0)) as peer:
		peer.settimeout(TIMEOUT)
		serve(peer)
	return int(status)


# Checks

class Checker:
	"""The fixture files and the checks that use them."""

	def __init__(self, client, wrapper, directory):
		self.client = os.path.abspath(client)
		self.wrapper = os.path.abspath(wrapper)
		self.package = os.path.join(directory, "hc.gguf")
		self.input = os.path.join(directory, "rows.f32")
		self.log = os.path.join(directory, "ssh.json")
		self.bin = os.path.join(directory, "bin")
		self.results = os.path.join(directory, "results")
		self.output = os.path.join(self.results, "result.f32")
		self.requests, self.expected = expected_run()

		os.mkdir(self.bin)
		os.mkdir(self.results)
		write_package(self.package)
		with open(self.input, "wb") as file:
			for row in range(len(SCALES)):
				file.write(struct.pack(f"={HIDDEN}f", *input_row(row)))

	def script(self, name, command):
		"""Create an executable shell script and return its path."""
		path = os.path.join(self.bin, name)
		with open(path, "w", encoding="utf-8") as file:
			file.write(f"#!/bin/sh\n{command}\n")
		os.chmod(path, 0o700)
		return path

	def check_published(self, errors):
		"""Check the only file of the output directory, then remove it."""
		require(os.listdir(self.results) == ["result.f32"], "unexpected files beside the output")
		mode = stat.S_IMODE(os.stat(self.output).st_mode)
		require(mode == 0o600, f"output mode {mode:o}")
		with open(self.output, "rb") as file:
			data = file.read()
		require(len(data) == len(SCALES) * WIDTH * 4, f"output of {len(data)} bytes")
		require(data == self.expected, "wrong output values")

		size = 2 * len(SCALES) * (HEADER.size + WIRE_ROW.size)
		report = f"SNBK rows={len(SCALES)} backend=cpu sent_bytes={size} received_bytes={size}\n"
		require(report in errors, f"missing report: {errors}")
		os.unlink(self.output)

	def check_kept(self):
		"""Check that an existing output is unchanged and alone, then remove it."""
		require(os.listdir(self.results) == ["result.f32"], "unexpected files beside the output")
		with open(self.output, "rb") as file:
			require(file.read() == b"keep", "an existing output was overwritten")
		os.unlink(self.output)

	def occupy(self, _peer=None):
		"""Create the output file before the client does."""
		with open(self.output, "xb") as file:
			file.write(b"keep")

	def run_client(self, fault=None, faulty=0, at_end=None):
		"""Run the client on a socketpair; return its status, its stderr and its requests.

		at_end(peer) runs when the client has ended its stream and waits for the
		worker to close: the output is not published yet.
		"""
		ours, theirs = socket.socketpair()
		with ours, theirs, tempfile.TemporaryFile() as errors:
			process = subprocess.Popen(
				[self.client, "--stdio", "--hc-package", self.package,
				 "--input-f32", self.input, "--output-f32", self.output],
				stdin=theirs, stdout=theirs, stderr=errors)
			try:
				theirs.close()
				ours.settimeout(TIMEOUT)
				requests = serve(ours, fault, faulty)
				if at_end is not None:
					at_end(ours)
				ours.close()
				status = process.wait(timeout=TIMEOUT)
			finally:
				if process.poll() is None:
					process.kill()
					process.wait()
			errors.seek(0)
			return status, errors.read().decode("utf-8", "replace"), requests

	def check_client(self):
		"""Check the requests, the output, and that an existing file is never replaced."""
		status, errors, requests = self.run_client()
		require(status == 0, f"client exited with {status}: {errors}")
		require([request[:2] for request in requests] ==
			[request[:2] for request in self.requests], "wrong request order or ids")
		require(requests == self.requests, "wrong request bytes")
		self.check_published(errors)

		self.occupy()
		status, errors, requests = self.run_client()
		require(status == 1 and not requests, f"existing output: status {status}, {errors}")
		self.check_kept()

		status, errors, requests = self.run_client(at_end=self.occupy)
		require(status == 1 and requests == self.requests, f"late output: status {status}, {errors}")
		self.check_kept()

	def check_refusals(self):
		"""Check that a bad answer stops the client without output or further request."""
		for fault, faulty, reason in (
				("capabilities", 1, "unexpected SNBK capabilities"),
				("disconnect", 1, "closed the connection"),
				("disconnect", 5, "closed the connection"),
				("truncated", 2, "truncated"),
				("magic", 2, "unsupported SNBK protocol"),
				("version", 2, "unsupported SNBK protocol"),
				("operation", 2, "answer to another request"),
				("id", 3, "answer to another request"),
				("size", 3, "invalid SNBK id or body size"),
				("nan", 3, "non-finite")):
			status, errors, requests = self.run_client(fault, faulty)
			self.check_refused(f"{fault}@{faulty}", status, errors, reason)
			require(requests == self.requests[:faulty], f"{fault}@{faulty}: wrong requests")

		def trailing(peer):
			peer.sendall(spoil(answer(MOE, len(self.requests)), None))

		status, errors, _ = self.run_client(at_end=trailing)
		self.check_refused("trailing", status, errors, "after the last answer")

	def check_refused(self, name, status, errors, reason):
		"""Check an ordinary error exit, for the right reason and without any file."""
		require(status == 1, f"{name}: status {status}: {errors}")
		require("SNR: " in errors and reason in errors, f"{name}: wrong reason: {errors}")
		require(not os.listdir(self.results), f"{name}: a file was left")

	def run_wrapper(self, ssh_status, arguments):
		"""Run snr_ssh.py with the fake ssh first in PATH."""
		if os.path.exists(self.log):
			os.unlink(self.log)
		self.script("ssh", "exec " + shlex.join(
			[sys.executable, os.path.abspath(__file__), "--fake-ssh", self.log,
			 str(ssh_status)]) + ' "$@"')
		return subprocess.run(
			[sys.executable, self.wrapper, "--host", HOST, "--worker", WORKER,
			 "--shard", SHARD, *arguments],
			stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT,
			env={**os.environ, "PATH": self.bin + os.pathsep + os.environ.get("PATH", os.defpath)})

	def check_remote(self, command):
		"""Check the host and the remote command given to ssh."""
		with open(self.log, encoding="utf-8") as file:
			arguments = json.load(file)
		require(arguments[-2] == HOST, f"wrong ssh host: {arguments}")
		require(shlex.split(arguments[-1]) == command, f"wrong remote command: {arguments[-1]}")

	def check_wrapper(self):
		"""Check that block mode publishes only if both processes succeed."""
		arguments = ["--mode", "block", "--client", self.client, "--hc-package", self.package,
			     "--input-f32", self.input, "--output-f32", self.output]
		remote = [WORKER, "--backend", "cpu", "--shard", SHARD]

		result = self.run_wrapper(0, arguments)
		require(result.returncode == 0, f"wrapper: {result.returncode}: {result.stderr}")
		self.check_remote(remote)
		self.check_published(result.stderr)

		# The report proves that the client itself succeeded.

		result = self.run_wrapper(3, arguments)
		require(result.returncode == 3, f"failed worker: {result.returncode}: {result.stderr}")
		require("SNBK rows=" in result.stderr, f"the client did not finish: {result.stderr}")
		self.check_remote(remote)
		require(not os.listdir(self.results), "failed worker: a file was published or left")

		self.occupy()
		result = self.run_wrapper(0, arguments)
		require(result.returncode == 2, f"existing output: {result.returncode}: {result.stderr}")
		require(not os.path.exists(self.log), "existing output: ssh was started")
		self.check_kept()

	def check_qff1(self):
		"""Check that the default mode still builds the QFF1 command lines."""
		log = os.path.join(self.bin, "client.args")
		client = self.script("client", f"printf '%s\\n' \"$@\" > {shlex.quote(log)}")
		remote = [WORKER, "--stdio", "--backend", "cuda", "--shard", SHARD]
		files = ["--input-f32", self.input, "--output-f32", self.output]
		for arguments, local, verify in ((["--verify"], ["--rounds", "20"], ["--verify"]),
						 (files, files, [])):
			result = self.run_wrapper(0, ["--client", client, *arguments])
			require(result.returncode == 0, f"QFF1: {result.returncode}: {result.stderr}")
			self.check_remote(remote + verify)
			with open(log, encoding="utf-8") as file:
				require(file.read().splitlines() == ["--stdio", *local, *verify],
					"QFF1: wrong client command")


def main():
	"""Run all checks; return 0 only if every one passes."""
	if len(sys.argv) >= 4 and sys.argv[1] == "--fake-ssh":
		return fake_ssh(sys.argv[2], sys.argv[3], sys.argv[4:])
	if len(sys.argv) != 3:
		print(f"usage: {sys.argv[0]} SNR_BLOCK_CLIENT SNR_SSH_PY", file=sys.stderr)
		return 2

	# A permissive umask must not make the output readable by others.

	os.umask(0)
	try:
		with tempfile.TemporaryDirectory(prefix="snr-block-test-") as directory:
			checker = Checker(sys.argv[1], sys.argv[2], directory)
			for check in (checker.check_client, checker.check_refusals,
				      checker.check_wrapper, checker.check_qff1):
				check()
				print(f"{check.__name__}: ok", flush=True)
	except (OSError, ValueError, subprocess.SubprocessError) as error:
		print(f"FAIL: {error}", file=sys.stderr)
		return 1

	print("PASS: synthetic weights and mock worker only")
	return 0


if __name__ == "__main__":
	sys.exit(main())
