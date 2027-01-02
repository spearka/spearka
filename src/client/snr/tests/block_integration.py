#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Local check of snr-block-client and snr_ssh.py against a mock SNBK worker.

The weights, the rows and the worker answers are synthetic. They are chosen so
that every FP32 operation is exact, so requests and results are compared byte
for byte. The gates are constant: snr-hc-test checks the general formulas, and
snr-ple-test those of the PLE. No network, no GPU, no real worker: a local
program stands in for ssh.
"""

import json
import math
import os
import re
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
VERSION, CHAIN_VERSION, PREFIX_VERSION = 1, 2, 3
HELLO, ATTENTION, MOE = 1, 2, 3
RESPONSE = 0x80000000
CPU, CUDA = 1, 2

# Version 2 adds the block and the position, and version 3 keeps them.
HEADERS = {VERSION: struct.Struct(">IIIIQ"), CHAIN_VERSION: struct.Struct(">IIIIQII"),
	   PREFIX_VERSION: struct.Struct(">IIIIQII")}
WIRE_ROW = struct.Struct(f">{HIDDEN}f")

# Version 3: the blocks whose package has its own option, all the main blocks, and a
# context of exactly the fixture tokens.
NAMED_BLOCKS = 4
ALL_BLOCKS = 40
CONTEXT = 16

# One magnitude per row, a power of two: the RMSNorm of such a row is exact.
SCALES = (0.5, 1.0, 4.0)

# Wanted 2*sigmoid(inject) of each stream. Only 0, 1 and 2 are exact.
ATTENTION_SCATTER = (1, 2, 0, 1)
MOE_SCATTER = (2, 0, 1, 1)
EQUAL_SCATTER = (1, 1, 1, 1)

# PLE fixture: bigrams, one head, and one table row per remainder of the hash.
PLE_MULTIPLIERS = (23703573157769, 20109073645365)
PLE_ROWS = 7
PLE_KERNEL = 4
FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
		       "include", "common", "snr", "ple_fixture.h")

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


def capabilities(version, blocks, context, backend=CPU):
	"""Return the body of the hello answer of a worker."""
	if version == VERSION:
		return struct.pack(">5I", 0x51424C30, 0, HIDDEN, 1, backend)
	if version == CHAIN_VERSION:
		return struct.pack(">5I", 0x51424C31, blocks, HIDDEN, 1, backend)
	return struct.pack(">6I", 0x51424C32, blocks, HIDDEN, 1, backend, context)


class Scenario:
	"""The exact requests, answers and files of one valid run."""

	def __init__(self, version, blocks=1, context=0):
		self.version = version
		self.header = HEADERS[version]
		self.requests = [(HELLO, 1, 0, 0, b"")]
		self.answers = [capabilities(version, blocks, context)]
		self.inputs = []
		self.outputs = []

	def add(self, operation, layer, position, request, answer):
		"""Add one exchange. Version 1 has no position."""
		if self.version == VERSION:
			position = 0
		self.requests.append((operation, len(self.requests) + 1, layer, position,
				      WIRE_ROW.pack(*request)))
		self.answers.append(WIRE_ROW.pack(*answer))

	def run_block(self, layer, position, streams, answers, scatters):
		"""Add the two exchanges of a block and return the streams after it."""
		self.add(ATTENTION, layer, position, premix(streams, ATTENTION_GAMMA), answers[0])
		streams = combine(streams, scatters[0], answers[0])
		self.add(MOE, layer, position, premix(streams, MOE_GAMMA), answers[1])
		return combine(streams, scatters[1], answers[1])

	def finish_row(self, row, streams):
		"""Keep the input row and its result."""
		self.inputs.append(row)
		self.outputs.append(sum(streams, []))

	def input_bytes(self):
		"""Return the content of the input file."""
		return b"".join(struct.pack(f"={HIDDEN}f", *row) for row in self.inputs)

	def output_bytes(self):
		"""Return the expected content of the output file."""
		return b"".join(struct.pack(f"={WIDTH}f", *row) for row in self.outputs)


def block_scenario():
	"""Block 0 alone, over version 1."""
	scenario = Scenario(VERSION)
	for row in range(len(SCALES)):
		values = input_row(row)
		streams = scenario.run_block(0, 0, [values] * STREAMS,
					     (attention_answer(row), moe_answer(row)),
					     (ATTENTION_SCATTER, MOE_SCATTER))
		scenario.finish_row(values, streams)
	return scenario


def fixture_tokens():
	"""Read the EOS and the tokens that are compiled into the client."""
	with open(FIXTURE, encoding="utf-8") as file:
		text = file.read()
	eos = int(re.search(r"\beos = (\d+);", text).group(1))
	names = re.search(r"\btokens\[\] = \{([^}]*)\}", text).group(1).split(",")
	return eos, [eos if name.strip() == "eos" else int(name) for name in names]


def ple_rows(eos, tokens):
	"""Return the table row of each token, from its bigram. The first one follows an EOS."""
	rows = []
	for previous, token in zip([eos] + tokens, tokens):
		mixed = token * PLE_MULTIPLIERS[0] ^ previous * PLE_MULTIPLIERS[1]
		rows.append(mixed % 2 ** 64 % PLE_ROWS)
	return rows


def sign(index):
	"""Sign of a value of the chain rows, the same for every token."""
	return 1 if index == 0 or (index * 7 + index // 5) % 5 < 3 else -1


def scaled(factor):
	"""Give the values of one magnitude, with the signs of the chain."""
	return [factor * sign(h) for h in range(HIDDEN)]


def chain_scenario():
	"""Block 0, the PLE and block 1 over version 2.

	The PLE adds r + 1 to the magnitude, r being the table row of the token. The mock
	MoE of block 0 compensates it, so that block 1 also gets a power of two. A wrong
	token, history or order then changes the requests of block 1.
	"""
	scenario = Scenario(CHAIN_VERSION, 2)
	eos, tokens = fixture_tokens()
	rows = ple_rows(eos, tokens)
	require(len(set(rows)) > 2, "the tokens select too few PLE rows")

	for position, selected in enumerate(rows):
		scale = SCALES[position % len(SCALES)]
		wanted = SCALES[(position + 1) % len(SCALES)]
		added = selected + 1
		values = scaled(scale)
		streams = scenario.run_block(0, position, [values] * STREAMS,
					     (scaled(-1.5 * scale), scaled(wanted - added + 0.5 * scale)),
					     (EQUAL_SCATTER, EQUAL_SCATTER))
		streams = [[value + more for value, more in zip(stream, scaled(added))]
			   for stream in streams]
		require(streams == [scaled(wanted)] * STREAMS, "inconsistent chain fixture")
		streams = scenario.run_block(1, position, streams,
					     (scaled(-1.5 * wanted), moe_answer(position)),
					     (ATTENTION_SCATTER, MOE_SCATTER))
		scenario.finish_row(values, streams)
	return scenario


def prefix_scenario(blocks, context=CONTEXT):
	"""The first blocks over version 3, with the PLE once, before block 1.

	The mock MoE of each block but the last one gives the next block a power of two, as
	in chain_scenario(). The residual streams add up all the answers, so that a missing
	block or PLE changes the output.
	"""
	scenario = Scenario(PREFIX_VERSION, blocks, context)
	for position, selected in enumerate(ple_rows(*fixture_tokens())):
		scale = SCALES[position % len(SCALES)]
		values = scaled(scale)
		streams = [values] * STREAMS
		for layer in range(blocks):
			if layer == 1:
				streams = [[value + more for value, more in
					    zip(stream, scaled(selected + 1))] for stream in streams]
			require(streams == [scaled(scale)] * STREAMS, "inconsistent prefix fixture")

			wanted = SCALES[(position + layer + 1) % len(SCALES)]
			added = selected + 1 if layer == 0 else 0
			experts = moe_answer(position) if layer == blocks - 1 else \
				  scaled(wanted - added + 0.5 * scale)
			streams = scenario.run_block(layer, position, streams,
						     (scaled(-1.5 * scale), experts),
						     (EQUAL_SCATTER, EQUAL_SCATTER))
			scale = wanted
		scenario.finish_row(values, streams)
	return scenario


# HC and PLE packages

def inject_matrix(scatter, sign):
	"""Read only the first normalized value (+1 or -1) and saturate the sigmoid with it."""
	values = [0.0] * (WIDTH * STREAMS)
	for stream, weight in enumerate(scatter):
		values[stream * WIDTH] = 400.0 * (weight - 1) * sign
	return values


# GGUF value types, then tensor types.

UINT32, INT32, FLOAT32, STRING, ARRAY, UINT64 = 4, 5, 6, 8, 9, 10
F32, Q8_0 = 0, 8


def string(text):
	"""Encode a GGUF string."""
	data = text.encode("utf-8")
	return struct.pack("<Q", len(data)) + data


def padded(data):
	"""Align a GGUF section."""
	return data + bytes(-len(data) % 32)


def packed(values):
	"""Encode FP32 weights."""
	return struct.pack(f"<{len(values)}f", *values)


def write_gguf(path, integers, arrays, tensors, extra=()):
	"""Write a GGUF v3 package: the fields common to all of them, the given ones, the tensors.

	The extra fields are already encoded.
	"""
	fields = [string("general.architecture") + struct.pack("<I", STRING) + string("qwen4exp"),
		  string("qwen4exp.attention.layer_norm_rms_epsilon") +
		  struct.pack("<If", FLOAT32, EPSILON)]
	for key, value in (("qwen4exp.embedding_length", HIDDEN),
			   ("qwen4exp.hyper_connection.count", STREAMS), *integers):
		fields.append(string(key) + struct.pack("<II", UINT32, value))
	for key, kind, values in arrays:
		code = "Q" if kind == UINT64 else "i"
		fields.append(string(key) + struct.pack(f"<IIQ{len(values)}{code}", ARRAY, kind,
							len(values), *values))
	fields.extend(extra)

	infos = b""
	offset = 0
	for name, shape, kind, data in tensors:
		infos += string(name)
		infos += struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, offset)
		offset += len(padded(data))

	head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(fields))
	with open(path, "wb") as package:
		package.write(padded(head + b"".join(fields) + infos))
		for _, _, _, data in tensors:
			package.write(padded(data))


def write_package(path, layer=0, scatters=(ATTENTION_SCATTER, MOE_SCATTER)):
	"""Write an HC package: separate attn weights, merged ffn ones."""

	# A zero "down" matrix makes every gate sigmoid(0) = 0.5.

	zeros = [0.0] * (WIDTH * RANK)
	attention_first = 1
	moe_first = 1 - 1.5 * scatters[0][0]
	tensors = (
		("attn_norm", (WIDTH,), sum(ATTENTION_GAMMA, [])),
		("attn_down", (WIDTH, RANK), zeros),
		("attn_up", (RANK, WIDTH), zeros),
		("attn_inject", (WIDTH, STREAMS),
		 inject_matrix(scatters[0], math.copysign(1, attention_first))),
		("ffn_norm", (HIDDEN, STREAMS), sum(MOE_GAMMA, [])),
		("ffn_down_inject", (WIDTH, RANK + STREAMS),
		 zeros + inject_matrix(scatters[1], math.copysign(1, moe_first))),
		("ffn_up", (RANK, WIDTH), zeros),
	)
	identity = [("snr.hc_package.version", 1)] if layer == 0 else \
		   [("snr.hc_package.version", 2), ("snr.hc_package.layer", layer)]
	write_gguf(path, [*identity, ("qwen4exp.hyper_connection.low_rank", RANK)], [],
		   [(f"blk.{layer}.hc_{name}.weight", shape, F32, packed(values))
		    for name, shape, values in tensors])


def write_ple(path, eos):
	"""Write a PLE package of block 1 that adds sign * (row + 1) to each stream.

	The zero key gives a gate of 0.5, and the zero kernel no convolution. The value
	matrix reads only the first value of the table row, and doubles it.
	"""
	value = bytearray(HIDDEN * HIDDEN * 4)
	for h in range(HIDDEN):
		struct.pack_into("<f", value, h * HIDDEN * 4, 2.0 * sign(h))
	table = [float(row + 1) for row in range(PLE_ROWS) for _ in range(HIDDEN)]
	ones = packed([1.0] * WIDTH)

	# A Q8_0 block is an FP16 scale and 32 integers: 34 bytes, here all zero.

	tensors = [
		("blk.1.ple_key.weight", (HIDDEN, WIDTH), Q8_0, bytes(HIDDEN * WIDTH // 32 * 34)),
		("blk.1.ple_value.weight", (HIDDEN, HIDDEN), F32, bytes(value)),
		("blk.1.ple_norm_key.weight", (WIDTH,), F32, ones),
		("blk.1.ple_norm_query.weight", (WIDTH,), F32, ones),
		("blk.1.ple_norm_conv.weight", (WIDTH,), F32, ones),
		("blk.1.ple_conv1d.weight", (PLE_KERNEL, WIDTH), F32, bytes(PLE_KERNEL * WIDTH * 4)),
		("per_layer_token_embd.weight", (HIDDEN, PLE_ROWS), F32, packed(table)),
	]
	write_gguf(path, [
		("snr.ple_package.version", 1), ("snr.ple_package.layer", 1),
		("qwen4exp.embedding_length_per_layer_input", HIDDEN),
		("qwen4exp.ple.ngram_size", 2), ("qwen4exp.ple.heads_per_ngram", 1),
		("qwen4exp.ple.conv_kernel", PLE_KERNEL), ("qwen4exp.ple.eos_token_id", eos),
	], [
		("qwen4exp.ple.layers", INT32, (1,)),
		("qwen4exp.ple.layer_multipliers", UINT64, PLE_MULTIPLIERS),
		("qwen4exp.ple.head_offsets", UINT64, (0,)),
		("qwen4exp.ple.head_vocab_sizes", UINT64, (PLE_ROWS,)),
	], tensors)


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


def answer(scenario, number):
	"""Return the correct answer to a request: the fields of its header, then the body.

	The fields are magic, version, operation, size and id, then layer and position from
	version 2 on.
	"""
	operation, _, layer, position, _ = scenario.requests[number - 1]
	body = scenario.answers[number - 1]
	fields = [MAGIC, scenario.version, operation | RESPONSE, len(body), number]
	if scenario.version != VERSION:
		fields += [layer, position]
	return [*fields, body]


def spoil(frame, fault):
	"""Apply one defect to an answer and return its bytes."""
	header = HEADERS[frame[1]]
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
	elif fault == "layer":
		frame[5] ^= 1
	elif fault == "position":
		frame[6] += 1
	elif fault == "nan":
		frame[-1] = struct.pack(">f", math.nan) + frame[-1][4:]
	elif fault == "capabilities":
		frame[-1] = struct.pack(">I", QFF1_MAGIC) + frame[-1][4:]
	elif fault == "blocks":
		frame[-1] = frame[-1][:4] + struct.pack(">I", 3) + frame[-1][8:]
	elif fault == "context":
		frame[-1] = frame[-1][:20] + struct.pack(">I", CONTEXT + 1)
	elif fault == "cuda":
		frame[-1] = frame[-1][:16] + struct.pack(">I", CUDA) + frame[-1][20:]
	elif fault == "old worker":
		header = HEADERS[VERSION]
		frame = [MAGIC, VERSION, *frame[2:5], frame[-1]]
	data = header.pack(*frame[:-1]) + frame[-1]
	if fault == "truncated":
		return data[:header.size + 100]
	return b"" if fault == "disconnect" else data


def serve(peer, scenario, fault=None, faulty=0):
	"""Answer until the client ends the stream.

	Return its requests as (operation, id, layer, position, body). The answer to the
	request of rank faulty gets the defect named by fault.
	"""
	requests = []
	while True:
		try:
			header = receive(peer, scenario.header.size, allow_eof=True)
		except ConnectionResetError:
			# The client left without reading the whole refused answer.

			require(fault is not None and len(requests) == faulty, "unexpected reset")
			return requests
		if header is None:
			return requests

		magic, version, operation, size, number, *place = scenario.header.unpack(header)
		require((magic, version) == (MAGIC, scenario.version),
			"wrong magic or version in a request")
		require(operation in (HELLO, ATTENTION, MOE), f"unknown request {operation}")
		require(size == (0 if operation == HELLO else WIRE_ROW.size), "wrong request size")
		requests.append((operation, number, *(place or (0, 0)), receive(peer, size)))
		require(len(requests) <= len(scenario.requests), "too many requests")
		require(operation == scenario.requests[len(requests) - 1][0], "wrong request order")

		frame = answer(scenario, len(requests))
		peer.sendall(spoil(frame, fault if len(requests) == faulty else None))
		if len(requests) == faulty and fault in ("disconnect", "truncated"):
			return requests


def fake_ssh(log, status, arguments):
	"""Stand in for ssh: record the arguments, serve the socket, exit with the status."""
	with open(log, "w", encoding="utf-8") as file:
		json.dump(arguments, file)
	worker = shlex.split(arguments[-1])
	if "--context" in worker:
		scenario = prefix_scenario(int(worker[worker.index("--blocks") + 1]),
					   int(worker[worker.index("--context") + 1]))
	else:
		scenario = chain_scenario() if "--blocks" in worker else block_scenario()
	with socket.socket(fileno=os.dup(0)) as peer:
		peer.settimeout(TIMEOUT)
		serve(peer, scenario)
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
		self.block = block_scenario()
		self.chain = chain_scenario()

		os.mkdir(self.bin)
		os.mkdir(self.results)
		write_package(self.package)
		with open(self.input, "wb") as file:
			file.write(self.block.input_bytes())
		self.block.options = ["--hc-package", self.package, "--input-f32", self.input]

		self.chain_files = {name: os.path.join(directory, name)
				    for name in ("hc0.gguf", "hc1.gguf", "ple.gguf", "chain.f32")}
		write_package(self.chain_files["hc0.gguf"], 0, (EQUAL_SCATTER, EQUAL_SCATTER))
		write_package(self.chain_files["hc1.gguf"], 1)
		write_ple(self.chain_files["ple.gguf"], fixture_tokens()[0])
		with open(self.chain_files["chain.f32"], "wb") as file:
			file.write(self.chain.input_bytes())
		self.chain.options = self.chain_options()

		# Version 3 reuses the rows, the PLE and the block 0 of the chain.

		self.all_packages = [self.chain_files["hc0.gguf"]]
		for layer in range(1, ALL_BLOCKS):
			self.all_packages.append(os.path.join(directory, f"prefix{layer}.gguf"))
			write_package(self.all_packages[layer], layer, (EQUAL_SCATTER, EQUAL_SCATTER))
		self.prefix_packages = self.all_packages[:NAMED_BLOCKS]

	def list_options(self, blocks, packages=None):
		"""Return the options of version 3 with one --hc-package for each block."""
		options = ["--blocks", str(blocks), "--context", str(CONTEXT),
			   "--input-f32", self.chain_files["chain.f32"],
			   "--ple-package", self.chain_files["ple.gguf"]]
		for path in self.all_packages[:blocks] if packages is None else packages:
			options += ["--hc-package", path]
		return options

	def prefix_options(self, blocks, context=CONTEXT, packages=None):
		"""Return the options of version 3 with the named packages, by default the right ones."""
		packages = self.prefix_packages[:blocks] if packages is None else packages
		options = ["--blocks", str(blocks), "--context", str(context),
			   "--hc-package", packages[0], "--input-f32", self.chain_files["chain.f32"]]
		for layer, path in enumerate(packages[1:], 1):
			options += [f"--block{layer}-hc-package", path]
		if len(packages) > 1:
			options += ["--ple-package", self.chain_files["ple.gguf"]]
		return options

	def chain_options(self, **replaced):
		"""Return the client options of the chain, with other files for some of them."""
		files = {"hc0": self.chain_files["hc0.gguf"], "hc1": self.chain_files["hc1.gguf"],
			 "ple": self.chain_files["ple.gguf"], "rows": self.chain_files["chain.f32"],
			 **replaced}
		return ["--hc-package", files["hc0"], "--block1-hc-package", files["hc1"],
			"--ple-package", files["ple"], "--input-f32", files["rows"]]

	def script(self, name, command):
		"""Create an executable shell script and return its path."""
		path = os.path.join(self.bin, name)
		with open(path, "w", encoding="utf-8") as file:
			file.write(f"#!/bin/sh\n{command}\n")
		os.chmod(path, 0o700)
		return path

	def check_published(self, errors, scenario):
		"""Check the only file of the output directory, then remove it."""
		rows = len(scenario.inputs)
		require(os.listdir(self.results) == ["result.f32"], "unexpected files beside the output")
		mode = stat.S_IMODE(os.stat(self.output).st_mode)
		require(mode == 0o600, f"output mode {mode:o}")
		with open(self.output, "rb") as file:
			data = file.read()
		require(len(data) == rows * WIDTH * 4, f"output of {len(data)} bytes")
		require(data == scenario.output_bytes(), "wrong output values")

		size = (len(scenario.requests) - 1) * (scenario.header.size + WIRE_ROW.size)
		report = f"SNBK rows={rows} backend=cpu sent_bytes={size} received_bytes={size}\n"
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

	def run_client(self, fault=None, faulty=0, at_end=None, scenario=None, options=None):
		"""Run the client on a socketpair; return its status, its stderr and its requests.

		at_end(peer) runs when the client has ended its stream and waits for the
		worker to close: the output is not published yet. The default scenario is
		block 0 alone, and the default options are those of the scenario.
		"""
		scenario = scenario or self.block
		ours, theirs = socket.socketpair()
		with ours, theirs, tempfile.TemporaryFile() as errors:
			process = subprocess.Popen(
				[self.client, "--stdio", *(options or scenario.options),
				 "--output-f32", self.output],
				stdin=theirs, stdout=theirs, stderr=errors)
			try:
				theirs.close()
				ours.settimeout(TIMEOUT)
				requests = serve(ours, scenario, fault, faulty)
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
		self.check_requests(requests, self.block)
		self.check_published(errors, self.block)

		self.occupy()
		status, errors, requests = self.run_client()
		require(status == 1 and not requests, f"existing output: status {status}, {errors}")
		self.check_kept()

		status, errors, requests = self.run_client(at_end=self.occupy)
		require(status == 1 and requests == self.block.requests,
			f"late output: status {status}, {errors}")
		self.check_kept()

	def check_requests(self, requests, scenario):
		"""Check all that the client has sent. Nothing else is on the wire."""
		require([request[:4] for request in requests] ==
			[request[:4] for request in scenario.requests], "wrong request order or ids")
		require(requests == scenario.requests, "wrong request bytes")

	def check_chain(self):
		"""Check block 0, the local PLE and block 1 on one connection."""
		status, errors, requests = self.run_client(scenario=self.chain)
		require(status == 0, f"chain: client exited with {status}: {errors}")
		self.check_requests(requests, self.chain)
		for step in ("attention_cut", "ple", "block1_attention_cut", "block1_moe_cut"):
			require(f"SNBK step={step} " in errors, f"chain: no time for {step}: {errors}")
		self.check_published(errors, self.chain)

	def check_chain_refusals(self):
		"""Check the wrong answers and the wrong local files of the chain."""
		for fault, faulty, reason in (
				("old worker", 1, "unsupported SNBK protocol"),
				("version", 1, "unsupported SNBK protocol"),
				("blocks", 1, "unexpected SNBK capabilities"),
				("layer", 2, "answer to another request"),
				("layer", 4, "answer to another request"),
				("position", 6, "answer to another request"),
				("disconnect", 4, "closed the connection")):
			status, errors, requests = self.run_client(fault, faulty, scenario=self.chain)
			self.check_refused(f"chain {fault}@{faulty}", status, errors, reason)
			require(requests == self.chain.requests[:faulty],
				f"chain {fault}@{faulty}: wrong requests")

		files = self.chain_files
		for options, reason in (
				(self.chain_options(hc1=files["hc0.gguf"]), "holds block 0, not 1"),
				(self.chain_options(hc0=files["hc1.gguf"]), "holds block 1, not 0"),
				(self.chain_options(ple=files["hc1.gguf"]), "ple_package.version"),
				(self.chain_options(rows=self.input), "fixture tokens"),
				(self.block.options + ["--ple-package", files["ple.gguf"]], "go together"),
				(self.block.options + ["--block1-hc-package", files["hc1.gguf"]],
				 "go together")):
			status, errors, requests = self.run_client(scenario=self.chain, options=options)
			self.check_refused(f"chain files: {reason}", status, errors, reason)
			require(not requests, f"chain files: {reason}: a request was sent")

	def check_prefix(self):
		"""Check the first 1 to 4 blocks over version 3."""
		for blocks in range(1, NAMED_BLOCKS + 1):
			scenario = prefix_scenario(blocks)
			status, errors, requests = self.run_client(scenario=scenario,
								   options=self.prefix_options(blocks))
			require(status == 0, f"{blocks} blocks: client exited with {status}: {errors}")
			self.check_requests(requests, scenario)
			require(("SNBK step=ple " in errors) == (blocks > 1),
				f"{blocks} blocks: wrong PLE report: {errors}")
			for layer in range(1, NAMED_BLOCKS):
				require((f"SNBK step=block{layer}_moe_cut " in errors) == (layer < blocks),
					f"{blocks} blocks: wrong report of block {layer}: {errors}")
			self.check_published(errors, scenario)

	def check_prefix_refusals(self):
		"""Check the wrong answers and the wrong local options of version 3."""
		scenario = prefix_scenario(NAMED_BLOCKS)
		options = self.prefix_options(NAMED_BLOCKS)

		# Request 8 is the attention of block 3.

		for fault, faulty, reason in (
				("old worker", 1, "unsupported SNBK protocol"),
				("version", 1, "unsupported SNBK protocol"),
				("blocks", 1, "unexpected SNBK capabilities"),
				("context", 1, "unexpected SNBK capabilities"),
				("layer", 8, "answer to another request"),
				("position", 8, "answer to another request"),
				("id", 8, "answer to another request"),
				("nan", 8, "non-finite"),
				("disconnect", 8, "closed the connection")):
			status, errors, requests = self.run_client(fault, faulty, scenario=scenario,
								   options=options)
			self.check_refused(f"prefix {fault}@{faulty}", status, errors, reason)
			require(requests == scenario.requests[:faulty],
				f"prefix {fault}@{faulty}: wrong requests")

		packages = self.prefix_packages
		swapped = [*packages[:3], packages[2]]
		unmatched = "does not match the"
		for wrong, reason in (
				(self.prefix_options(4, packages=packages[:3]), unmatched),
				(self.prefix_options(3, packages=packages), unmatched),
				(self.prefix_options(1, packages=packages[:2]), unmatched),
				(self.chain_options() + ["--block2-hc-package", packages[2]], unmatched),
				(self.prefix_options(4, packages=swapped), "holds block 2, not 3"),
				(self.prefix_options(5, packages=packages), unmatched),
				(self.prefix_options(41, packages=packages), "outside permitted range"),
				([*options, "--block3-hc-package", packages[3]], "repeated client option"),
				(self.prefix_options(4, context=0), "outside permitted range"),
				(self.prefix_options(4, context=4097), "outside permitted range"),
				(self.prefix_options(4, context=CONTEXT - 1), "exceed the context"),
				(self.chain_options() + ["--blocks", "2"], "go together"),
				(self.chain_options() + ["--context", "16"], "go together"),
				(options[:-2], "go together")):
			status, errors, requests = self.run_client(scenario=scenario, options=wrong)
			self.check_refused(f"prefix options: {reason}", status, errors, reason)
			require(not requests, f"prefix options: {reason}: a request was sent")

	def check_all_blocks(self):
		"""Check the 40 main blocks, then a prefix that has no option names of its own."""
		for blocks in (ALL_BLOCKS, 5):
			scenario = prefix_scenario(blocks)
			status, errors, requests = self.run_client(scenario=scenario,
								   options=self.list_options(blocks))
			require(status == 0, f"{blocks} listed blocks: status {status}: {errors}")
			self.check_requests(requests, scenario)
			require(errors.count("SNBK step=ple ") == 1, f"not one PLE report: {errors}")
			require(f"SNBK step=block{blocks - 1}_moe_cut " in errors,
				f"no report of the last block: {errors}")
			self.check_published(errors, scenario)

	def check_all_refusals(self):
		"""Check the wrong answers at the last block, and the wrong lists of packages."""
		scenario = prefix_scenario(ALL_BLOCKS)

		# Requests 80 and 81 are those of block 39, and 82 starts the second token.

		for fault, faulty, reason in (
				("blocks", 1, "unexpected SNBK capabilities"),
				("layer", 80, "answer to another request"),
				("nan", 81, "non-finite"),
				("disconnect", 81, "closed the connection"),
				("position", 82, "answer to another request")):
			status, errors, requests = self.run_client(fault, faulty, scenario=scenario,
								   options=self.list_options(ALL_BLOCKS))
			self.check_refused(f"all {fault}@{faulty}", status, errors, reason)
			require(requests == scenario.requests[:faulty], f"all {fault}@{faulty}: wrong requests")

		packages = self.all_packages
		swapped = [*packages[:10], packages[11], packages[10], *packages[12:]]
		unmatched = "does not match the"
		for wrong, reason in (
				(self.list_options(40, packages[:39]), unmatched),
				(self.list_options(39, packages), unmatched),
				(self.list_options(40, [*packages[:39], packages[38]]), "holds block 38, not 39"),
				(self.list_options(40, [packages[0], *packages[:39]]), "holds block 0, not 1"),
				(self.list_options(40, swapped), "holds block 11, not 10"),
				(self.list_options(3, packages[:2]) + ["--block2-hc-package", packages[2]],
				 "repeat --hc-package"),
				(self.prefix_options(3, packages=packages[:1]) +
				 ["--ple-package", self.chain_files["ple.gguf"],
				  "--block2-hc-package", packages[2]], "--block1-hc-package is missing")):
			status, errors, requests = self.run_client(scenario=scenario, options=wrong)
			self.check_refused(f"package list: {reason}", status, errors, reason)
			require(not requests, f"package list: {reason}: a request was sent")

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
			require(requests == self.block.requests[:faulty],
				f"{fault}@{faulty}: wrong requests")

		def trailing(peer):
			peer.sendall(spoil(answer(self.block, len(self.block.requests)), None))

		status, errors, _ = self.run_client(at_end=trailing)
		self.check_refused("trailing", status, errors, "after the last answer")

	def check_backend(self):
		"""Check that a worker on another backend gets no activation, in all the versions."""
		for scenario, options in ((self.block, self.block.options),
					  (self.chain, self.chain.options),
					  (prefix_scenario(4), self.prefix_options(4))):
			for fault, expected, reason in (
					("cuda", [], "runs on cuda, but cpu was requested"),
					("cuda", ["--worker-backend", "cpu"], "runs on cuda, but cpu was requested"),
					(None, ["--worker-backend", "cuda"], "runs on cpu, but cuda was requested")):
				status, errors, requests = self.run_client(fault, 1, scenario=scenario,
									   options=[*options, *expected])
				self.check_refused("backend", status, errors, reason)
				require(requests == scenario.requests[:1], "backend: an activation was sent")

		status, errors, requests = self.run_client(
			options=[*self.block.options, "--worker-backend", "gpu"])
		self.check_refused("unknown backend", status, errors, "cpu, cuda or auto")
		require(not requests, "unknown backend: a request was sent")

		status, errors, requests = self.run_client(
			"cuda", 1, options=[*self.block.options, "--worker-backend", "cuda"])
		require(status == 0 and " backend=cuda " in errors, f"cuda worker: {status}: {errors}")
		self.check_requests(requests, self.block)
		os.unlink(self.output)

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
		self.check_published(result.stderr, self.block)

		# The two packages of block 1 select version 2 on both sides.

		result = self.run_wrapper(0, ["--mode", "block", "--client", self.client,
					      *self.chain.options, "--output-f32", self.output])
		require(result.returncode == 0, f"chain wrapper: {result.returncode}: {result.stderr}")
		self.check_remote([WORKER, "--backend", "cpu", "--blocks", "2", "--shard", SHARD])
		self.check_published(result.stderr, self.chain)

		# An explicit prefix selects version 3 on both sides.

		block = ["--mode", "block", "--client", self.client, "--output-f32", self.output]
		result = self.run_wrapper(0, [*block, *self.prefix_options(4)])
		require(result.returncode == 0, f"prefix wrapper: {result.returncode}: {result.stderr}")
		self.check_remote([WORKER, "--backend", "cpu", "--blocks", "4", "--context", "16",
				   "--shard", SHARD])
		self.check_published(result.stderr, prefix_scenario(4))

		# The 40 local packages do not appear in the remote command.

		result = self.run_wrapper(0, [*block, *self.list_options(ALL_BLOCKS),
					      "--memory-limit", "50000"])
		require(result.returncode == 0, f"wrapper of 40: {result.returncode}: {result.stderr}")
		self.check_remote([WORKER, "--backend", "cpu", "--blocks", "40", "--context", "16",
				   "--memory-limit", "50000", "--shard", SHARD])
		self.check_published(result.stderr, prefix_scenario(ALL_BLOCKS))

		for wrong in (self.prefix_options(4, packages=self.prefix_packages[:3]),
			      self.prefix_options(5), self.prefix_options(4, context=4097),
			      self.list_options(40, self.all_packages[:39]),
			      self.list_options(39, self.all_packages),
			      self.list_options(41, self.all_packages),
			      self.list_options(3, self.all_packages[:2]) +
			      ["--block2-hc-package", self.all_packages[2]],
			      self.list_options(4) + ["--memory-limit", "0"]):
			result = self.run_wrapper(0, [*block, *wrong])
			require(result.returncode == 2, f"wrong prefix: {result.returncode}: {result.stderr}")
			require(not os.path.exists(self.log), "wrong prefix: ssh was started")

		# The mock worker always announces the CPU, whatever the remote command asks for.

		result = self.run_wrapper(0, [*arguments, "--backend", "cuda", "--device", "1"])
		require(result.returncode == 1 and "cuda was requested" in result.stderr,
			f"other backend: {result.returncode}: {result.stderr}")
		self.check_remote([WORKER, "--backend", "cuda", "--device", "1", "--shard", SHARD])
		require(not os.listdir(self.results), "other backend: a file was published or left")

		for wrong in (["--device", "0"], ["--backend", "cuda", "--device", "64"],
			      ["--head-backend", "cpu"]):
			result = self.run_wrapper(0, [*arguments, *wrong])
			require(result.returncode == 2, f"{wrong}: {result.returncode}: {result.stderr}")
			require(not os.path.exists(self.log), f"{wrong}: ssh was started")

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
				      checker.check_chain, checker.check_chain_refusals,
				      checker.check_prefix, checker.check_prefix_refusals,
				      checker.check_all_blocks, checker.check_all_refusals,
				      checker.check_backend, checker.check_wrapper, checker.check_qff1):
				check()
				print(f"{check.__name__}: ok", flush=True)
	except (OSError, ValueError, subprocess.SubprocessError) as error:
		print(f"FAIL: {error}", file=sys.stderr)
		return 1

	print("PASS: synthetic weights and mock worker only")
	return 0


if __name__ == "__main__":
	sys.exit(main())
