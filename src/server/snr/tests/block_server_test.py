#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Local check of snr-block-server on synthetic models of 4 and 40 blocks.

A model has three linear-attention blocks, then a full-attention one with QSA, and so
on, with random FP32 weights and the hidden size of the protocol. The test covers the
choice of the stage of each block, their states, the context, the memory check and the
refusals. It compares the worker with itself only: the tests of the stages check their
formulas. No network, no GPU and no real weights.
"""

import math
import os
import random
import struct
import subprocess
import sys
import tempfile

HIDDEN = 2048
BLOCKS = 4
FULL_BLOCK = 3
ALL_BLOCKS = 40

# Small dimensions, except for the hidden size.
DIM = 4
CHANNELS = 3 * DIM
KERNEL = 4
EXPERTS = 2
WIDTH = 4
RATIO = 2
MODEL_CONTEXT = 64

# Tokens of a sequence. The second one completes a pool of the full-attention block.
TOKENS = 3

MAGIC = 0x534E424B
HELLO, ATTENTION, MOE = 1, 2, 3
RESPONSE = 0x80000000
SHORT_HEADER = struct.Struct(">IIIIQ")
LONG_HEADER = struct.Struct(">IIIIQII")
ROW = struct.Struct(f">{HIDDEN}f")
TIMEOUT = 60

# GGUF value types, then the only tensor type.
UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY = 4, 5, 6, 7, 8, 9
F32 = 0


def require(condition, message):
	"""Raise ValueError when a check fails; unlike assert, also under python -O."""
	if not condition:
		raise ValueError(message)


# Synthetic model

def string(text):
	"""Encode a GGUF string."""
	return struct.pack("<Q", len(text)) + text.encode("ascii")


def padded(data):
	"""Align a GGUF section."""
	return data + bytes(-len(data) % 32)


def mixer_shapes(full):
	"""Return the attention weights of a block and their GGML dimensions."""
	if full:
		return {"attn_q.weight": (HIDDEN, 2 * DIM), "attn_k.weight": (HIDDEN, DIM),
			"attn_v.weight": (HIDDEN, DIM), "attn_output.weight": (DIM, HIDDEN),
			"attn_q_norm.weight": (DIM,), "attn_k_norm.weight": (DIM,),
			"indexer.q_proj.weight": (HIDDEN, DIM), "indexer.k_proj.weight": (HIDDEN, DIM),
			"indexer.q_norm.weight": (DIM,), "indexer.k_norm.weight": (DIM,)}
	return {"attn_qkv.weight": (HIDDEN, CHANNELS), "attn_gate.weight": (HIDDEN, DIM),
		"ssm_beta.weight": (HIDDEN, 1), "ssm_alpha.weight": (HIDDEN, 1),
		"ssm_conv1d.weight": (KERNEL, CHANNELS), "ssm_dt.bias": (1,), "ssm_a": (1,),
		"ssm_norm.weight": (DIM,), "ssm_out.weight": (DIM, HIDDEN)}


EXPERT_SHAPES = {
	"ffn_gate_inp.weight": (HIDDEN, EXPERTS),
	"ffn_gate_exps.weight": (HIDDEN, WIDTH, EXPERTS),
	"ffn_up_exps.weight": (HIDDEN, WIDTH, EXPERTS),
	"ffn_down_exps.weight": (WIDTH, HIDDEN, EXPERTS),
	"ffn_gate_inp_shexp.weight": (HIDDEN,),
	"ffn_gate_shexp.weight": (HIDDEN, WIDTH),
	"ffn_up_shexp.weight": (HIDDEN, WIDTH),
	"ffn_down_shexp.weight": (WIDTH, HIDDEN),
}


def weights(generator, name, shape):
	"""Give random weights. Those of a hidden row are small, so that its products are near 1."""
	count = math.prod(shape)
	if name == "ssm_a":
		values = [-0.5] * count
	elif shape[0] == HIDDEN:
		values = [generator.uniform(-1, 1) / 32 for _ in range(count)]
	else:
		values = [generator.uniform(0.25, 1) for _ in range(count)]
	return struct.pack(f"<{count}f", *values)


def write_model(path, blocks=BLOCKS, full=(FULL_BLOCK,), mtp=0):
	"""Write an unsplit GGUF v3 model.

	Only the blocks of full have full attention. The last mtp blocks are declared as
	MTP ones, and are otherwise ordinary.
	"""
	integers = {
		"block_count": blocks, "nextn_predict_layers": mtp, "embedding_length": HIDDEN, "context_length": MODEL_CONTEXT,
		"ssm.state_size": DIM, "ssm.group_count": 1, "ssm.time_step_rank": 1,
		"ssm.conv_kernel": KERNEL, "ssm.inner_size": DIM,
		"attention.head_count": 1, "attention.head_count_kv": 1,
		"attention.key_length": DIM, "attention.value_length": DIM,
		"attention.indexer.head_count": 1, "attention.indexer.key_length": DIM,
		"attention.indexer.top_k": 8, "rope.dimension_count": DIM,
		"expert_count": EXPERTS, "expert_used_count": 1,
		"expert_feed_forward_length": WIDTH, "expert_shared_feed_forward_length": WIDTH,
	}
	floats = {"attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 100.0}
	recurrent = [layer not in full for layer in range(blocks)]
	ratios = [RATIO if layer in full else 0 for layer in range(blocks)]

	fields = [string("general.architecture") + struct.pack("<I", STRING) + string("qwen4exp")]
	for key, value in integers.items():
		fields.append(string(f"qwen4exp.{key}") + struct.pack("<II", UINT32, value))
	for key, value in floats.items():
		fields.append(string(f"qwen4exp.{key}") + struct.pack("<If", FLOAT32, value))
	for key, kind, code, values in (
			("attention.recurrent_layers", BOOL, "?", recurrent),
			("attention.compress_ratios", INT32, "i", ratios),
			("rope.dimension_sections", INT32, "i", [1, 1, 0, 0])):
		fields.append(string(f"qwen4exp.{key}") +
			      struct.pack(f"<IIQ{len(values)}{code}", ARRAY, kind, len(values), *values))

	generator = random.Random(1)
	infos, data = bytearray(), bytearray()
	count = 0
	for layer in range(blocks):
		for name, shape in {**mixer_shapes(layer in full), **EXPERT_SHAPES}.items():
			infos += string(f"blk.{layer}.{name}")
			infos += struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, F32, len(data))
			data += padded(weights(generator, name, shape))
			count += 1

	head = b"GGUF" + struct.pack("<IQQ", 3, count, len(fields))
	with open(path, "wb") as file:
		file.write(padded(head + b"".join(fields) + infos))
		file.write(data)


def input_row(token, layer, operation):
	"""Give the body of a request: another row for each token, block and operation."""
	generator = random.Random(1000 * token + 10 * layer + operation)
	return ROW.pack(*(generator.uniform(-1, 1) for _ in range(HIDDEN)))


# Client side

class Worker:
	"""One worker process and its connection."""

	def __init__(self, program, model, blocks=None, context=None, options=(), env=None):
		command = [program, "--shard", model, *options]
		if blocks is not None:
			command += ["--blocks", str(blocks)]
		if context is not None:
			command += ["--context", str(context)]
		self.version = 1 if blocks is None else 2 if context is None else 3
		self.blocks = blocks or 1
		self.context = context
		self.number = 0
		self.errors = tempfile.TemporaryFile()
		self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
						stderr=self.errors, bufsize=0, env=env)

	def __enter__(self):
		return self

	def __exit__(self, *_):
		if self.process.poll() is None:
			self.process.kill()
		self.process.wait()
		self.process.stdin.close()
		self.process.stdout.close()
		self.errors.close()

	def read(self, size):
		"""Read size bytes, or fewer at the end of the stream."""
		data = b""
		while len(data) < size:
			part = self.process.stdout.read(size - len(data))
			if not part:
				break
			data += part
		return data

	def pack(self, operation, size, layer, position):
		"""Encode a header of the version of the worker."""
		fields = (MAGIC, self.version, operation, size, self.number)
		if self.version == 1:
			return SHORT_HEADER.pack(*fields)
		return LONG_HEADER.pack(*fields, layer, position)

	def ask(self, operation, layer=0, position=0, body=b""):
		"""Send a request and return the body of its answer, or None if the worker ends."""
		self.number += 1
		try:
			data = self.pack(operation, len(body), layer, position) + body
			while data:
				data = data[self.process.stdin.write(data):]
		except BrokenPipeError:
			pass

		header = self.read(SHORT_HEADER.size if self.version == 1 else LONG_HEADER.size)
		if not header:
			return None
		if operation == HELLO:
			size = 24 if self.version == 3 else 20
		else:
			size = ROW.size
		require(header == self.pack(operation | RESPONSE, size, layer, position),
			f"wrong answer header: {header.hex()}")
		answer = self.read(size)
		require(len(answer) == size, "truncated answer")
		return answer

	def hello(self):
		"""Check the capabilities."""
		words = [0x51424C30, 0, HIDDEN, 1, 1]
		if self.version > 1:
			words[:2] = [0x51424C30 + self.version - 1, self.blocks]
		if self.version == 3:
			words.append(self.context)
		answer = self.ask(HELLO)
		require(answer == struct.pack(f">{len(words)}I", *words),
			f"wrong capabilities: {answer}: {self.stderr()}")

	def run_token(self, position, token=None):
		"""Run a token through all the blocks; return the answers by block and operation."""
		token = position if token is None else token
		answers = {}
		for layer in range(self.blocks):
			for operation in (ATTENTION, MOE):
				answer = self.ask(operation, layer, position if self.version > 1 else 0,
						  input_row(token, layer, operation))
				require(answer is not None, f"no answer: {self.stderr()}")
				require(all(map(math.isfinite, ROW.unpack(answer))) and any(answer),
					f"block {layer}: zero or non-finite answer")
				answers[layer, operation] = answer
		return answers

	def stderr(self):
		"""Return what the worker has written so far."""

		# The worker shares the offset of the file: a seek would move its next write.

		return os.pread(self.errors.fileno(), 1 << 20, 0).decode("utf-8", "replace")

	def finish(self, status, reason=""):
		"""End the stream, then check the exit status, the reason and that no byte is left."""
		self.process.stdin.close()
		rest = self.read(1)
		require(not rest, "unexpected bytes after the last answer")
		code = self.process.wait(timeout=TIMEOUT)
		errors = self.stderr()
		require(code == status, f"exit status {code}, not {status}: {errors}")
		require(reason in errors, f"wrong reason, not '{reason}': {errors}")


# Checks

class Checker:
	"""The models and the checks that use them."""

	def __init__(self, program, directory):
		self.program = os.path.abspath(program)
		self.model = os.path.join(directory, "model.gguf")
		self.other = os.path.join(directory, "other.gguf")
		self.mtp = os.path.join(directory, "mtp.gguf")
		self.large = os.path.join(directory, "large.gguf")
		write_model(self.model)
		write_model(self.other, full=(1, 2))
		write_model(self.mtp, mtp=1)
		write_model(self.large, ALL_BLOCKS, range(FULL_BLOCK, ALL_BLOCKS, 4))

	def run(self, blocks=None, context=None, tokens=range(TOKENS), model=None):
		"""Run a whole sequence and return the answers of each token."""
		with Worker(self.program, model or self.model, blocks, context) as worker:
			worker.hello()
			answers = [worker.run_token(position, token) for position, token in enumerate(tokens)]
			worker.finish(0)
		return answers

	def check_states(self):
		"""Check that each block keeps its state, and that a connection starts without one."""
		answers = self.run(BLOCKS, TOKENS)
		require(self.run(BLOCKS, TOKENS) == answers, "two connections give other results")

		alone = self.run(BLOCKS, TOKENS, [1])[0]
		for layer in range(BLOCKS):
			require(answers[1][layer, ATTENTION] != alone[layer, ATTENTION],
				f"block {layer} ignores the previous token")
			require(answers[1][layer, MOE] == alone[layer, MOE],
				f"the MoE of block {layer} depends on the previous token")

	def check_versions(self):
		"""Check that the shorter prefixes and the older versions give the same answers."""
		answers = self.run(BLOCKS, TOKENS)
		for blocks, context in ((3, TOKENS), (1, TOKENS), (3, None), (2, None), (None, None)):
			expected = [{place: answer for place, answer in token.items()
				     if place[0] < (blocks or 1)} for token in answers]
			require(self.run(blocks, context) == expected,
				f"blocks={blocks} context={context}: other results")

	def check_all_blocks(self):
		"""Check the 40 blocks: their kinds, their own states, and a shorter prefix."""
		with Worker(self.program, self.large, ALL_BLOCKS, 2) as worker:
			worker.hello()
			require("SNBK plan blocks=40 linear=30 full=10 " in worker.stderr(),
				f"wrong plan: {worker.stderr()}")
			answers = [worker.run_token(position) for position in range(2)]
			worker.finish(0)

		alone = self.run(ALL_BLOCKS, 2, [1], self.large)[0]
		for layer in range(ALL_BLOCKS):
			require(answers[1][layer, ATTENTION] != alone[layer, ATTENTION],
				f"block {layer} of 40 ignores the previous token")
			require(answers[1][layer, MOE] == alone[layer, MOE],
				f"the MoE of block {layer} of 40 depends on the previous token")

		expected = [{place: answer for place, answer in token.items() if place[0] < 9}
			    for token in answers]
		require(self.run(9, 2, range(2), self.large) == expected,
			"9 blocks do not give the answers of the first 9 of 40")

	def check_roster(self):
		"""Check that the model alone decides which blocks have full attention."""
		answers = self.run(BLOCKS, TOKENS, model=self.other)
		alone = self.run(BLOCKS, TOKENS, [1], self.other)[0]
		for layer in range(BLOCKS):
			require(answers[1][layer, ATTENTION] != alone[layer, ATTENTION],
				f"block {layer} of the other model ignores the previous token")

	def check_memory(self):
		"""Check that a limit stops the worker before it loads a weight."""
		with Worker(self.program, self.model, BLOCKS, TOKENS, ("--memory-limit", "1")) as worker:
			worker.finish(1, "over the limit of 1 MiB")
			require("loaded " not in worker.stderr(), "weights were loaded over the limit")
		with Worker(self.program, self.model, BLOCKS, TOKENS,
			    ("--memory-limit", "4096")) as worker:
			worker.hello()
			worker.finish(0)

	def check_cuda_refusals(self):
		"""Check what stops a CUDA worker before it uses a device. No case goes further."""
		name = "GGML_CUDA_ENABLE_UNIFIED_MEMORY"
		large, small = ("--memory-limit", "8192"), ("--memory-limit", "1")
		for blocks, context, limit, unified, reason in (
				(BLOCKS, TOKENS, (), None, "needs an explicit --memory-limit"),
				(None, None, (), None, "needs an explicit --memory-limit"),
				(BLOCKS + 1, TOKENS, large, None, "at most 4 blocks"),
				(ALL_BLOCKS, TOKENS, large, None, "at most 4 blocks"),
				(BLOCKS, TOKENS, large, "1", f"unset {name}"),
				(BLOCKS, TOKENS, small, "0", "over the limit of 1 MiB"),
				(BLOCKS, TOKENS, small, None, "over the limit of 1 MiB")):
			env = {key: value for key, value in os.environ.items() if key != name}
			if unified is not None:
				env[name] = unified
			with Worker(self.program, self.large, blocks, context,
				    ("--backend", "cuda", *limit), env) as worker:
				worker.finish(1, reason)
				require("SNBK device" not in worker.stderr(), "a device was used")
				require("loaded " not in worker.stderr(), "weights were loaded")

	def check_context(self):
		"""Check that the worker stops at a token over the context, without an answer."""
		with Worker(self.program, self.model, BLOCKS, 2) as worker:
			worker.hello()
			for position in range(2):
				worker.run_token(position)
			require(worker.ask(ATTENTION, 0, 2, input_row(2, 0, ATTENTION)) is None,
				"an answer over the context")
			worker.finish(1, "SNBK context full: 2 tokens")

	def check_order(self):
		"""Check a wrong block, a wrong operation and an early end, at the start of block 3."""
		place = "expected block 3 at position 0"
		for operation, layer, position, reason in (
				(ATTENTION, 2, 0, place), (ATTENTION, 3, 1, place), (ATTENTION, 0, 1, place),
				(MOE, 3, 0, "request out of order"), (None, 0, 0, "inside a token")):
			with Worker(self.program, self.model, BLOCKS, TOKENS) as worker:
				worker.hello()
				for block in range(FULL_BLOCK):
					for step in (ATTENTION, MOE):
						answer = worker.ask(step, block, 0, input_row(0, block, step))
						require(answer is not None, f"no answer: {worker.stderr()}")
				if operation is not None:
					body = input_row(0, layer, operation)
					require(worker.ask(operation, layer, position, body) is None,
						"an answer to a wrong request")
				worker.finish(1, reason)

	def check_startup(self):
		"""Check the options and the models that the worker refuses before the hello."""
		for model, blocks, context, reason in (
				(self.model, 5, 16, "the model has 4 main blocks"),
				(self.mtp, 4, 16, "the model has 3 main blocks"),
				(self.large, 41, 16, "outside permitted range"),
				(self.model, 0, 16, "outside permitted range"),
				(self.model, 4, 0, "outside permitted range"),
				(self.model, 4, 4097, "SNBK version 3 cannot run"),
				(self.model, 4, 1048577, "outside permitted range"),
				(self.model, None, 16, "--context needs --blocks"),
				(self.model, 4, MODEL_CONTEXT + 1, "unsupported sequence capacity"),
				(self.model, 4, None, "block 3 is a full-attention block"),
				(self.large, 40, None, "block 3 is a full-attention block"),
				(self.other, 2, None, "block 1 is a full-attention block")):
			with Worker(self.program, model, blocks, context) as worker:
				worker.finish(1, reason)


def main():
	"""Run all checks; return 0 only if every one passes."""
	if len(sys.argv) != 2:
		print(f"usage: {sys.argv[0]} SNR_BLOCK_SERVER", file=sys.stderr)
		return 2

	try:
		with tempfile.TemporaryDirectory(prefix="snr-block-server-") as directory:
			checker = Checker(sys.argv[1], directory)
			for check in (checker.check_states, checker.check_versions,
				      checker.check_all_blocks, checker.check_roster,
				      checker.check_memory, checker.check_cuda_refusals,
				      checker.check_context,
				      checker.check_order, checker.check_startup):
				check()
				print(f"{check.__name__}: ok", flush=True)
	except (OSError, ValueError, subprocess.SubprocessError) as error:
		print(f"FAIL: {error}", file=sys.stderr)
		return 1

	print("PASS: synthetic model only, compared with itself")
	return 0


if __name__ == "__main__":
	sys.exit(main())
