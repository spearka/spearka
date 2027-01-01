#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Local check of snr-generate-client, snr_ssh.py and compare_generation.py with a mock worker.

The model is synthetic: two blocks and 16 tokens. The mock worker reads each token back from the
first request, so it checks that a chosen token is really decoded next, and it decides which logit
is the largest. No network, no GPU, no real worker or weights: this says nothing about the text
that the real model gives.
"""

import array
import json
import math
import os
import shlex
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time

import block_integration as block
from block_integration import (ATTENTION, F32, HELLO, HIDDEN, HOST, INT32, MAGIC, MOE,
			       PREFIX_VERSION, Q8_0, RANK, RESPONSE, SHARD, STRING, TIMEOUT,
			       WIDTH, WIRE_ROW, WORKER, require)

BLOCKS = 2
LETTERS = "abcdefghijklmn"
PLE_EOS, EOS = 14, 15
VOCABULARY = [*LETTERS, "<|endoftext|>", "<|im_end|>"]
NORMAL, CONTROL = 1, 3

# The other GGUF value types are in block_integration.

BOOL, ARRAY = 7, 9

# A logit is half of the normalized residual value of its column.

PEAK = 1000.0
PROMPT = b"abca"
PROMPT_TOKENS = [0, 1, 2, 0]

# The choice of a prefill row must be ignored: no expected text holds this token.

IGNORED = [9]
PREFILL = [IGNORED] * (len(PROMPT_TOKENS) - 1)


# Packages

def text_field(key, text):
	"""Encode a string field."""
	return block.string(key) + struct.pack("<I", STRING) + block.string(text)


def texts_field(key, texts):
	"""Encode an array of strings."""
	return block.string(key) + struct.pack("<IIQ", ARRAY, STRING, len(texts)) + \
	       b"".join(map(block.string, texts))


def write_client(path, vocabulary=None, kinds=None, eos=EOS, extra=()):
	"""Write a client package. The embedding of token t is 1 everywhere, but -1 in column t.

	Another vocabulary comes with the kinds of its tokens. The extra fields are already encoded.
	"""
	if vocabulary is None:
		vocabulary = VOCABULARY
		kinds = [NORMAL] * len(LETTERS) + [CONTROL] * 2
	rows = bytearray()
	for token in range(len(vocabulary)):
		values = [64] * HIDDEN
		values[token] = -64

		# A Q8_0 block is an FP16 scale, here 1/64, and 32 integers.

		for start in range(0, HIDDEN, 32):
			rows += struct.pack("<e32b", 1 / 64, *values[start:start + 32])

	block.write_gguf(path, [
		("snr.client_package.version", 1), ("qwen4exp.block_count", BLOCKS),
		("qwen4exp.ple.eos_token_id", PLE_EOS), ("tokenizer.ggml.eos_token_id", eos),
	], [("tokenizer.ggml.token_type", INT32, kinds)],
		[("token_embd.weight", (HIDDEN, len(vocabulary)), Q8_0, bytes(rows))],
		[text_field("tokenizer.ggml.model", "gpt2"), text_field("tokenizer.ggml.pre", "qwen35"),
		 texts_field("tokenizer.ggml.tokens", vocabulary),
		 texts_field("tokenizer.ggml.merges", ["x y"]), *extra])


def write_head(path, vocabulary=len(VOCABULARY)):
	"""Write a head package: gates of 0.5, and logit t read from column t."""
	projection = [0.0] * (HIDDEN * vocabulary)
	for token in range(vocabulary):
		projection[token * HIDDEN + token] = 1.0
	zeros = block.packed([0.0] * (WIDTH * RANK))
	block.write_gguf(path, [
		("snr.head_package.version", 1), ("snr.head_package.vocabulary", vocabulary),
		("qwen4exp.hyper_connection.low_rank", RANK),
	], [], [
		("output_hc_norm.weight", (WIDTH,), F32, block.packed([1.0] * WIDTH)),
		("output_hc_down.weight", (WIDTH, RANK), F32, zeros),
		("output_hc_up.weight", (RANK, WIDTH), F32, zeros),
		("output.weight", (HIDDEN, vocabulary), F32, block.packed(projection)),
	], [block.string("snr.head_package.tied") + struct.pack("<I?", BOOL, False)])


# Mock worker

class Worker:
	"""A worker of two blocks that makes the logits of a plan.

	The plan gives, for each position, the columns that share the largest logit.
	"""

	def __init__(self, plan, context, fault=None, faulty=0, vocabulary=len(VOCABULARY),
		     backend=block.CPU):
		self.backend = backend
		self.plan = plan
		self.context = context
		self.vocabulary = vocabulary
		self.fault = fault
		self.faulty = faulty
		self.requests = 0
		self.tokens = []
		self.streams = []

	def expected_place(self):
		"""Return the operation, the layer and the position of the next request."""
		if not self.requests:
			return HELLO, 0, 0
		position, step = divmod(self.requests - 1, 2 * BLOCKS)
		return (ATTENTION, MOE)[step % 2], step // 2, position

	def read_token(self, row):
		"""Find the token in the first request of its position, and derive its next streams."""
		values = [value / (1.25 * (1 + h % 3)) for h, value in enumerate(row)]
		token = values.index(min(values))
		wanted = [-1.0 if h == token else 1.0 for h in range(HIDDEN)]
		require(token < self.vocabulary and
			all(abs(a - b) < 1e-5 for a, b in zip(values, wanted)), "not an embedding")
		self.tokens.append(token)

		# The PLE adds this before block 1. It depends on the previous token too.

		added = block.ple_rows(PLE_EOS, self.tokens)[-1] + 1
		self.streams = [value + added * block.sign(h) for h, value in enumerate(wanted)]

	def check_mixed(self, row, gain, period):
		"""Check a request of block 1 against the streams, all equal."""
		rms = math.sqrt(math.fsum(value * value for value in self.streams) / HIDDEN)
		require(all(abs(got - gain * (1 + h % period) * value / rms) < 1e-4
			    for h, (got, value) in enumerate(zip(row, self.streams))),
			f"wrong request of block 1 at position {len(self.tokens) - 1}")

	def answer(self, operation, layer, position, body):
		"""Check the body of a request and return that of its answer."""
		if operation == HELLO:
			return block.capabilities(PREFIX_VERSION, BLOCKS, self.context, self.backend)
		row = WIRE_ROW.unpack(body)
		result = [0.0] * HIDDEN
		if layer == 0 and operation == ATTENTION:
			self.read_token(row)
		elif layer == 1 and operation == ATTENTION:
			self.check_mixed(row, 1.25, 3)
		elif layer == 1:
			self.check_mixed(row, 1.875, 5)
			require(position < len(self.plan), "a token was decoded after the stop")
			result = [(PEAK if h in self.plan[position] else 0.0) - value
				  for h, value in enumerate(self.streams)]
		return WIRE_ROW.pack(*result)

	def serve(self, peer, extra=(), control=None):
		"""Answer on the only connection until the client ends it, or until the fault.

		With extra prompts and a control pipe, the session mode: the remaining prompts
		go there, one length prefix at a time, and the pipe then ends.
		"""
		header = block.HEADERS[PREFIX_VERSION]
		pending = list(extra)
		while True:
			data = block.receive(peer, header.size, allow_eof=True)
			if data is None:
				return
			operation, layer, position = self.expected_place()
			size = 0 if operation == HELLO else WIRE_ROW.size
			require(header.unpack(data) == (MAGIC, PREFIX_VERSION, operation, size,
							self.requests + 1, layer, position),
				f"wrong header of request {self.requests + 1}")
			body = block.receive(peer, size)
			self.requests += 1
			result = self.answer(operation, layer, position, body)
			if self.requests == self.faulty:
				if self.fault == "disconnect":
					return
				result = struct.pack(">f", math.nan) + result[4:]
			peer.sendall(header.pack(MAGIC, PREFIX_VERSION, operation | RESPONSE, len(result),
						 self.requests, layer, position) + result)
			if control is not None and pending:
				# The client reads the next prompt only after this token.
				prompt = pending.pop(0)
				os.write(control, struct.pack(">I", len(prompt)) + prompt)


class BatchWorker(Worker):
	"""Independent layer-major SNBK v4 mock: each position still has its own state."""

	def __init__(self, plan, context, prompt_count, batch, fault=None):
		super().__init__(plan, context)
		self.prompt_count = prompt_count
		self.batch = batch
		self.fault = fault
		self.position_streams = {}

	def serve(self, peer):
		"""Check each batch and the consecutive local PLE inputs."""
		header = block.HEADERS[PREFIX_VERSION]
		data = block.receive(peer, header.size)
		require(header.unpack(data) == (MAGIC, 4, HELLO, 0, 1, 0, 0), "wrong v4 hello")
		caps = struct.pack(">6I", 0x51424c33, BLOCKS, HIDDEN, 8, block.CPU, self.context)
		peer.sendall(header.pack(MAGIC, 4, HELLO | RESPONSE, len(caps), 1, 0, 0) + caps)
		self.requests = 1
		position = 0
		while position < len(self.plan):
			count = min(self.batch, self.prompt_count - position) if position < self.prompt_count else 1
			for layer in range(BLOCKS):
				for op in (ATTENTION, MOE):
					data = block.receive(peer, header.size)
					self.requests += 1
					require(header.unpack(data) == (MAGIC, 4, op, count * WIRE_ROW.size,
									self.requests, layer, position),
						f"wrong batch at {position}, layer {layer}, op {op}")
					body = block.receive(peer, count * WIRE_ROW.size)
					result = bytearray()
					for i in range(count):
						at = position + i
						if layer == 1:
							self.streams = self.position_streams[at]
						result.extend(self.answer(op, layer, at,
									 body[i * WIRE_ROW.size:(i + 1) * WIRE_ROW.size]))
						if layer == 0 and op == ATTENTION:
							self.position_streams[at] = self.streams
					if self.fault == "short reply" and self.requests == 2:
						result = result[:WIRE_ROW.size]
					peer.sendall(header.pack(MAGIC, 4, op | RESPONSE, len(result),
								 self.requests, layer, position) + result)
					if self.fault and self.requests == 2:
						return
			position += count
		require(block.receive(peer, header.size, allow_eof=True) is None, "extra batch")


def fake_ssh(log, status, plan, arguments):
	"""Stand in for ssh: record the arguments, serve the socket, exit with the status."""
	with open(log, "w", encoding="utf-8") as file:
		json.dump(arguments, file)
	command = shlex.split(arguments[-1])
	context = int(command[command.index("--context") + 1])
	worker = (BatchWorker(json.loads(plan), context, len(PROMPT_TOKENS), 3)
		  if "--protocol" in command else Worker(json.loads(plan), context))
	with socket.socket(fileno=os.dup(0)) as peer:
		peer.settimeout(TIMEOUT)
		worker.serve(peer)
	return int(status)


# Checks

class Case:
	"""A prompt, the limits, the plan of the worker and the result to expect."""

	def __init__(self, plan, chosen, stop, **limits):
		self.plan = plan
		self.chosen = chosen
		self.stop = stop
		self.context = limits.get("context", 16)
		self.maximum = limits.get("maximum", 3)
		self.prompt = limits.get("prompt", PROMPT)
		self.tokens = limits.get("tokens", PROMPT_TOKENS)
		self.special = limits.get("special", False)

	def text(self):
		"""Return the generated text, without the control tokens."""
		return "".join(LETTERS[token] for token in self.chosen if token < len(LETTERS))

	def token_file(self):
		"""Return the content of the token file."""
		return "".join([*(f"prompt {token}\n" for token in self.tokens),
				*(f"generated {token}\n" for token in self.chosen),
				f"stop {self.stop}\n"])


# Three tokens after the prompt. The last one is not decoded.

SIMPLE = Case([*PREFILL, [3], [4], [5]], [3, 4, 5], "max_tokens")


class Checker:
	"""The synthetic model and the checks that use it."""

	def __init__(self, client, wrapper, comparator, directory):
		self.client = os.path.abspath(client)
		self.wrapper = os.path.abspath(wrapper)
		self.comparator = os.path.abspath(comparator)
		self.directory = directory
		self.prompt = os.path.join(directory, "prompt.txt")
		self.log = os.path.join(directory, "ssh.json")
		self.bin = os.path.join(directory, "bin")
		self.results = os.path.join(directory, "results")
		self.outputs = {name: os.path.join(self.results, name)
				for name in ("text", "tokens", "logits")}
		self.files = {name: os.path.join(directory, name + ".gguf")
			      for name in ("client", "head", "ple", "hc0", "hc1", "hc2")}
		os.mkdir(self.bin)
		os.mkdir(self.results)

		write_client(self.files["client"])
		write_head(self.files["head"])
		block.write_ple(self.files["ple"], PLE_EOS)
		for layer in range(BLOCKS + 1):
			block.write_package(self.files[f"hc{layer}"], layer,
					    (block.EQUAL_SCATTER, block.EQUAL_SCATTER))

	def write_prompt(self, data):
		"""Replace the prompt file."""
		with open(self.prompt, "wb") as file:
			file.write(data)

	def model_options(self, packages=BLOCKS, **replaced):
		"""Return the options of the local packages, with other files for some of them."""
		files = {**self.files, **replaced}
		options = ["--client-package", files["client"], "--ple-package", files["ple"],
			   "--head-package", files["head"]]
		for layer in range(packages):
			options += ["--hc-package", files[f"hc{layer}"]]
		return options

	def run_options(self, case, sampling=("--sampling", "greedy")):
		"""Write the prompt and return the options of a generation."""
		self.write_prompt(case.prompt)
		options = ["--prompt-file", self.prompt, *sampling, "--context", str(case.context),
			   "--max-new-tokens", str(case.maximum)]
		for name, path in self.outputs.items():
			options += ["--output-" + name, path]
		return options + ["--parse-special"] * case.special

	def run_client(self, worker, options):
		"""Run the client with a worker; return its status and its stderr."""
		ours, theirs = socket.socketpair()
		with ours, theirs, tempfile.TemporaryFile() as errors:
			process = subprocess.Popen([self.client, "--stdio", *options],
						   stdin=theirs, stdout=theirs, stderr=errors)
			try:
				theirs.close()
				ours.settimeout(TIMEOUT)
				worker.serve(ours)
				ours.close()
				status = process.wait(timeout=TIMEOUT)
			finally:
				if process.poll() is None:
					process.kill()
					process.wait()
			errors.seek(0)
			return status, errors.read().decode("utf-8", "replace")

	def clear(self):
		"""Remove the outputs."""
		for path in self.outputs.values():
			os.unlink(path)

	def read(self, name):
		"""Return the content of an output."""
		with open(self.outputs[name], "rb") as file:
			return file.read()

	def check_logits(self, case):
		"""Check one row for each decoded position, prompt included."""
		values = array.array("f")
		values.frombytes(self.read("logits"))
		require(len(values) == len(case.plan) * len(VOCABULARY), f"{len(values)} logits")
		for position, columns in enumerate(case.plan):
			row = values[position * len(VOCABULARY):(position + 1) * len(VOCABULARY)]
			peak = 0.5 * math.sqrt(HIDDEN / len(columns))
			require(all(abs(value - (peak if token in columns else 0.0)) < 1e-3
				    for token, value in enumerate(row)), f"wrong logits at {position}")

	def check_published(self, case, errors):
		"""Check the three outputs and the report, which holds no prompt."""
		require(sorted(os.listdir(self.results)) == sorted(self.outputs),
			f"wrong output files: {os.listdir(self.results)}")
		for path in self.outputs.values():
			mode = stat.S_IMODE(os.stat(path).st_mode)
			require(mode == 0o600, f"output mode {mode:o}")
		require(self.read("text").decode("ascii") == case.text(), "wrong text")
		require(self.read("tokens").decode("ascii") == case.token_file(), "wrong token file")
		self.check_logits(case)

		report = (f"SNR generation prompt_tokens={len(case.tokens)} "
			  f"generated_tokens={len(case.chosen)} stop={case.stop} "
			  f"positions={len(case.plan)} vocabulary={len(VOCABULARY)} ")
		require(report in errors, f"missing report: {errors}")
		require(case.prompt.decode("ascii") not in errors, "the prompt is in the log")

	def check_generation(self):
		"""Check the stop conditions, the tie and the control tokens of the prompt."""
		special = b"a<|im_end|>b"
		for name, case in (
				("max_tokens", SIMPLE),
				("eos", Case([*PREFILL, [3], [EOS]], [3, EOS], "eog")),
				("other eog", Case([*PREFILL, [PLE_EOS]], [PLE_EOS], "eog")),
				("eog first", Case([*PREFILL, [EOS]], [EOS], "eog", maximum=1)),
				("context", Case([*PREFILL, [3], [4]], [3, 4], "context", context=5,
						 maximum=10)),
				("full prompt", Case([*PREFILL, [3]], [3], "context", context=4)),
				("tie", Case([*PREFILL, [3, 6]], [3], "max_tokens", maximum=1)),
				("plain text", Case([IGNORED] * 6 + [[2]], [2], "max_tokens", maximum=1,
						    prompt=special, tokens=[0, 8, 12, 4, 13, 3, 1])),
				("special", Case([IGNORED] * 2 + [[2]], [2], "max_tokens", maximum=1,
						 prompt=special, tokens=[0, EOS, 1], special=True))):
			worker = Worker(case.plan, case.context)
			status, errors = self.run_client(worker, [*self.model_options(),
								  *self.run_options(case)])
			require(status == 0, f"{name}: client exited with {status}: {errors}")
			require(worker.tokens == [*case.tokens, *case.chosen[:-1]],
				f"{name}: wrong decoded tokens")
			require(worker.requests == 1 + 2 * BLOCKS * len(case.plan),
				f"{name}: {worker.requests} requests")
			self.check_published(case, errors)
			self.clear()

	def check_batch(self):
		"""v3 and v4 must have identical results, with fewer exchanges."""
		options = [*self.model_options(), *self.run_options(SIMPLE)]
		status, errors = self.run_client(Worker(SIMPLE.plan, SIMPLE.context), options)
		require(status == 0, errors)
		baseline = {name: self.read(name) for name in self.outputs}
		self.clear()
		for size in (2, 3, 8):
			worker = BatchWorker(SIMPLE.plan, SIMPLE.context, len(SIMPLE.tokens), size)
			prefill = os.path.join(os.path.dirname(self.results), "batch-prefill")
			status, errors = self.run_client(worker, [*options, "--prefill-batch", str(size),
								  "--prefill-progress-file", prefill])
			require(status == 0, errors)
			phases = {}
			for line in errors.splitlines():
				if line.startswith("SNBK batch_phase="):
					name, value = line.split()[1:]
					phases[name.split("=")[1]] = float(value.split("=")[1])
			require(set(phases) == {"hc_init", "ple", "hc_attn_pre", "attention_cut",
					       "hc_attn_post", "hc_ffn_pre", "moe_cut", "hc_ffn_post"},
				"missing batch timing phases")
			require(all(math.isfinite(v) and v >= 0 for v in phases.values()), "bad batch timing")
			require("SNR hello_ms=" in errors and "prefill_embedding_ms=" in errors and
				"prefill_head_ms=" in errors, "missing local generation timing")
			require(worker.tokens == [*SIMPLE.tokens, *SIMPLE.chosen[:-1]], "wrong batch tokens")
			batches = (len(SIMPLE.tokens) + size - 1) // size + len(SIMPLE.chosen) - 1
			require(worker.requests == 1 + 2 * BLOCKS * batches, "wrong batch request count")
			require(all(self.read(name) == data for name, data in baseline.items()), "changed batch result")
			with open(prefill, "rb") as file:
				require(file.read() == b"." * len(SIMPLE.tokens), "wrong batch prefill progress")
			os.unlink(prefill)
			self.clear()

		# An extended capacity changes only the negotiated context, not these short results.
		extended = options[:]
		extended[extended.index("--context") + 1] = "8192"
		worker = BatchWorker(SIMPLE.plan, 8192, len(SIMPLE.tokens), 8)
		status, errors = self.run_client(worker, [*extended, "--prefill-batch", "8"])
		require(status == 0, errors)
		require(all(self.read(name) == data for name, data in baseline.items()), "extended context changed results")
		self.clear()

		# The head need not project unused prompt positions without a logits file.
		short = options[:]
		index = short.index("--output-logits")
		del short[index:index + 2]
		worker = BatchWorker(SIMPLE.plan, SIMPLE.context, len(SIMPLE.tokens), 3)
		status, errors = self.run_client(worker, [*short, "--prefill-batch", "3"])
		require(status == 0, errors)
		require(not os.path.exists(self.outputs["logits"]), "unexpected logits file")
		require(self.read("text") == baseline["text"] and self.read("tokens") == baseline["tokens"],
			"omitting intermediate logits changed generation")
		os.unlink(self.outputs["text"])
		os.unlink(self.outputs["tokens"])

		worker = BatchWorker(SIMPLE.plan, SIMPLE.context, len(SIMPLE.tokens), 3, "short reply")
		self.check_refused("short batch response", self.run_client(worker, [*options, "--prefill-batch", "3"]),
				   "answer to another request")

		result = self.run_wrapper(0, ["--mode", "generate", *options, "--prefill-batch", "3"])
		require(result.returncode == 0, result.stderr)
		require(all(self.read(name) == data for name, data in baseline.items()), "wrapper changed batch result")
		with open(self.log, encoding="utf-8") as file:
			command = shlex.split(json.load(file)[-1])
		require(command[command.index("--protocol") + 1] == "4", "missing v4 worker option")
		self.clear()

	def check_refused(self, name, result, reason):
		"""Check an ordinary error exit, for the right reason and without any file."""
		status, errors = result
		require(status == 1, f"{name}: status {status}: {errors}")
		require("SNR: " in errors and reason in errors, f"{name}: wrong reason: {errors}")
		require(not os.listdir(self.results), f"{name}: a file was left")

	def check_faults(self):
		"""Check that a failed worker leaves no output, in the prefill or later."""
		options = [*self.model_options(), *self.run_options(SIMPLE)]
		for fault, faulty, reason in (("disconnect", 1, "closed the connection"),
					      ("disconnect", 6, "closed the connection"),
					      ("nan", 9, "non-finite"),
					      ("disconnect", 20, "closed the connection"),
					      ("nan", 25, "non-finite")):
			worker = Worker(SIMPLE.plan, SIMPLE.context, fault, faulty)
			self.check_refused(f"{fault}@{faulty}", self.run_client(worker, options), reason)
			require(worker.requests == faulty, f"{fault}@{faulty}: another request was sent")

	def check_refusals(self):
		"""Check that a wrong local input is refused before the first frame."""
		other_ple = os.path.join(self.directory, "other-ple.gguf")
		other_head = os.path.join(self.directory, "other-head.gguf")
		block.write_ple(other_ple, PLE_EOS - 1)
		write_head(other_head, len(VOCABULARY) - 1)

		def prompt(data, context=16):
			return Case([], [], "", prompt=data, context=context)

		model = self.model_options()
		for name, packages, case, sampling, reason in (
				("empty prompt", model, prompt(b""), None, "the prompt must be a file"),
				("NUL", model, prompt(b"ab\0c"), None, "NUL byte"),
				("not UTF-8", model, prompt(b"ab\xff"), None, ""),
				("long prompt", model, prompt(PROMPT, 3), None, "the prompt has 4 tokens"),
				("v3 context", model, prompt(PROMPT, 4097), None, "SNBK version 3 cannot run"),
				("excess context", model, prompt(PROMPT, 1048577), None, "outside permitted range"),
				("no sampling", model, prompt(PROMPT), (), "are required"),
				("random sampling", model, prompt(PROMPT), ("--sampling", "random"),
				 "sampling must be greedy or harness"),
				("missing package", self.model_options(1), prompt(PROMPT), None,
				 "HC packages"),
				("extra package", self.model_options(3), prompt(PROMPT), None,
				 "not all the main blocks"),
				("PLE of another model", self.model_options(ple=other_ple), prompt(PROMPT),
				 None, "different EOS tokens"),
				("head of another model", self.model_options(head=other_head),
				 prompt(PROMPT), None, "different dimensions"),
				("not a client package", self.model_options(client=self.files["head"]),
				 prompt(PROMPT), None, "client")):
			options = self.run_options(case) if sampling is None else \
				  self.run_options(case, sampling)
			worker = Worker([], case.context)
			self.check_refused(name, self.run_client(worker, [*packages, *options]), reason)
			require(not worker.requests, f"{name}: a request was sent")

		# One existing output is enough to refuse the three of them.

		with open(self.outputs["logits"], "xb") as file:
			file.write(b"keep")
		worker = Worker([], SIMPLE.context)
		status, errors = self.run_client(worker, [*model, *self.run_options(SIMPLE)])
		require(status == 1 and not worker.requests and "an output exists" in errors,
			f"existing output: {status}: {errors}")
		require(os.listdir(self.results) == ["logits"] and self.read("logits") == b"keep",
			"existing output: the directory changed")
		os.unlink(self.outputs["logits"])

	def check_backends(self):
		"""Check the backend of the worker, and the options of the local head."""
		options = [*self.model_options(), *self.run_options(SIMPLE)]
		for backend, expected, reason in (
				(block.CUDA, [], "runs on cuda, but cpu was requested"),
				(block.CPU, ["--worker-backend", "cuda"], "runs on cpu, but cuda was requested")):
			worker = Worker(SIMPLE.plan, SIMPLE.context, backend=backend)
			self.check_refused("backend", self.run_client(worker, [*options, *expected]), reason)
			require(worker.requests == 1, "backend: an activation was sent")

		worker = Worker(SIMPLE.plan, SIMPLE.context, backend=block.CUDA)
		status, errors = self.run_client(worker, [*options, "--worker-backend", "cuda",
							  "--head-backend", "cpu"])
		require(status == 0 and "SNBK backend=cuda " in errors and
			"SNR head backend=cpu device_bytes=0\n" in errors, f"cuda worker: {status}: {errors}")
		self.check_published(SIMPLE, errors)
		self.clear()

		# The last device does not exist, or the client has no CUDA support: never the CPU instead.

		for wrong, reason in (
				(["--head-backend", "gpu"], "cpu or cuda"),
				(["--head-device", "0"], "needs the cuda head backend"),
				(["--head-backend", "cpu", "--head-memory-limit", "1"],
				 "needs the cuda head backend"),
				(["--head-backend", "cuda", "--head-device", "64"], "outside permitted range"),
				(["--head-backend", "cuda", "--head-device", "63"], "CUDA")):
			worker = Worker([], SIMPLE.context)
			self.check_refused(f"head {wrong}", self.run_client(worker, [*options, *wrong]), reason)
			require(not worker.requests, f"head {wrong}: a request was sent")

	def run_wrapper(self, ssh_status, arguments):
		"""Run snr_ssh.py with the fake ssh first in PATH."""
		if os.path.exists(self.log):
			os.unlink(self.log)
		command = [sys.executable, os.path.abspath(__file__), "--fake-ssh", self.log,
			   str(ssh_status), json.dumps(SIMPLE.plan)]
		path = os.path.join(self.bin, "ssh")
		with open(path, "w", encoding="utf-8") as file:
			file.write(f"#!/bin/sh\nexec {shlex.join(command)} \"$@\"\n")
		os.chmod(path, 0o700)
		return subprocess.run(
			[sys.executable, self.wrapper, "--host", HOST, "--worker", WORKER,
			 "--shard", SHARD, "--client", self.client, *arguments],
			stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT,
			env={**os.environ, "PATH": self.bin + os.pathsep + os.environ.get("PATH", os.defpath)})

	def check_wrapper(self):
		"""Check that generate mode publishes only if both processes succeed."""
		arguments = ["--mode", "generate", *self.model_options(), *self.run_options(SIMPLE)]
		progress = os.path.join(os.path.dirname(self.results), "progress")
		prefill = progress + "-prefill"
		result = self.run_wrapper(0, [*arguments, "--progress-file", progress,
					      "--prefill-progress-file", prefill])
		require(result.returncode == 0, f"wrapper: {result.returncode}: {result.stderr}")
		with open(progress, "rb") as file:
			require(file.read() == b"." * len(SIMPLE.chosen), "wrong liveness count")
		require(stat.S_IMODE(os.stat(progress).st_mode) == 0o600, "progress not private")
		os.unlink(progress)
		with open(prefill, "rb") as file:
			require(file.read() == b"." * len(SIMPLE.tokens), "wrong prefill liveness count")
		require(stat.S_IMODE(os.stat(prefill).st_mode) == 0o600, "prefill progress not private")
		os.unlink(prefill)
		self.check_published(SIMPLE, result.stderr)
		self.clear()

		# The remote command holds neither a local path nor a limit on the generated tokens.

		with open(self.log, encoding="utf-8") as file:
			ssh = json.load(file)
		require(ssh[-2] == HOST and shlex.split(ssh[-1]) ==
			[WORKER, "--backend", "cpu", "--blocks", str(BLOCKS), "--context", "16",
			 "--shard", SHARD], f"wrong ssh command: {ssh}")

		# Sampling settings and seed likewise remain local.

		sampled = ["--mode", "generate", *self.model_options(),
			   *self.run_options(SIMPLE, ("--sampling", "harness", "--temperature", "0.25",
						      "--seed", "42"))]
		result = self.run_wrapper(0, sampled)
		require(result.returncode == 0, f"sampling wrapper: {result.returncode}: {result.stderr}")
		self.check_published(SIMPLE, result.stderr)
		self.clear()
		with open(self.log, encoding="utf-8") as file:
			require(json.load(file) == ssh, "sampling parameters reached SSH")

		# These inputs pass wrapper argument checks but fail locally before HELLO.
		# No SSH process, remote model load or result is permitted in either case.
		for name, data in (("invalid UTF-8", b"a\xff"), ("too many tokens", b"a" * 17)):
			self.write_prompt(data)
			result = self.run_wrapper(0, arguments)
			require(result.returncode != 0, f"{name}: unexpectedly accepted")
			require(not os.path.exists(self.log), f"{name}: ssh was started")
			require(not os.listdir(self.results), f"{name}: a result was left")
		self.write_prompt(SIMPLE.prompt)

		# The report proves that the client itself succeeded.

		result = self.run_wrapper(3, arguments)
		require(result.returncode == 3, f"failed worker: {result.returncode}: {result.stderr}")
		require("SNR generation " in result.stderr, f"the client failed: {result.stderr}")
		require(not os.listdir(self.results), "failed worker: a file was published or left")

		for name, wrong in (
				("blocks", [*arguments, "--blocks", "3"]),
				("rounds", [*arguments, "--rounds", "1"]),
				("sampling", ["--mode", "generate", *self.model_options(),
					      *self.run_options(SIMPLE, ())]),
				("other mode", arguments[2:]),
				("device of a CPU worker", [*arguments, "--device", "0"]),
				("oversized batch", [*arguments, "--prefill-batch", "9"]),
				("zero worker threads", [*arguments, "--worker-threads", "0"]),
				("oversized worker threads", [*arguments, "--worker-threads", "9"]),
				("CUDA threads", [*arguments, "--worker-threads", "8", "--backend", "cuda"]),
				("CUDA batch", [*arguments, "--prefill-batch", "3", "--backend", "cuda"]),
				("device of a CPU head", [*arguments, "--head-device", "0"]),
				("limit of a CPU head", [*arguments, "--head-memory-limit", "1024"]),
				("head limit", [*arguments, "--head-backend", "cuda", "--head-memory-limit", "0"]),
				("bad temperature", [*sampled, "--temperature", "nan"]),
				("bad seed", [*sampled, "--seed", "4294967296"]),
				("same progress", [*arguments, "--progress-file", self.outputs["tokens"]]),
				("same prefill", [*arguments, "--prefill-progress-file", self.outputs["tokens"]]),
				("same progress paths", [*arguments, "--progress-file", progress,
							 "--prefill-progress-file", progress]),
				("same outputs", [*arguments, "--output-text", self.outputs["tokens"]])):
			result = self.run_wrapper(0, wrong)
			require(result.returncode == 2, f"{name}: {result.returncode}: {result.stderr}")
			require(not os.path.exists(self.log), f"{name}: ssh was started")

		with open(self.outputs["text"], "xb") as file:
			file.write(b"keep")
		result = self.run_wrapper(0, arguments)
		require(result.returncode == 2 and not os.path.exists(self.log),
			f"existing output: {result.returncode}: {result.stderr}")
		require(os.listdir(self.results) == ["text"] and self.read("text") == b"keep",
			"existing output: the directory changed")
		os.unlink(self.outputs["text"])

	def run_session(self, worker, prompts, directory, extra=()):
		"""Run the client in session mode with a mock worker; return its status and stderr.

		The prompts travel on the control pipe as the transport sends them: the first
		before the client starts, the others once it is ready, then the end of the pipe.
		"""
		ours, theirs = socket.socketpair()
		control_read, control_write = os.pipe2(os.O_CLOEXEC)
		options = [self.client, "--stdio", *self.model_options(), "--sampling", "greedy",
			   "--context", "16", "--max-new-tokens", "3", "--session", directory,
			   "--session-control", str(control_read), *extra]
		status = None
		process = None
		with ours, theirs, tempfile.TemporaryFile() as errors:
			try:
				# As the transport: the first prompt goes before the client starts, the
				# others right after, all buffered in the pipe, then the write end
				# closes. The read end stays open in the client for the whole session.
				os.write(control_write, struct.pack(">I", len(prompts[0])) + prompts[0])
				process = subprocess.Popen(options, stdin=theirs, stdout=theirs,
							  stderr=errors, pass_fds=(control_read,))
				for prompt in prompts[1:]:
					os.write(control_write, struct.pack(">I", len(prompt)) + prompt)
				os.close(control_write)
				control_write = -1
				os.close(control_read)
				control_read = -1
				theirs.close()
				ours.settimeout(TIMEOUT)
				worker.serve(ours)
				ours.close()
				status = process.wait(timeout=TIMEOUT)
			finally:
				for descriptor in (control_write, control_read):
					if descriptor is not None and descriptor >= 0:
						os.close(descriptor)
				if process is not None and process.poll() is None:
					process.kill()
					process.wait()
			errors.seek(0)
			return status if status is not None else -1, errors.read().decode("utf-8", "replace")

	def check_live_session(self):
		"""Requests arrive after the previous result; caps apply before decode, divergence is typed."""
		directory = os.path.join(self.directory, "live")
		plan = [*PREFILL, [3], IGNORED, [5], [6]]
		command = [sys.executable, os.path.abspath(__file__), "--fake-ssh", self.log,
			   "0", json.dumps(plan)]
		path = os.path.join(self.bin, "ssh")
		with open(path, "w", encoding="utf-8") as file:
			file.write(f'#!/bin/sh\nexec {shlex.join(command)} "$@"\n')
		os.chmod(path, 0o700)
		args = [sys.executable, self.wrapper, "--host", HOST, "--worker", WORKER,
			"--shard", SHARD, "--client", self.client, "--mode", "generate",
			*self.model_options(), "--context", "16", "--sampling", "greedy",
			"--max-new-tokens", "3", "--session", directory, "--session-requests", "-"]
		env = {**os.environ, "PATH": self.bin + os.pathsep + os.environ.get("PATH", os.defpath)}
		with tempfile.TemporaryFile() as errors:
			process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
						   stderr=errors, env=env)

			def request(prompt, cap, marker):
				process.stdin.write(struct.pack(">II", len(prompt), cap) + prompt)
				process.stdin.flush()
				deadline = time.monotonic() + TIMEOUT
				while not os.path.exists(os.path.join(directory, marker)):
					if process.poll() is not None or time.monotonic() >= deadline:
						errors.seek(0)
						raise ValueError("live session did not publish " + marker + ": " +
								 errors.read().decode("utf-8", "replace"))
					time.sleep(0.02)

			try:
				request(PROMPT, 1, "request-1/.complete")
				require(process.poll() is None, "live worker exited after first request")
				require(open(os.path.join(directory, "request-1", "text"), "rb").read() == b"d",
					"first reply cap was not applied")
				request(b"abcade", 2, "request-2/.complete")
				require(process.poll() is None, "live worker exited after second request")
				require(open(os.path.join(directory, "request-2", "text"), "rb").read() == b"fg",
					"suffix or second reply cap was incorrect")
				request(b"abba", 1, "request-3.reset")
				process.stdin.close()
				require(process.wait(timeout=TIMEOUT) != 0, "divergence must refuse the request")
				require(not os.path.exists(os.path.join(directory, "request-3")),
					"divergence published output")
			finally:
				if process.poll() is None:
					process.kill()
					process.wait()
			errors.seek(0)
			report = errors.read().decode("utf-8", "replace")
			require("reused=4 new_prefill=2 evaluated=7" in report, f"wrong reuse report: {report}")

	def check_session(self):
		"""Two inferences, exact evaluated prefix, suffix only, and divergence."""
		directory = os.path.join(self.directory, "session")
		plan = [*PREFILL, [3], [4], [5], IGNORED, [7], [8], [EOS]]
		worker = Worker(plan, 16)
		second = b"abcadefg"
		second_tokens = [0, 1, 2, 0, 3, 4, 5, 6]
		status, errors = self.run_session(worker, [PROMPT, second], directory)
		require(status == 0, f"session: {status}: {errors}")
		require(worker.tokens == [*second_tokens, 7, 8],
			f"session: wrong decoded tokens: {worker.tokens}")
		require(worker.requests == 1 + 2 * BLOCKS * 10,
			f"session: {worker.requests} requests")
		for number, text, prompt, chosen, stop in (
				(1, "def", PROMPT_TOKENS, [3, 4, 5], "max_tokens"),
				(2, "hi", second_tokens, [7, 8, EOS], "eog")):
			place = os.path.join(directory, f"request-{number}")
			require(open(os.path.join(place, "text"), "rb").read().decode() == text,
				f"session request {number}: wrong text")
			require(open(os.path.join(place, "tokens"), "rb").read().decode() ==
				"".join(f"prompt {token}\n" for token in prompt) +
				"".join(f"generated {token}\n" for token in chosen) +
				f"stop {stop}\n", f"session request {number}: wrong tokens")
			require(os.path.getsize(os.path.join(place, "last-logits.f32")) ==
				4 * len(VOCABULARY), "wrong final logits")
		require("reused=0 new_prefill=4 evaluated=6" in errors and
			"reused=6 new_prefill=2 evaluated=10" in errors, f"wrong report: {errors}")

		directory = os.path.join(self.directory, "session-diverged")
		worker = Worker([*PREFILL, [3], [4], [5]], 16)
		status, errors = self.run_session(worker, [PROMPT, b"abba"], directory)
		require(status == 1 and "must extend the kept state" in errors,
			f"diverged session: {status}: {errors}")
		require(worker.tokens == [*PROMPT_TOKENS, 3, 4],
			f"diverged session: wrong decoded tokens: {worker.tokens}")
		require(sorted(os.listdir(directory)) == ["request-1"],
			f"diverged session: wrong files: {os.listdir(directory)}")

	def compare(self, name, wanted, *arguments):
		"""Run the comparator and check its exit status."""
		result = subprocess.run([sys.executable, self.comparator, *arguments],
					stdin=subprocess.DEVNULL, capture_output=True, text=True,
					timeout=TIMEOUT)
		require(result.returncode == wanted, f"comparator, {name}: {result.returncode}: "
			f"{result.stdout}{result.stderr}")

	def check_comparator(self):
		"""Compare the files of one run with exact and altered copies of them."""
		status, errors = self.run_client(Worker(SIMPLE.plan, SIMPLE.context),
						 [*self.model_options(), *self.run_options(SIMPLE)])
		require(status == 0, f"client exited with {status}: {errors}")
		tokens, logits = self.outputs["tokens"], self.outputs["logits"]
		copies = {name: os.path.join(self.directory, "copy-" + name)
			  for name in ("tokens", "logits", "other-tokens", "other-logits", "short-logits")}
		shutil.copyfile(tokens, copies["tokens"])
		shutil.copyfile(logits, copies["logits"])
		with open(copies["other-tokens"], "w", encoding="ascii") as file:
			file.write(SIMPLE.token_file().replace("generated 5", "generated 6"))
		data = self.read("logits")
		with open(copies["other-logits"], "wb") as file:
			file.write(struct.pack("=f", 0.5) + data[4:])
		with open(copies["short-logits"], "wb") as file:
			file.write(data[:-4])

		vocabulary = ("--vocabulary", str(len(VOCABULARY)))
		limit = ("--max-abs", "0", "--reason", "same files")
		self.compare("same tokens", 0, tokens, copies["tokens"])
		self.compare("other token", 1, tokens, copies["other-tokens"])
		self.compare("same file", 2, tokens, tokens)
		self.compare("not a token file", 2, tokens, self.outputs["text"])
		self.compare("same logits", 0, tokens, copies["tokens"],
			     "--logits", logits, copies["logits"], *vocabulary, *limit)
		self.compare("no limit", 3, tokens, copies["tokens"],
			     "--logits", logits, copies["logits"], *vocabulary)
		self.compare("other logits", 1, tokens, copies["tokens"],
			     "--logits", logits, copies["other-logits"], *vocabulary, *limit)
		self.compare("short logits", 2, tokens, copies["tokens"],
			     "--logits", logits, copies["short-logits"], *vocabulary, *limit)
		self.compare("tokens of other logits", 2, tokens, copies["other-tokens"],
			     "--logits", logits, copies["logits"], *vocabulary, *limit)
		self.clear()


def main():
	"""Run all checks; return 0 only if every one passes."""
	if len(sys.argv) >= 5 and sys.argv[1] == "--fake-ssh":
		return fake_ssh(*sys.argv[2:5], sys.argv[5:])
	if len(sys.argv) != 4:
		print(f"usage: {sys.argv[0]} SNR_GENERATE_CLIENT SNR_SSH_PY COMPARE_GENERATION_PY",
		      file=sys.stderr)
		return 2

	# A permissive umask must not make the outputs readable by others.

	os.umask(0)
	try:
		with tempfile.TemporaryDirectory(prefix="snr-generate-test-") as directory:
			checker = Checker(*sys.argv[1:], directory)
			for check in (checker.check_generation, checker.check_batch, checker.check_faults,
				      checker.check_refusals, checker.check_backends, checker.check_wrapper,
				      checker.check_session, checker.check_live_session, checker.check_comparator):
				check()
				print(f"{check.__name__}: ok", flush=True)
	except (OSError, ValueError, subprocess.SubprocessError) as error:
		print(f"FAIL: {error}", file=sys.stderr)
		return 1

	print("PASS: synthetic weights and mock worker only")
	return 0


if __name__ == "__main__":
	sys.exit(main())
