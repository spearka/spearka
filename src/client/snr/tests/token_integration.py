#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Local check of snr-token-client against a real client package.

Values: the expected rows come from the GGUF reader and Q8_0 dequantization
below, written from the format definition without GGML or llama.cpp.
Token IDs: llama-tokenize is NOT an independent reference. It must come from the
same build as the client, so both use the same libllama and vocabulary; a
tokenizer defect common to both goes unnoticed.

The texts are synthetic. No network, no GPU, and the package is only read.
"""

import argparse
import array
import json
import math
import mmap
import os
import re
import struct
import subprocess
import sys
import time

WIDTH = 2048
VOCABULARY = 248320
TENSOR = "token_embd.weight"

TYPE_Q8_0 = 8
BLOCK_VALUES = 32
BLOCK = struct.Struct("<e32b")
ROW_BYTES = WIDTH // BLOCK_VALUES * BLOCK.size
OUTPUT_ROW_BYTES = WIDTH * 4

# GGUF scalar types: u8, i8, u16, i16, u32, i32, f32, bool, u64, i64, f64.
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
	   7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
TYPE_UINT32 = 4
TYPE_BOOL = 7
TYPE_STRING = 8
TYPE_ARRAY = 9

MAX_ABS = 1e-7
TIMEOUT = 60

TEXTS = (
	("ascii", "The quick brown fox jumps over 13 lazy dogs."),
	("unicode", "Été à Zürich : 你好, мир, 🙂"),
	("spaces", "  two  spaces\tand a tab\n\n   end  "),
)


def require(condition, message):
	"""Raise ValueError when a check fails; unlike assert, also under python -O."""
	if not condition:
		raise ValueError(message)


class Reader:
	"""Bounds-checked sequential reader of the GGUF metadata."""

	def __init__(self, data):
		self.data = data
		self.position = 0

	def skip(self, size):
		"""Advance by size bytes and return the previous position."""
		start = self.position
		require(size <= len(self.data) - start, "truncated GGUF metadata")
		self.position = start + size
		return start

	def scalar(self, layout):
		"""Read one little-endian value."""
		return struct.unpack_from(layout, self.data, self.skip(struct.calcsize(layout)))[0]

	def string(self):
		"""Read one length-prefixed UTF-8 string."""
		size = self.scalar("<Q")
		start = self.skip(size)
		return self.data[start:start + size].decode("utf-8")

	def value(self):
		"""Read one typed value as (type, value); an array yields only its length."""
		kind = self.scalar("<I")
		if kind == TYPE_STRING:
			return kind, self.string()

		if kind == TYPE_ARRAY:
			item = self.scalar("<I")
			count = self.scalar("<Q")
			if item == TYPE_STRING:
				for _ in range(count):
					self.skip(self.scalar("<Q"))
			else:
				require(item in SCALARS, f"unsupported GGUF array type {item}")
				self.skip(count * struct.calcsize(SCALARS[item]))
			return kind, count

		require(kind in SCALARS, f"unsupported GGUF value type {kind}")
		value = self.scalar(SCALARS[kind])
		require(kind != TYPE_BOOL or value <= 1, "invalid GGUF boolean")
		return kind, value


def find_embedding(data):
	"""Validate the client package and return the file offset of its embedding rows."""
	reader = Reader(data)
	require(data[reader.skip(4):4] == b"GGUF", "not a GGUF file")
	require(reader.scalar("<I") == 3, "not GGUF version 3")
	tensors = reader.scalar("<Q")
	fields = reader.scalar("<Q")
	require(tensors == 1, "a client package holds exactly one tensor")

	metadata = {}
	for _ in range(fields):
		key = reader.string()
		require(key not in metadata, f"duplicate GGUF key {key}")
		metadata[key] = reader.value()

	require(metadata.get("general.architecture") == (TYPE_STRING, "qwen4exp"),
		"unexpected architecture")
	require(metadata.get("snr.client_package.version") == (TYPE_UINT32, 1),
		"not an SNR client package")
	kind, alignment = metadata.get("general.alignment", (TYPE_UINT32, 32))
	require(kind == TYPE_UINT32 and alignment > 0 and alignment & (alignment - 1) == 0,
		"invalid GGUF alignment")

	name = reader.string()
	dimensions = reader.scalar("<I")
	require(name == TENSOR and dimensions == 2, "unexpected tensor name or rank")
	shape = (reader.scalar("<Q"), reader.scalar("<Q"))
	require(shape == (WIDTH, VOCABULARY), f"unexpected tensor shape {shape}")
	require(reader.scalar("<I") == TYPE_Q8_0, "the embedding is not Q8_0")
	offset = reader.scalar("<Q")
	require(offset % alignment == 0, "misaligned tensor offset")

	# Tensor offsets are relative to the data section, which starts at the next
	# aligned position after the metadata.

	start = (reader.position + alignment - 1) // alignment * alignment + offset
	require(start + VOCABULARY * ROW_BYTES <= len(data), "truncated tensor data")
	return start


def reference_row(data, start, token):
	"""Dequantize one row: each block is an FP16 scale and 32 signed bytes."""
	row = []
	first = start + token * ROW_BYTES
	for position in range(first, first + ROW_BYTES, BLOCK.size):
		scale, *values = BLOCK.unpack_from(data, position)
		row.extend(scale * value for value in values)
	return row


def run(command, text=None):
	"""Run one local process with a deadline and no visible CUDA device."""
	source = {"stdin": subprocess.DEVNULL} if text is None else {"input": text}
	return subprocess.run(command, capture_output=True, timeout=TIMEOUT,
			      env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, **source)


def reference_tokens(options, text):
	"""Return the token IDs given by llama-tokenize (same libllama as the client)."""
	result = run([options.tokenizer, "-m", options.package, "-p", text,
		      "--ids", "--no-bos", "--no-escape"])
	require(result.returncode == 0, f"llama-tokenize exited with {result.returncode}")
	tokens = json.loads(result.stdout)
	require(isinstance(tokens, list) and tokens, "llama-tokenize returned no token")
	require(all(type(token) is int and 0 <= token < VOCABULARY for token in tokens),
		"token ID out of vocabulary")
	return tokens


def check_text(options, data, start, name, text):
	"""Compare every client value with the reference row of its token."""
	tokens = reference_tokens(options, text)
	print(f"{name}: ids={tokens}")

	begin = time.monotonic()
	result = run([options.client, options.package], text.encode("utf-8"))
	elapsed = time.monotonic() - begin
	require(result.returncode == 0, f"client exited with {result.returncode}")

	counts = re.findall(rb"^SNR local tokens=(\d+) embedding_width=(\d+)$",
			    result.stderr, re.MULTILINE)
	require(counts == [(b"%d" % len(tokens), b"%d" % WIDTH)],
		f"client reported {counts}, expected {len(tokens)} tokens")
	require(len(result.stdout) == len(tokens) * OUTPUT_ROW_BYTES,
		f"client wrote {len(result.stdout)} bytes for {len(tokens)} tokens")

	actual = array.array("f")
	require(actual.itemsize == 4, "native float is not FP32")
	actual.frombytes(result.stdout)
	expected = [value for token in tokens for value in reference_row(data, start, token)]
	require(all(map(math.isfinite, expected)), "non-finite reference value")
	require(all(map(math.isfinite, actual)), "non-finite client value")

	errors = [abs(a - b) for a, b in zip(actual, expected)]
	max_abs = max(errors)
	rms = math.sqrt(math.fsum(error * error for error in errors) / len(errors))
	peak = max(map(abs, expected))
	print(f"{name}: tokens={len(tokens)} values={len(errors)} client_s={elapsed:.3f} "
	      f"max_abs={max_abs:.3e} rms={rms:.3e} reference_peak={peak:.3e}")
	require(peak > 0, "the reference rows are all zero")
	require(max_abs <= MAX_ABS, f"max_abs exceeds {MAX_ABS}")


def check_empty(options):
	"""Empty input must be refused by an ordinary error exit, without any row."""
	result = run([options.client, options.package], b"")
	print(f"empty: status={result.returncode} stdout_bytes={len(result.stdout)}")
	require(result.returncode > 0, "empty input was accepted or crashed the client")
	require(not result.stdout, "empty input produced output")


def main():
	"""Run all checks; return 0 only if every one passes."""
	parser = argparse.ArgumentParser(description=__doc__,
					 formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--package", required=True, help="client GGUF package")
	parser.add_argument("--tokenizer", required=True,
			    help="llama-tokenize of the llama.cpp build used by the client")
	parser.add_argument("--client", required=True, help="snr-token-client executable")
	options = parser.parse_args()

	print("token IDs: llama-tokenize, same libllama as the client (not independent)")
	print("values: independent Q8_0 reader; client_s includes process start and vocabulary load")
	try:
		with open(options.package, "rb") as package, \
		     mmap.mmap(package.fileno(), 0, access=mmap.ACCESS_READ) as data:
			start = find_embedding(data)
			for name, text in TEXTS:
				check_text(options, data, start, name, text)
			check_empty(options)
	except (OSError, ValueError, subprocess.SubprocessError) as error:
		print(f"FAIL: {error}", file=sys.stderr)
		return 1

	print("PASS: local evidence only (real package, one host)")
	return 0


if __name__ == "__main__":
	sys.exit(main())
