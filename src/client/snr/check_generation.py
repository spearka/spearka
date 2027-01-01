#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Local check of one greedy generation against its own recorded logits.

Every generated token must be the index of the largest value of the logits row
it was chosen from, the lowest index on a tie, and every value must be finite.

This is NOT an independent model oracle: the logits come from the run under
test. Wrong logits with a consistent choice pass. Only a comparison with the
original model, by compare_generation.py, can detect that.

No token ID, logit or text is printed, errors included. Nothing is sent.
"""

import argparse
import array
import hashlib
import math
import os
import re
import sys

VOCABULARY = 248320
MAX_TOKENS = 1048576
MAX_LINE = 32
STOPS = ("eog", "max_tokens", "context")
LINE = re.compile(r"(prompt|generated) (0|[1-9][0-9]{0,9})")


def require(condition, message):
	"""Raise ValueError when a check fails; unlike assert, also under python -O."""
	if not condition:
		raise ValueError(message)


def read_tokens(path, vocabulary):
	"""Return (prompt tokens, generated tokens, stop reason) of a token file."""
	limit = (MAX_TOKENS + 1) * MAX_LINE
	with open(path, "rb") as source:
		data = source.read(limit + 1)
	require(len(data) <= limit, "the token file is too large")
	require(data.isascii() and data.endswith(b"\n"), "malformed token file")

	lines = data.decode("ascii")[:-1].split("\n")
	stop = lines.pop()
	require(stop.startswith("stop ") and stop[5:] in STOPS, "missing or unknown stop reason")

	prompt = []
	generated = []
	for number, line in enumerate(lines, 1):
		match = LINE.fullmatch(line)
		require(match is not None, f"malformed line {number} of the token file")
		token = int(match[2])
		require(token < vocabulary, f"line {number}: token outside the vocabulary")
		if match[1] == "prompt":
			require(not generated, f"line {number}: prompt token after a generated one")
			prompt.append(token)
		else:
			generated.append(token)

	require(prompt and generated, "the token file needs prompt and generated tokens")
	return prompt, generated, stop[5:]


def check(tokens_path, logits_path, vocabulary):
	"""Check one generation; return the fields of its report."""
	prompt, generated, stop = read_tokens(tokens_path, vocabulary)

	# The last generated token is not decoded, so it has no row of its own.

	rows = len(prompt) + len(generated) - 1
	row_bytes = vocabulary * 4
	digest = hashlib.sha256()
	with open(logits_path, "rb") as logits:
		size = os.fstat(logits.fileno()).st_size
		require(size == rows * row_bytes,
			f"the logits hold {size} bytes, expected {rows} rows of {row_bytes}")

		for index in range(rows):
			data = logits.read(row_bytes)
			require(len(data) == row_bytes, "truncated logits")
			digest.update(data)
			row = array.array("f")
			require(row.itemsize == 4, "native float is not FP32")
			row.frombytes(data)
			require(all(map(math.isfinite, row)), f"non-finite value in row {index + 1}")

			# The first generated token is chosen from the row of the last prompt token.

			choice = index - (len(prompt) - 1)
			if choice >= 0:
				require(row.index(max(row)) == generated[choice],
					f"generated token {choice + 1} is not the largest logit of row {index + 1}")

	return {"prompt_tokens": len(prompt), "generated_tokens": len(generated), "rows": rows,
		"values": rows * vocabulary, "stop": stop, "logits_sha256": digest.hexdigest()}


def main():
	"""Check one generation; return 0 only if every check passes."""
	parser = argparse.ArgumentParser(description=__doc__,
					 formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("tokens", help="file of --output-tokens")
	parser.add_argument("logits", help="file of --output-logits, from the same run")
	parser.add_argument("--vocabulary", type=int, default=VOCABULARY,
			    help="values per row (default: %(default)s)")
	options = parser.parse_args()
	if options.vocabulary < 1:
		parser.error("--vocabulary is a positive number")

	try:
		report = check(options.tokens, options.logits, options.vocabulary)
	except (OSError, ValueError) as error:
		print(f"FAIL: {error}", file=sys.stderr)
		return 1

	print(" ".join(f"{name}={value}" for name, value in report.items()))
	print("PASS: each generated token is the argmax of its recorded row, all values finite "
	      "(self-consistency, not an independent model oracle)")
	return 0


if __name__ == "__main__":
	sys.exit(main())
