#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Compare two greedy generations: their token files and, optionally, their logit files.

The logits are compared for every position that decoded the same tokens on both sides, prompt
included. The row that made the first different choice is therefore the last one compared. Each
file of logits must also give the tokens of its own token file. No token ID is printed.

Exit status: 0 if the tokens and the stop reasons are the same and the logits, if given, are
within the limit; 1 otherwise; 2 on an error; 3 if logits were given without a limit.
"""

import argparse
import array
import math
import os
import re
import sys

from compare_logits import compare_row, limit_value

LINE = re.compile(r"(prompt|generated) (\d+)")
STOPS = ("eog", "max_tokens", "context")


class Generation:
	"""The content of a token file, as written with --output-tokens."""

	def __init__(self, path):
		with open(path, encoding="ascii") as file:
			*lines, last = file.read().splitlines() or [""]
		self.path = path
		self.tokens = []
		self.prompt = 0
		for line in lines:
			match = LINE.fullmatch(line)
			if not match or (match[1] == "prompt" and self.prompt != len(self.tokens)):
				raise ValueError(f"{path}: not a token file")
			self.tokens.append(int(match[2]))
			self.prompt += match[1] == "prompt"
		word, _, self.stop = last.partition(" ")
		if word != "stop" or self.stop not in STOPS or not 0 < self.prompt < len(self.tokens):
			raise ValueError(f"{path}: incomplete token file")

		# The last token is chosen, but not decoded.

		self.rows = len(self.tokens) - 1


def common_length(first, second):
	"""Return the length of the common prefix of two lists."""
	length = 0
	for one, other in zip(first, second):
		if one != other:
			break
		length += 1
	return length


def read_row(file, path, vocabulary):
	"""Read the next row of logits."""
	values = array.array("f")
	values.frombytes(file.read(vocabulary * values.itemsize))
	if len(values) != vocabulary or not all(map(math.isfinite, values)):
		raise ValueError(f"{path}: truncated or non-finite logits")
	return values


def check_choice(generation, row, values, path):
	"""Check that a row gives the token that was generated from it, the first one on a tie."""
	chosen = row + 1
	if chosen >= generation.prompt and values.index(max(values)) != generation.tokens[chosen]:
		raise ValueError(f"{path}: row {row} does not give the token of {generation.path}")


def compare_logits(options, reference, candidate, rows):
	"""Print the metrics of the comparable rows and return the largest error."""
	for path, generation in ((options.logits[0], reference), (options.logits[1], candidate)):
		expected = generation.rows * options.vocabulary * 4
		if os.path.getsize(path) != expected:
			raise ValueError(f"{path}: expected {generation.rows} rows, {expected} bytes")

	largest = differing = 0
	margin = math.inf
	with open(options.logits[0], "rb") as first, open(options.logits[1], "rb") as second:
		for row in range(rows):
			expected = read_row(first, options.logits[0], options.vocabulary)
			actual = read_row(second, options.logits[1], options.vocabulary)
			check_choice(reference, row, expected, options.logits[0])
			check_choice(candidate, row, actual, options.logits[1])
			result = compare_row(expected, actual)
			largest = max(largest, result["max_abs"])
			differing += result["differing"]
			margin = min(margin, result["margin"])
			print(f"row={row} step={'prefill' if row + 1 < reference.prompt else 'choice'} "
			      f"max_abs={result['max_abs']:.9g} rms={result['rms']:.9g} "
			      f"differing={result['differing']} margin={result['margin']:.9g} "
			      f"argmax={'same' if result['same_top'] else 'DIFFERENT'}")
	print(f"logits rows={rows} max_abs={largest:.9g} differing={differing} "
	      f"smallest_margin={margin:.9g}")
	return largest


def compare(options):
	"""Print the comparison and return the exit status."""
	reference = Generation(options.reference)
	candidate = Generation(options.candidate)
	same = common_length(reference.tokens, candidate.tokens)
	if reference.prompt != candidate.prompt or same < reference.prompt:
		print("verdict=DIFFERENT (the prompts have other tokens)")
		return 1

	identical = reference.tokens == candidate.tokens and reference.stop == candidate.stop
	print(f"prompt_tokens={reference.prompt} "
	      f"generated reference={len(reference.tokens) - reference.prompt} "
	      f"candidate={len(candidate.tokens) - candidate.prompt} "
	      f"identical={same - reference.prompt} "
	      f"stop reference={reference.stop} candidate={candidate.stop}")

	largest = None
	if options.logits is not None:
		rows = min(same, reference.rows, candidate.rows)
		largest = compare_logits(options, reference, candidate, rows)
	if not identical:
		print("verdict=DIFFERENT")
		return 1
	if largest is None:
		print("verdict=SAME_TOKENS")
		return 0
	if options.max_abs is None:
		print("verdict=NONE (same tokens, no limit given for the logits)")
		return 3

	passed = largest <= options.max_abs
	print(f"limit max_abs={options.max_abs} reason={options.reason}")
	print(f"verdict={'WITHIN_LIMITS' if passed else 'OUTSIDE_LIMITS'}")
	return 0 if passed else 1


def main():
	"""Parse the arguments and compare; report an invalid file with status 2."""
	parser = argparse.ArgumentParser(description=__doc__,
					 formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("reference", help="token file of snr-generate-reference")
	parser.add_argument("candidate", help="token file of snr-generate-client")
	parser.add_argument("--logits", nargs=2, metavar=("REFERENCE", "CANDIDATE"),
			    help="logit files of the same runs")
	parser.add_argument("--vocabulary", type=int, default=248320, help="logits per row")
	parser.add_argument("--max-abs", type=limit_value, help="limit for every logit")
	parser.add_argument("--reason", help="why this limit is right; printed with the verdict")
	options = parser.parse_args()
	if options.vocabulary < 2:
		parser.error("--vocabulary is at least 2")
	if (options.max_abs is not None) != bool(options.reason and options.reason.strip()) or \
	   (options.max_abs is not None and options.logits is None):
		parser.error("--max-abs needs --logits and --reason")

	pairs = [(options.reference, options.candidate)]
	if options.logits is not None:
		pairs.append(options.logits)
	try:
		for first, second in pairs:
			if os.path.samefile(first, second):
				raise ValueError("the two paths are the same file")
		return compare(options)
	except (OSError, ValueError) as error:
		print(f"compare_generation: {error}", file=sys.stderr)
		return 2


if __name__ == "__main__":
	raise SystemExit(main())
