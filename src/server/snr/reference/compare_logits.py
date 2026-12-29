#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Compare two logit files: native FP32, one row of the vocabulary size per token.

For each row, print the errors, whether the largest logit is at the same index, and
the margin between the two largest reference logits. No index is printed. If the
maximum error of a row is below half its margin, the index cannot differ.

Exit status: 0 within the given limits and the same index in every row, 1 otherwise,
2 on an error, 3 if no limit was given (metrics only, which is not a success).
"""

import argparse
import array
import hashlib
import math
import os
import sys

MAX_ROWS = 4096


def load(path, vocabulary, rows):
	"""Return the values and the SHA-256 of a file; ValueError if it is not valid."""
	expected = rows * vocabulary * 4
	size = os.path.getsize(path)
	if size != expected:
		raise ValueError(f"{path}: expected {rows} rows of {vocabulary} FP32 values, "
				 f"{expected} bytes, not {size}")
	with open(path, "rb") as file:
		data = file.read(expected + 1)
	if len(data) != expected:
		raise ValueError(f"{path}: the size changed while reading")
	values = array.array("f")
	values.frombytes(data)
	if not all(map(math.isfinite, values)):
		raise ValueError(f"{path}: non-finite value")
	return values, hashlib.sha256(data).hexdigest()


def compare_row(reference, candidate):
	"""Return the metrics of one row; normalized is the L2 error over the L2 reference."""
	errors = [abs(a - b) for a, b in zip(reference, candidate)]
	squares = math.fsum(error * error for error in errors)
	power = math.fsum(value * value for value in reference)
	if not power:
		raise ValueError("a reference row is all zero")

	# The first index wins a tie, on both sides.

	best = max(reference)
	top = reference.index(best)
	rest = max(max(reference[:top], default=-math.inf),
		   max(reference[top + 1:], default=-math.inf))
	return {
		"max_abs": max(errors),
		"squares": squares,
		"rms": math.sqrt(squares / len(errors)),
		"normalized": math.sqrt(squares / power),
		"differing": sum(error != 0 for error in errors),
		"margin": best - rest,
		"same_top": candidate.index(max(candidate)) == top,
	}


def limit_value(text):
	"""Parse a limit: a finite number, zero included."""
	value = float(text)
	if not math.isfinite(value) or value < 0:
		raise argparse.ArgumentTypeError("a limit is a finite number >= 0")
	return value


def parse_options():
	"""Parse the arguments; a limit needs its reason."""
	parser = argparse.ArgumentParser(description=__doc__,
					 formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("reference", help="output of snr-block-reference --logits-f32")
	parser.add_argument("candidate", help="output of snr-head-verify")
	parser.add_argument("--vocabulary", type=int, default=248320, help="values per row")
	parser.add_argument("--rows", type=int, default=16, help="rows of both files")
	parser.add_argument("--max-abs", type=limit_value, help="limit for every value")
	parser.add_argument("--max-normalized", type=limit_value, help="limit for every row")
	parser.add_argument("--reason", help="why these limits are right; printed with the verdict")
	options = parser.parse_args()
	if options.vocabulary < 2 or not 1 <= options.rows <= MAX_ROWS:
		parser.error(f"--vocabulary is at least 2 and --rows is 1 to {MAX_ROWS}")
	limited = options.max_abs is not None or options.max_normalized is not None
	if limited != bool(options.reason and options.reason.strip()):
		parser.error("limits and --reason go together")
	return options


def compare(options):
	"""Print the metrics and the verdict; return the exit status."""
	if os.path.samefile(options.reference, options.candidate):
		raise ValueError("the two paths are the same file")
	reference, reference_hash = load(options.reference, options.vocabulary, options.rows)
	candidate, candidate_hash = load(options.candidate, options.vocabulary, options.rows)
	print(f"reference sha256={reference_hash}")
	print(f"candidate sha256={candidate_hash}")

	rows = []
	for row in range(options.rows):
		start = row * options.vocabulary
		end = start + options.vocabulary
		result = compare_row(reference[start:end], candidate[start:end])
		rows.append(result)
		print(f"row={row} max_abs={result['max_abs']:.9g} rms={result['rms']:.9g} "
		      f"normalized={result['normalized']:.9g} differing={result['differing']} "
		      f"margin={result['margin']:.9g} "
		      f"argmax={'same' if result['same_top'] else 'DIFFERENT'}")

	largest = max(result["max_abs"] for result in rows)
	worst = max(result["normalized"] for result in rows)
	same = sum(result["same_top"] for result in rows)
	rms = math.sqrt(math.fsum(result["squares"] for result in rows) / len(reference))
	print(f"all rows={options.rows} max_abs={largest:.9g} rms={rms:.9g} "
	      f"worst_row_normalized={worst:.9g} "
	      f"differing={sum(result['differing'] for result in rows)} "
	      f"argmax_same={same}/{options.rows} "
	      f"smallest_margin={min(result['margin'] for result in rows):.9g}")

	if options.reason is None:
		print("verdict=NONE (no limit given)")
		return 3
	passed = same == options.rows and \
		 (options.max_abs is None or largest <= options.max_abs) and \
		 (options.max_normalized is None or worst <= options.max_normalized)
	print(f"limits max_abs={options.max_abs} max_normalized={options.max_normalized} "
	      f"argmax=same reason={options.reason}")
	print(f"verdict={'WITHIN_LIMITS' if passed else 'OUTSIDE_LIMITS'}")
	return 0 if passed else 1


def main():
	"""Run the comparison; report an invalid file with status 2."""
	options = parse_options()
	try:
		return compare(options)
	except (OSError, ValueError) as error:
		print(f"compare_logits: {error}", file=sys.stderr)
		return 2


if __name__ == "__main__":
	raise SystemExit(main())
