#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Compare two residual files: native FP32, 4 streams of 2048 values per row.

The files hold the streams after a block or after the PLE, up to 16 rows.

With --base, also compare what a module added to its input streams: a small
contribution can be wrong and still look right next to a large residual.

Exit status: 0 within the given limits, 1 outside them, 2 on an error, 3 if no
limit was given (metrics only, which is not a success).
"""

import argparse
import array
import hashlib
import math
import os
import sys

HIDDEN = 2048
STREAMS = 4
ROW_VALUES = HIDDEN * STREAMS
MAX_ROWS = 16


def load(path):
	"""Return the values and the SHA-256 of a file; ValueError if it is not valid."""
	limit = MAX_ROWS * ROW_VALUES * 4
	with open(path, "rb") as file:
		data = file.read(limit + 1)
	if not data or len(data) > limit or len(data) % (ROW_VALUES * 4):
		raise ValueError(f"{path}: expected 1 to {MAX_ROWS} rows of {ROW_VALUES * 4} bytes")
	values = array.array("f")
	values.frombytes(data)
	if not all(map(math.isfinite, values)):
		raise ValueError(f"{path}: non-finite value")
	return values, hashlib.sha256(data).hexdigest()


def metrics(reference, candidate):
	"""Return the error metrics; normalized is the L2 error over the L2 reference."""
	errors = [abs(a - b) for a, b in zip(reference, candidate)]
	squares = math.fsum(error * error for error in errors)
	power = math.fsum(value * value for value in reference)
	if not power:
		raise ValueError("a compared part of the reference is all zero")
	largest = max(errors)
	return {
		"max_abs": largest,
		"rms": math.sqrt(squares / len(errors)),
		"normalized": math.sqrt(squares / power),
		"peak": max(map(abs, reference)),
		"differing": sum(error != 0 for error in errors),
		"at": errors.index(largest),
	}


def show(label, result):
	"""Print one line of metrics."""
	print(f"{label} max_abs={result['max_abs']:.9g} rms={result['rms']:.9g} "
	      f"normalized={result['normalized']:.9g} peak={result['peak']:.9g} "
	      f"differing={result['differing']}")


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
	parser.add_argument("reference", help="output of snr-block-reference")
	parser.add_argument("candidate", help="output of snr-block-client or snr-ple-verify")
	parser.add_argument("--base", nargs=2, metavar=("REFERENCE_INPUT", "CANDIDATE_INPUT"),
			    help="input streams of the module on each side")
	parser.add_argument("--max-abs", type=limit_value, help="limit for every value")
	parser.add_argument("--max-normalized", type=limit_value,
			    help="limit for every stream of every row")
	parser.add_argument("--max-change", type=limit_value,
			    help="with --base: normalized limit for the change of every stream")
	parser.add_argument("--reason", help="why these limits are right; printed with the verdict")
	options = parser.parse_args()
	limited = any(limit is not None for limit in
		      (options.max_abs, options.max_normalized, options.max_change))
	if limited != bool(options.reason and options.reason.strip()):
		parser.error("limits and --reason go together")
	if options.max_change is not None and options.base is None:
		parser.error("--max-change needs --base")
	return options


def load_change(path, values):
	"""Return values minus the input streams of a file, in double precision."""
	base, digest = load(path)
	if len(base) != len(values):
		raise ValueError(f"{path}: not the same number of rows as the output")
	return [value - start for value, start in zip(values, base)], digest


def compare_changes(options, reference, candidate):
	"""Print the metrics of the change of each stream; return the worst normalized one."""
	reference_change, reference_hash = load_change(options.base[0], reference)
	candidate_change, candidate_hash = load_change(options.base[1], candidate)
	print(f"reference input sha256={reference_hash}")
	print(f"candidate input sha256={candidate_hash}")

	worst = 0.0
	for first in range(0, len(reference), HIDDEN):
		part = metrics(reference_change[first:first + HIDDEN],
			       candidate_change[first:first + HIDDEN])
		show(f"change row={first // ROW_VALUES} stream={first % ROW_VALUES // HIDDEN}", part)
		worst = max(worst, part["normalized"])
	print(f"worst_change_normalized={worst:.9g}")
	return worst


def compare(options):
	"""Print the metrics and the verdict; return the exit status."""
	if os.path.samefile(options.reference, options.candidate):
		raise ValueError("the two paths are the same file")
	reference, reference_hash = load(options.reference)
	candidate, candidate_hash = load(options.candidate)
	if len(reference) != len(candidate):
		raise ValueError("the files do not have the same number of rows")

	rows = len(reference) // ROW_VALUES
	print(f"reference sha256={reference_hash}")
	print(f"candidate sha256={candidate_hash}")
	total = metrics(reference, candidate)
	show(f"all rows={rows}", total)

	# A whole-file norm could hide one bad stream, so the limit applies to each.

	worst = 0.0
	for row in range(rows):
		start = row * ROW_VALUES
		end = start + ROW_VALUES
		result = metrics(reference[start:end], candidate[start:end])
		show(f"row={row}", result)
		print(f"row={row} max_abs_at stream={result['at'] // HIDDEN} "
		      f"index={result['at'] % HIDDEN}")
		for stream in range(STREAMS):
			first = start + stream * HIDDEN
			part = metrics(reference[first:first + HIDDEN], candidate[first:first + HIDDEN])
			show(f"row={row} stream={stream}", part)
			worst = max(worst, part["normalized"])
	print(f"worst_stream_normalized={worst:.9g}")
	change = compare_changes(options, reference, candidate) if options.base else 0.0

	if options.reason is None:
		print("verdict=NONE (no limit given)")
		return 3
	passed = (options.max_abs is None or total["max_abs"] <= options.max_abs) and \
		 (options.max_normalized is None or worst <= options.max_normalized) and \
		 (options.max_change is None or change <= options.max_change)
	print(f"limits max_abs={options.max_abs} max_normalized={options.max_normalized} "
	      f"max_change={options.max_change} reason={options.reason}")
	print(f"verdict={'WITHIN_LIMITS' if passed else 'OUTSIDE_LIMITS'}")
	return 0 if passed else 1


def main():
	"""Run the comparison; report an invalid file with status 2."""
	options = parse_options()
	try:
		return compare(options)
	except (OSError, ValueError) as error:
		print(f"compare_block: {error}", file=sys.stderr)
		return 2


if __name__ == "__main__":
	raise SystemExit(main())
