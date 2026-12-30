#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Check what snr-generate-reference refuses, without a model. It compares no result."""

import os
import subprocess
import sys
import tempfile

TIMEOUT = 30


def require(condition, message):
	"""Raise ValueError when a check fails; unlike assert, also under python -O."""
	if not condition:
		raise ValueError(message)


def check(program, directory):
	"""Run every refused command line; none may leave a file."""
	prompt = os.path.join(directory, "prompt.txt")
	broken = os.path.join(directory, "broken.gguf")
	results = os.path.join(directory, "results")
	output = os.path.join(results, "tokens.txt")
	os.mkdir(results)
	for path in (prompt, broken):
		with open(path, "w", encoding="utf-8") as file:
			file.write("synthetic")

	limits = ["--max-new-tokens", "2", "--context", "16"]
	common = ["--prompt-file", prompt, "--sampling", "greedy", *limits]
	valid = ["--model", broken, *common, "--output-tokens", output]
	for name, arguments, reason in (
			("no option", [], "--model is required"),
			("no model", valid[2:], "--model is required"),
			("no output", ["--model", broken, *common], "at least one output"),
			("no sampling", ["--model", broken, "--prompt-file", prompt, *limits,
					 "--output-tokens", output], "are required"),
			("two models", [*valid, "--model", broken], "invalid or repeated option"),
			("seed with greedy", [*valid, "--seed", "1"], "temperature and seed need harness sampling"),
			("temperature with greedy", [*valid, "--temperature", "0.25"],
			 "temperature and seed need harness sampling"),
			("missing harness temperature", ["--model", broken, "--prompt-file", prompt,
			 "--sampling", "harness", *limits, "--output-tokens", output],
			 "harness sampling needs a temperature"),
			("invalid harness seed", ["--model", broken, "--prompt-file", prompt,
			 "--sampling", "harness", "--temperature", "0.25", "--seed", "-1", *limits,
			 "--output-tokens", output], "seed must be an unsigned 32-bit integer"),
			("threads", [*valid, "--threads", "9"], "outside permitted range"),
			("context", [*valid, "--context", "16"], "repeated option"),
			("missing value", [*valid, "--threads"], "missing value"),
			("existing output", [*valid, "--output-text", prompt], "an output exists"),
			("invalid model", valid, "cannot load the model")):
		result = subprocess.run([program, *arguments], stdin=subprocess.DEVNULL,
					capture_output=True, text=True, timeout=TIMEOUT,
					env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
		require(result.returncode == 1, f"{name}: status {result.returncode}: {result.stderr}")
		require(reason in result.stderr, f"{name}: wrong reason: {result.stderr}")
		require(not os.listdir(results), f"{name}: a file was left")
	with open(prompt, encoding="utf-8") as file:
		require(file.read() == "synthetic", "an existing file changed")


def main():
	"""Run the checks; return 0 only if every one passes."""
	if len(sys.argv) != 2:
		print(f"usage: {sys.argv[0]} SNR_GENERATE_REFERENCE", file=sys.stderr)
		return 2
	try:
		with tempfile.TemporaryDirectory(prefix="snr-reference-test-") as directory:
			check(os.path.abspath(sys.argv[1]), directory)
	except (OSError, ValueError, subprocess.SubprocessError) as error:
		print(f"FAIL: {error}", file=sys.stderr)
		return 1
	print("PASS: refused options only, no model was run")
	return 0


if __name__ == "__main__":
	sys.exit(main())
