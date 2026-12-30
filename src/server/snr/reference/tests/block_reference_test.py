#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Negative tests of the optional block-0 CUDA reference, with no model or GPU."""

import os
import pathlib
import subprocess
import sys
import tempfile


def check(program, directory):
	"""Refuse malformed options or a nonexistent device before publishing output."""
	root = pathlib.Path(directory)
	model = root / "broken.gguf"
	rows = root / "rows.f32"
	output = root / "capture.f32"
	model.write_bytes(b"synthetic")
	rows.write_bytes(bytes(2048 * 4))
	base = ["--model", str(model), "--input-f32", str(rows), "--output-f32", str(output)]
	ple = ["--model", str(model), "--ple-before-f32", str(root / "before.f32"),
	       "--ple-after-f32", str(root / "after.f32")]
	for name, args, reason in (
			("missing value", [*base, "--cuda-block0"], "missing option value"),
			("invalid number", [*base, "--cuda-block0", "GPU"], "requires one device"),
			("out of range", [*base, "--cuda-block0", "64"], "requires one device"),
			("duplicate", [*base, "--cuda-block0", "0", "--cuda-block0", "1"],
			 "requires one device"),
			("PLE", [*ple, "--cuda-block0", "0"], "limited to block-0 embeddings"),
			("unavailable device", [*base, "--cuda-block0", "63"], "no dedicated CUDA device")):
		result = subprocess.run([program, *args], stdin=subprocess.DEVNULL,
					capture_output=True, text=True, timeout=20,
					env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
		if result.returncode != 1 or reason not in result.stderr:
			raise ValueError(f"{name}: unexpected status/reason: {result.returncode}: {result.stderr}")
		if set(root.iterdir()) != {model, rows}:
			raise ValueError(f"{name}: a file was left")
	print("PASS: CUDA block-0 reference refused incompatible options and unavailable device")


def main():
	"""Return success only if every refused case leaves no capture."""
	if len(sys.argv) != 2:
		return 2
	try:
		with tempfile.TemporaryDirectory(prefix="snr-block-reference-test-") as directory:
			check(os.path.abspath(sys.argv[1]), directory)
	except (OSError, ValueError, subprocess.SubprocessError) as error:
		print(f"FAIL: {error}", file=sys.stderr)
		return 1
	return 0


if __name__ == "__main__":
	sys.exit(main())
