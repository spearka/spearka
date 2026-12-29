#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Test of check_generation.py on synthetic files. Usage: check_generation_test.py [CHECKER]"""

import array
import math
import os
import subprocess
import sys
import tempfile
import unittest

CHECKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "check_generation.py")
VOCABULARY = 1000

# Distinctive IDs, so that finding one in the output means that it was printed.

PROMPT = (701, 702, 703)
GENERATED = (811, 822, 833)


def rows_for(prompt, generated):
	"""Return logits whose largest value selects each generated token."""
	rows = [[-1.0] * VOCABULARY for _ in range(len(prompt) + len(generated) - 1)]
	for index, token in enumerate(generated):
		rows[len(prompt) - 1 + index][token] = 2.5
	return rows


def token_lines(prompt, generated, stop="max_tokens"):
	"""Return the content of a token file."""
	lines = [f"prompt {token}" for token in prompt]
	lines += [f"generated {token}" for token in generated]
	return "\n".join([*lines, f"stop {stop}"]) + "\n"


class CheckGeneration(unittest.TestCase):
	"""Runs the program as the operator does."""

	def run_checker(self, tokens, rows, cut=0):
		"""Run the checker on the given content; cut removes bytes from the logits."""
		data = b"".join(array.array("f", row).tobytes() for row in rows)
		with tempfile.TemporaryDirectory() as directory:
			tokens_path = os.path.join(directory, "tokens")
			logits_path = os.path.join(directory, "logits")
			with open(tokens_path, "w", encoding="ascii") as output:
				output.write(tokens)
			with open(logits_path, "wb") as output:
				output.write(data[:len(data) - cut])
			result = subprocess.run([sys.executable, "-I", CHECKER, tokens_path, logits_path,
						 "--vocabulary", str(VOCABULARY)],
						capture_output=True, text=True, timeout=60)

		# The digest is hexadecimal and may hold the digits of an ID by chance.

		shown = " ".join(word for word in (result.stdout + result.stderr).split()
				 if not word.startswith("logits_sha256="))
		for token in PROMPT + GENERATED:
			self.assertNotIn(str(token), shown)
		return result

	def refuse(self, message, tokens, rows, cut=0):
		"""Expect a failure with a message, and no verdict on stdout."""
		result = self.run_checker(tokens, rows, cut)
		self.assertEqual(result.returncode, 1, result.stderr)
		self.assertIn(message, result.stderr)
		self.assertEqual(result.stdout, "")

	def test_consistent(self):
		"""A consistent generation passes, with its counts and the stated limit."""
		for stop in ("eog", "max_tokens", "context"):
			result = self.run_checker(token_lines(PROMPT, GENERATED, stop),
						  rows_for(PROMPT, GENERATED))
			self.assertEqual(result.returncode, 0, result.stderr)
			self.assertIn(f"prompt_tokens=3 generated_tokens=3 rows=5 values=5000 stop={stop}",
				      result.stdout)
			self.assertIn("not an independent model oracle", result.stdout)

	def test_wrong_choice(self):
		"""One wrong token fails, the first and the last included."""
		for index in range(len(GENERATED)):
			rows = rows_for(PROMPT, GENERATED)
			rows[len(PROMPT) - 1 + index][5] = 3.0
			self.refuse(f"generated token {index + 1} is not the largest",
				    token_lines(PROMPT, GENERATED), rows)

	def test_tie(self):
		"""On a tie, only the lowest index is the greedy choice."""
		rows = rows_for(PROMPT, GENERATED)
		rows[2][GENERATED[0] + 1] = 2.5
		self.assertEqual(self.run_checker(token_lines(PROMPT, GENERATED), rows).returncode, 0)
		rows[2][GENERATED[0] - 1] = 2.5
		self.refuse("generated token 1", token_lines(PROMPT, GENERATED), rows)

	def test_not_finite(self):
		"""A non-finite value fails in any row, those of the prompt included."""
		for value in (math.nan, math.inf, -math.inf):
			for index in (0, 4):
				rows = rows_for(PROMPT, GENERATED)
				rows[index][7] = value
				self.refuse(f"non-finite value in row {index + 1}",
					    token_lines(PROMPT, GENERATED), rows)

	def test_size(self):
		"""The rows must be exactly those of the decoded tokens."""
		rows = rows_for(PROMPT, GENERATED)
		tokens = token_lines(PROMPT, GENERATED)
		self.refuse("expected 5 rows", tokens, rows, cut=4)
		self.refuse("expected 5 rows", tokens, rows[1:])
		self.refuse("expected 5 rows", tokens, rows + rows[:1])

	def test_token_file(self):
		"""A malformed token file fails without quoting its content."""
		rows = rows_for(PROMPT, GENERATED)
		good = token_lines(PROMPT, GENERATED)
		for message, tokens in (
				("malformed token file", good[:-1]),
				("stop reason", good.replace("max_tokens", "other")),
				("stop reason", good.replace("stop max_tokens\n", "")),
				("malformed line 2", good.replace("prompt 702", "prompt -702")),
				("line 4: token outside", good.replace("811", "8110")),
				("prompt token after", token_lines((), GENERATED[:1]).replace(
					"stop", "prompt 701\nstop")),
				("needs prompt and generated", token_lines(PROMPT, ())),
				("needs prompt and generated", token_lines((), GENERATED))):
			self.refuse(message, tokens, rows)


if __name__ == "__main__":
	if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
		CHECKER = sys.argv.pop(1)
	unittest.main()
