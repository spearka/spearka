# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Check the scoring rules without a model."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import bench
from cases import CASES


class ScoringTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def verdict(self, name, answer, edited=None, tools=(), reason="completed"):
        before = dict(CASES[name].files)
        after = {**before, **(edited or {})}
        for path, content in after.items():
            target = self.folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        records = [dict(kind="tool_result", name=t, ok=True) for t in tools]
        records += [dict(kind="raw_turn", text=answer, calls=[]),
                    dict(kind="turn_end", terminal_reason=reason)]
        return bench.score(name, [dict(seconds=1, records=records)], before, after, self.folder)

    def test_answer_is_exact_apart_from_quoting(self):
        self.assertTrue(self.verdict("calc", "`0x40`.")["passed"])
        self.assertFalse(self.verdict("calc", "La valeur est 0x40")["passed"])
        self.assertFalse(self.verdict("calc", "0x40", reason="interrupted")["passed"])

    def test_tool_use_on_a_toolless_case_is_counted(self):
        self.assertEqual(self.verdict("calc", "0x40", tools=["terminal"])["wasted_tools"], 1)
        self.assertEqual(self.verdict("follow", "12500", tools=["read_file"])["wasted_tools"], 0)

    def test_edit_requires_the_exact_change_and_nothing_else(self):
        good = CASES["edit"].edits
        self.assertTrue(self.verdict("edit", "Fait.", good)["passed"])
        self.assertFalse(self.verdict("edit", "Fait.")["passed"])
        self.assertFalse(self.verdict("edit", "Fait.", {**good, "can.conf.orig": "x"})["passed"])
        self.assertFalse(self.verdict("edit", "Fait.", {**good, "extra": "x"})["passed"])

    def test_fix_is_judged_by_the_hidden_check(self):
        source = CASES["fix"].files["ring.c"]
        self.assertTrue(self.verdict(
            "fix", "Corrigé.", {"ring.c": source.replace("> RING_SIZE", ">= RING_SIZE")})["passed"])
        self.assertFalse(self.verdict("fix", "Corrigé.", {"ring.c": source + "\n"})["passed"])

    def test_log_has_the_announced_count(self):
        log = CASES["count"].files["can.log"].splitlines()
        self.assertEqual(sum(line.split()[1] == "ERROR" for line in log),
                         int(CASES["count"].expected))


if __name__ == "__main__":
    unittest.main()
