#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Check the live harness arguments without launching SSH or loading a model."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from unittest import TestCase, main
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import snr_ssh


class GroupedTransport(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.local = str(root / "local.gguf")
        Path(self.local).touch()
        self.args = ["snr_ssh.py", "--mode", "generate", "--host", "user@worker",
                     "--worker", "/remote/worker", "--shard", "/remote/shard",
                     "--client", "/local/client", "--client-package", self.local,
                     "--head-package", self.local, "--ple-package", self.local,
                     "--context", "8192", "--prefill-batch", "128", "--sampling", "greedy",
                     "--session", str(root / "session"), "--session-requests", "-",
                     "--max-new-tokens", "16", "--checkpoints", "--remote-hc-dir", "/remote/hc"]

    def parse(self, *args, blocks=40):
        # ModelInference passes 40 HC paths but no explicit block count.
        with patch.object(sys, "argv", self.args + ["--hc-package", self.local] * blocks + list(args)):
            return snr_ssh.parse_options()

    def test_inferred_count_and_local_only_arguments(self):
        for version, args in (("8", []), ("9", ["--local-block", self.local]),
                              ("10", ["--local-block", self.local, "--speculative"])):
            worker, client = [], []
            options = self.parse(*args)
            with patch.object(snr_ssh, "relay") as relay:
                snr_ssh.run_session(options, worker, client)
                self.assertTrue(relay.call_args.kwargs["live"])
            self.assertEqual(worker[worker.index("--blocks") + 1], "40")
            self.assertEqual(worker[worker.index("--protocol") + 1], version)
            self.assertNotIn(self.local, worker)
            self.assertEqual("--speculative" in client, version == "10")

    def test_long_session_limits(self):
        pos = self.args.index("--context") + 1
        self.args[pos] = "1048576"
        self.assertEqual(self.parse("--local-block", self.local).context, 1048576)
        with contextlib.redirect_stderr(io.StringIO()):
            self.args[pos] = "1048577"
            with self.assertRaises(SystemExit):
                self.parse()
            self.args[pos] = "8193"
            del self.args[self.args.index("--remote-hc-dir"):]
            self.args.remove("--checkpoints")
            self.args[self.args.index("--prefill-batch") + 1] = "8"
            with self.assertRaises(SystemExit):
                self.parse()

    def test_vectorized_wide_prefill(self):
        self.args[self.args.index("--prefill-batch") + 1] = "512"
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.parse("--local-block", self.local)
            with self.assertRaises(SystemExit):
                self.parse("--vectorized-prefill")
        options = self.parse("--local-block", self.local, "--vectorized-prefill")
        worker, client = [], []
        with patch.object(snr_ssh, "relay"):
            snr_ssh.run_session(options, worker, client)
        self.assertEqual(worker[worker.index("--protocol") + 1], "11")
        self.assertEqual(client[client.index("--prefill-batch") + 1], "512")
        self.assertIn("--vectorized-prefill", worker)
        self.assertIn("--vectorized-prefill", client)
        self.assertNotIn(self.local, worker)
        self.args[self.args.index("--prefill-batch") + 1] = "128"
        worker, client = [], []
        with patch.object(snr_ssh, "relay"):
            snr_ssh.run_session(self.parse("--local-block", self.local, "--vectorized-prefill"), worker, client)
        self.assertEqual(worker[worker.index("--protocol") + 1], "11")
        self.args[self.args.index("--prefill-batch") + 1] = "513"
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--local-block", self.local, "--vectorized-prefill")

    def test_incompatible_requests(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.parse(blocks=39)
            with self.assertRaises(SystemExit):
                self.parse("--speculative")
            with self.assertRaises(SystemExit):
                self.parse("--local-block", self.local, "--speculative", "--vectorized-prefill")


if __name__ == "__main__":
    main()
