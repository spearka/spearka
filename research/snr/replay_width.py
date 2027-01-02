#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 REDS Institute (HEIG-VD)
"""Replay a saved target while its companions advance. Run on the worker host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/server/snr/tests"))
from shared_decode_batch import Connection, ROW  # noqa: E402


def streams(fifo):
    data, refs = [], []
    for tag in range(3):
        gen = random.Random(602100 + tag)
        data.append([ROW.pack(*(gen.uniform(-0.1, 0.1) for _ in range(8192)))
                     for _ in range(32)])
        raw = (fifo / f"3-{tag}.bin").read_bytes()
        if len(raw) != 33 * ROW.size or raw[-ROW.size:] != raw[4*ROW.size:5*ROW.size]:
            raise ValueError("expected the 32-row FIFO trace and its replay")
        refs.append([raw[i*ROW.size:(i+1)*ROW.size] for i in range(32)])
    return data, refs


def trial(worker, data, refs, target, width):
    left, right = (target + 1) % 3, (target + 2) % 3
    hits = total = 0
    with ExitStack() as stack:
        conns = []
        for _ in range(3):
            conn = Connection(worker)
            stack.callback(conn.close)
            conns.append(conn)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=3))

        def step(tags):
            nonlocal hits, total
            barrier = threading.Barrier(len(tags))

            def send(tag):
                pos = conns[tag].pos
                barrier.wait(timeout=10)
                output = conns[tag].row(data[tag][pos])
                return tag, pos, output

            replies = list(pool.map(send, tags))
            for tag, pos, output in replies:
                total += 1
                hits += output == refs[tag][pos]
            return replies[0][2]

        # Different positions throughout. A checkpoint belongs to the target alone.
        for tag in (left, right, right):
            step([tag])
        original = [target, left, right][:width]
        for _ in range(4):
            step(original)
        conns[target].checkpoint()
        before = [step(original) for _ in range(4)]
        tests = []
        for replay in (1, 2, 3):
            conns[target].restore(4)
            after = [step([target, right, left][:replay]) for _ in range(4)]
            tests.append(dict(width=replay,
                              same_as_first=sum(a == b for a, b in zip(after, before)),
                              same_as_fifo=sum(a == b for a, b in zip(after, refs[target][4:8]))))
        return dict(target=target, prefix_width=width, compared=total, exact=hits, replay=tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path, help="isolated daemon directory")
    parser.add_argument("fifo", type=Path, help="existing synthetic-fifo directory")
    parser.add_argument("--check-log", type=Path, help="check a dedicated daemon log after shutdown")
    args = parser.parse_args()
    if args.check_log:
        counts = re.findall(r"decode batches single=(\d+) dual=(\d+) triple=(\d+)",
                            args.check_log.read_text())
        if counts != [("87", "60", "60")]:
            sys.exit(f"unconfirmed dispatch widths: {counts}")
        return
    if not __debug__:
        sys.exit("run without -O so the SNBK fixture checks all replies")
    data, refs = streams(args.fifo)
    trials = [trial(args.worker.resolve(), data, refs, tag, width)
              for tag in range(3) for width in (1, 2, 3)]
    print(json.dumps(dict(binary_sha256=hashlib.sha256(
        (args.worker / "snr-block-server").read_bytes()).hexdigest(), trials=trials),
        indent=2))


if __name__ == "__main__":
    main()
