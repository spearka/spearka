#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Opt-in live worker benchmark: independent synthetic SNBK rows, no user data."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import pathlib
import random
import struct
import subprocess
import threading
import time

HEADER = struct.Struct(">IIIIQII")
ROW = struct.Struct(">8192f")
MAGIC, VERSION, RESPONSE = 0x534e424b, 11, 0x80000000


class Connection:
    def __init__(self, root):
        config = (root / "worker.args").read_text().splitlines()
        exclude = {"--decode-batch", "--batch-wait-us", "--max-sessions", "--initial-context"}
        args = [item for key, val in zip(config[::2], config[1::2])
                if key not in exclude for item in (key, val)]
        self.proc = subprocess.Popen(
            [str(root / "snr-block-server"), "--connect", str(root / "worker.sock"), *args],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ident = 0
        self.pos = 0
        caps = self.exchange(1, 0, 0, b"")
        assert struct.unpack(">6I", caps)[:5] == (0x51424c3a, 40, 2048, 512, 2)

    def exchange(self, op, layer, pos, data):
        self.ident += 1
        self.proc.stdin.write(HEADER.pack(MAGIC, VERSION, op, len(data), self.ident, layer, pos) + data)
        self.proc.stdin.flush()
        h = self.proc.stdout.read(HEADER.size)
        assert len(h) == HEADER.size, f"unexpected EOF {self.ident}"
        magic, version, reply, size, ident, rlayer, rpos = HEADER.unpack(h)
        assert (magic, version, reply, ident, rlayer, rpos) == (MAGIC, VERSION, op | RESPONSE, self.ident, layer, pos)
        body = self.proc.stdout.read(size)
        assert len(body) == size
        return body

    def row(self, data):
        out = self.exchange(6, 1, self.pos, data)
        self.pos += 1
        assert len(out) == ROW.size
        return out

    def checkpoint(self):
        assert self.exchange(4, 1, self.pos, b"") == b""

    def restore(self, pos):
        assert self.exchange(5, 1, pos, b"") == b""
        self.pos = pos

    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait(timeout=30) == 0

def run(root, users, steps, out):
    barrier = threading.Barrier(users)
    def client(tag):
        conn = Connection(root)
        gen = random.Random(602100 + tag)
        inputs = [ROW.pack(*(gen.uniform(-0.1, 0.1) for _ in range(8192))) for _ in range(steps)]
        rows = []
        try:
            barrier.wait(timeout=60)
            start = time.monotonic()
            for i, data in enumerate(inputs):
                barrier.wait(timeout=30)
                rows.append(conn.row(data))
                if i == 3:
                    conn.checkpoint()
            end = time.monotonic()
            conn.restore(4)
            barrier.wait(timeout=30)
            replay = conn.row(inputs[4])
            assert all(math.isfinite(x) for row in rows for x in ROW.unpack(row))
            (out / f"{users}-{tag}.bin").write_bytes(b"".join(rows) + replay)
            return dict(tag=tag, start=start, end=end, replay_equal=replay == rows[4],
                        sha=hashlib.sha256(b"".join(rows)).hexdigest())
        finally:
            conn.close()
    with concurrent.futures.ThreadPoolExecutor(max_workers=users) as pool:
        arrivals = list(pool.map(client, range(users)))
    elapsed = max(x["end"] for x in arrivals) - min(x["start"] for x in arrivals)
    return dict(users=users, rows=steps*users, seconds=elapsed,
                rows_per_second=steps*users/elapsed, sessions=arrivals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--reference", type=pathlib.Path, help="compare all rows to a previous FIFO run")
    args = parser.parse_args()
    assert args.steps >= 5
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for users in (2, 3):
        result = run(args.worker_dir, users, args.steps, args.output)
        print(json.dumps(result), flush=True)
        (args.output / f"{users}.json").write_text(json.dumps(result, indent=2))
    if args.reference:
        for path in sorted(args.output.glob("*.bin")):
            if path.read_bytes() != (args.reference / path.name).read_bytes():
                raise ValueError(f"non-identical output: {path.name}")
            print("EXACT", path.name, flush=True)
