#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Tiny deterministic Q8_0 GGUF (weights are synthetic, not Qwen weights)."""
import pathlib
import socket
import struct
import subprocess
import sys
import tempfile
import time

server, client = sys.argv[1:3]


def text(value):
    b = value.encode()
    return struct.pack("<Q", len(b)) + b


def kv_string(key, value):
    return text(key) + struct.pack("<I", 8) + text(value)


def kv_u32(key, value):
    return text(key) + struct.pack("<II", 4, value)


def write_gguf(path, names, first, split_count=1, split_id=0):
    fields = []
    if first:
        fields = [kv_string("general.architecture", "qwen4exp"),
                  kv_u32("qwen4exp.embedding_length", 2048)]
    if split_count > 1:
        fields += [kv_u32("split.count", split_count), kv_u32("split.no", split_id),
                   kv_u32("split.tensors.count", 3)]
    details = b""
    data = bytearray()
    for index, (name, width, height) in enumerate(names):
        data.extend(b"\0" * (-len(data) % 32))
        details += text(name) + struct.pack("<IQQIQ", 2, width, height, 8, len(data))
        # Q8_0: 16-bit scale, then 32 signed quantized values.
        row = b"".join(struct.pack("<e", 0.001 * (index + 1)) +
                       bytes((i * 7 + j * 11) % 31 for i in range(32))
                       for j in range(width // 32))
        data.extend(row * height)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(names), len(fields)) + b"".join(fields) + details
    path.write_bytes(header + b"\0" * (-len(header) % 32) + data)


def check(cmd, ok=True):
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    print(proc.stdout.strip(), proc.stderr.strip())
    assert (proc.returncode == 0) == ok, (proc.returncode, cmd)


def open_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def reject(port, opcode, size, body=b""):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(struct.pack(">IIIIQ", 0x534e5231, 1, opcode, size, 1) + body)
        s.shutdown(socket.SHUT_WR)
        try:
            assert s.recv(1) == b"", "invalid frame unexpectedly answered"
        except ConnectionResetError:
            pass  # rejected before reading full body; TCP reset is valid


with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp)
    names = [("blk.0.ffn_gate_shexp.weight", 2048, 512),
             ("blk.0.ffn_up_shexp.weight", 2048, 512),
             ("blk.0.ffn_down_shexp.weight", 512, 2048)]
    shards = [root / f"shard{i}.gguf" for i in range(3)]
    write_gguf(shards[0], [], True, 3, 0)
    write_gguf(shards[1], names[:1], False, 3, 1)
    write_gguf(shards[2], names[1:], False, 3, 2)
    args = [part for p in shards for part in ("--shard", str(p))]
    check([server, *args, "--mode", "self-test"])
    check([server, *args[2:], "--mode", "self-test"], False)
    check([server, *args[:2], *args[4:], *args[2:4], "--mode", "self-test"], False)
    short = root / "short.gguf"
    short.write_bytes(shards[2].read_bytes()[:-100])
    check([server, *args[:4], "--shard", str(short), "--mode", "self-test"], False)
    bad = root / "badshape.gguf"
    write_gguf(bad, [("blk.0.ffn_gate_shexp.weight", 1024, 512), *names[1:]], True)
    check([server, "--shard", str(bad), "--mode", "self-test"], False)
    port = open_port()
    worker = subprocess.Popen([server, *args, "--verify", "--port", str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                if worker.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("worker did not start")
                time.sleep(0.05)
        reject(port, 99, 0)
        reject(port, 2, 4, b"\0"*4)
        reject(port, 2, 8196)
        reject(port, 2, 8192, struct.pack(">f", float("nan")) + b"\0"*8188)
        check([client, "--port", str(port), "--rounds", "5", "--verify"])
    finally:
        worker.terminate()
        worker.wait(timeout=5)
        print(worker.stderr.read())

    left, right = socket.socketpair()
    stream_worker = subprocess.Popen([server, *args, "--verify", "--stdio"],
                                     stdin=right, stdout=right, stderr=subprocess.PIPE)
    right.close()
    stream_client = subprocess.Popen([client, "--stdio", "--rounds", "5", "--verify"],
                                     stdin=left, stdout=left, stderr=subprocess.PIPE)
    left.close()
    try:
        _, report = stream_client.communicate(timeout=20)
        assert stream_client.returncode == 0, report
        assert b"verified=1" in report, report
        _, report = stream_worker.communicate(timeout=20)
        assert stream_worker.returncode == 0, report
    finally:
        for child in (stream_client, stream_worker):
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    bad_stream = subprocess.run([server, *args, "--stdio"],
                                input=b"SNR1", capture_output=True, timeout=20)
    assert bad_stream.returncode != 0
    assert not bad_stream.stdout, "error text corrupted the binary stream"
