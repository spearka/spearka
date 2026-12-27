#!/usr/bin/env python3
"""Loopback integration and malformed-frame rejection; synthetic inputs only."""
import math
import socket
import struct
import subprocess
import sys
import time

SERVER, CLIENT = sys.argv[1:3]
MAGIC = 0x534e5230

def frame(op, size, ident=1, magic=MAGIC, version=1):
    return struct.pack("!IIIIQ", magic, version, op, size, ident)

def connexion():
    return socket.create_connection(("127.0.0.1", port), timeout=1)

def expect_rejected(data, shutdown=False):
    with connexion() as s:
        s.sendall(data)
        if shutdown:
            s.shutdown(socket.SHUT_WR)
        try:
            result = s.recv(1)
            assert result == b"", f"unexpected response: {result.hex()}"
        except ConnectionResetError:
            pass

with socket.socket() as temp:
    temp.bind(("127.0.0.1", 0))
    port = temp.getsockname()[1]
proc = subprocess.Popen([SERVER, "--port", str(port)], stderr=subprocess.PIPE, text=True)
try:
    for _ in range(100):
        try:
            with connexion():
                break
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError("server terminated early")
            time.sleep(.05)
    else:
        raise RuntimeError("server did not start")
    subprocess.run([CLIENT, "--port", str(port), "--rounds", "10"], check=True)
    expect_rejected(frame(1, 0, magic=0))
    expect_rejected(frame(1, 0, version=2))
    expect_rejected(frame(1, 0, ident=0))
    expect_rejected(frame(99, 0))
    expect_rejected(frame(2, 4097))
    expect_rejected(frame(2, 4))
    expect_rejected(frame(2, 4096) + struct.pack("!f", math.nan) + bytes(4092))
    expect_rejected(frame(2, 4096) + struct.pack("!f", math.inf) + bytes(4092))
    expect_rejected(frame(2, 4096) + bytes(16), shutdown=True)
    with connexion() as s:
        s.sendall(frame(1, 0))
        response = b""
        while len(response) < 40:
            chunk = s.recv(40-len(response))
            assert chunk
            response += chunk
        s.sendall(frame(1, 0))
        assert s.recv(1) == b""
    # Confirm server is still functional after malformed traffic.
    subprocess.run([CLIENT, "--port", str(port), "--rounds", "10"], check=True)
    print("PASS: 10 malformed/replayed frame cases rejected; server remains functional")
finally:
    proc.terminate()
    try:
        _, err = proc.communicate(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        _, err = proc.communicate()
    print(err, end="")
