#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Local RAG endpoint. Model computation belongs to the native GGUF worker.

The preceding embedding endpoint contract is kept, not its server or inference
mechanism. One private child per loaded model keeps the weights in memory.
"""
import argparse
import atexit
import json
import os
from pathlib import Path
import signal
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

MAX_BODY = 16 * 1024 * 1024


class Encoder:
    def __init__(self, binary, model, window, threads):
        self.args = [binary, str(model), str(window), str(threads)]
        self.lock = Lock()
        self.proc = None
        self.context = window

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.close()
        self.proc = subprocess.Popen(self.args, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True,
                                     encoding="utf-8", bufsize=1)
        ready = json.loads(self.proc.stdout.readline())
        if not ready.get("ready") or ready.get("dimension", 0) <= 0:
            self.close()
            raise RuntimeError("native encoder failed to initialize")
        self.context = int(ready["context"])

    def call(self, request):
        with self.lock:
            try:
                self.start()
                self.proc.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
                self.proc.stdin.flush()
                result = json.loads(self.proc.stdout.readline())
                if "error" in result:
                    raise ValueError("native encoder rejected input")
                return result
            except (BrokenPipeError, OSError, json.JSONDecodeError):
                self.close()
                raise RuntimeError("native encoder unavailable") from None

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        proc.stdin.close()
        proc.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--preload", default="")
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 4))
    args = parser.parse_args()
    config = json.loads(Path(args.manifest).read_text())["embedding"]
    model_dir = Path(args.models).resolve()
    window = int(config["endpoint"]["ctx_size"]) // int(config["endpoint"].get("parallel", 1))
    models = {}
    for spec in config["models"]:
        path = (model_dir / spec["file"]).resolve()
        if path.is_relative_to(model_dir) and path.is_file():
            models[spec["name"]] = Encoder(args.encoder, path, window, args.threads)
    if not models:
        raise SystemExit("No manifest embedding model exists locally")
    default = args.preload or next(iter(models))
    if default not in models:
        raise SystemExit("Configured preload model is not available")

    def cleanup():
        for encoder in models.values():
            encoder.close()

    atexit.register(cleanup)
    if args.preload:
        models[default].start()

    class Handler(BaseHTTPRequestHandler):
        def answer(self, status, value):
            data = json.dumps(value, ensure_ascii=True, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *values):
            # Never log payloads or model input.
            return

        def do_GET(self):
            if self.path == "/health":
                return self.answer(200, {"status":"ok","native_embedding":True})
            if self.path in ("/models", "/v1/models"):
                return self.answer(200, {"object":"list","data":[{"id":name,"object":"model"}
                                                              for name in models]})
            if self.path == "/props":
                return self.answer(200, {"default_generation_settings":{"n_ctx":models[default].context}})
            self.answer(404, {"error":"unknown embedding route"})

        def do_POST(self):
            try:
                count = int(self.headers.get("Content-Length", "0"))
                if count < 1 or count > MAX_BODY:
                    return self.answer(413, {"error":"invalid request size"})
                body = json.loads(self.rfile.read(count))
                if not isinstance(body, dict):
                    raise ValueError()
                name = body.get("model", default)
                encoder = models.get(name)
                if encoder is None:
                    return self.answer(404, {"error":"embedding model unavailable"})
                if self.path == "/tokenize":
                    request = {"op":"tokenize","content":body["content"]}
                elif self.path == "/detokenize":
                    request = {"op":"detokenize","tokens":body["tokens"]}
                elif self.path in ("/embeddings", "/v1/embeddings"):
                    texts = body["input"]
                    if isinstance(texts, str):
                        texts = [texts]
                    if (not isinstance(texts, list) or not texts or
                            any(not isinstance(text, str) for text in texts) or
                            body.get("encoding_format", "float") != "float"):
                        raise ValueError()
                    request = {"op":"embed","input":texts}
                else:
                    return self.answer(404, {"error":"unknown embedding route"})
                result = encoder.call(request)
                if request["op"] == "embed":
                    result.update({"model":name,"object":"list"})
                self.answer(200, result)
            except (KeyError, ValueError, TypeError):
                self.answer(400, {"error":"invalid embedding request"})
            except (RuntimeError, OSError):
                self.answer(503, {"error":"native embedding worker unavailable"})

    def terminate(_sig, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        cleanup()


if __name__ == "__main__":
    main()
