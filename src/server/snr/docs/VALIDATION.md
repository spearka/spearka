# SNR V0.1 validation record — 2026-12-27

## Scope

Initial validation was performed in a Linux x86-64 test environment rather than on the target inference host. No CUDA device or toolkit was available for runtime testing in that environment. Target deployment and GPU validation were pending at this stage.

## Build

- Linux 6.18.64; x86-64 Intel Xeon Platinum 8573C (host CPU reported by /proc/cpuinfo).
- GCC C++ 14.2.0; CMake 3.31.6; GGML 1.3.0 upstream source.
- GGML revision 1b7fc2e968acd728a254926a97e673ce375e0942; archive SHA-256 599f23a93a771419598462322a404708e2d41a243600f31dca6fd79bb43d7c5a. Master archive used in build compared with unpacked pinned revision via diff -qr (no differences).
- Release build, GGML_NATIVE=OFF, default 2 CPU threads in server, 1024×1024 F32 synthetic weight matrix, 5 warm-ups.
- Build succeeded. One warning from upstream ggml-backend.h (`-Wshadow`, ggml_backend_graph_copy) was observed.
- Optional CUDA source branch compiled in syntax-only check against upstream headers; no CUDA build/link/run test. CPU-only binary correctly rejected explicit --backend cuda rather than falling back.

## Local CPU loopback benchmark

```text
backend=cpu rounds=100 shape=1024x1024 application_wire_bytes_per_request=8240
max_abs_error=0.000000 mean_ms=0.276447 p50_ms=0.192658 p95_ms=0.667145
PASS: all remote outputs match independent local reference within 1e-3
```

The inputs and weights are constructed from small binary-representable fractions; exact agreement here does not imply equivalence for trained model weights or quantized formats. The client checks every output independently using scalar double-precision arithmetic. Request timing includes application-level send and receive, server compute and the TCP loopback transport; excludes input creation, client reference calculation and warm-ups. These values are not remote network measurements and not LLM tokens/s.

## CTest integration

```text
1/1 Test #1: snr_integration ... Passed
100% tests passed, 0 tests failed out of 1
PASS: 10 malformed/replayed frame cases rejected; server remains functional
```

Positive numerical checks on both sides of negative tests. Rejection cases: incorrect magic, version, zero request ID, unsupported opcode, oversized payload, wrong tensor length, NaN, infinity, truncated body, repeated request ID. No customer data, no tokenizer and no prompts.

## Pending target work

1. Use an approved target shell in a dedicated worktree.
2. Run scripts/probe-reds.sh and choose a permitted reserved GPU. Do not use an occupied inference GPU without permission.
3. Build the identical pinned dependency and repeat CPU and CUDA tests on REDS.
4. Run laptop-to-REDS test via SSH forwarding. Compare RTT, measured bytes, errors and compute times.
5. Validate a real pinned GGUF model and split architecture separately.

This does not establish confidentiality against REDS host operators or reconstructive attacks. No production security guarantee is made.

## SPEARKA split-tree validation — 2026-12-27



The client now lives in src/client/snr, the worker in src/server/snr, and the shared interface in src/include/common/snr. The split standalone build and client-only build passed with pinned GGML 1.3.0. A minimal CMake parent configured in C++11 successfully registered both SNR targets and the integration test.



On the development laptop, the standalone SNR build passed using the existing llama.cpp-next/ggml checkout at be4a6a63eb2b848e19c277bdcf2bd399e8af76d9 (GGML 0.15.2; GCC 13.3.0, CMake 3.28.3). CTest passed 1/1: max abs error 0, all 10 malformed/replayed frame cases rejected; measured loopback p50 0.129307 ms and 0.103297 ms in the two ten-request test runs. These are CPU synthetic graph measurements, not LLM token rates.



The full SPEARKA CMake configure stopped before SNR because the environment lacks the existing libcurl pkg-config dependency. No packages or services were changed. CUDA and inference on the remote GPU host remain unvalidated.
