# SNR PoC 0.2 — real Qwen4 shared-expert FFN

The REDS model inspected on 2026-12-27 is the three-file
Qwen4-35B-A3B-Q8_0 GGUF v3, architecture qwen4exp, 40 blocks,
hidden dimension 2048. Metadata is in shard 1; block 0 shared-expert
gate/up/down are in shard 3. The loader checks ordered split metadata,
declared total tensor count, architecture, selected tensor types and
shapes, duplicate selected names and file bounds. It reads exactly
3 x 1,114,112 bytes of Q8_0 weights; no full-model load. The GGUF parser
is GGML's local trusted-model parser, not an untrusted upload endpoint.
Split metadata is not cryptographic model authentication: use reviewed
local model files.

## Placement

| Step | Where | Real weights / shape |
|---|---|---|
| Synthetic hidden activation | Laptop | F32 2048 |
| Gate and up projections | REDS | blk.0.ffn_gate_shexp.weight and blk.0.ffn_up_shexp.weight, Q8_0 2048 x 512 each |
| SwiGLU: SiLU(gate) * up | Laptop | F32 512 |
| Down projection | REDS | blk.0.ffn_down_shexp.weight, Q8_0 512 x 2048 |
| Returned hidden activation | Laptop | F32 2048 |

This is the shared-expert MLP mathematical subgraph, **not a complete
Qwen4 block**: it omits normalization, residuals, shared-expert gating,
routing and all attention/SSM/PLE/HC operations. No tokenizer, text,
sampling or KV cache is connected yet. No claim of exact llama-server
logits is made. The new QFF1 wire is separate from V0; fixed sizes,
finite values, monotonic request IDs, loopback-only listener. No
arbitrary weights/graph selection over the network. Only in explicit
verification mode is a CPU monolithic reference opcode available.

## Build and validate

From the canonical SPEARKA develop checkout, no worktree:

    cmake -S src/server/snr -B build-snr-ffn -DGGML_SOURCE_DIR="$PWD/llama.cpp-next/ggml" -DCMAKE_BUILD_TYPE=Release
    cmake --build build-snr-ffn -j4
    ctest --test-dir build-snr-ffn --output-on-failure

For GPU add -DSNR_CUDA=ON and use the approved CUDA toolkit. The test
creates a tiny synthetic split GGUF fixture; it tests real Q8_0 graph
execution, reordering/missing/truncated files, wrong shape, malformed
network input and CPU numerical agreement. The client-only target has
no GGML dependency.

On REDS, use a reviewed copy of the develop sources and the existing
local GGML build or a separately built compatible GGML. Pass all ordered
shards explicitly:

    snr-ffn-server --shard /path/model-00001-of-00003.gguf \
      --shard /path/model-00002-of-00003.gguf --shard /path/model-00003-of-00003.gguf \
      --backend cuda --device 0 --mode self-test

For the end-to-end loopback benchmark use --verify --port 39128 instead
of --mode self-test and run snr-ffn-client --port 39128 --rounds 20 --verify.
For laptop-to-REDS use an operator-authorized SSH local forward on port
39128, then run the same client on the laptop. No remote listener is
published. Do not place sensitive activations on command lines or send
production data. The diagnostic --mode gate-up / --mode down and
client --activate are for synthetic inputs only (console/argv exposure).
The server diagnoses rejection without logging frame payloads.

## Observed REDS results, 2026-12-27

- Existing server-side GGML 1.2.0, llama.cpp revision
  489b7443e8611f256bef3bdd0d3344ec4510060d; existing CUDA shared libraries
  linked without rebuilding or altering the active inference services.
- Q8_0 bytes per selected tensor: 1,114,112; total 3,342,336.
- CPU self-test seed 1 vs monolithic CPU: max abs 0, RMS 0.
- CUDA self-test seed 1 vs monolithic CPU: max abs 0.00243413448,
  reference peak 0.462769598, RMS 0.0000880780336.
- CUDA loopback 20 rounds: 22,624 application bytes per split (reference
  traffic excluded), p50 0.093606 ms, p95 0.215185 ms, worst abs
  0.00386498868, worst RMS 0.000346620419. Not a physical laptop-to-REDS
  latency or full-model performance result.
- The comparison tolerances are PoC engineering checks (CPU
  0.0001 + 0.002*peak; CUDA 0.002 + 0.05*peak), not a guarantee for
  arbitrary model states. Existing llama-server processes remained running.

The server test deployment is isolated under
/home/redsroot/spearka/snr-validation-f58a3e7; the previous inference
runtime and its GGUF files remain under /home/redsroot/spear/runtime.
No service restart or server repository rename is part of this test.

## Security / next steps

SSH encrypts transport but numeric activations can contain sensitive
semantic information. This PoC is not cryptographic confidentiality
against the server. Next steps: model/artifact identity hashes,
authenticated sessions, quotas, activation leakage analysis, complete
shared-expert gating and an exact qwen4exp block with state, local
embedding/tokenization and measured real laptop/server RTT.

## Physical diagnostic across laptop and REDS (seed 7)

The actual laptop C++ client computed SwiGLU from 1024 floats returned by the REDS CUDA gate/up stage using the approved SSH command transport. The resulting 512 floats were sent back, and all 2048 CUDA down outputs were retrieved and compared against the monolithic REDS CPU reference: max abs 0.00015556812286376953, peak 2.585866689682007, RMS 0.000009523868750680455 (PASS). Only synthetic activations were used. This diagnostic used discrete SSH commands (the remote stage generated the seed input); it does not measure persistent network RTT. The standard TCP client sends the complete input through QFF1. Both CTest cases passed on the laptop with llama.cpp-next/ggml be4a6a63eb2b848e19c277bdcf2bd399e8af76d9.

## Persistent byte-stream transport (QFF1)

Both endpoints accept `--stdio`. One authenticated SSH session can connect
the client's standard input/output to the server's standard output/input;
a single worker keeps its weights and graph allocated across requests.
No new TCP port is necessary. All diagnostics go to stderr, and the peer
closes on an invalid frame. The former hexadecimal argv diagnostics have
been removed; intermediate values must not appear in shell history or logs.

The client and worker also retain the loopback TCP transport for tests or
an operator-managed SSH forward. Do not expose QFF1 on a public interface.
Use the exact authorized SSH host and strict host-key verification. The
SPEARKA operator command interface currently accepts only isolated quoted
SSH commands, not a duplex stream. The new transport is exercised with
a socketpair in CI; the live SSH test requires operator-side transport.

The SNR standalone build links the same SPEARKA common support library as
the harness. Build the harness common target first, or point
`SNR_COMMON_LIBRARY` at its already-built archive. C++ failures use pending
SPEARKA errors rather than language exceptions.

From an operator's laptop terminal, not as an unrestricted model command:

```sh
python3 src/client/snr/snr_ssh.py --host USER@REDS_HOST \
    --client ./build-snr-ffn/snr-ffn-client \
    --worker /absolute/remote/snr-ffn-server \
    --shard /absolute/model-00001-of-00003.gguf \
    --shard /absolute/model-00002-of-00003.gguf \
    --shard /absolute/model-00003-of-00003.gguf --verify
```

Strict host-key checks are mandatory; the program does not change the
operator's SSH policy or install SSH keys.

## Client model package

`snr-client-model-export OUTPUT SHARD1 SHARD2 SHARD3` copies the exact
metadata and only `token_embd.weight` (Q8_0, 2048 × 248320) into a private
standalone GGUF, with an SNR package version. Existing output is never
overwritten. No expert, attention or PLE tensor is included.

The package generated from the actual REDS Qwen4 shards is 526 MiB. The
source architecture remains qwen4exp. A compatible local tokenizer is
required: the laptop's present llama.cpp-next does not implement that
architecture. Configure the optional `snr-token-client` target using
`-DSNR_TOKENIZER_ROOT=/path/to/compatible/llama.cpp`. This is a temporary
client-only libllama vocabulary dependency; neither the SNR worker nor its
protocol uses llama-server. The client reads local text on stdin and writes
native FP32 embedding rows on stdout. A caller must discard the output if the
client exits with an error. Text and token IDs are never serialized by QFF1.

A synthetic four-token local tokenizer run on REDS with the exact compatible
library produced 32,768 bytes (four 2048-dimensional FP32 rows). This validates
the package and local computation path, not yet laptop placement. The package
still needs authorized transfer, and the first complete block graph remains
to be implemented. Block 0 is recurrent linear attention, four hyperconnection
streams and 8-of-256 routed experts plus the shared expert. PLE starts at block 1;
do not send token IDs to the server to implement it.
