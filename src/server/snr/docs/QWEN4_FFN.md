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
| Synthetic activation or raw token embedding | Laptop | F32 2048 |
| Gate and up projections | REDS | blk.0.ffn_gate_shexp.weight and blk.0.ffn_up_shexp.weight, Q8_0 2048 x 512 each |
| SwiGLU: SiLU(gate) * up | Laptop | F32 512 |
| Down projection | REDS | blk.0.ffn_down_shexp.weight, Q8_0 512 x 2048 |
| Returned hidden activation | Laptop | F32 2048 |

This is the shared-expert MLP mathematical subgraph, **not a complete
Qwen4 block**: it omits normalization, residuals, shared-expert gating,
routing and all attention/SSM/PLE/HC operations. Local token embeddings
can be used as input rows (`--input-f32`), but no sampling or KV cache is
connected. No claim of exact llama-server logits is made. The new QFF1 wire is separate from V0; fixed sizes,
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
shared-expert gating and an exact qwen4exp block with state, a CUDA run of
the laptop–REDS dataflow and a separate measurement of the network RTT.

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
a socketpair in CI; the live SSH test requires operator-side transport and
was run on 2026-12-28 (see the observed dataflow below).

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
library produced 32,768 bytes (four 2048-dimensional FP32 rows). That run validated
the package and local computation path only; laptop placement was exercised on
2026-12-28 (next section). The first complete block graph remains
to be implemented. Block 0 is recurrent linear attention, four hyperconnection
streams and 8-of-256 routed experts plus the shared expert. PLE starts at block 1;
do not send token IDs to the server to implement it.

## Hyper-connection package

`snr-hc-export OUTPUT SHARD1 [SHARD2 ...]` writes the block-0 hyper-connection
weights read by the client's `snrhc` library. Give all shards, in order. Only
the GGUF headers and the selected tensors are read.

- The `attn` and `ffn` modules must each be complete, with either the merged
  `down_inject` or the separate `down` and `inject` weights. The
  [client README](../../../client/snr/README.md#hyper-connections-snrhc) lists
  the names, dimensions and types.
- The matrices are F32, BF16 or Q8_0, and the norms F32. Any other type is
  refused, F16 included.
- Tensor names, dimensions, types and bytes are copied unchanged. The metadata
  is limited to the five fields the client reads, plus
  `snr.hc_package.version` = 1: no vocabulary is copied.
- Reordered, missing or inconsistent shards, duplicate or unknown
  `blk.0.hc_*` tensors, and contradictory metadata are refused. So is a package
  over 64 MiB.
- The output has mode 0600 and an existing file is never overwritten.

The target is built on request. Its test exports small synthetic shards, with
Q8_0 then BF16 `ffn` matrices, compares the bytes and loads the package with the
client code. `LLAMA` is a llama.cpp tree
that implements `qwen4exp`, with its shared libraries in `build/bin`:

```sh
cmake -S src/server/snr -B build-snr-hc-export -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_TOKENIZER_ROOT="$LLAMA"
cmake --build build-snr-hc-export --target snr-hc-export-test -j4
ctest --test-dir build-snr-hc-export -R '^snr_hc_export$' --output-on-failure --no-tests=error
```

To build only the exporter, use `--target snr-hc-export`; `SNR_TOKENIZER_ROOT` is
then not needed.

## Linear attention

`snrlinear` is an experimental static library, used by the
[block-0 worker](#block-0-worker-and-snbk-protocol) only. It follows `build_layer_attn_linear()` of `qwen4exp.cpp`, revision `489b7443`, for
block 0 and one sequence per call.

`InputStage` computes:

- the QKV, `z`, `beta` and `alpha` projections, with merged or separate weights;
- `sigmoid(beta)`, and the gate `softplus(alpha + ssm_dt) * ssm_a`;
- the causal convolution of QKV, then SiLU. The caller owns the state: the last
  `kernel - 1` projected rows.

`RecurrentStage` contains an `InputStage` and adds the rest of the token mixer:

- the L2 norm of each Q and K head, `x / sqrt(sum(x^2) + eps)`;
- the recurrence of `ggml_gated_delta_net_ext()`, for each value head and token.
  Value head `h` reads key head `h % key_heads`:

  ```text
  S = exp(gate) * S
  S = S + beta * k * (v - k S)
  y = q S / sqrt(head_dim)
  ```

- the gated norm `rms_norm(y) * ssm_norm * sigmoid(z)`, then the `ssm_out`
  projection.

Its caller owns a `RecurrentState` per sequence: the state of the input stage and
the delta state, FP32 `[head_dim, head_dim, value_heads]`, with the key index
contiguous. This is 2 MiB for the REDS model. The stage also needs `ssm_norm`,
`ssm_out` and `qwen4exp.attention.layer_norm_rms_epsilon`.

The projections are F32, BF16 or Q8_0, the other weights F32. Non-finite
weights, inputs, states and results are refused, and a failed run changes
neither state.

**Not implemented:** multiple sequences in one graph, state replay and rollback.
The hyper-connections and the FFN around the token mixer are not connected.

The test compares small synthetic F32 models with scalar formulas, as one run
and in chunks, with another sequence run in between. It covers neither BF16 and
Q8_0, nor split files, CUDA or the real weights.

`LLAMA` is a llama.cpp tree at the revision above. The local `llama.cpp-next` has
no `ggml_gated_delta_net_ext()` and cannot build this library.

```sh
cmake -S src/server/snr -B build-snr-linear -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_LINEAR_ATTN=ON
cmake --build build-snr-linear --target snr-linear-attn-test -j4
ctest --test-dir build-snr-linear -R '^snr_linear_attn$' --output-on-failure --no-tests=error
```

## Mixture of experts

`snrmoe` is an experimental static library, used by the
[block-0 worker](#block-0-worker-and-snbk-protocol) only. It computes the whole FFN of block 0 from its normalized input, without state. It
follows `build_layer_ffn()` of `src/models/qwen4exp.cpp` and `build_moe_ffn()` of
`src/llama-graph.cpp`, llama.cpp revision `489b7443`:

```text
p      = softmax(ffn_gate_inp x)
routes = the expert_used_count most probable experts, in descending order
w      = p[routes] / max(sum(p[routes]), 2^-14)
routed = sum of w[i] * down_e(silu(gate_e(x)) * up_e(x)), e = routes[i]
shared = sigmoid(ffn_gate_inp_shexp x) * down(silu(gate(x)) * up(x))
output = routed + shared
```

| Weight, `blk.0.*.weight` | REDS model dimensions | Accepted types |
|---|---|---|
| `ffn_gate_inp` | 2048 x 256 | F32 |
| `ffn_gate_exps`, `ffn_up_exps` | 2048 x 512 x 256 | F32, BF16, Q8_0 |
| `ffn_down_exps` | 512 x 2048 x 256 | F32, BF16, Q8_0 |
| `ffn_gate_inp_shexp` | 2048 | F32 |
| `ffn_gate_shexp`, `ffn_up_shexp` | 2048 x 512 | F32, BF16, Q8_0 |
| `ffn_down_shexp` | 512 x 2048 | F32, BF16, Q8_0 |

The metadata of the REDS model gives 256 experts, 8 used per token, and a width
of 512 for the routed and the shared experts. Its shared-expert matrices are
Q8_0. The types of its routers and routed experts have not been read from the
shards: at this revision, the Q8_0 conversion keeps both routers in F32 and
gives Q8_0 experts. In Q8_0, the three routed tensors take 816 MiB.

Limits:

- Block 0 only, 1 to 512 rows per run, and at most the dimensions above.
- Merged `ffn_gate_up_exps`, expert groups and any other type, F16 included, are
  refused. So are non-finite weights, inputs and results, and an input large
  enough to overflow the router.
- The normalization before the FFN and the hyper-connections are not included.
- The order of experts with equal probabilities is not defined.

The test compares small synthetic models with scalar formulas that do not use
GGML: routes and their weights, routed experts, gated shared expert and output,
in one batch and row by row. The tolerance is 2e-5 of the peak value in F32. It
is 5 % in BF16 and Q8_0, because GGML also rounds the activations. The test
covers neither CUDA nor the real weights.

`LLAMA` is a llama.cpp tree at the revision above. Use a Release build: the
assertions of a debug GGML abort on the non-finite result that the test provokes.

```sh
cmake -S src/server/snr -B build-snr-moe -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_MOE=ON
cmake --build build-snr-moe --target snr-moe-test -j4
ctest --test-dir build-snr-moe -R '^snr_moe$' --output-on-failure --no-tests=error
```

## Block-0 worker and SNBK protocol

`snr-block-server` runs `RecurrentStage` and `moe::Stage` for a client that keeps
the text, the token IDs, the normalizations and the hyper-connections:
[`snr-block-client`](../../../client/snr/README.md#block-0-client-snr-block-client).
SNBK is not QFF1: the magic differs, and each protocol refuses the frames of the
other.

A frame is a 24-byte header, then the body. The integers are big-endian:

| Offset | Bytes | Field |
|---|---|---|
| 0 | 4 | Magic `0x534e424b`, "SNBK" |
| 4 | 4 | Version, 1 |
| 8 | 4 | Operation; bit 31 is set in a response |
| 12 | 4 | Body size |
| 16 | 8 | Request id, copied in the response |

| Operation | Request body | Response body |
|---|---|---|
| 1, hello | Empty | Five 32-bit words: graph `0x51424c30`, block 0, hidden size 2048, 1 token per frame, backend (1 CPU, 2 CUDA) |
| 2, attention | Mixed block input, 2048 FP32 | `RecurrentStage` output, 2048 FP32 |
| 3, MoE | Normalized FFN input, 2048 FP32 | `moe::Stage` output, 2048 FP32 |

Rules of a connection:

- One hello, then an attention and a MoE request for each token. The first id is
  1 and each request adds 1.
- One worker process serves one connection and one sequence. The recurrent state
  starts at zero and lasts until the end of the connection.
- The client may close the stream only after the hello response or a MoE response.
  The worker then exits with status 0.
- Any other end, a wrong header, size, order or id, and a non-finite value stop the
  worker with status 1. There is no error frame: the client sees the end of the
  stream, and the reason is on the worker's stderr.
- Each header and each body must arrive within 30 seconds, idle time between two
  requests included. The worker answers the hello only once the weights are loaded.

Only frames go to stdout: the worker redirects any other output to stderr. There is
no network listener. The options are `--shard FILE`, once per shard and in order,
`--backend cpu|cuda` (default `cpu`), `--threads N` (default 2) and `--device N`.

The protocol test uses fake stages: frames, order, state across tokens, truncated
streams and non-finite values. It does not start the worker, so it covers neither
its loading of a model nor the real weights. It needs no GGML:

```sh
cmake -S src/client/snr -B build-snr-block-protocol -DCMAKE_BUILD_TYPE=Release
cmake --build build-snr-block-protocol --target snr-block-protocol-test -j4
find build-snr-block-protocol -name snr-block-protocol-test -type f -exec {} \;
```

To build the worker, `LLAMA` is a llama.cpp tree at revision `489b7443`. `SNR_BLOCK`
also enables the two stages and their tests:

```sh
cmake -S src/server/snr -B build-snr-block -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_BLOCK=ON
cmake --build build-snr-block -j4 \
    --target snr-block-server snr-block-protocol-test snr-linear-attn-test snr-moe-test
ctest --test-dir build-snr-block -R '^snr_(block_protocol|linear_attn|moe)$' \
    --output-on-failure --no-tests=error
```

## Observed laptop–REDS dataflow, 2026-12-28

Local text to local embeddings on the laptop, then QFF1 to the REDS worker and
back, over one persistent SSH connection:

- Client package SHA-256:
  `4fb8d0932fbf30ddbf80133d96b8574410bcf13c79c49b18037822d38b19e8d7`;
  compatible llama.cpp revision `489b7443e8611f256bef3bdd0d3344ec4510060d`.
- The synthetic text `SNR validates local embeddings.` gave 6 FP32 rows,
  49,152 bytes. The output file has the same size and mode 0600.
- The worker loaded the three real Q8_0 weights, 1,114,112 bytes each.
- Exit status 0.
- Local targeted CTest `snr_ffn_integration`: 1/1 passed, 2.41 s.

Command, with local directories and the client, worker and shard options elided:

```sh
snr_ssh.py --host redsroot@reds-ml-2 --backend cpu --verify ... \
    --input-f32 .../smoke.f32 --output-f32 .../ffn-smoke-cpu.f32
```

Client report:

```text
backend=cpu rounds=6 bytes_per_split=22624 p50_ms=18.093414 p95_ms=18.641873 max_abs=0 worst_rms=0 verified=1
```

Limits of this result:

- **CPU backend only.** The CUDA run was deliberately not launched: 443 MiB of
  GPU memory was free at the precheck. No inference service was stopped.
- The reference runs in the worker and shares its GGML and weights, so
  `max_abs=0` shows that the split matches the unsplit graph, not that either
  matches an independent implementation.
- The latencies cover six whole splits, local SwiGLU included, without warm-up.
  They are not a network RTT or a model performance figure.
- The rows are raw token embeddings, not normalized, and QFF1 is not a complete
  transformer block. The output has no meaning for the text.
- This is not evidence of confidentiality: the worker receives the embeddings
  and activations, from which text might be inferred.
