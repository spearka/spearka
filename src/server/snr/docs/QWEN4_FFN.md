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
authenticated sessions, quotas, activation leakage analysis, the blocks after
block 0, CUDA runs of the laptop–REDS dataflow and of block 0, and a separate
measurement of the network RTT.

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
2026-12-28 ([dataflow result](#observed-laptopreds-dataflow-2026-12-28)). The
complete block 0 is run by the
[block-0 worker](#block-0-worker-and-snbk-protocol) and its client. Block 0 is recurrent linear attention, four hyperconnection
streams and 8-of-256 routed experts plus the shared expert. PLE starts at block 1;
do not send token IDs to the server to implement it.

## Hyper-connection package

`snr-hc-export [--layer N] OUTPUT SHARD1 [SHARD2 ...]` writes the hyper-connection
weights of one block, read by the client's `snrhc` library. Give all shards, in
order. Only the GGUF headers and the selected tensors are read.

- `N` is a [main block](#main-blocks-of-the-model), 0 by default. The option comes
  first. `qwen4exp.block_count` is always required.

- The `attn` and `ffn` modules must each be complete, with either the merged
  `down_inject` or the separate `down` and `inject` weights. The
  [client README](../../../client/snr/README.md#hyper-connections-snrhc) lists
  the names, dimensions and types.
- The matrices are F32, BF16 or Q8_0, and the norms F32. Any other type is
  refused, F16 included.
- Tensor names, dimensions, types and bytes are copied unchanged. The metadata
  is limited to the five fields the client reads and the package identity: no
  vocabulary is copied.
- The identity is `snr.hc_package.version` = 1 for block 0, as before. For another
  block it is version 2 and `snr.hc_package.layer` = `N`. A package holds one block,
  and the client refuses it if it asks for another one.
- Reordered, missing or inconsistent shards, duplicate or unknown
  `blk.N.hc_*` tensors, and contradictory metadata are refused. So is a package
  over 64 MiB.
- The output has mode 0600 and an existing file is never overwritten.

The target is built on request. Its test exports small synthetic shards, with
Q8_0 then BF16 `ffn` matrices, compares the bytes and loads the package with the
client code. It also exports blocks 0, 1, 10 and 11 of one model. `LLAMA` is a llama.cpp tree
that implements `qwen4exp`, with its shared libraries in `build/bin`:

```sh
cmake -S src/server/snr -B build-snr-hc-export -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_TOKENIZER_ROOT="$LLAMA"
cmake --build build-snr-hc-export --target snr-hc-export-test -j4
ctest --test-dir build-snr-hc-export -R '^snr_hc_export$' --output-on-failure --no-tests=error
```

To build only the exporter, use `--target snr-hc-export`; `SNR_TOKENIZER_ROOT` is
then not needed.

## N-gram embedding package

`snr-ple-export OUTPUT SHARD1 [SHARD2 ...]` writes the n-gram hash embedding (PLE) of
the model, read by the client's `snr_ple` library. Give all shards, in order. The
[client README](../../../client/snr/README.md#n-gram-hash-embedding-snr_ple) lists the
tensors, their types and the metadata.

- The block is the one in `qwen4exp.ple.layers`. The reference supports only one.
- For the REDS model, the table alone takes 11,520,258,048 bytes: IQ4_NL,
  128 x 160003584. The file system of `OUTPUT` needs that space, plus about 23 MB for
  the other weights.
- The weights are copied through a 1 MiB buffer. Names, dimensions, types and bytes do
  not change.
- All the values are checked during the copy, table included. The client cannot do this,
  because it reads only the rows it needs.
- Reordered, missing or inconsistent shards are refused. So are missing, duplicate,
  unknown, incompatible or truncated PLE tensors, and metadata that the client would
  refuse.
- The output has mode 0600, appears only when complete, and never replaces an existing
  file. An error leaves nothing. A killed export can leave `OUTPUT.tmp.*`: delete it.

**Status: exported from the real shards** at commit `f490fb0f`: 11,542,705,600 bytes,
SHA-256 `fa3e8d76109c60980b0e41bf8532cea73b588c61dd3dc182d757cc13e6450a42`, identical
after the transfer to the laptop. The PLE computation on this package was validated separately, on
2026-12-29: see the [PLE result](#observed-ple-result). The test uses synthetic shards of at most
about 1 MB. It compares the bytes and the metadata, loads and runs the package with the
client code, and checks the refusals. `LLAMA` is a llama.cpp tree that implements
`qwen4exp`, with its shared libraries in `build/bin`:

```sh
cmake -S src/server/snr -B build-snr-ple-export -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_TOKENIZER_ROOT="$LLAMA"
cmake --build build-snr-ple-export --target snr-ple-export-test -j4
ctest --test-dir build-snr-ple-export -R '^snr_ple_export$' --output-on-failure --no-tests=error
```

To build only the exporter, use `--target snr-ple-export`; `SNR_TOKENIZER_ROOT` is then
not needed.

## Main blocks of the model

The stages below load one block, given by the last parameter of `create()`: 0 by
default. The worker uses block 0, or several blocks from 0 with `--blocks`. The metadata of the first shard decides what
the block is:

| Metadata, `qwen4exp.*` | Use | REDS model |
|---|---|---|
| `block_count` | Number of blocks, MTP included | 40 |
| `nextn_predict_layers` | Final MTP blocks, not main blocks; absent means 0 | Absent |
| `attention.recurrent_layers` | One boolean per block: linear or full attention | Three linear blocks, then a full-attention one, 10 times |
| `expert_count` | Common to the model: all the blocks are routed, or all are dense | 256 |
| `ple.layers` | Block that starts with the n-gram memory | 1 |

These values were read from the client package, which copies the metadata of the
model. Blocks 3, 7, ..., 39 therefore have full attention, and the 40 blocks are
routed.

- `RecurrentStage` and `InputStage` accept the 30 linear blocks and refuse the others.
- `attention::Stage` accepts the 10 [full-attention blocks](#full-attention-and-qsa) and
  refuses the others. The worker uses it in
  [version 3](#version-3-prefix-with-full-attention) only.
- `moe::Stage` accepts any main block, since the FFN does not depend on the kind of
  attention. A model without experts is refused: its dense FFN is not implemented.
- A layer out of range, an MTP block, an array without one entry per block, a missing
  or incompatible weight, and weights that contradict the metadata are refused. So is
  an absent `recurrent_layers`, although the reference would derive it from
  `full_attention_interval`.
- The reference reads the expert widths and the used count of block 0 for most
  operations on every block. An array with another value for the requested block is
  refused.
- `block_count` is required, except for block 0.

Loading the stages of a block is not running the block. Block 1 also needs its PLE module,
which runs on the client: it was validated on the real weights on 2026-12-29, with exact
agreement on [16 tokens](#observed-ple-result). The reference refuses a PLE block that is
not a linear one, which agrees with the metadata of block 1. The loaders check the names,
dimensions and types of the attention and MoE weights, and refuse any difference: those of the
40 blocks were [loaded](#observed-laptopreds-all-40-main-blocks-2026-12-29) from the real
shards.

## Linear attention

`snrlinear` is an experimental static library, used by the
[block-0 worker](#block-0-worker-and-snbk-protocol) only. It follows
`build_layer_attn_linear()` of `qwen4exp.cpp`, revision `489b7443`, for one
[linear-attention block](#main-blocks-of-the-model) and one sequence per call.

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

Its caller owns a `RecurrentState` per sequence and per block: the state of the input
stage and the delta state, FP32 `[head_dim, head_dim, value_heads]`, with the key
index contiguous. This is 2 MiB per block for the REDS model. `reset()` records the
block in the state, and the stage of another block refuses it. The stage also needs `ssm_norm`,
`ssm_out` and `qwen4exp.attention.layer_norm_rms_epsilon`.

The projections are F32, BF16 or Q8_0, the other weights F32. Non-finite
weights, inputs, states and results are refused, and a failed run changes
neither state.

**Not implemented:** multiple sequences in one graph, state replay and rollback.
The hyper-connections and the FFN around the token mixer are not connected.

The test compares small synthetic F32 models with scalar formulas, as one run
and in chunks, with another sequence run in between. It also loads blocks 0, 1 and
10 of one model, runs two of them in turn with their own states, and checks the
refused blocks. It covers neither BF16 and Q8_0, nor split files, CUDA or the real
weights.

`LLAMA` is a llama.cpp tree at the revision above. The local `llama.cpp-next` has
no `ggml_gated_delta_net_ext()` and cannot build this library.

```sh
cmake -S src/server/snr -B build-snr-linear -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_LINEAR_ATTN=ON
cmake --build build-snr-linear --target snr-linear-attn-test -j4
ctest --test-dir build-snr-linear -R '^snr_linear_attn$' --output-on-failure --no-tests=error
```

## Full attention and QSA

`snrfullattn` is an experimental static library, used by the
[block worker](#version-3-prefix-with-full-attention) only. It follows
`build_layer_attn()`, `build_qsa_sel()` and `build_attn_qsa()` of `qwen4exp.cpp`, revision
`489b7443`, for one [full-attention block](#main-blocks-of-the-model) and one sequence per
call. The first one of the REDS model is block 3.

**Status: exact on the real weights of block 3, on one
[16-token CPU test](#observed-laptopreds-blocks-0-to-3-2026-12-29).** The selection on the
real model, beyond 2,051 tokens, has not been tested. The CTest `snr_full_attn` covers it on
the synthetic F32 fixtures described below. A [test and a program](#selection-beyond-the-budget)
exist for the real ratio and budget; they have no recorded run yet.

```text
both        = attn_q x                     query then gate, interleaved for each head
q           = rope(rms_norm(query) * attn_q_norm)
k           = rope(rms_norm(attn_k x) * attn_k_norm)
y           = softmax(q k / sqrt(head_dim)) attn_v x     over the selected tokens
output      = attn_output (y * sigmoid(gate))
```

QSA selects the tokens. The sequence is cut in pools of `compress_ratios` consecutive
tokens. A token attends to:

- the `top_k / ratio` best pools among those complete up to this token. The score of a
  pool is the sum over the index heads of `max(q k, 0) / sqrt(index_dim)`, where `k` is the
  mean of the raw `indexer.k_proj` rows of the pool, then normed and rotated to the
  position of its first token;
- the tokens after the last complete pool, itself included.

A token that completes a pool attends to itself only if this pool is selected, as in the
reference. A ratio of 0 for the block means dense causal attention.

| Metadata, `qwen4exp.*` | REDS model |
|---|---|
| `attention.head_count`, `head_count_kv` | 16, 2 |
| `attention.key_length`, `value_length` | 256 |
| `rope.dimension_count` | 64: a quarter of each head is rotated |
| `rope.dimension_sections` | 11, 11, 10, 0, interleaved (IMRoPE) |
| `rope.freq_base` | 1e7 |
| `attention.indexer.head_count`, `key_length`, `top_k` | 4, 128, 2048 |
| `attention.compress_ratios` | 4 for block 3 |

These values were read from the client package, which copies the metadata of the model.
The first 2,051 tokens are therefore all selected: **a comparison on a shorter sequence does
not test the selection.**

| Weight, `blk.N.*.weight` | Expected dimensions, REDS model | Accepted types |
|---|---|---|
| `attn_q` | 2048 x 8192 | F32, BF16, Q8_0 |
| `attn_k`, `attn_v` | 2048 x 512 | F32, BF16, Q8_0 |
| `attn_output` | 4096 x 2048 | F32, BF16, Q8_0 |
| `attn_q_norm`, `attn_k_norm` | 256 | F32 |
| `indexer.q_proj` | 2048 x 512 | F32, BF16, Q8_0 |
| `indexer.k_proj` | 2048 x 128 | F32, BF16, Q8_0 |
| `indexer.q_norm`, `indexer.k_norm` | 128 | F32 |

The dimensions follow from the metadata. On the real shards, the loader accepted those of
block 3, whose types are in the
[recorded result](#observed-laptopreds-blocks-0-to-3-2026-12-29). The other blocks have not
been loaded: any difference is refused.

`Stage::open()` allocates the cache of a `Sequence` for a fixed capacity, at most 32,768
tokens and the context length of the model. The caller owns it, one per sequence and per
block, and only the stage that opened it accepts it.

- The keys, values, raw index keys and pooled keys are FP16, the default of the reference.
  For the REDS model, this is about 2.3 KiB per token.
- The rows are written in place, without a copy of the cache. The token count advances only
  after a complete run, and a failed run clears its rows.
- Positions are those of text: 0, 1, 2..., equal in time, height and width.

Limits:

- Text only, 1 to 512 tokens per run. No image positions, rollback, shift, or several
  sequences in one graph.
- Refused: RoPE scaling, another section order, sections that do not cover the rotated
  dimensions, biases, a merged `attn_qkv`, F16 weights, MTP blocks, non-finite weights,
  inputs, results and cache rows.
- GGML rounds differently for one token and for a batch. To compare with the reference bit
  for bit, use the same tokens per run and threads. The reference must also have FP16
  caches and flash attention, its defaults on the CPU.

The test compares small synthetic F32 models with scalar formulas that do not use GGML:
QSA, dense attention, and QSA with a budget for all the tokens over 300 tokens. Each runs at
once, token by token and in uneven chunks, with another sequence run in between. It also
covers a model in two shards, the refused models, splits and inputs, and a sequence
that goes on after a refused run. The tolerance is 1 % of the largest value, because of the
FP16 caches. It covers neither BF16 and Q8_0, nor CUDA or the real weights.

The shards are read by `WeightShards`, with the checks of the other stages. These still have
their own loaders, which the validated runs used.

`LLAMA` is a llama.cpp tree at the revision above. Use a Release build: the test provokes
an overflow, on which the assertions of a debug GGML may abort.

```sh
cmake -S src/server/snr -B build-snr-full-attn -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_FULL_ATTN=ON
cmake --build build-snr-full-attn --target snr-full-attn-test -j4
ctest --test-dir build-snr-full-attn -R '^snr_full_attn$' --output-on-failure --no-tests=error
```

### Selection beyond the budget

**Status: written, not built or run yet.** There is no result to report, on the fixture or on the real
weights.

With a ratio of 4 and a budget of 2,048 tokens, a token selects at most 512 pools. Position 2,050 is
the last one that sees all the earlier tokens. Position 2,051 completes pool 513, and is the first one to
reject a pool.

`Stage::run()` can copy the scores and the mask of a run in a `Selection`. The graph is the same with or
without it, and the worker never asks for it. `SelectionOracle` then checks each token against its own
scalar code, in double precision:

- the scores of the complete pools, within a bound derived from the two FP16 roundings of the cached keys;
- `-inf` for the pools that are not complete yet;
- a mask of whole pools, exactly `min(complete pools, 512)`, then the incomplete pool and nothing later;
- no rejected pool with a better score than a selected one. Equal scores leave the choice open: a token is
  counted as `decided` only if the scalar scores allow one set of pools.

| | CTest `snr_qsa_boundary` | Program `snr-qsa-check` |
|---|---|---|
| Weights | Synthetic: F32, index projections in BF16 | The ten attention weights of one real block |
| Dimensions | Ratio, budget, index (4 x 128), head size and RoPE of the model; hidden size 64, 4 heads | Those of the model |
| Input | 2,063 synthetic rows | 2,063 synthetic rows by default, `--tokens` up to 4,096 |
| Expected pools | Known by construction, and scalar scores | Scalar scores |
| Chunks | 512 tokens, and uneven ones with single tokens at the boundary | The same two kinds |
| Before position 2,051 | Identical to dense attention with the same chunks | Identical to dense attention |
| From position 2,051 | Output compared with scalar pruned attention, within 1 % | Difference from dense attention printed, not judged |

The fixture makes three pools weak, in the middle, at the beginning and near the end, so that neither a
sliding window nor the oldest pools give the right answer. It gives them a large weight in the attention: if
they were kept, the output would be outside the tolerance. The test also gives wrong selections to the
oracle, which must refuse them, and runs the program on the fixture.

```sh
cmake -S src/server/snr -B build-snr-qsa -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_FULL_ATTN=ON
cmake --build build-snr-qsa -j4 --target snr-full-attn-test snr-qsa-boundary-test snr-qsa-check
ctest --test-dir build-snr-qsa -R '^snr_(full_attn|qsa_boundary)$' --output-on-failure --no-tests=error

# where the shards are: the real block 3, on the CPU
build-snr-qsa/snr-qsa-check --layer 3 --tokens 2063 --threads 2 \
    --shard /absolute/model-00001-of-00003.gguf \
    --shard /absolute/model-00002-of-00003.gguf \
    --shard /absolute/model-00003-of-00003.gguf
```

- The program reads no text, token ID or activation file, opens no connection and writes no file. It loads
  the attention weights of the block twice, about 32 MB each time, and no expert.
- It prints counts, errors and positions, then `QSA verdict=PASS scope=selection oracle=scalar`. The status
  is 1 after any failed check. A short sequence that rejects nothing is refused.
- **What a pass proves**: on these rows, the GGML kernels and the graph of the stage select the pools that the
  scalar formulas give, and the caches do not depend on the chunks beyond the FP16 bound.
- **What it does not prove**: the formulas, the metadata and the GGUF reader are those of SNR, so a wrong
  reading of the original graph would pass. The rows are not activations of the model. The output of the real
  block is not compared with a reference after the boundary. Only a run of the original llama.cpp on more than
  2,051 tokens would be a full oracle; it has not been done.

#### Observed real-weight QSA selection (2026-12-30)

On REDS, the CPU checker built from the pinned GGML tree at `489b7443` and the SNR selection
code introduced by `41123254` ran on the ten actual attention tensors of block 3
(Q8_0 projections, BF16 index projections and F32 norms), 2,063 deterministic synthetic hidden
rows, seed 1, two CPU threads. No text, token IDs, client activations or GPU allocation were involved.
The private directory is `/home/redsroot/spearka/snr-qsa-cadbb6c0`; executable SHA-256
`0a0e51bdc36d14dd71c316fa981040937c69815164da60d745cc9e374ab475e4`.
The user unit `spearka-snr-qsa-cadbb6c0.service` (invocation
`0d2061ae81e44b82967d93af4d5099d2`) completed with exit 0 in 4.336 s wall time
(259.5 MB peak memory); its private log SHA-256 is
`f84d3f836b4a8305872941c1bb8b65841b2fbbed0ea19e0302af8edfec79e318`.

Both chunkings reported 12 pruned positions, 24 rejected pool occurrences and 531,456 selected
pool occurrences. The first rejection was position 2,051; position 2,062 rejected three pools.
The selections agreed between chunkings (different_sets=0); output difference was 3.93e-05.
The dense difference was zero before the boundary and at most 0.018 after it. The scalar-check
worst score error was 0.0029, worst bound ratio 0.0181. No pruned selection was uniquely
decided by the conservative scalar score intervals (decided=0, margin=0); this is a bounded
selection PASS, not proof of exact top-k ranking against an independent llama.cpp graph.

## Mixture of experts

`snrmoe` is an experimental static library, used by the
[block-0 worker](#block-0-worker-and-snbk-protocol) only. It computes the whole FFN
of one [main block](#main-blocks-of-the-model) from its normalized input, without
state. It follows `build_layer_ffn()` of `src/models/qwen4exp.cpp` and `build_moe_ffn()` of
`src/llama-graph.cpp`, llama.cpp revision `489b7443`:

```text
p      = softmax(ffn_gate_inp x)
routes = the expert_used_count most probable experts, in descending order
w      = p[routes] / max(sum(p[routes]), 2^-14)
routed = sum of w[i] * down_e(silu(gate_e(x)) * up_e(x)), e = routes[i]
shared = sigmoid(ffn_gate_inp_shexp x) * down(silu(gate(x)) * up(x))
output = routed + shared
```

| Weight, `blk.N.*.weight` | REDS model dimensions | Accepted types |
|---|---|---|
| `ffn_gate_inp` | 2048 x 256 | F32 |
| `ffn_gate_exps`, `ffn_up_exps` | 2048 x 512 x 256 | F32, BF16, Q8_0 |
| `ffn_down_exps` | 512 x 2048 x 256 | F32, BF16, Q8_0 |
| `ffn_gate_inp_shexp` | 2048 | F32 |
| `ffn_gate_shexp`, `ffn_up_shexp` | 2048 x 512 | F32, BF16, Q8_0 |
| `ffn_down_shexp` | 512 x 2048 | F32, BF16, Q8_0 |

The metadata of the REDS model gives 256 experts, 8 used per token, and a width
of 512 for the routed and the shared experts. The shared-expert matrices of block 0
are Q8_0. The types of its routers and routed experts have not been read from the
shards: at this revision, the Q8_0 conversion keeps both routers in F32 and
gives Q8_0 experts. In Q8_0, the three routed tensors take 816 MiB per block.

Limits:

- One block per stage, 1 to 512 rows per run, and at most the dimensions above.
- Merged `ffn_gate_up_exps`, expert groups and any other type, F16 included, are
  refused. So are non-finite weights, inputs and results, and an input large
  enough to overflow the router.
- The normalization before the FFN and the hyper-connections are not included.
- The order of experts with equal probabilities is not defined.

The test compares small synthetic models with scalar formulas that do not use
GGML: routes and their weights, routed experts, gated shared expert and output,
in one batch and row by row. It also loads blocks 0, 1 and 10 of one model together
and checks the refused blocks. The tolerance is 2e-5 of the peak value in F32. It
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
`--backend cpu|cuda` (default `cpu`), `--threads N` (default 2), `--device N`,
[`--memory-limit MIB`](#memory-of-the-worker), and `--blocks N`, which selects version 2, or
version 3 with `--context N`.

### Version 2: several blocks

`--blocks N` alone runs the blocks 0 to N-1 on one connection. Without it, the worker speaks
version 1, unchanged. A process accepts one version, and refuses the header of the other
one at once: there is no negotiation and no fallback.

- The version field is 2. Two 32-bit words follow the 24 common bytes, for a header of
  32 bytes: the block at offset 24, and the position of the token, from 0, at offset 28.
  The response copies both. They are 0 in the hello.
- The hello response gives graph `0x51424c31`, the number of blocks, then the same three
  words as version 1. The client refuses another number of blocks than its own.
- For each token: attention then MoE of block 0, attention then MoE of block 1, and so on.
  The position then adds 1. Another block, position, operation or id stops the worker
  before any computation, and the stream may not end between two blocks.
- The worker keeps one recurrent state for each block. A connection is one sequence: a new
  sequence needs a new connection.
- A block from 40 on is refused in the frame, and `--blocks` accepts 1 to 40. The loaders
  then apply the [metadata of the model](#main-blocks-of-the-model): an MTP block, or a
  full-attention one such as block 3, stops the worker before the hello response. With the
  REDS model, `N` is therefore at most 3.
- No frame holds a token ID or text. The PLE of block 1 runs on the client, between the
  MoE response of block 0 and the attention request of block 1. The worker cannot check
  that it was applied.

**Status: run on the real weights on 2026-12-29 with two blocks, with exact agreement on one
16-token CPU test.** See the [recorded result](#observed-laptopreds-blocks-0-and-1-2026-12-29).
The client side and the whole procedure are in the
[client README](../../../client/snr/README.md#blocks-0-and-1-with-the-ple).

### Version 3: prefix with full attention

`--blocks N --context C` runs the first `N` main blocks, 1 to 40, with linear or full
attention. Versions 1 and 2 are unchanged, and a process still accepts one version only.

**Status: run on the real weights with 4, then with all 40 main blocks, with exact agreement on
one 16-token CPU test each.** See the recorded results for
[4 blocks](#observed-laptopreds-blocks-0-to-3-2026-12-29), when that was the limit, and for
[40 blocks](#observed-laptopreds-all-40-main-blocks-2026-12-29).

- The version field is 3. The 32-byte header, the operations and the order are those of
  version 2. A block from 40 on, or a position from 4,096 on, is refused in the frame.
- The frames did not change with the limit: up to 4 blocks, a peer of the first release of
  version 3 still works with the present one. It refuses a longer prefix.
- `C` is the largest number of tokens of the connection, 1 to 4,096 and at most the context
  length of the model. The worker allocates the cache of each full-attention block for it
  before the hello response: at most about 9.3 MiB per block for the REDS model.
- The hello response has six words: graph `0x51424c32`, the number of blocks, the same three
  words as version 1, then `C`. The client refuses another number of blocks or another `C`
  than its own.
- A request at position `C` stops the worker before any computation. The client refuses it
  too, before it sends anything.
- `attention.recurrent_layers` of the model decides the kind of each block, not the protocol:
  see the [main blocks](#main-blocks-of-the-model). MTP blocks are refused. Version 2 has no
  context, so it still refuses a full-attention block.
- The state stays on the worker: a recurrent state for each linear block, and the keys,
  values and index keys of each full-attention one. A connection is one sequence, so the frames hold no
  sequence number: the ids and the positions detect a lost, repeated or foreign request.
- **There is no rollback of a token across the blocks.** A failed stage leaves its own state
  unchanged, but the earlier blocks have already advanced. The worker therefore stops at the
  first error, which frees all the states, and the client publishes nothing. Start again with
  a new connection.

`snr_block_server` starts the real worker on synthetic models of 4 and 40 small F32 blocks. It
checks the choice of the stages, the state of each block, the agreement with shorter prefixes
and with versions 1 and 2, a full context, the memory limit, wrong requests and refused models.
It compares the worker with itself, not with a reference.

The client side is in the client README, for
[four blocks](../../../client/snr/README.md#first-four-blocks) and for
[all of them](../../../client/snr/README.md#all-main-blocks).

### Memory of the worker

Before it loads anything, in every version, the worker reads the headers of the shards. It
checks that the blocks exist and that their kinds fit the version, then prints one line:

```text
SNBK plan blocks=N linear=N full=N weights_bytes=N states_bytes=N total_bytes=N
```

- `weights_bytes` is the exact size of the attention and MoE weights of these blocks.
  `states_bytes` is an upper bound of the recurrent states and of the whole caches. The total
  adds 256 MiB for the graphs and the copies made while loading.
- The worker stops with status 1, without loading a weight, if the total exceeds
  `--memory-limit MIB` or, on the CPU backend, `MemAvailable` of `/proc/meminfo`.
- **For 40 blocks of the REDS model and a context of 16, the total is 36,182,544,896 bytes**,
  34,507 MiB rounded up. To read the total without loading, run the worker with
  `--memory-limit 1`: it prints the line, then stops.
- The weights are private copies in memory, not a mapping shared with another process that uses
  the same files. Each block is loaded one matrix at a time for the experts, and one block at a
  time for the attention, so there is never a second copy of the model.
- **`MemAvailable` includes the page cache**, which holds the mapped weights of a running
  inference service. The kernel may drop them to make room, which slows that service. On a shared
  host, set `--memory-limit` to what can really be spared. The limits of a cgroup or container
  are not read either.
- The check is not a reservation: memory taken by another process during the load is not seen.
- The CUDA backend has [its own checks](#checks-before-a-cuda-run), on the memory of the device.

```sh
snr-block-server --blocks 40 --context 16 --memory-limit 1 \
    --shard /absolute/model-00001-of-00003.gguf \
    --shard /absolute/model-00002-of-00003.gguf \
    --shard /absolute/model-00003-of-00003.gguf < /dev/null
```

### CUDA backend of the block worker

**Status: built on REDS, but no inference has run.** The worker refused the only plans tried, as intended: see
the [recorded build](#observed-reds-cuda-build-and-refused-plans-2026-12-29). The table below comes from reading
the sources, not from a GPU. A worker built with
`-DSNR_CUDA=ON` accepts `--backend cuda --device N`. It has no fallback, and announces its backend in the hello
response, which the client [checks](../../../client/snr/README.md#greedy-generation-snr-generate-client).

At revision `489b7443`:

| Subject | Finding |
|---|---|
| Weights | F32, BF16 and Q8_0 products are supported |
| Linear attention | `SSM_CONV` needs a number of channels that is a multiple of 128. `GATED_DELTA_NET` needs contiguous states and gates |
| Index of the full attention | `LIGHTNING_INDEXER` needs heads of 128 values, and 4, 16, 32 or 64 of them. The model has 4 heads of 128 |
| Full attention | `FLASH_ATTN_EXT` has kernels for heads of 256 values, those of the model |
| Unsupported operation | Each stage asks the backend about every operation before it computes, and stops with an error |
| Working memory | Each request allocates and frees its buffer on the device: bounded, but slow |
| Memory check | See the [checks before a CUDA run](#checks-before-a-cuda-run) |
| CUDA runtime error | GGML aborts the worker; the client sees the end of the stream |

#### Checks before a CUDA run

The worker makes these checks in this order. The first failure stops it with status 1, before it allocates
a buffer on the device, loads a weight or answers the hello. It never continues on the CPU.

1. **Options.** `--memory-limit` is required, and `--blocks` is at most 4. This bound is provisional, for the
   first runs on a shared device. The CPU still accepts 40 blocks without a limit.
2. **Unified memory.** The worker refuses any value of `GGML_CUDA_ENABLE_UNIFIED_MEMORY` but `0` or an empty
   one, and does not change the variable. Managed memory can move to the host, and GGML would then report the
   memory of the host as free.
3. **Plan against the limit**, from the headers of the shards. The sums are checked for overflow. The need is
   the `total_bytes` of the [plan](#memory-of-the-worker), plus the first two parts below.
4. **Device.** It must exist and have its own memory. Its free memory must hold the need and the margin.

| Part | Size | Nature |
|---|---|---|
| Padding of the tensors and rounding of the three buffers | 16 MiB per block | Upper bound, if the driver rounds a buffer to 2 MiB |
| Scratch pool, cuBLAS workspace, code of the kernels | 512 MiB | Estimate, never measured |
| Margin left free for the other processes | 1024 MiB | Choice. `--memory-limit` does not include it |

Step 4 prints one more line:

```text
SNBK device=N needed_bytes=N margin_bytes=N free_bytes=N device_bytes=N
```

What the checks do not guarantee:

- **They reserve nothing.** A neighbour can take the memory after the reading, and the margin only makes this
  less likely. A buffer that cannot be allocated is an error. A scratch pool that cannot grow aborts the worker.
- **Reading the free memory starts the CUDA context**, which takes memory of its own. `free_bytes` already
  excludes it, but this happens before the comparison. Steps 1 to 3 do not use the device.
- The 1024 MiB protect a neighbour only if it needs less than that. An inference service can grow by more.
- **The operations are not checked here.** Each stage asks the backend just before it computes, so an
  unsupported one stops the worker at the first request, after the load. An earlier check needs graphs
  without weights, hence loaders split in two.

`snr_device_preflight` runs these checks with fixed answers instead of a driver. `snr_block_server` checks that
the real worker stops at steps 1 to 3. Neither uses a device, even in a CUDA build.

#### Isolated CUDA build

Check the toolkit and the host first. The
[recorded build](#observed-reds-cuda-build-and-refused-plans-2026-12-29) used CUDA 13.1.115 and GCC 15.2.0, for
a Blackwell GPU of compute capability 12.0.

```sh
# read-only: the device, the toolkits, the host compiler and CMake
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.free --format=csv
ls -d /usr/local/cuda*; command -v nvcc
c++ --version; cmake --version

# set these from the answers
CUDA=/usr/local/cuda-13.1
LLAMA=/absolute/llama.cpp-489b7443
"$CUDA/bin/nvcc" --version

# new directories only; the first build gives the common library
cmake -S . -B build-snr-common -DCMAKE_BUILD_TYPE=Release
cmake --build build-snr-common --target spearkacommon -j4
cmake -S src/server/snr -B build-snr-block-cuda -DCMAKE_BUILD_TYPE=Release \
    -DSNR_COMMON_LIBRARY="$PWD/build-snr-common/src/common/libspearkacommon.a" \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_BLOCK=ON -DSNR_CUDA=ON -DGGML_NATIVE=OFF \
    -DCUDAToolkit_ROOT="$CUDA" -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-snr-block-cuda -j4 --target snr-block-server snr-device-preflight-test
ctest --test-dir build-snr-block-cuda -R '^snr_(device_preflight|block_server)$' \
    --output-on-failure --no-tests=error
ldd build-snr-block-cuda/snr-block-server | grep -E 'ggml|cuda|cublas'
```

- The output of CMake must name the chosen toolkit. GGML replaces the architecture `120` by `120a`, which a
  Blackwell GPU needs; the code then runs on no other architecture.
- If `nvcc` refuses the host compiler, give it a supported one with `-DCMAKE_CUDA_HOST_COMPILER=`. Do not
  force it.
- With `GGML_NATIVE=OFF`, GGML does not adapt its CPU kernels to the host. Use the usual CPU build for the
  reference and for CPU runs.
- `LLAMA` must be the unmodified tree at revision `489b7443`. An unpacked archive has no Git revision to
  check: compare its digest with the one recorded when it was downloaded.
- The build uses no GPU, but it takes CPU and memory from the services of the host: lower `-j` if needed.

#### Progressive runs, 1 to 4 blocks

The memory left on the shared REDS GPU cannot hold the 40 blocks: they need about 35 GiB. At the last
measurement, 1,209 MiB were free, **less than one block needs**. Measure again before each run, and stop no
service to make room.

The worker gave these needs for the real shards, rounded up to one MiB:

| `--blocks` | Need | Free memory required, with the margin |
|---|---|---|
| 1 | 1,642 MiB | 2,666 MiB |
| 2 | 2,516 MiB | 3,540 MiB |
| 3 | 3,390 MiB | 4,414 MiB |
| 4, with the first full-attention block | 4,258 MiB | 5,282 MiB |

```sh
# exact need of N blocks, without using the device: the error gives it in MiB
build-snr-block-cuda/snr-block-server --backend cuda --blocks N --context 16 --memory-limit 1 \
    --shard SHARD1 --shard SHARD2 --shard SHARD3 < /dev/null
nvidia-smi --query-gpu=index,memory.free --format=csv
```

For `N` = 1, 2, 3, then 4, and only if the previous run passed:

1. Set `--memory-limit` to the exact need, rounded up slightly, not to the free memory.
2. Run the [prefix](../../../client/snr/README.md#first-four-blocks) from the laptop on the synthetic rows, with
   `--blocks N --context 16 --backend cuda --device D --memory-limit MIB` for `snr_ssh.py`.
3. During the run, note the largest memory of the worker given by `nvidia-smi`. Compare it with `needed_bytes`:
   this is the first measurement of the 512 MiB.
4. Compare the output with the CPU reference after block `N - 1`. The limit 0 of the CPU does not apply:
   calibrate with an independent same-device reference first, then choose and record limits before testing a new fixture.
5. Check that the memory is free again and that the other services still answer.

- Stop at the first unsupported operation, abort, or need above the plan.
- `GGML_CUDA_GRAPHS` is off by default in this build, which takes GGML without llama.cpp. If it is turned on,
  `GGML_CUDA_DISABLE_GRAPHS=1` in the environment of the worker separates the graphs from the kernels.
- A prefix that passes says nothing about the 36 other blocks, longer contexts or the QSA selection.

### First real REDS CUDA run (2026-12-30)

The RTX PRO 6000 Blackwell made 7,683 MiB available without stopping any service.
The isolated worker from `3121360c` (SHA-256
`1670f9a4034db240b4d0b39b4647bae7c643f46b45e0f6ed379c67389188b2ac`)
ran the original block-0 six-row synthetic embedding fixture with SNBK v3,
context 16, device 0 and memory limit 1,650 MiB. The actual preflight reported
1,721,443,072 bytes needed, a 1,073,741,824-byte margin and 7,473,004,544
bytes free. The unit exited zero and the worker returned six complete rows.
The local result and the saved CPU llama.cpp oracle were both 196,608 bytes:

| Artifact | SHA-256 |
|---|---|
| CUDA SNR | `1b1c476fddd418d2c0b3d6d293f5173763478511c6a823c729d624f00c542aa3` |
| CPU original oracle | `d32ad564957713aaaa3e988ed141973b958ea0228a5eabfa2f002701705c7907` |

The descriptive comparison found max absolute error 0.00368583202,
RMS 0.0000945028608, global normalized RMS 0.00160495197 and worst
stream normalized RMS 0.00304388899. These are observations, not acceptance
thresholds: no numerical CUDA PASS is assigned before calibration on an
independent reference. A single cold run measured p50 23.8018 ms and
p95 63.325 ms per row, 177.611 ms total and 98,688 bytes in each direction
excluding hello. This is not a speedup benchmark. Peak worker memory was
not sampled. The GPU returned to 7,683 MiB free, the existing processes
were unchanged and the inference service health check remained OK.
The run log and output are in the private local validation tree
`build/snr-phase4-489b7443/reds-cuda-3121360c/prefix1-20261230/`.
Full 40-block GPU execution remains unqualified and does not fit the
currently free memory. No client data, prompt or token IDs were transferred.

### Tests of the protocol and of the worker

The protocol test uses fake stages: frames, order, state across tokens and blocks, version
mismatches, contexts, truncated streams and non-finite values. It also runs the client side on
recorded answers. It does not start the worker, so it covers neither
its loading of a model nor the real weights. It needs no GGML:

```sh
cmake -S src/client/snr -B build-snr-block-protocol -DCMAKE_BUILD_TYPE=Release
cmake --build build-snr-block-protocol --target snr-block-protocol-test -j4
find build-snr-block-protocol -name snr-block-protocol-test -type f -exec {} \;
```

To build the worker, `LLAMA` is a llama.cpp tree at revision `489b7443`. `SNR_BLOCK`
also enables the three stages and their tests:

```sh
cmake -S src/server/snr -B build-snr-block -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SOURCE_DIR="$LLAMA/ggml" -DSNR_BLOCK=ON
cmake --build build-snr-block -j4 --target snr-block-server snr-block-protocol-test \
    snr-device-preflight-test snr-linear-attn-test snr-full-attn-test snr-moe-test
ctest --test-dir build-snr-block --output-on-failure --no-tests=error \
    -R '^snr_(block_protocol|block_server|device_preflight|linear_attn|full_attn|moe)$'
```

## Block-0 reference from the llama.cpp graph

`snr-block-reference` gives the expected output of `snr-block-client`, computed by
libllama and not by SNR. It decodes the same embeddings through the whole model and
copies the tensor `l_last-0`, the residual streams after block 0, with the
evaluation callback of the scheduler. It uses no SNR hyper-connection, attention or
MoE code.

**Status: run on 2026-12-28, with exact agreement on one 6-row CPU test.** See the
[recorded result](#observed-laptopreds-block-0-2026-12-28).

`LLAMA` is a llama.cpp tree at revision `489b7443`, with its shared libraries in
`build/bin`. The project is separate: no other build includes it.

```sh
cmake -S src/server/snr/reference -B build-snr-reference \
    -DCMAKE_BUILD_TYPE=Release -DSNR_TOKENIZER_ROOT="$LLAMA"
cmake --build build-snr-reference --target snr-block-reference -j4
```

As for the other programs, `-DSNR_COMMON_LIBRARY=...` selects another
`libspearkacommon.a`. Run it where the shards are, with the input file given to
`snr-block-client`:

```sh
build-snr-reference/snr-block-reference \
    --model /absolute/model-00001-of-00003.gguf \
    --input-f32 smoke.f32 --output-f32 block-reference.f32 --threads 4
```

- Give the first shard only: libllama finds the others from its name.
- The input is 1 to 8 rows of 2048 finite native FP32 values. The output has the
  layout of `snr-block-client`: 4 streams of 2048 values per row, 196,608 bytes for
  6 rows.
- The rows are decoded one by one, at positions 0, 1, 2..., in one context that
  keeps the recurrent state, as the SNBK worker does.
- The callback requires the exact name, FP32, `[2048, 4, 1]`, contiguous strides
  and finite values, once per decode. Every decode must succeed through all the
  blocks before the output appears, as a new file of mode 0600. An existing file is
  never overwritten.
- An embedding has no token ID. libllama then hashes its placeholder, the image
  token or else EOS, for the n-gram memory. This is applied before block 1, so it
  does not change `l_last-0`; the later blocks and the logits have no meaning.
- Everything runs on the CPU, even with a CUDA libllama. The weights are memory
  mapped and not repacked. **The whole model is read, not only block 0**: on a shared
  host, check the free memory first, because the page cache competes with the
  running services.

### Comparison

`compare_block.py` needs only the Python standard library. Copy the reference to the
laptop, then:

```sh
python3 src/server/snr/reference/compare_block.py block-reference.f32 residual.f32
```

It prints the SHA-256 of both files, then the maximum absolute error, RMS,
normalized error (L2 of the error over L2 of the reference) and reference peak, for
the file, each row and each stream. Without a limit, it gives no verdict and exits
with status 3. `--max-abs` and `--max-normalized` set limits, and need a `--reason`,
which is printed. The normalized limit applies to each stream of each row. It accepts
1 to 16 rows. `--base REFERENCE_INPUT CANDIDATE_INPUT` also compares what a module added
to its input streams, with its own limit, `--max-change`.

There is no default limit. The recorded run met a limit of 0, but this does not
justify a limit for other inputs, CPUs or backends:

- With the same GGML revision, build options and CPU, the expected difference is
  small, possibly zero. `--max-abs 0` is the first test, and a failure there is a
  difference to explain, not an error in itself.
- With different CPUs, the kernels accumulate in another order. Q8_0 and BF16
  products also round their input, so a tiny change can move a value by a whole
  quantization step, and could change the selected experts.
- To justify another limit, measure the reference against itself, for example built
  or run on the two CPUs involved, and use that difference. Do not derive the limit
  from the error being judged.

The reference and SNR share the GGUF weights and, at the same revision, the GGML
kernels. Agreement shows that SNR builds the same graph and keeps the same state; it
does not validate the kernels. It covers neither CUDA nor the other blocks.

## PLE reference from the llama.cpp graph

`snr-block-reference` has a second mode, for the n-gram memory (PLE) at the start of
block 1. It captures the residual streams just before and just after `build_ple()`.

**Status: run on 2026-12-29, with exact agreement on the 16-token CPU test.** See the
[recorded result](#observed-ple-result). The option `--block1-f32` was added later, and run
the same day for [blocks 0 and 1](#observed-laptopreds-blocks-0-and-1-2026-12-29).

```sh
build-snr-reference/snr-block-reference \
    --model /absolute/model-00001-of-00003.gguf \
    --ple-before-f32 ple-before.f32 --ple-after-f32 ple-after.f32 --threads 4
```

- The input is the 16 synthetic tokens of `src/include/common/snr/ple_fixture.h`,
  compiled into this program and into the client's `snr-ple-verify`. No token ID is
  sent or read from a file. A model with another PLE EOS token is refused.
- **The entries are real tokens, not embeddings.** libllama stores their IDs in its
  cells, from which the graph hashes each n-gram. With embeddings, as in the block-0
  mode, it would hash a placeholder.
- The tokens are decoded one by one in one context, which keeps the token and the
  convolution history. The sequence repeats a trigram, has isolated and doubled EOS, and
  is longer than the 9 past positions that the convolution reads.
- The input of the module is `l_last-0`. **Its output has no stable name in the
  graph**: it is recognized by its operands,
  `l_last-0 + (ple_gated_value-1 + ple_conv_out-1)`. Each tensor must appear exactly
  once per decode, with the checks of the block-0 mode.
- `--block1-f32 FILE` also writes `l_last-1`, the streams after the whole of block 1, from
  the same decodes. It needs the two PLE files: with embeddings, block 1 would have no
  meaning.
- `--blockN-f32 FILE` writes `l_last-N` in the same way, for any `N` from 1 to 39. Several of
  these options can be given, for the same decodes. The graph is not modified: the callback only
  copies tensors that the graph already names. A block that the model does not have stops the
  program after the first decode. **Only `N` = 1, 3 and 39 have a recorded run.**
- `--logits-f32 FILE` writes the logits of the same decodes, given by `llama_get_logits_ith()`:
  see the [output head](#output-head). The other captures do not change.
- Each output is 16 x 4 x 2048 FP32 values, 524,288 bytes, in the block-0 layout. The
  files are new, of mode 0600, and appear only after every decode succeeded.
- As in the block-0 mode, everything runs on the CPU and the whole model is read.

The [client README](../../../client/snr/README.md#real-weight-validation-snr-ple-verify)
gives the whole procedure and the comparison.

### Observed PLE result

Distributed block 0, then the PLE stage on the laptop, give exactly the streams of the
original llama.cpp graph before and after the module, for the 16 fixture tokens.

| Side | Setup |
|---|---|
| Candidate | Block 0 split between the laptop CPU and the REDS worker, CPU backend, over one SSH connection; then `snr-ple-verify` on the laptop CPU, with the private package exported at `f490fb0f` (11,542,705,600 bytes) |
| Reference | `snr-block-reference` on REDS, llama.cpp revision `489b7443`, CPU, 4 threads, real token inputs; invocation `131031a6493440b1a191bc9967288ad0`, result `success`, exit status 0 |

The model is Qwen4-35B-A3B in Q8_0, with its real weights. The token IDs are compiled
into the program on each side; none is sent over SNBK.

| Streams, 16 x 4 x 2048 FP32, 524,288 bytes | SHA-256, reference and candidate |
|---|---|
| Before the PLE | `6f6e51bed56711156d8b069e32a8c7ca7bae44a867c3d9a2f6289da2e435bab2` |
| After the PLE | `a27526fc5830ba7c87e5416386c1be623aef4a7099614513d89789e78e287584` |

- `cmp` exited with status 0 for both pairs.
- `compare_block.py`, with `--max-abs 0` and `--max-change 0`, gave `WITHIN_LIMITS`:
  maximum absolute error 0, RMS 0, no differing value, `worst_change_normalized` 0.
- The targeted builds of `snr-ple-verify`, `snr-ple-test` and `snr-block-reference`
  succeeded. CTest `snr_ple`: 1/1 passed, 0.02 s.

Timing of the candidate, for one cold run of 16 tokens:

| Step | Time |
|---|---|
| Block 0, per token | p50 21.3744 ms, p95 23.9587 ms |
| Block 0, 16 tokens | 345.401 ms |
| SNBK hello, separate | 576.914 ms |
| PLE on the laptop, 16 tokens, 9-position history | 51.061 ms |

Block 0 sent 262,912 bytes and received as many, SNBK framing included.

Limits of this result:

- **One cold run of one 16-token sequence, on CPU.** It is not a general benchmark, and
  guarantees nothing for other inputs or CPUs. CUDA was not tested.
- Only block 0 and the PLE at the start of block 1 are covered: neither the rest of
  block 1 nor the logits were validated.
- Both sides share the weights and the GGML kernels, which are therefore not validated.
- This is no guarantee of confidentiality: the token IDs are not sent, but the worker
  receives activations, from which text might be inferred.

## Output head

The head turns the residual streams after block 39 into logits. It runs on the client only: SNBK
does not change, and no logit, token ID or text is sent.

**Status: run on the real weights at commit `ffcc7f1e`, with exact agreement of the logits on one
16-token CPU test.** See the [recorded result](#observed-local-output-head-and-logits-2026-12-29).

It follows the end of the graph in `qwen4exp.cpp`, revision `489b7443`. For the 4 streams `x` of one
token:

```text
n      = rms_norm(x) * output_hc_norm          for each stream; there is no output_norm
low    = silu(output_hc_down n / 4)            256 values, from the 4 streams together
g      = sigmoid(output_hc_up low)             one gate for each value of each stream
mixed  = (n0 g0 + n1 g1 + n2 g2 + n3 g3) / 4   2048 values
logits = P mixed                               P is output.weight, or token_embd.weight
```

- This is the mixer of a block without its injection weights: nothing is added back to the streams.
- The reference calls it without a layer number. It therefore never uses the fused operation
  `ggml_dsv4_hc_pre_gated()` of the blocks, but a separate product and sum. The client does the same.
- The loader looks for `output.weight` first. **If it is absent, the output is tied**: the token
  embedding is loaded a second time as `P`. The metadata has no field for this.
- The MTP blocks have their own mixer, `blk.N.nextn.hc_head_*`, which is not used here.

The client side is in the
[client README](../../../client/snr/README.md#output-head-snrhead), with the whole procedure.

### Output head package

`snr-hc-export --head OUTPUT SHARD1 [SHARD2 ...]` is the exporter of the
[hyper-connection packages](#hyper-connection-package), with the same checks of the shards and the
same private output. Give all the shards, in order: only then is a missing `output.weight` a proof
that the output is tied. It prints what it found:

```text
output head: tied=0|1 projection=NAME type=TYPE rows=V
```

- The package holds the three `output_hc_*` weights, and `output.weight` if the model has it. Names,
  dimensions, types and bytes do not change.
- If the output is tied, the embedding is not copied. The package holds its SHA-256, and the client
  uses its existing [client package](#client-model-package).
- The metadata are the five model fields of an HC package, `snr.head_package.version` (uint32, 1),
  `snr.head_package.vocabulary` (uint32), `snr.head_package.tied` (bool) and, only if tied,
  `snr.head_package.embedding_sha256`.
- The matrices are F32, BF16 or Q8_0. Another type is refused, and the message gives the type and the
  dimensions found.
- Any other `output*` or `token_embd.*` tensor is refused. So are the metadata `prism.hadamard.*` and
  `general.tensor_extra.*`: with them, or with a `.scale` or `.input_scale` tensor, the reference
  would not compute a plain product.

The test of the hyper-connection exporter covers this mode too, on synthetic shards.

### Logits from libllama

`snr-block-reference --logits-f32 FILE` writes the logits of the 16 fixture tokens, in the PLE mode
only. They are those of `llama_get_logits_ith()` after each decode, in the order of the tokens, one
row of the vocabulary size per token. The graph is not modified, and the other files are the same as
without the option. The model and the memory needs are those of the
[PLE reference](#ple-reference-from-the-llamacpp-graph).

### Comparison of the logits

`compare_logits.py REFERENCE CANDIDATE` needs only the Python standard library. It expects 16 rows of
248,320 values, unless `--rows` and `--vocabulary` say otherwise. For each row, it prints the errors,
whether the largest logit has the same index, and the margin between the two largest reference
logits. It never prints an index. As for `compare_block.py`, a limit needs a `--reason`, and status 3
means that no limit was given. With a limit, every row must also have the same index.

- **Start with `--max-abs 0`.** Both sides start from the same 524,288 bytes, whose agreement was
  [recorded](#observed-laptopreds-all-40-main-blocks-2026-12-29), and run the same GGML revision, on
  one row at a time, with 2 threads. No other difference is expected than that of the two CPUs and
  of their C library, whose exponential GGML uses in the sigmoid.
- If the result is not 0, first check that `block39-reference.f32` and `block39.f32` are identical.
  Then run `snr-head-verify` where the reference ran, on the same input. If that output is exact, the
  graph is right, and the difference between the outputs of the two machines is the limit to give.
  If it is not, the graph or the setup differs: do not raise the limit.
- **An error below half the margin cannot change the index** of that row. This is what greedy
  decoding needs, but it is not a proof that the graph is right.

### Logits of a projection on CUDA

The client can compute `P mixed` on a
[local GPU](../../../client/snr/README.md#projection-on-a-local-gpu). `mixed` still comes from the CPU,
bit for bit. The product does not: the CUDA kernels round the input of a Q8_0 product, and add the terms,
in another way. A limit of 0 is therefore not expected to hold.

**Status: run on a laptop RTX 4060, within the limits below on the 16 fixture rows.** See the
[recorded result](#observed-local-cuda-projection-2026-12-29).

1. Run `compare_logits.py` without a limit, with the independent CPU reference first. Status 3 is then
   normal. Check that the index of the largest logit is the same on all 16 rows, and record the errors.
2. Choose `--max-abs` from these errors and from the smallest margin, then run it again with a
   `--reason`. The smallest margin of the 16 recorded rows is 0.0531: below 0.0265, no index can
   change.
3. If the errors are larger than that, do not raise the limit. Run `snr_head_cuda`, then compare again
   with `GGML_CUDA_DISABLE_GRAPHS=1`, which turns off the recorded CUDA graphs.

A pass covers the projection on these rows only. It validates neither the CUDA worker nor a generated text.

Two generations then used this projection, with the same limits: see the
[recorded runs](#observed-generation-with-the-local-cuda-projection-2026-12-29). One of their rows has a margin of
0.0030, so there the limit of 0.0265 alone does not protect the index: it was checked separately, on every row.

## Greedy generation reference

`snr-generate-reference` generates text with the original model in libllama. It gives the expected
output of [`snr-generate-client`](../../../client/snr/README.md#greedy-generation-snr-generate-client).

**Status: compiled, and its synthetic CTest passed. Not run on the real weights**: no generated token has
been compared with the original model. See the
[recorded generation](#observed-laptopreds-greedy-generation-2026-12-29) for the reason.

```sh
cmake -S src/server/snr/reference -B build-snr-reference \
    -DSNR_TOKENIZER_ROOT=/path/to/pinned/llama.cpp
cmake --build build-snr-reference --target snr-generate-reference
ctest --test-dir build-snr-reference -R '^snr_generate_reference$' --output-on-failure --no-tests=error

build-snr-reference/snr-generate-reference --model /absolute/model-00001-of-00003.gguf \
    --prompt-file prompt.txt --sampling greedy --max-new-tokens 16 --context 64 \
    --output-text reference.txt --output-tokens reference.tokens \
    --output-logits reference-logits.f32 --threads 2
```

- The tokenizer, the graph and the logits are those of libllama, without a callback. The program
  decodes one token at a time, prompt included, as the client does. It uses `llama_process()` with the
  type `DECODE`: in the pinned revision, `llama_decode()` is deprecated.
- **It shares the generation loop with the client**: options, choice of the largest logit, stop
  conditions and file formats. An error there would not show in a comparison. `snr_generation` tests
  that code alone.
- Use synthetic prompts only: this program needs the prompt where the shards are.
- The CTest covers refused command lines only. A real run needs the model.

### Comparison of two generations

```sh
python3 src/server/snr/reference/compare_generation.py reference.tokens client.tokens \
    --logits reference-logits.f32 client-logits.f32 \
    --max-abs 0 --reason 'same GGML revision, kernels, threads and row shape'
```

It compares the prompt tokens, the generated tokens and the stop reasons, then the logits of each
position that decoded the same tokens on both sides. It also checks that each row of logits gives the
token chosen from it. No token ID is printed.

| Status | Meaning |
|---|---|
| 0 | Same tokens and stop reason; logits, if given, within the limit |
| 1 | Another token or stop reason, or logits outside the limit |
| 2 | Invalid file or option |
| 3 | Same tokens, but logits given without a limit |

If the tokens differ, the last row compared is the one that made the first different choice. Its margin
and its error tell whether a small numerical difference can explain it.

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

## Observed laptop–REDS block 0, 2026-12-28

The whole of block 0, split between the laptop and REDS, gives exactly the output
of the original llama.cpp graph on one 6-row CPU test. This run used SNBK version 1.

| Side | Setup |
|---|---|
| Candidate | SPEARKA commit `40bc030245f78a89d4c9915075689b60aaadbdfc`: hyper-connections on the laptop, attention and MoE in the REDS worker, CPU backend, one persistent SSH session |
| Reference | `snr-block-reference` with the original llama.cpp, revision `489b7443e8611f256bef3bdd0d3344ec4510060d`, CPU, 4 threads: tensor `l_last-0` |

Both sides used the three real GGUF shards and the same 6 synthetic embedding rows,
supplied locally and processed in sequence. The input SHA-256 is
`9bd2ca78b310764e422944e9693767fa7daf08632b2e46a1bcb7a872318a18aa`.

Commands, with the builds described above:

```sh
# laptop: candidate
python3 src/client/snr/snr_ssh.py --mode block --host USER@REDS_HOST \
    --client ./build-snr-block-client/snr-block-client \
    --worker /absolute/remote/snr-block-server \
    --shard /absolute/model-00001-of-00003.gguf \
    --shard /absolute/model-00002-of-00003.gguf \
    --shard /absolute/model-00003-of-00003.gguf \
    --hc-package hc.gguf --input-f32 smoke.f32 --output-f32 residual.f32

# where the shards are: reference, on a copy of the same input
build-snr-reference/snr-block-reference \
    --model /absolute/model-00001-of-00003.gguf \
    --input-f32 smoke.f32 --output-f32 block-reference.f32 --threads 4

# laptop: comparison, after copying the reference back
sha256sum smoke.f32 block-reference.f32 residual.f32
cmp block-reference.f32 residual.f32
python3 src/server/snr/reference/compare_block.py \
    --max-abs 0 --max-normalized 0 \
    --reason 'Exact FP32 agreement with pinned original graph' \
    block-reference.f32 residual.f32
```

Numerical result:

- The reference exited with status 0. Each output has 6 x 4 x 2048 FP32 values,
  196,608 bytes, and mode 0600.
- Both outputs have the SHA-256
  `d32ad564957713aaaa3e988ed141973b958ea0228a5eabfa2f002701705c7907`, and `cmp`
  exited with status 0.
- `compare_block.py` gave the verdict `WITHIN_LIMITS`: maximum absolute error 0,
  RMS 0, normalized error 0, and no differing value among the 49,152.

Timing of the candidate, for one cold run of 6 tokens:

| Step | p50 | p95 |
|---|---|---|
| Whole row, end to end | 23.4406 ms | 25.1409 ms |
| Attention cut | 11.0146 ms | 12.6197 ms |
| MoE cut | 10.3661 ms | 11.8319 ms |

The 6 rows took 139.731 ms in total. The handshake is separate: 645.381 ms. Each
token sent 16,432 bytes and received as many, SNBK framing included, which is
98,592 bytes in each direction for the 6 rows.

Limits of this result:

- **The agreement is exact for this test only**: one input, 6 tokens, these
  revisions and the CPU backend. It guarantees nothing for other inputs or CPUs.
- **Nothing is shown for a GPU.** No inference service was stopped for this test.
- The reference and SNR share the weights and the GGML kernels: the result validates
  the graph and its state, not the kernels.
- The cuts include the worker's computation, SSH and the network. They are not a bare
  RTT, and 6 tokens without warm-up are not a performance benchmark.
- Only block 0 is covered: there is no full-model generation.
- This is not cryptographic confidentiality: the worker receives the activations in
  clear.

## Observed laptop–REDS blocks 0 and 1, 2026-12-29

Block 0, the PLE and block 1, split between the laptop and REDS, give exactly the streams
of the original llama.cpp graph after block 1, for the 16 synthetic fixture tokens. The
commands are in the
[client README](../../../client/snr/README.md#blocks-0-and-1-with-the-ple).

| Side | Setup |
|---|---|
| Candidate | Hyper-connections and PLE on the laptop, attention and MoE of both blocks in the REDS worker, CPU backend, SNBK version 2 over one real SSH connection |
| Worker | `snr-block-server`, SHA-256 `02c9df0de501b34588f50b0e63583f6b603ca2b238cdd02597ce5be820974657` |
| Reference | `snr-block-reference --block1-f32`, llama.cpp pinned at revision `489b7443`, CPU, 4 threads: tensor `l_last-1`; invocation `30e2fd52bb524e49be1341363be19716`, exit status 0 |

The model is Qwen4-35B-A3B in Q8_0, with its real weights. No token ID is sent over SNBK.

The hyper-connection package of block 1 (`snr-hc-export --layer 1`) has 6 tensors,
13,011,680 bytes and mode 0600. Its SHA-256 is the same on the laptop and on REDS:
`3fb246d813a76f0c2144e1bca5e4c3a5b97396e4ffdf46ebe6326a13d2705260`.

Numerical result:

- Each output has 16 x 4 x 2048 FP32 values, 524,288 bytes. Both have the SHA-256
  `3f9464593598f4ac4468408314a81f4a52e532b156cb79675f08a2cf81ba93c9`, and `cmp` exited
  with status 0.
- `compare_block.py` gave `WITHIN_LIMITS`: maximum absolute error 0, RMS 0, normalized
  error 0, `differing=0`.
- The targeted builds of the server, client and reference exited with status 0. CTest
  `snr_block_protocol`: 1/1 passed, 0.01 s; `snr_block_client`: 1/1 passed, 1.08 s.

Timing of the candidate, for one cold run of 16 tokens:

| Step | p50 | p95 | Total |
|---|---|---|---|
| Row | 47.2253 ms | 51.6022 ms | 754.21 ms |
| PLE on the laptop | 2.40488 ms | 3.37709 ms | 37.5484 ms |

The SNBK hello took 811.975 ms. Excluding it, 526,336 bytes went in each direction.

Limits of this result:

- **One cold run of one 16-token sequence, on CPU.** It is not a benchmark, and guarantees
  nothing for other inputs or CPUs. CUDA was not tested.
- Only blocks 0 and 1 are covered: neither the other blocks nor the logits were validated.
- Both sides share the weights and the GGML kernels, which are therefore not validated.
- This is not cryptographic confidentiality: the worker receives the activations in
  clear.

## Observed laptop–REDS blocks 0 to 3, 2026-12-29

Blocks 0 to 3, with the PLE of block 1 and the full attention (QSA) of block 3, split between
the laptop and REDS, give exactly the streams of the original llama.cpp graph after block 3,
for the 16 synthetic fixture tokens. The commands are in the
[client README](../../../client/snr/README.md#first-four-blocks).

| Side | Setup |
|---|---|
| Candidate | SPEARKA commit `ff24fc7e`: hyper-connections and PLE on the laptop, attention and MoE of the four blocks in the REDS worker, CPU backend, SNBK version 3 with 4 blocks and a context of 16, one SSH connection |
| Worker | `snr-block-server`, SHA-256 `9975e20c23d0da8cd5d2b9a3a45aa0507610d270a21f32c62366e9c6d3a9ab64` |
| Reference | `snr-block-reference --block3-f32`, SHA-256 `51954edbbb7232b7e4c1492c6dd11015202de8cb86b2addb2a89a6797ed445b1`, original llama.cpp pinned at revision `489b7443`, CPU, 2 threads: tensor `l_last-3`; unit invocation `c0554c5f98504e2a86058d02e1344da9`, exit status 0 |

The hyper-connection packages of blocks 2 and 3 have 13,011,680 bytes each and mode 0600:

| Package | SHA-256 |
|---|---|
| Block 2 | `4d0df1eed4fde621485981fd01daa055727229b611058ce3e3278a15f0728b41` |
| Block 3 | `6b02b0670d57d2af972f7a1f141f8cbe16100e7bddd5cdbc15a694b7842d302f` |

The loader read these types for the attention weights of block 3 on the real shards:

| Weights | Type |
|---|---|
| `attn_q`, `attn_k`, `attn_v`, `attn_output` | Q8_0 |
| `attn_q_norm`, `attn_k_norm` | F32 |
| `indexer.q_proj`, `indexer.k_proj` | BF16 |
| `indexer.q_norm`, `indexer.k_norm` | F32 |

Numerical result:

- Each output has 16 x 4 x 2048 FP32 values, 524,288 bytes, and mode 0600. Both have the
  SHA-256 `1fac28ce8895b8aa6eeaf292101625140096014b9adc81b90ecbfe0bc9e5f200`.
- `compare_block.py` and `cmp` exited with status 0: maximum absolute error 0, RMS 0,
  normalized error 0, `differing=0`.
- The targeted builds of `snr-block-server`, `snr-block-protocol-test`,
  `snr-linear-attn-test`, `snr-full-attn-test`, `snr-moe-test`, `snr-block-client` and
  `snr-block-reference` succeeded. CTest: 5/5 passed on the server side, 0.61 s, and 1/1 on
  the client side, 3.19 s.

Timing of the candidate, for one cold run of 16 tokens:

| Step | p50 | p95 | Total |
|---|---|---|---|
| Row, four blocks and the PLE | 143.838 ms | 207.979 ms | 2345.07 ms |

The SNBK hello took 2653.09 ms. Excluding it, 1,052,672 bytes went in each direction.

Limits of this result:

- **One cold run of one 16-token sequence, on CPU.** It is not a benchmark, and guarantees
  nothing for other inputs or CPUs. CUDA was not tested.
- **The QSA selection did not drop any token.** The first 2,051 tokens are all selected, so
  the pruning remains untested on the real model.
- Only blocks 0 to 3 are covered: neither the other blocks nor the logits were validated.
- Both sides share the weights and the GGML kernels, which are therefore not validated.
- This is not cryptographic confidentiality: the worker receives the activations in
  clear.

## Observed laptop–REDS all 40 main blocks, 2026-12-29

The 40 main blocks, with the PLE of block 1, split between the laptop and REDS, give exactly
the streams of the original llama.cpp graph after block 39, for the 16 synthetic fixture
tokens. The commands are in the
[client README](../../../client/snr/README.md#all-main-blocks).

| Side | Setup |
|---|---|
| Candidate | SPEARKA commit `62df9684`: hyper-connections and PLE on the laptop, attention and MoE of the 40 blocks in the REDS worker, CPU backend, SNBK version 3 with 40 blocks and a context of 16; unit invocation `c7240896f46043d7b71486598b5034a8`, exit status 0 |
| Worker | `snr-block-server`, SHA-256 `b118339713b481f035af13760649e80c3df055e942d696a237036711319fbc47`, `--memory-limit 40000` |
| Reference | `snr-block-reference --block39-f32`, SHA-256 `bd75de607b324a07a89ce6914688654c6992f72cb57382100459395a21ba8e89`, original llama.cpp pinned at revision `489b7443`, CPU, 2 threads: tensor `l_last-39`; unit invocation `214fc9b603fe4e3b84f001cdeb146520`, exit status 0 |

The hyper-connection packages of blocks 4 to 39 were exported and copied to the laptop. The 36
digests were verified there; the SHA-256 of their manifest is
`b93ec8390f80aaeb326316a5c9ad4bfa9c48b07afcfdadd65f69c357c166dee1`.

Memory plan printed by the worker for the real shards:

| Field | Value |
|---|---|
| Blocks | 40: 30 linear, 10 with full attention |
| `weights_bytes` | 35,840,709,120 |
| `states_bytes` | 73,400,320 |
| `total_bytes` | 36,182,544,896, or 34,507 MiB rounded up |

With `--memory-limit 1`, the worker stopped with status 1 before loading any weight.

Numerical result:

- Each output has 16 x 4 x 2048 FP32 values, 524,288 bytes, and mode 0600. Both have the
  SHA-256 `a7293c04e3a7eb93b525062ad9b6546bf22768c740dea429eef28d88a45586cd`.
- `compare_block.py` and `cmp` exited with status 0: maximum absolute error 0, RMS 0,
  normalized error 0, `differing=0`.
- The targeted builds of the block server, the protocol, linear, full-attention, MoE and HC
  export tests, the block client, the HC test and the reference succeeded. CTest: 6/6 passed on
  the server side, 2.06 s, and 2/2 on the client side, 16.98 s.

Timing of the candidate, for one cold run of 16 tokens:

| Step | p50 | p95 | Total |
|---|---|---|---|
| Row, 40 blocks and the PLE | 889.996 ms | 942.727 ms | 14306.6 ms |

The SNBK hello took 9941.91 ms. Excluding it, 10,526,720 bytes went in each direction.

Limits of this result:

- **One cold run of one 16-token sequence, on CPU.** It is not a benchmark, and guarantees
  nothing for other inputs or CPUs. CUDA was not tested.
- **The QSA selection did not drop any token**, as for four blocks: pruning needs more than
  2,051 tokens, and remains untested on the real model.
- The streams after block 39 are not logits: this run covers neither the
  [output head](#output-head) nor the generation of text. The head was
  [run later](#observed-local-output-head-and-logits-2026-12-29).
- Both sides share the weights and the GGML kernels, which are therefore not validated.
- This is not cryptographic confidentiality: the worker receives the activations in
  clear.

## Observed local output head and logits, 2026-12-29

The 40 main blocks split between the laptop and REDS, then the output head on the laptop, give
exactly the logits of the original llama.cpp for the 16 synthetic fixture tokens. The commands are in
the [client README](../../../client/snr/README.md#real-weight-validation-snr-head-verify).

| Side | Setup |
|---|---|
| Candidate | SPEARKA commit `ffcc7f1e`: streams after block 39 of the split chain, CPU backend, then `snr-head-verify` on the laptop CPU, 2 threads |
| Reference | `snr-block-reference --logits-f32`, original llama.cpp, CPU, 2 threads; unit invocation `08b7b712d9b74caaaf060aae65b9d103`, exit status 0 |

The head package, `Qwen4-head-ffcc7f1e.gguf`, stays on the laptop:

| Field | Value |
|---|---|
| Projection | `output.weight`, Q8_0, 248,320 rows: the output is **not tied** |
| Tensors | 4 |
| Size and mode | 548,766,336 bytes, 0600 |
| SHA-256 | `dd7dc9806acebfb01dffa9c456030713bf1f8422903ea781ed22e0b4929978b0` |

Numerical result:

- The streams after block 39 are identical on both sides: `cmp` exited with status 0.
- Each logit file has 16 x 248,320 = 3,973,120 FP32 values, 15,892,480 bytes, and mode 0600. Both
  have the SHA-256 `2dd93c62a17a3f15c4a3cdc880f3a83299ed9403e87bd76f6ff2c95fff974c63`, and `cmp`
  exited with status 0.
- `compare_logits.py` exited with status 0: maximum absolute error 0, RMS 0, normalized error 0, no
  differing value, same largest logit in 16 rows of 16. The smallest margin between the two largest
  logits is 0.0531044006.
- CTest: `snr_head` 1/1 passed, 0.04 s; `snr_hc_export` 1/1 passed, 0.20 s.

The head took 492.728 ms for the 16 rows, on the laptop CPU with 2 threads.

Limits of this result:

- **One 16-token sequence, on CPU.** It is not a benchmark, and guarantees nothing for other inputs
  or CPUs. CUDA was not tested.
- The tokens are fixed: none was chosen from the logits. This run is not a generation of text.
- **The QSA selection did not drop any token**: that needs more than 2,051 tokens.
- Both sides share the weights and the GGML kernels, which are therefore not validated.
- This is not cryptographic confidentiality: the worker receives the activations in
  clear.

## Observed local CUDA projection, 2026-12-29

The output head ran on the laptop with its projection on the local GPU, on the 16 synthetic fixture rows
and the real weights. **The logits are within the chosen limits of the original CPU ones, with the same
largest logit in every row. They are not identical.** The procedure is in the
[client README](../../../client/snr/README.md#projection-on-a-local-gpu).

| Item | Value |
|---|---|
| Code | SPEARKA commit `2c8c39dc` with uncommitted changes; SHA-256 of `projection.cpp`: `601ea65cd4eb5d8e68d6ac10ad713f8cac1c378720c982b242d1ba1ef5dad844`, of `projection.h`: `a54b987c5dd831d8608bc8c20c788cd413f19adc0d1ecda6455d3c984e157ecd` |
| Device | NVIDIA GeForce RTX 4060 Laptop GPU, compute capability 8.9, 7,807 MiB; 7,794 MiB free before the run, as noted by the operator |
| Candidate | `snr-head-verify --backend cuda`, 2 CPU threads, exit status 0: norm, gate and mean on the CPU, product with the Q8_0 `output.weight` on the device |
| Reference | The [original llama.cpp logits](#observed-local-output-head-and-logits-2026-12-29), computed on the CPU |
| Artifacts | `build/snr-phase4-489b7443/cuda-head-prep-2c8c39dc` and `head-cuda-build` beside it, on the laptop only |

Build, in two new directories. The existing CPU build of llama.cpp was kept:

| Part | Configuration |
|---|---|
| GGML | llama.cpp pinned at revision `489b7443`, target `ggml-cuda` only, in `llama/build-cuda` |
| Options | `Release`, `BUILD_SHARED_LIBS=ON`, `GGML_CUDA=ON`, `GGML_NATIVE=OFF`, `GGML_BACKEND_DL=OFF`, `CMAKE_CUDA_ARCHITECTURES=89`; `GGML_CUDA_GRAPHS` is `ON`, the default of that tree |
| Compilers | CUDA 12.0.140 (`/usr/bin/nvcc`) with GCC 12.4.0 as its host compiler (`CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12`); GCC 13.3.0 for C and C++ |
| Client | `Release`, `SNR_TOKENIZER_ROOT` on the llama.cpp tree, `SNR_HEAD_CUDA_BUILD` on `llama/build-cuda` |
| Libraries, from `ldd` | `libggml-base` and `libggml-cpu` from `llama/build`, only `libggml-cuda` from `llama/build-cuda` |

Numerical result:

- The output has 16 x 248,320 FP32 values, 15,892,480 bytes, and mode 0600. Its SHA-256 is
  `5bae20367679b978cb95406b0b801a158f9264b40edf0639504756b540ab5271`; that of the reference is
  `2dd93c62a17a3f15c4a3cdc880f3a83299ed9403e87bd76f6ff2c95fff974c63`.
- `compare_logits.py` gave `WITHIN_LIMITS`:

| Measure | Value | Limit |
|---|---|---|
| Largest absolute error | 5.7220459e-06 | 0.0265 |
| Largest normalized (L2) error of a row | 2.31229942e-07 | 0.005 |
| RMS error | 4.06826906e-07 | None |
| Same largest logit | 16 rows of 16 | All |
| Different values | 3,337,891 of 3,973,120 | None |

The absolute limit is below half the smallest margin of the reference, 0.0531044006: within it, no greedy
choice can change on these rows. The relative one is a budget of 0.5 % for each row.

Tests:

- CUDA build, on the device: `snr_head` and `snr_head_cuda`, 2/2 passed, 2.23 s, none skipped.
- CPU build of the client: 6/6 passed (`snr_block_client`, `snr_generation`, `snr_generate_client`,
  `snr_conversation`, `snr_check_generation`, `snr_head`).
- SPEARKA itself: 3/3 passed (`shell_snr_launcher`, `client_test_model_io`, `client_test_snr_backend`). The
  last one made 528 checks, on mocks.

Time and memory, for one run of 16 rows:

| | CPU projection | CUDA projection |
|---|---|---|
| Whole head, `total_ms` | 492.728 ms | 85.679 ms |
| Device buffer | None | 541,345,792 bytes |

- The ratio is 5.75. **It is that of the output head alone, not of a generation**, where the blocks
  and the network dominate. Both times include the CPU part of the head and the output file, and exclude
  the opening of the package and the copy of the weights to the device.
- The CPU time is that of the earlier run recorded above, by another build. Each one is a single run.
- The buffer holds the weights, one input row and one row of logits. It does not include the CUDA context or
  the working memory of the kernels, which were not measured.

Limits of this result:

- **One 16-token sequence, one device and one toolkit.** It guarantees nothing for other inputs, for a row
  with a smaller margin, or for another architecture.
- No text was generated in this run. The
  [generations](#observed-generation-with-the-local-cuda-projection-2026-12-29) came later.
- **Nothing is shown for CUDA on REDS.** The input rows come from the CPU worker. The
  [CUDA worker](#cuda-backend-of-the-block-worker) has still not run. No service was stopped.
- The reference is the original model on the CPU: it validates this product on these rows, not the other CUDA
  kernels.
- **This is not a security result.** The separate build only separates libraries. The logits are as sensitive
  as the text, and the clearing of the device memory after the run was not examined. With a remote worker,
  the activations are still sent in clear.

## Observed laptop–REDS greedy generation, 2026-12-29

`snr-generate-client` generated text from two synthetic prompts, with the 40 main blocks split between
the laptop and REDS. **The runs completed; their tokens were not compared with the original model.**

| Item | Value |
|---|---|
| Code | SPEARKA commit `afcbf903`, targets `snr-generate-client`, `snr-generation-test`, `snr-block-client`, `snr-token-client` and `snr-generate-reference` |
| Setup | Worker on the REDS CPU, SNBK version 3, one connection and one sequence per prompt, context 64, greedy, 12 new tokens at most |
| Unit | `spearka-snr-gen-afcbf903`, invocation `01a529c9931d45b490bfffad0d59dd31`: result success, inactive, `ExecMainStatus` 0 |
| Artifacts | `build/snr-phase4-489b7443/gen-afcbf903`, on the laptop only |

| | Prompt A | Prompt B |
|---|---|---|
| Exit status | 0 | 0 |
| Prompt tokens | 5 | 6 |
| Generated tokens | 12 | 12 |
| Decoded positions | 16 | 17 |
| Stop | `max_tokens` | `max_tokens` |
| Prefill | 8539.08 ms | 8185.96 ms |
| Decode | 15579.6 ms | 14080.4 ms |
| Row, p50 | 1505.88 ms | 1331.92 ms |
| Row, p95 | 2245.52 ms | 1623.75 ms |
| Rows, total | 23654.8 ms | 21713.7 ms |
| Bytes sent | 10,526,752 | 11,184,672 |
| Bytes received | 10,526,776 | 11,184,696 |
| Text file | 56 bytes | 62 bytes |
| Token file | 246 bytes | 274 bytes |
| Logits file, mode 0600 | 15,892,480 bytes | 16,885,760 bytes |

SHA-256 of the logits:

- A: `83a00ac8396a95654beec22cfcce2c3dcfabd99081be83ac9bc011bdd263552d`
- B: `9600d26fc5ae66c0a2e4f20ac22b18052d303cfec78a0313fa641766987bfa5d`

Tests on the same code: 3/3 passed on the client side, 14.52 s, and 1/1 for the reference, 0.08 s.
`token_integration.py` on the real client package: the ASCII, Unicode and space texts give exactly the
values of its scalar Q8_0 reader, and an empty text is refused.

[`check_generation.py`](../../../client/snr/README.md#self-check-of-a-generation) on these artifacts, on the
laptop:

| | Prompt A | Prompt B |
|---|---|---|
| Verdict | PASS | PASS |
| Generated tokens that are the argmax of their recorded row | 12 of 12 | 12 of 12 |
| Finite logits | all 3,973,120 | all 4,221,440 |

The test of the checker itself passed, 6 of 6.

What this shows:

- Each generated token is the greedy choice from the logits that the run recorded.
- The local tokenizer, embedding, hyper-connections, PLE and head, and the remote attention and MoE, run
  together for a whole generation. The state on the worker is kept from one token to the next.
- The sizes are consistent: the last generated token is not decoded, so there are
  prompt + generated − 1 rows of 993,280 bytes.

Limits of this result:

- **The autoregressive reference was not run on REDS.** `snr-generate-reference` needs the prompt where the
  shards are. An automatic safety review denied sending the text of the synthetic prompts, because
  prompts and token IDs must not leave the laptop. This rule was not worked around: neither was sent in
  another form.
- The exact results that remain valid are those of fixed tokens: the
  [40 blocks](#observed-laptopreds-all-40-main-blocks-2026-12-29) and the
  [logits](#observed-local-output-head-and-logits-2026-12-29). They support this run, but do not prove its
  tokens.
- `check_generation.py` checks a generation against its own logits. **It is not an independent oracle**:
  wrong logits with a consistent choice would pass.
- Two short prompts, on CPU: this is not a benchmark, and says nothing about the quality of the text.
  CUDA, a stop on an end-of-generation token, a full context and the QSA selection were not exercised.
- This is not cryptographic confidentiality: the worker receives the activations in clear.

## Observed native SPEARKA turn, 2026-12-29

SPEARKA itself ran one turn on the real model, through its provider selection: `spearka-chat eval snr-turn`
with the backend `snr_backend`, the 40 main blocks and the REDS CPU worker. **The answer is that of the
client run above, not one checked against the original model.**

| Item | Value |
|---|---|
| Code | SPEARKA commit `b28a923cc84b2715436225ceef2405382ae36cfc` |
| Unit | `spearka-snr-native-b28a923c`, invocation `6d58bf56307441849ade46ac40b0bdeb`: result success, exit status 0 |
| Controller | Complete at 13:40:31; the session was then resumed |
| Report | `SNR turn backend=snr_backend input_tokens=5 output_tokens=12 stop=max_tokens` |
| Answer | 56 bytes, mode 0600, SHA-256 `eb1124df061398b9d71c25c431eb5d253322f9b7509aaf42339929e2f1e2be31` |
| Comparison | `cmp`: identical to the text of prompt A of the generation above |
| Artifacts | `build/snr-phase4-489b7443/native-b28a923c`, on the laptop only |

What this shows: the dispatch of SPEARKA, `snr_ssh.py`, the client and the worker run together on the real
model, and the turn gives the same bytes as the client started by hand.

Limits of this result:

- **It is not an independent oracle.** Both texts come from the same client and worker. The original model
  still has not run on this prompt, for the reason given above.
- One raw prompt, without a chat template, cut by the limit of 12 tokens.
- The chat of `--provider snr` came later: this run says nothing about it. See the next section.

## Observed native SPEARKA chat, 2026-12-29

The text-only chat of `--provider snr` answered two turns on the real model, with the chat template of the
local GGUF package, the 40 main blocks and the REDS CPU worker. **The answers were not compared with the
original model.**

| Item | Value |
|---|---|
| Code | SPEARKA commit `2c8c39dcb6081b1ff9de56f5962b3ee25754a4d1` |
| Unit | `spearka-snr-chat-2c8c39dc`, invocation `fe3b6e7dfd4642bbad51fd4d775c2a33`: result success, `ExecMainStatus` 0, exit code 0 |
| Controller | Complete at 14:34:04; the session was then resumed |
| Setup | Context 256, worker on the REDS CPU |
| Log | 590 bytes, mode 0600, SHA-256 `67b359f6e8881d33551b1ca4b6f546a7debb300bcd1957446b88bb3ed1015306` |

| | Turn 1 | Turn 2, with the history |
|---|---|---|
| Input tokens | 28 | 54 |
| Output tokens | 8 | 8 |
| Subject of the synthetic question | France | Switzerland |
| Answer | Names Paris | Truncated |

What this shows: the template of the real package renders a conversation, and the second turn carries the
history of the first one through the whole path.

Limits of this result:

- **It is not an independent oracle**, for the reason given for the
  [greedy generation](#observed-laptopreds-greedy-generation-2026-12-29).
- Two short synthetic turns, on CPU. The second answer is incomplete, so it cannot be judged.
- CUDA, a full context and the QSA selection were not exercised.
- The worker receives the activations in clear.

## Observed REDS CUDA build and refused plans, 2026-12-29

The CUDA worker was built on REDS, and refused to start for lack of memory, as intended. **No CUDA inference has
run on REDS**: nothing is known yet about its results, its speed or its real memory.

| Item | Value |
|---|---|
| Code | SPEARKA commit `3121360c`; SHA-256 of its archive: `7dc38887d0822bc857d9013d34b86faf7d38de3533351a44f813ef40344d7429` |
| Directory | `/home/redsroot/spearka/snr-cuda-3121360c` on REDS, private |
| Unit | Invocation `18a4a27b6b4446ba95d7e2cde0c18534`: result success, exit status 0 |
| Compilers | CUDA 13.1.115, GCC 15.2.0 |
| GGML | llama.cpp pinned at revision `489b7443`, clean sources, architecture `120a` |
| Worker | `snr-block-server`, SHA-256 `1670f9a4034db240b4d0b39b4647bae7c643f46b45e0f6ed379c67389188b2ac` |
| Libraries, from `ldd` | The three GGML ones come from this build directory, not from the inference service |
| Test | CTest `snr_device_preflight`: 1/1 passed. **It simulates the device**: it does not test a GPU |

With `--memory-limit 1`, the worker read the headers of the real shards and stopped with status 1 for each of 1,
2, 3 and 4 blocks. It gave the needs of the [table above](#progressive-runs-1-to-4-blocks): 1,642, 2,516, 3,390
and 4,258 MiB, without the margin of 1,024 MiB. This check comes before any use of the device.

The GPU had 1,209 MiB free, less than one block needs. The active service (PID 8943 at that time) stayed healthy,
and the unrelated services were not touched. The normal PolicyKit check for stopping and starting a service was
refused, for lack of privilege. No stop was attempted, and this refusal must not be worked
around: a CUDA run needs memory freed by the operator of the host.

## Observed generation with the local CUDA projection, 2026-12-29

`snr-generate-client` generated text from two synthetic prompts, with its output projection on the laptop GPU and the
40 main blocks on the REDS CPU worker. **The tokens and the text are those of the earlier
[CPU runs](#observed-laptopreds-greedy-generation-2026-12-29), byte for byte. These are SNR runs too, not an
independent oracle.**

| Item | Value |
|---|---|
| Unit | Invocation `a63ee5d5381d45e3bd28f59b2c3bf741`: result success, exit status 0 for both prompts |
| Device | NVIDIA GeForce RTX 4060 Laptop GPU, buffer of 541,345,792 bytes |
| Setup | SNBK version 3, 40 blocks, context 64, greedy, 12 new tokens at most |
| Artifacts | `build/snr-phase4-489b7443/reds-cuda-3121360c/gen-head-cuda-fixed`, on the laptop only; generated files of mode 0600 |

`compare_logits.py` against the logits of the CPU runs gave `WITHIN_LIMITS` twice, with the limits chosen earlier for
the [16 fixture rows](#observed-local-cuda-projection-2026-12-29):

| | Prompt A | Prompt B | Limit |
|---|---|---|---|
| Rows | 16 | 17 | |
| Same largest logit | 16 | 17 | All |
| Largest absolute error | 6.67572021e-06 | 5.7220459e-06 | 0.0265 |
| Largest normalized (L2) error of a row | 2.34705844e-07 | 2.0780185e-07 | 0.005 |
| RMS error | 4.88619042e-07 | 4.69909663e-07 | None |
| Smallest margin of the reference | 0.0327882767 | 0.00302219391 | None |

The absolute limit does not protect an index whose margin is below 0.053, which is the case for both prompts. The
observed errors are far smaller than half of each margin, and the index was compared on all the 33 rows.

| | Prompt A | Prompt B |
|---|---|---|
| Prompt and generated tokens | 5 and 12 | 6 and 12 |
| Prefill | 6440.53 ms | 7779.2 ms |
| Decode | 13493.9 ms | 13576.1 ms |
| Rows, total | 19829.8 ms | 21250.2 ms |
| Bytes sent | 10,526,752 | 11,184,672 |
| Bytes received | 10,526,776 | 11,184,696 |

Limits of this result:

- **No end-to-end speedup is claimed.** Each time is a single run, and the blocks and the network dominate it.
- **The original model did not generate these texts.** Its autoregressive run needs the prompts on REDS, which was
  refused earlier; this was not worked around.
- Only the output projection used a GPU. The worker ran on the CPU.
- The QSA selection did not drop any token: the sequences have at most 17 decoded positions.
- The worker receives the activations in clear.

A first attempt stopped with exit status 2 in the argument parser of `snr_ssh.py`, before any SSH connection:
systemd had expanded the shell array of the command itself. The run above is another unit, started with
`--expand-environment=no`.

### Optional mixed-device block-0 calibration reference

The independent reference executable (the pinned original llama.cpp graph)
accepts `--cuda-block0 DEVICE` **only** with the block-0 embedding fixture.
This mode overrides the buffer type of the original graph's block-0
`attn_`, `ssm_` and `ffn_` weights, leaving HC, other blocks, the output
head and the default CPU mode unchanged. No prompt or token IDs are required.
It is not an all-CUDA graph. The evaluation callback must observe both
ordinary and expert matrix products on the explicitly selected device at
every position; otherwise it refuses to publish the capture. It copies an
FP32 residual only from host memory or that same device.

The preflight refuses unified memory, a non-dedicated/unavailable device and
less than 6 GiB free (4 GiB conservative estimated budget plus 2 GiB margin);
this estimate is not a memory reservation or a guarantee against concurrent
GPU allocation. The mode does not stop services or retry on CPU. The
`snr_block_reference_options` and `snr_generate_reference` negative tests
passed 2/2 on the isolated CPU build. No numeric CUDA qualification is implied
by these tests or by the existence of this option: a successful mixed-device
reference run and separate comparisons with the original CPU and SNR CUDA
captures are still required, and mixed placement may differ from the worker.

### CPU regression of the calibration executable, 2026-12-30

The exact calibration executable from commit `2f24ea2e` (SHA-256
`c078b1fcf6a02483092937b009b1875151dbb21002fb975fa7ae9551f163a7b8`)
was transferred alone to a private REDS directory. It was linked at runtime
against the installed original llama.cpp libraries at the same pinned revision,
not the earlier archived CPU binaries. The GPU had only 1209 MiB free, so the
CPU regression was run with `CUDA_VISIBLE_DEVICES=` and two threads using
the already present six-row synthetic embedding fixture. No prompt or token
IDs were transferred. Unit invocation `b89aa20f5ebb4264a2c2b037eec4cefd`
ended successfully (exit 0); the capture was l_last-0, 6 x 4 x 2048 FP32,
196608 bytes, mode 0600, SHA-256
`70f7854f809dba5038c9bab8d7cd78ed24b2d436b946f18347a7a48ba40dcbdf`.

| Metrics-only comparison | Maximum absolute error | RMS | Normalized L2 | Worst stream |
|---|---:|---:|---:|---:|
| Installed-runtime original CPU vs archived original CPU | 1.1920929e-07 | 4.65005236e-09 | 7.89723256e-08 | 2.10639677e-07 |
| Earlier SNR CUDA block 0 vs installed-runtime original CPU | 0.00368583202 | 9.45029545e-05 | 0.00160495356 | 0.00304389669 |

The two original CPU captures are not bit-identical: the libraries and build
options differ (including GGML_NATIVE, AVX, FMA and CUDA). The measured CPU
difference is on the scale of FP32 rounding, but its exact cause is not
isolated. The earlier SNR CUDA difference is much larger. Both comparisons
were metrics-only (compare_block exit 3); neither is a numerical qualification
against a predeclared tolerance. The mixed-device CUDA oracle remains unrun.
No inference service was stopped or altered.

### Independent mixed-device CUDA calibration, 2026-12-30

The original graph ran on REDS using the exact already deployed reference
executable and the existing six-row synthetic embedding fixture. GPU capacity
became available naturally. Unit launch invocation
`d87ff0769fbc4d72b4c2d86da20e73b0` and the remote exit file both record a
successful run (exit 0). Its preflight saw 7473004544 bytes free, and the
original loader placed 855.57 MiB of weights in CUDA0. For each of positions
0 through 5 the callback observed eight ordinary and three expert CUDA
matrix products. The capture `l_last-0` (6 x 4 x 2048 FP32, mode 0600,
196608 bytes) has SHA-256
`9f86aca796f95c5f6c47b38ba95643e35150abb7dfeb0662a0c85b3809b7a193`.
No service was stopped, and the GPU returned to 7683 MiB free with the
inference service healthy.

| Metrics-only comparison | Maximum absolute error | RMS | Normalized L2 | Worst stream |
|---|---:|---:|---:|---:|
| Installed original CPU vs original mixed CUDA block 0 | 0.00368583202 | 9.45029906e-05 | 0.00160495417 | 0.00304390886 |
| Original mixed CUDA block 0 vs earlier SNR CUDA block 0 | 1.1920929e-07 | 5.98409114e-09 | 1.01627523e-07 | 2.93367942e-07 |

These are metrics-only (exit 3), not retrospective PASS results.
The original mixed graph reproduces the earlier CPU-to-CUDA discrepancy
almost entirely: SNR and the original mixed CUDA graph now differ at the
scale of FP32 roundoff. The executable uses the original graph, but its
placement is mixed, not identical to the worker. This is evidence for
block 0 only, not yet for the remaining blocks, QSA, logits or generation.

### Predeclared holdout for block 0

The next independent check uses eight synthetic numerical embedding rows
(2048 FP32 components each), without tokenization, text or IDs. The rows are
defined by `0.02 * sin((r + 1) * (i + 1) * 0.013) + 0.01 * cos((r + 3) *
(i + 5) * 0.007)` for zero-based row r and component i. Generate once and
compare the byte-identical fixture on both runs. To qualify this holdout
against the mixed CUDA original, require max absolute error <= 2e-6 and
normalized L2 error of every stream <= 1e-5. These empirical engineering
limits are set before either holdout run, providing about 17x and 34x
headroom respectively over the independent calibration's observed maximum
absolute error and worst-stream error. They account for cumulative FP32
rounding on different builds and modest input variation; they are not
general error bounds or a guarantee of stable output tokens. Compare
both finite full residuals, require the original GPU-placement evidence,
and do not widen the limits if the holdout fails.

**Observed holdout result (2026-12-30): WITHIN_LIMITS.** The specification and
limits above were written before generating or running the fixture (the
pre-run documentation diff SHA-256 was
`8b6f0fac683d36b1199e152e40e014af9e82759b62863ae2fdd671814ab898c4`, unchanged
at comparison). The embedding file had SHA-256
`c121d133599c3806369e953245ef83801b9febda0d44e8a39b5619322c6a9e0c`,
65536 bytes and mode 0600 on both machines. The original mixed CUDA unit
(invocation `16cce1429def4c47806e47c247b6e831`) observed eight ordinary and
three expert CUDA matrix products at every position 0 through 7. The SNR
unit (invocation `a178442a90ca434d9aa47041330b8d31`) used SNBK v3, context
16, CUDA device 0 and the isolated worker from `3121360c`. Both units and
their exit files gave exit 0. Every output is 262144 bytes, mode 0600:

| Artifact | SHA-256 |
|---|---|
| Original mixed CUDA | `82b695829ab999678dfad8a75058a00392266307cf3772c820118452f23cdf20` |
| SNR CUDA | `25ab1f42a706f98c425d7bcf7961ca5020acdf4bbaa7b2331fe4f09d3ceba309` |

The independent comparison returned exit 0, max absolute error
1.1920929e-07, RMS 5.18238784e-09, normalized L2 4.61342689e-08, worst
stream 2.14187042e-07, within both predeclared limits. These eight positions
qualify the tested block-0 configuration only. The candidate's single run
measured p50 28.2797 ms, p95 53.544 ms, total 245.808 ms and 131584 bytes
in each direction excluding hello. This is not an end-to-end benchmark.
The GPU recovered 7683 MiB free and the existing service was healthy.
No data other than synthetic numerical activations crossed the SNR wire;
the separate reference received only the numerical fixture. No service
was stopped. Logs and captures are kept privately in
`build/snr-phase4-489b7443/ref-cuda-2f24ea2e/holdout`.

## Observed batched prefill (2026-12-30)

SNBK v4 (QBL3) is opt-in, with 2 to 8 consecutive prompt positions in a
frame, and a single position for autoregressive decoding. The frame size is
bounded to eight FP32 rows, its response must match its request, and all
rows are validated before any stage of the batch. Every batch goes through
the 40 blocks in layer order, with attention before MoE and ascending
positions within each stage. All PLE and HC work remains local, without
changing numerical precision. No implicit downgrade: v3 is unchanged by
default, and worker CUDA v4 is explicitly refused until qualified.

A real CPU laptop–REDS run used the same binary and libraries for v3 and
v4, two existing local synthetic prompts A/B, context 64, greedy 12, all 40
blocks, batch capacity 8. The host unit
`spearka-snr-batch-a6e2d47d`, invocation
`b7353c05016f425ab8119e812efff581`, finished 17:06:54 CET, all four
exit codes 0, with artifacts mode 0600 under
`build/snr-phase4-489b7443/batch-a6e2d47d`. Before and after the run the
GPU had 7683 MiB free and the inference service health was OK. No service
was stopped or restarted; no CUDA computation was used by these CPU runs.

| Prompt | v3 prefill/decode (ms) | v4 prefill/decode (ms) | v3 sent/received (bytes) | v4 sent/received (bytes) |
| --- | ---: | ---: | ---: | ---: |
| A (5 prompt, 16 decoded) | 24930.4 / 24931.7 | 2363.73 / 17616.4 | 10526752 / 10526776 | 10516512 / 10516536 |
| B (6 prompt, 17 decoded) | 8200.82 / 44139.7 | 2692.41 / 15280.2 | 11184672 / 11184696 | 11171872 / 11171896 |

The counters include SNBK headers and HELLO, not SSH/TCP framing.
Prefill request counts A 400→80 and B 480→80, while each decode position
still needs 80 exchanges. In the tested prompts this saves 10240 and 12800
bytes per direction (only headers); the raw activation volume is unchanged,
655360 bytes per direction per position. These are individual observed
timings under varying load, not a reproducible benchmark or a guarantee
of speedup. The 8-row prefill cap bounds added buffering. This grouping
does not make the activation cut private; equality, timing, lengths and
reconstruction threats remain.

All six comparisons (text, tokens and logits for each prompt) were exact
`cmp` exit 0. The 16 and 17 arrays contain 8,194,560 FP32 logits in total;
SHA256 for A in both modes
`83a00ac8396a95654beec22cfcce2c3dcfabd99081be83ac9bc011bdd263552d`,
and for B
`9600d26fc5ae66c0a2e4f20ac22b18052d303cfec78a0313fa641766987bfa5d`.
These also match the earlier archived v3 results, not an independent
autoregressive original-model oracle. Tested worker SHA256
`0b6ef3bbd6612678c858494feed1cd86117721b4e3d65bf32255543f27ee262e`;
client `50bf2b36c0e2bfd363488b375c0c1c1f179bae2a7bff26675d03f2d85991f8c8`.
Worker and matching GGML libs live in a separate private directory
`/home/redsroot/spearka/snr-batch-a6e2d47d`, checked by SHA and ldd.

Targeted client tests 4/4, server 2/2, original generation reference 1/1;
the mock generation also tests v4 capacities 2, 3 and 8, multiple
batches, exact artifacts, invalid size, wrong reply and no SSH on local
UTF-8 and context refusal. The real A/B prefill each used one batch;
real long or agentic multi-batch sequences remain to be qualified.

### Explicit v4 context capacity for agentic requests

An isolated tracked skill-gate fixture (one local rule, one local skill,
no client state or RAG index) exercised the real harness context composer.
The native tokenizer measured 4715 input tokens and refused the previous
4096 limit before SSH. The error now reports counts only; it does not
print prompt contents or token IDs. The explicit CPU v4 context ceiling
is 8192, while v3 remains 4096 and the generation output cap is unchanged.
There is no silent truncation or fallback. Actual REDS metadata planning
at 8192 and 40 blocks reported 35840709120 bytes of weights, 276561920
bytes of states, total 36385706496 bytes (34701 MiB); a 1 MiB budget
correctly refused before loading. Targeted client 4/4, server 2/2,
reference 1/1 and host 3/3 passed (680 SNR checks, zero failures).

A separate short synthetic run from the container over the existing
strict SSH connection to the authorized canonical REDS hostname used
CPU SNBK v4, 40 blocks, context capacity 8192 and prefill batch 8. The
host-only alias was not resolvable in the container; no SSH policy or
known-hosts configuration was changed. Worker SHA256
`601400be53c904a138d4a99d99eca2e440e58664c6a2e567566e1f230e0f2b5b`.
For the existing local five-token prompt A, 12 generated tokens and 16
decoded positions, all three comparisons (text, token record, logits)
against archived CPU SNR A were byte-exact. Logits SHA256
`83a00ac8396a95654beec22cfcce2c3dcfabd99081be83ac9bc011bdd263552d`;
private artifacts under `build/snr-phase4-489b7443/context-fqdn-1ca639fe`.
Prefill 2214.34 ms, decode 14815.3 ms, one run only. This verifies the
negotiated capacity and short inference path, not 8192 executed positions,
not a full agentic tool loop or an independent autoregressive oracle.

### Agentic prefill liveness

The deployed 8192-capacity CPU v4 worker was exercised from the isolated
skill-gate harness with the real local rule/skill and no retrieval index.
The request reached REDS and computed multiple batches. At 18:16:55 CET,
worker 2365845 had used 6m06 CPU, resident memory 35301708 KiB, and its
process wchar counter was 1232585521 (not an SSH payload measurement).
The outer harness command timed out at 600 s but the child was still
running. The inner harness then reported no liveness at 900 s and
cancelled the turn before any tool call. The worker exited and service
health remained OK. Private log `build/snr-agentic-9ac4fae2/agentic-8192.log`.
This is a failed agentic qualification, not a numerical failure.

Prefill progress now uses a separate private file: the client writes one
opaque byte for each completed input position only after a validated batch.
The original selected-token progress file is unchanged. The harness polls
both, with separate context/output bounds, and checks both counts against
the final report. It keeps the existing watchdog and cancellation, does
not add fabricated heartbeats, and never sends either file to REDS.
The text and structured tool calls remain transactional, not partial text
streaming. The outer 600 s command timeout is a separate limitation.

The new code passed generation/client 2/2, reference 1/1 and host 3/3
(688 SNR checks, zero failures), including prefill-count mismatch and
cancellation during prefill. Real CPU v4 40-block run from the container,
context capacity 8192 and batch 2, used the existing local synthetic A:
5 input positions in three batches, 12 selected tokens, 16 decoded
positions. Both private opaque files contained exactly 5 and 12 dots;
text, tokens and 3973120 logits were byte-exact against archived SNR A.
Artifacts in `build/snr-phase4-489b7443/prefill-progress-f1cc8c40`, all
mode 0600. Prefill 6377.73 ms, decode 23024.7 ms, one run, not a benchmark.
The long real agentic loop still needs to be qualified.


### CPU worker thread characterization (2026-12-31)

The same real 40-block CPU worker (SHA-256
`601400be53c904a138d4a99d99eca2e440e58664c6a2e567566e1f230e0f2b5b`)
was used for four sequential runs with SNBK v4, batch 8, context 64 and
greedy 12. The two local synthetic prompts A/B are the previously recorded
five/six-token fixtures. Both peers still exchange only FP32 activation rows
and protocol metadata; changing worker threads changes neither payload nor
the local tokenizer, PLE, HC or head. The worker host had 16 physical cores,
32 logical CPUs and 111,941 MiB available RAM before the test; the test
was bounded to 8 CPU threads without stopping any service. Order A2, A8, B8,
B2 was chosen before running. The gate was exact bytes, including against the
previously saved CPU SNR fixtures, not an independent autoregressive oracle.

| Prompt | Threads | HELLO ms | Prefill ms | Decode ms | Batched attention cut ms | Batched MoE cut ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 2 | 10261.4 | 1762.1 | 9874.32 | 753.098 | 659.748 |
| A | 8 | 10185.8 | 7420.95 | 14147.5 | 3701.97 | 3360.33 |
| B | 8 | 10224.5 | 1871.92 | 17661.5 | 823.238 | 694.461 |
| B | 2 | 10515.9 | 2266.88 | 9888.29 | 1081.13 | 843.974 |

All four transport runs exited 0 and the predeclared cmp gate exited 0:
8,194,560 distinct logits across the two fixture shapes and 24 generated
tokens, including text, are byte-identical at both thread counts and to saved
CPU SNR. A's logits are SHA-256
`83a00ac8396a95654beec22cfcce2c3dcfabd99081be83ac9bc011bdd263552d`,
B's `9600d26fc5ae66c0a2e4f20ac22b18052d303cfec78a0313fa641766987bfa5d`.
Per direction bytes were A 10,516,512 sent / 10,516,536 received and B
11,171,872 / 11,171,896 at either setting. HELLO is separate from prefill.
Cut timings include remote kernels and SSH/codec turnaround; they do not
isolate network-only time. These are one run per pair, with variable load:
eight threads did not reliably accelerate prefill and decode was slower in
both pairs. Keep two threads as the default; do not claim a speedup from
thread tuning. The optional 1..8 setting and phase instrumentation are for
subsequent controlled profiling, not a change to protocol or defaults.
The next priorities are actual kernel batching and avoiding repeated
prefill across isolated harness turns, with independent validity checks.

Private artifacts: `build/snr-phase4-489b7443/threads-profile-54e766a7`,
directory mode 700 and logits/compare mode 600. Host unit
`spearka-snr-threads-ab-54e766a7.service`, invocation
`556fd349363d4b5b8e2d7641a233a2d5`, completed at 14:12:26 CET, exit 0;
no remaining worker and historical service health OK. Targeted client CTest
5/5 and harness CTest 3/3 passed; 716 SNR harness checks, 0 failures.
