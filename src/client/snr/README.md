# SNR client

Client-side programs of the experimental SPEARKA Neural Runtime. One of them, `snr-generate-client`,
generates text from a local prompt or conversation. It is the default
[model provider](#use-from-spearka) of SPEARKA. Worker, tests and architecture:
[src/server/snr](../../server/snr/README.md).

## Targets

| Target | Function | Input | Built |
|---|---|---|---|
| `snr-client` | V0 linear graph, 1024 × 1024, checked against a scalar reference computed in the client | Synthetic | Always |
| `snr-ffn-client` | [QFF1](../../server/snr/docs/QWEN4_FFN.md): remote gate/up projections, local SwiGLU, remote down projection | Synthetic, or local FP32 rows | Always |
| `snr-token-client` | Local tokenization and embedding lookup; no network code | Text on stdin | Only with `SNR_TOKENIZER_ROOT` |
| `snrhc`, `snr-hc-test` | [Hyper-connections](#hyper-connections-snrhc) of one block: library and its test | Synthetic | On request, with `SNR_TOKENIZER_ROOT`; the test only in a standalone client build |
| `snr-hc-verify` | [Checks `snrhc` on real weights](#real-weight-verification-snr-hc-verify) | Private weight package and local FP32 rows | On request, with `SNR_TOKENIZER_ROOT` |
| `snr_ple`, `snr-ple-test` | [N-gram hash embedding](#n-gram-hash-embedding-snr_ple) of block 1: library and its test | Synthetic | On request, with `SNR_TOKENIZER_ROOT`; the test only in a standalone client build |
| `snr-ple-verify` | [Runs `snr_ple` on real weights](#real-weight-validation-snr-ple-verify), for a comparison with the llama.cpp graph | Private packages and the output of `snr-block-client` | On request, with `SNR_TOKENIZER_ROOT` |
| `snr-block-client` | [Block 0](#block-0-client-snr-block-client), [blocks 0 and 1 with the PLE](#blocks-0-and-1-with-the-ple), the [first four blocks](#first-four-blocks), or up to [all 40 main blocks](#all-main-blocks): local hyper-connections and PLE, remote attention and MoE | Private weight packages and local FP32 rows | On request, with `SNR_TOKENIZER_ROOT` |
| `snrhead`, `snr-head-test` | [Output head](#output-head-snrhead): library and its test | Synthetic | On request, with `SNR_TOKENIZER_ROOT`; the test only in a standalone client build |
| `snr-head-verify` | [Computes logits](#real-weight-validation-snr-head-verify) from the streams after the last block; no network code | Private packages and the output of `snr-block-client` | On request, with `SNR_TOKENIZER_ROOT` |
| `snr-generate-client` | [Greedy generation](#greedy-generation-snr-generate-client): local tokenizer, embedding, hyper-connections, PLE and head, remote attention and MoE | Private packages and a local prompt | On request, with `SNR_TOKENIZER_ROOT` |
| `snrconversation` | [Conversations](#conversations---chat): the chat template of the package, run by `libllama-common` | Private client package and a local conversation | With `snr-generate-client` |
| `snrgeneration`, `snr-generation-test` | Generation loop, stop conditions and output files: library, shared with the reference, and its test | Synthetic | On request |

`snr_ssh.py` connects a client to its remote worker over one SSH session: `snr-ffn-client` and
`snr-ffn-server` by default, `snr-block-client` and `snr-block-server` with `--mode block`,
`snr-generate-client` and `snr-block-server` with `--mode generate`. Shared
contracts: `src/include/common/snr/wire.hpp` (V0), `ffn.h` (QFF1) and `block.h` (SNBK).

## Build

The client needs a Linux C++20 compiler, CMake, and the SPEARKA common library with its
dependencies. `snr-client` and `snr-ffn-client` need neither GGML nor CUDA.

```bash
# from the SPEARKA checkout root
cmake -S . -B build
cmake --build build --target spearkacommon
cmake -S src/client/snr -B build-snr-client -DCMAKE_BUILD_TYPE=Release
cmake --build build-snr-client
```

For a common library built elsewhere, pass `-DSNR_COMMON_LIBRARY=/path/to/libspearkacommon.a`.

`snr-token-client` also needs a llama.cpp tree that implements `qwen4exp`, with its headers and its
shared `libllama` and `libggml-base` in `build/bin`:

```bash
cmake -S src/client/snr -B build-snr-token -DCMAKE_BUILD_TYPE=Release \
  -DSNR_TOKENIZER_ROOT=/path/to/compatible/llama.cpp
cmake --build build-snr-token --target snr-token-client
```

Use a new build directory when changing `SNR_TOKENIZER_ROOT`: CMake caches the libraries it found.

## snr-token-client

```bash
snr-token-client CLIENT_GGUF < local_text > local_embeddings
```

- `CLIENT_GGUF` is the package written by `snr-client-model-export` (server build): GGUF v3,
  architecture `qwen4exp`, `snr.client_package.version` 1, and the single tensor
  `token_embd.weight`, Q8_0, 2048 × 248320. Anything else is refused.
- Input is 1 byte to 8 MiB and at most 1,048,576 tokens. No special token is added, and special-token
  text is not interpreted. A trailing newline is part of the text.
- libllama loads the vocabulary only, without GPU layers. Each embedding row is read from the file
  and dequantized locally.
- Standard output is raw FP32 in the machine's byte order, 2048 values (8192 bytes) per token, in
  token order. The token count goes to stderr; token IDs are not printed.
- Exit status is 1 on error. Rows may already have been written: discard the output.

## snr-ffn-client with local rows

By default the client sends synthetic input, `--rounds` times. With `--input-f32` it processes the
rows of a local file instead, such as the output of `snr-token-client`, over one connection:

```bash
snr-token-client client.gguf < input.txt > rows.f32 &&
python3 src/client/snr/snr_ssh.py --host USER@REDS_HOST \
    --client ./build-snr-client/snr-ffn-client \
    --worker /absolute/remote/snr-ffn-server \
    --shard /absolute/model-00001-of-00003.gguf \
    --shard /absolute/model-00002-of-00003.gguf \
    --shard /absolute/model-00003-of-00003.gguf \
    --verify --input-f32 rows.f32 --output-f32 result.f32
```

Without `snr_ssh.py`, give the same two options to `snr-ffn-client --port PORT`.

- `--input-f32` and `--output-f32` go together and exclude `--rounds`. Both files are local: their
  paths are not passed to the SSH worker.
- The input is 1 to 4096 rows of 2048 finite FP32 values in the machine's byte order. The client
  checks the whole file before sending any frame. `snr_ssh.py` checks the size and that the output
  does not exist before it opens SSH; a non-finite value is found only after SSH is started.
- Each row goes through gate/up, local SwiGLU and down; `--verify` also compares it with the
  worker's reference. In the report, `rounds` is the number of rows.
- The output has the same format, one result row per input row. It is created with mode 0600, only
  after every row succeeded, and an existing file is never overwritten.
- Text and token IDs are not sent, but the rows and the activations derived from them are.

**This proves the dataflow only.** The rows are raw token embeddings: they are not normalized and
are not a valid input of the full block, which applies other operations before its FFN. The result
rows are not Qwen4 hidden states and have no meaning for the text.

## Hyper-connections (snrhc)

`snrhc` is a static library, used by [`snr-block-client`](#block-0-client-snr-block-client). `src/include/client/snr/hc.h` gives the
operations around each module of a block, on the local CPU: `init` (copies of the embedding), `norm`
(RMSNorm of each stream), `pre` (block input and scatter weights) and `post` (residual combination).
They follow `build_hc_mix()` and `build_hc_combine()` of `qwen4exp.cpp`. The GGML of
`SNR_TOKENIZER_ROOT` is required, with its shared `libggml-cpu`: other trees may lack the
`ggml_dsv4_hc_*` operations.

```bash
cmake -S src/client/snr -B build-snr-hc -DCMAKE_BUILD_TYPE=Release \
  -DSNR_TOKENIZER_ROOT=/path/to/compatible/llama.cpp
cmake --build build-snr-hc --target snr-hc-test
ctest --test-dir build-snr-hc -R '^snr_hc$' --output-on-failure --no-tests=error
```

The test uses small synthetic F32 and BF16 weights and compares each stage with scalar formulas
written without GGML. It also checks that F16 is refused. It covers neither the real weights nor
Q8_0 values.

`HyperConnection::create` reads a GGUF v3 package of at most 64 MiB, written by
[`snr-hc-export`](../../server/snr/docs/QWEN4_FFN.md#hyper-connection-package) (server build).
A package holds one block, and `create` refuses it if its `layer` parameter (0 by default) is another
one:

| `snr.hc_package.version` (uint32) | `snr.hc_package.layer` (uint32) | Block |
|---|---|---|
| 1 | Must be absent | 0 |
| 2 | Required | The value of this field |

It also needs, copied from the model, `general.architecture`,
`qwen4exp.embedding_length` (2048), `qwen4exp.hyper_connection.count` (4),
`qwen4exp.hyper_connection.low_rank` (256) and `qwen4exp.attention.layer_norm_rms_epsilon`.
`create` reads into memory only the weights of the requested module. `snr-hc-verify` uses block 0
only, and `snr-block-client` any main block. The tensors of block `N`, for `MODULE` = `attn` (before the token mixer) and `ffn` (before the MoE), with
GGML dimensions, fastest first:

| Tensor | Dimensions | Type |
|---|---|---|
| `blk.N.hc_MODULE_norm.weight` | 8192, or 2048 × 4 | F32 |
| `blk.N.hc_MODULE_up.weight` | 256 × 8192 | F32, BF16 or Q8_0 |
| `blk.N.hc_MODULE_down_inject.weight` | 8192 × 260 | F32, BF16 or Q8_0 |

Other types, F16 included, are refused. In block 0, the REDS model has Q8_0 matrices for `attn` and
BF16 ones for `ffn`. BF16 weights stay in BF16 in memory: the GGML CPU product also rounds its input activations to
BF16, in its work buffer, and accumulates in FP32.

The converter merges `down` and `inject` into the last one. A model without it has
`blk.N.hc_MODULE_down.weight` (8192 × 256) and `blk.N.hc_MODULE_inject.weight` (8192 × 4) instead.
Copy `norm` unchanged: the converter has already added 1 to it.

### Real-weight verification (snr-hc-verify)

```bash
cmake --build build-snr-hc --target snr-hc-verify
build-snr-hc/snr-hc-verify HC_GGUF ROWS_F32 [TOKENS]
```

The program reads the two local files, writes none and opens no connection. It is not a CTest,
because the files are private. `ROWS_F32` is the output of `snr-token-client`; at most 8 rows are
read and 1 to 4 tokens are verified (2 by default). It prints metrics, never weights or activations.
The exit status is 0 if every value is within its tolerance, 1 on a mismatch or an error, 2 on wrong
arguments.

It checks `init`, then `norm`, `pre` and `post` of `attn` followed by those of `ffn`, in the order of
the reference graph. It does so twice: on the streams given by `init`, and on four distinct streams
made from the input rows. **The block output given to `post` is synthetic**: attention and MoE are
not run, so this does not verify a whole block.

The reference is scalar code in double precision, with its own Q8_0, FP16 and BF16 decoding. It
shares only the GGUF parser (metadata, tensor names and offsets) with the library. The formulas come
from the same reading of `qwen4exp.cpp`: this is not a comparison with a run of the complete model.

GGML rounds the input of each matrix product to the type of the weights. The reference does the same:

- Q8_0: for each 32 values, an FP16 scale of `max / 127` and integers rounded to nearest, ties to even.
- BF16: 8 significant bits, ties to even.

Each value has its own tolerance, with `u` = 2^-24:

| Source | Tolerance |
|---|---|
| `init` | 0: it is a copy |
| `norm` | 8 `u`, relative |
| Dot product of `n` values | `min(d, 4 sqrt(d)) u sum(abs(w x))`, with `d = n / 32 + 8`, or `n / 8 + 8` for BF16 with several tokens |
| Activation close to a rounding boundary | The change that the FP32 error of that activation can cause |
| SiLU, sigmoid, mean, residual sum | 2 to 24 `u`, multiplied by the slope for a propagated error |

`d` is the accumulation depth of the AVX2 kernels: 32 values per step, or 8 in the kernel that GGML
uses for BF16 products with several tokens. Up to `d` = 16 the bound is the worst case, `d u`; above,
`4 sqrt(d) u` is a probabilistic bound, not a worst case. Narrower kernels accumulate more per lane
and can exceed it.

In the report, `normalized` is the L2 norm of the error divided by that of the reference, and
`tolerance_normalized` is the same for the tolerance. `worst_ratio` is the largest error divided by
its tolerance, at most 1. `unrounded_ratio` is a control: the same ratio for a reference that does
not round the activations. Above 1, the tolerance is strict enough to detect a missing rounding; at
or below 1, it is not. `library_ms` is one call without warm-up, graph construction included.

## N-gram hash embedding (snr_ple)

`snr_ple` is a static library, used by `snr-ple-verify` and `snr-block-client`. `src/include/client/snr/ple.h` gives the PLE
module, which the reference applies to the residual streams before the hyper-connections of block 1.
It follows `set_input()`, `build_inp_ple()` and `build_ple()` of `qwen4exp.cpp`, on the local CPU and
with the GGML of `SNR_TOKENIZER_ROOT`.

```bash
cmake -S src/client/snr -B build-snr-ple -DCMAKE_BUILD_TYPE=Release \
  -DSNR_TOKENIZER_ROOT=/path/to/compatible/llama.cpp
cmake --build build-snr-ple --target snr-ple-test
ctest --test-dir build-snr-ple -R '^snr_ple$' --output-on-failure --no-tests=error
```

`PleStage::run` takes 1 to 512 consecutive tokens of one sequence and their residual streams:

- The state holds the last two tokens, the last 9 inputs of the convolution and the next position.
  Start with `reset()`. The given position must be the next one.
- The state and the output change only if the whole run succeeds.
- `placeholder` stands for a position without a token, such as a part of an image. It is hashed as
  the image token, or as EOS if the package has none. Each position counts as one token: the
  repeated positions of M-RoPE are not supported.

`PleStage::create` maps a GGUF v3 package, written by
[`snr-ple-export`](../../server/snr/docs/QWEN4_FFN.md#n-gram-embedding-package) (server build). It
holds the following tensors and no other one, with GGML dimensions, fastest first:

| Tensor | Dimensions | Type |
|---|---|---|
| `per_layer_token_embd.weight` | 128 × 160003584 | F32 or IQ4_NL |
| `per_layer_token_embd.scale` (optional) | 1 | F32 |
| `blk.1.ple_key.weight` | 2048 × 8192 | F32, BF16 or Q8_0 |
| `blk.1.ple_value.weight` | 2048 × 2048 | F32, BF16 or Q8_0 |
| `blk.1.ple_norm_key.weight`, `ple_norm_query`, `ple_norm_conv` | 8192, or 2048 × 4 | F32 |
| `blk.1.ple_conv1d.weight` | 4 × 8192, or 4 × 1 × 8192 | F32 or BF16 |

The metadata are:

- `snr.ple_package.version` (uint32, 1) and `snr.ple_package.layer` (uint32, the block).
- Copied from the model: `general.architecture`, `qwen4exp.embedding_length`,
  `qwen4exp.embedding_length_per_layer_input`, `qwen4exp.hyper_connection.count`,
  `qwen4exp.attention.layer_norm_rms_epsilon`, and the `qwen4exp.ple.*` fields `layers`,
  `ngram_size`, `heads_per_ngram`, `conv_kernel`, `eos_token_id`, `image_token_id` (optional),
  `layer_multipliers`, `head_offsets` and `head_vocab_sizes`. The last three are uint64 arrays.

The table takes 11.5 GB, so it is never read completely. `create` checks its type, dimensions and
span; each run checks and reads only its 16 rows per token. Invalid values in other rows are
therefore not detected here; the exporter checks all of them. Do not truncate or modify the package while it is open: reading a missing
page of a mapped file kills the process.

The test compares the row indices exactly, and the streams with scalar formulas written without GGML,
within 2e-5 plus the effect of an uncertain BF16 rounding. It uses F32 weights, then IQ4_NL, Q8_0 and
BF16 ones, in one run, in chunks and token by token. It also checks the refusal of invalid metadata,
tensors, truncated files, inputs and states. This test uses no real weights. The comparison with the
original graph on the real ones was done separately, on 2026-12-29, as described below.

### Real-weight validation (snr-ple-verify)

**Status: run on real weights on 2026-12-29, with exact agreement on 16 tokens, on CPU.** Both comparisons of
step 5 met a limit of 0. Figures and limits are in the
[recorded result](../../server/snr/docs/QWEN4_FFN.md#observed-ple-result).

The program runs `PleStage` on the real package, with the 16 synthetic tokens of
`src/include/common/snr/ple_fixture.h`. It opens no connection. The expected streams come from the
unmodified llama.cpp graph, which decodes the same tokens: see the
[PLE reference](../../server/snr/docs/QWEN4_FFN.md#ple-reference-from-the-llamacpp-graph).

```bash
cmake --build build-snr-ple --target snr-ple-verify

# 1. laptop: embeddings of the fixture tokens, from the client package
build-snr-ple/snr-ple-verify embed client.gguf ple-rows.f32

# 2. operator: distributed block 0 on these rows, over SSH; other options as for snr-block-client
python3 src/client/snr/snr_ssh.py --mode block ... --hc-package hc.gguf \
    --input-f32 ple-rows.f32 --output-f32 block0.f32

# 3. laptop: the PLE stage on the real package
build-snr-ple/snr-ple-verify run ple.gguf block0.f32 ple-out.f32

# 4. where the shards are: the reference, then copy its two files back
build-snr-reference/snr-block-reference --model /absolute/model-00001-of-00003.gguf \
    --ple-before-f32 ple-before.f32 --ple-after-f32 ple-after.f32 --threads 4

# 5. laptop: the streams before the module, then after it
python3 src/server/snr/reference/compare_block.py --max-abs 0 \
    --reason 'same GGML revision and kernels' ple-before.f32 block0.f32
python3 src/server/snr/reference/compare_block.py --max-abs 0 --max-change 0 \
    --reason 'same GGML revision and kernels' --base ple-before.f32 block0.f32 \
    ple-after.f32 ple-out.f32
```

- `run` maps the package and reads 16 table rows per token, never the whole table. It processes one
  token at a time, as the reference does, because GGML can use other kernels for several tokens.
- The input must hold exactly the 16 fixture tokens, 524,288 bytes. A package with another EOS token
  is refused. The outputs are new files of mode 0600.
- Step 5 needs both comparisons. The first covers the embeddings and block 0, the second the PLE.
  `--max-change` applies to what the module adds, which a large residual could otherwise hide.
- If the first comparison is not exact, run step 3 on `ple-before.f32` instead of `block0.f32`, and
  give `--base ple-before.f32 ple-before.f32`: the PLE is then tested alone, on the reference input.
- The limit is 0 because both sides run the same GGML CPU kernels. The recorded run met it. Two different
  CPUs may differ: explain a failure, and derive any other limit as described for
  [the comparison](../../server/snr/docs/QWEN4_FFN.md#comparison), not from the observed error.
- Agreement shows that the hash, the histories and the graph are the same for these tokens. It does
  not validate the GGML kernels, other tokens, image positions, runs of several tokens, the rest of
  block 1, the logits or CUDA.

## Block-0 client (snr-block-client)

For each input row, the client runs the hyper-connections of block 0 locally and asks the worker for
the attention, then for the MoE, over [SNBK](../../server/snr/docs/QWEN4_FFN.md#block-0-worker-and-snbk-protocol).
The rows are one sequence: the worker keeps the recurrent state from one row to the next.

```bash
cmake -S src/client/snr -B build-snr-block-client -DCMAKE_BUILD_TYPE=Release \
  -DSNR_TOKENIZER_ROOT=/path/to/compatible/llama.cpp
cmake --build build-snr-block-client --target snr-block-client
python3 src/client/snr/snr_ssh.py --mode block --host USER@REDS_HOST \
    --client ./build-snr-block-client/snr-block-client \
    --worker /absolute/remote/snr-block-server \
    --shard /absolute/model-00001-of-00003.gguf \
    --shard /absolute/model-00002-of-00003.gguf \
    --shard /absolute/model-00003-of-00003.gguf \
    --hc-package hc.gguf --input-f32 rows.f32 --output-f32 residual.f32
```

- `--hc-package` is the local [HC package](#hyper-connections-snrhc). It is never sent.
- The input is that of `snr-ffn-client --input-f32`: 1 to 4096 rows of 2048 finite FP32 values.
- The output holds the residual streams after block 0: for each row, 4 streams of 2048 FP32 values,
  one after the other (32768 bytes), in the machine's byte order.
- The output is a new file of mode 0600. An existing file is never overwritten. `snr_ssh.py`
  publishes it only if the client and the remote worker both exit with status 0.
- The worker backend is `cpu` by default, not `cuda` as in the QFF1 mode. `--rounds` and `--verify`
  are refused.
- The client waits up to 1800 seconds for the hello: the worker loads its weights first. If the worker
  stops, the client sees the end of the stream at once.
- The time of each step goes to stderr. `attention_cut` and `moe_cut` include the network and the
  worker.

The test runs the client and `snr_ssh.py` locally, with a synthetic HC package, a mock worker and a
fake `ssh`:

```bash
cmake --build build-snr-block-client --target snr-block-client
ctest --test-dir build-snr-block-client -R '^snr_block_client$' --output-on-failure --no-tests=error
```

It compares the requests (order, ids, bytes) and the output exactly. It also checks the refusal of
malformed answers and disconnections, that nothing is published when the worker fails, and the
command lines of the QFF1 mode. It does the same for blocks 0 and 1, with a synthetic PLE package whose
rows depend on the tokens. It covers neither the real worker, SSH and weights, nor the general formulas,
which `snr_hc` and `snr_ple` check.

With the real worker, SSH and weights, the output for 6 synthetic rows is identical to that of the
original llama.cpp graph, on CPU. To reproduce it, run the command above, then the
[reference and the comparison](../../server/snr/docs/QWEN4_FFN.md#block-0-reference-from-the-llamacpp-graph)
on the same input. Figures and limits are in the
[recorded result](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-block-0-2026-12-28).

### Blocks 0 and 1 with the PLE

**Status: run on the real weights on 2026-12-29, with exact agreement on one 16-token CPU test.** See the
[recorded result](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-blocks-0-and-1-2026-12-29).

With `--block1-hc-package` and `--ple-package`, which go together, the client runs for each row, on one
connection:

1. block 0, as above;
2. the [PLE](#n-gram-hash-embedding-snr_ple) of block 1, locally, on the mapped package;
3. the hyper-connections of block 1 locally, its attention and MoE on the worker.

- The tokens are the 16 of `src/include/common/snr/ple_fixture.h`, compiled into the client. Only the
  local PLE reads them; no frame holds a token ID. The input must be their 16 embeddings, written by
  `snr-ple-verify embed`. The client checks the number of rows, not their values: other rows give a
  wrong result, which only the comparison shows.
- The connection uses [SNBK version 2](../../server/snr/docs/QWEN4_FFN.md#version-2-several-blocks), and
  the worker needs `--blocks 2`, which `snr_ssh.py` adds. A worker of version 1, or with another number of
  blocks, is refused. The worker needs about twice the memory of block 0.
- The output holds the streams after block 1, in the same layout. The steps of block 1 are reported with
  the prefix `block1_`, and the PLE as `ple`.

```bash
# 1. where the shards are: the HC package of block 1, then copy it to the laptop
snr-hc-export --layer 1 hc1.gguf SHARD1 SHARD2 SHARD3

# 2. laptop: embeddings of the fixture tokens
build-snr-ple/snr-ple-verify embed client.gguf ple-rows.f32

# 3. laptop: the chain
python3 src/client/snr/snr_ssh.py --mode block --host USER@REDS_HOST \
    --client ./build-snr-block-client/snr-block-client \
    --worker /absolute/remote/snr-block-server \
    --shard /absolute/model-00001-of-00003.gguf \
    --shard /absolute/model-00002-of-00003.gguf \
    --shard /absolute/model-00003-of-00003.gguf \
    --hc-package hc.gguf --block1-hc-package hc1.gguf --ple-package ple.gguf \
    --input-f32 ple-rows.f32 --output-f32 block1.f32

# 4. where the shards are: the reference, then copy block1-reference.f32 to the laptop
build-snr-reference/snr-block-reference --model /absolute/model-00001-of-00003.gguf \
    --ple-before-f32 ple-before.f32 --ple-after-f32 ple-after.f32 \
    --block1-f32 block1-reference.f32 --threads 4

# 5. laptop
python3 src/server/snr/reference/compare_block.py --max-abs 0 \
    --reason 'same GGML revision and kernels' block1-reference.f32 block1.f32
```

If step 5 is not exact, first run the [PLE validation](#real-weight-validation-snr-ple-verify), which
compares block 0 and the PLE separately.

### First four blocks

**Status: run on the real weights at commit `ff24fc7e`, with exact agreement on one 16-token CPU
test.** See the
[recorded result](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-blocks-0-to-3-2026-12-29).

`--blocks N --context C` runs the first `N` blocks over
[SNBK version 3](../../server/snr/docs/QWEN4_FFN.md#version-3-prefix-with-full-attention).
Without these two options, which go together, the client works as described above.

- Give exactly the HC packages of the `N` blocks: `--hc-package`, then `--block1-hc-package`,
  `--block2-hc-package` and `--block3-hc-package`. From two blocks on, `--ple-package` is also
  required. `snr-hc-export --layer` writes each package. Any other set is refused. For more than
  four blocks, use the [list of packages](#all-main-blocks).
- All the hyper-connections run locally. The PLE runs locally, once per token, before block 1.
- `C`, 1 to 4096, is the largest number of tokens on the worker. Both sides must have the same
  value, which `snr_ssh.py` gives to both. The input may not have more than `C` rows.
- From two blocks on, the input is the 16 fixture rows, as for
  [blocks 0 and 1](#blocks-0-and-1-with-the-ple). No text or token ID is sent.
- The output holds the streams after block `N - 1`. The steps of block `n` have the prefix
  `blockn_`.
- An error at any point closes the connection and publishes nothing. The sequence cannot go on.

```bash
# 1. where the shards are: the packages of blocks 2 and 3, then copy them to the laptop
snr-hc-export --layer 2 hc2.gguf SHARD1 SHARD2 SHARD3
snr-hc-export --layer 3 hc3.gguf SHARD1 SHARD2 SHARD3

# 2. laptop: the chain, with the rows written by snr-ple-verify embed
python3 src/client/snr/snr_ssh.py --mode block --host USER@REDS_HOST \
    --client ./build-snr-block-client/snr-block-client \
    --worker /absolute/remote/snr-block-server \
    --shard /absolute/model-00001-of-00003.gguf \
    --shard /absolute/model-00002-of-00003.gguf \
    --shard /absolute/model-00003-of-00003.gguf \
    --blocks 4 --context 16 \
    --hc-package hc.gguf --block1-hc-package hc1.gguf \
    --block2-hc-package hc2.gguf --block3-hc-package hc3.gguf --ple-package ple.gguf \
    --input-f32 ple-rows.f32 --output-f32 block3.f32

# 3. where the shards are: the reference, then copy block2-reference.f32 and
#    block3-reference.f32 to the laptop
build-snr-reference/snr-block-reference --model /absolute/model-00001-of-00003.gguf \
    --ple-before-f32 ple-before.f32 --ple-after-f32 ple-after.f32 \
    --block1-f32 block1-reference.f32 --block2-f32 block2-reference.f32 \
    --block3-f32 block3-reference.f32 --threads 2

# 4. laptop
python3 src/server/snr/reference/compare_block.py --max-abs 0 \
    --reason 'same GGML revision and kernels' block3-reference.f32 block3.f32
```

- The reference uses 2 threads, the default of the worker, so that both sides split the work in
  the same way.
- If step 4 is not exact, run step 2 with `--blocks 3`, without `--block3-hc-package` and with
  another output, and compare with `block2-reference.f32`. This separates the full attention
  from the linear blocks.
- **16 tokens do not test the QSA selection**: on the real model, the first 2,051 tokens are all
  selected.
- The worker needs about four times the memory of block 0, plus the small cache of block 3.

`snr_block_client`, described above, also covers one to four blocks with exact synthetic values,
the wrong answers and the refused options.

### All main blocks

**Status: run on the real weights at commit `62df9684`, with exact agreement after block 39 on one
16-token CPU test.** See the
[recorded result](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-all-40-main-blocks-2026-12-29).

The same command runs up to the 40 main blocks. Instead of the `--blockN-hc-package` options, repeat
`--hc-package`, once for each block, from block 0:

- The number of packages must be `N`. The client compares the block in the metadata of each package
  with its place in the list, so a missing, extra, repeated or misplaced package is refused before
  the first frame. File names do not matter.
- The two forms do not mix. Any other option given twice is refused.
- Each package is about 13 MB, so 40 of them take about 520 MB of memory. The PLE package is mapped
  and used once per token, before block 1.
- The result holds the streams after block 39. **They are not logits**: the
  [output head](#output-head-snrhead) is a separate local step. For text, use the
  [generation client](#greedy-generation-snr-generate-client). MTP blocks are not supported.
- `--memory-limit MIB` of `snr_ssh.py` goes to the worker, which then refuses to load blocks that
  need more. See the [memory of the worker](../../server/snr/docs/QWEN4_FFN.md#memory-of-the-worker)
  **before a run on a shared host**.

```bash
# 1. where the shards are: one package per block, in a new directory; then copy it to the laptop
mkdir -m 700 hc && for n in $(seq 0 39); do
    snr-hc-export --layer "$n" "hc/$n.gguf" SHARD1 SHARD2 SHARD3 || break
done

# 2. laptop: the 40 blocks, with the rows written by snr-ple-verify embed
packages=(); for n in $(seq 0 39); do packages+=(--hc-package "hc/$n.gguf"); done
python3 src/client/snr/snr_ssh.py --mode block --host USER@REDS_HOST \
    --client ./build-snr-block-client/snr-block-client \
    --worker /absolute/remote/snr-block-server \
    --shard /absolute/model-00001-of-00003.gguf \
    --shard /absolute/model-00002-of-00003.gguf \
    --shard /absolute/model-00003-of-00003.gguf \
    --blocks 40 --context 16 --memory-limit 40000 \
    "${packages[@]}" --ple-package ple.gguf \
    --input-f32 ple-rows.f32 --output-f32 block39.f32

# 3. where the shards are: the reference, with some blocks in between; then copy the files
build-snr-reference/snr-block-reference --model /absolute/model-00001-of-00003.gguf \
    --ple-before-f32 ple-before.f32 --ple-after-f32 ple-after.f32 \
    --block7-f32 block7-reference.f32 --block19-f32 block19-reference.f32 \
    --block39-f32 block39-reference.f32 --threads 2

# 4. laptop
python3 src/server/snr/reference/compare_block.py --max-abs 0 \
    --reason 'same GGML revision and kernels' block39-reference.f32 block39.f32
```

If step 4 is not exact, run step 2 with a shorter prefix, for example `--blocks 8` with the first 8
packages, and compare with the reference of its last block, here `block7-reference.f32`. This finds
the first wrong block by bisection.

`snr_block_client` also runs 40 blocks, with small synthetic packages and a mock worker.

## Output head (snrhead)

`snrhead` is a static library. `src/include/client/snr/head.h` gives the last step of the model, on the
local CPU, or with its [projection on a local GPU](#projection-on-a-local-gpu): from the 4 residual streams after block 39 to one logit per vocabulary entry. It follows the
end of the `qwen4exp.cpp` graph, with the GGML of `SNR_TOKENIZER_ROOT`. The
[operations](../../server/snr/docs/QWEN4_FFN.md#output-head) are in the server documentation.

**Status: run on the real weights at commit `ffcc7f1e`, with exact logits on one 16-token CPU test.**
See the [recorded result](../../server/snr/docs/QWEN4_FFN.md#observed-local-output-head-and-logits-2026-12-29).

`OutputHead::create` maps a GGUF v3 package written by
[`snr-hc-export --head`](../../server/snr/docs/QWEN4_FFN.md#output-head-package) (server build). It holds
the following tensors and no other one, with GGML dimensions, fastest first. `V` is the vocabulary:

| Tensor | Dimensions | Type |
|---|---|---|
| `output_hc_norm.weight` | 8192, or 2048 × 4 | F32 |
| `output_hc_down.weight` | 8192 × 256 | F32, BF16 or Q8_0 |
| `output_hc_up.weight` | 256 × 8192 | F32, BF16 or Q8_0 |
| `output.weight`, only if the output is not tied | 2048 × `V` | F32, BF16 or Q8_0 |

- **Tied output.** If the model has no `output.weight`, the reference projects on `token_embd.weight`. The
  package then has `snr.head_package.tied` true and the SHA-256 of that tensor. `create` takes it from the
  client package of `snr-client-model-export`, already on the laptop, and refuses another embedding. If the
  output is not tied, a client package is refused.
- `create` reads all the weights once to check them, and the digest of a tied embedding needs a second
  pass. The weights stay in the mapped files: do not truncate or modify them while they are open.
- `run` takes one row, as the reference decodes one token at a time. Its working memory is that of one row.

```bash
cmake -S src/client/snr -B build-snr-head -DCMAKE_BUILD_TYPE=Release \
  -DSNR_TOKENIZER_ROOT=/path/to/compatible/llama.cpp
cmake --build build-snr-head --target snr-head-test
ctest --test-dir build-snr-head -R '^snr_head$' --output-on-failure --no-tests=error
```

The test compares the mean stream and the logits with scalar formulas in double precision, written without
GGML, within 2e-5. It uses small synthetic F32, BF16 and Q8_0 weights, tied and not tied, with its own
decoding and rounding of each type. It also checks the refusals, and runs `snr-head-verify` on files. It
uses no real weights.

### Real-weight validation (snr-head-verify)

The [recorded run](../../server/snr/docs/QWEN4_FFN.md#observed-local-output-head-and-logits-2026-12-29)
met the limit of 0 in step 4. The output of the REDS model is not tied: its `output.weight` is Q8_0, so
step 2 takes no client package.

```bash
# 1. where the shards are: the head package, then copy it to the laptop and compare the digests
snr-hc-export --head head.gguf SHARD1 SHARD2 SHARD3
sha256sum head.gguf

# 2. laptop: logits of the 16 rows written by the chain of 40 blocks.
#    Add --client-package client.gguf if and only if step 1 printed tied=1.
build-snr-head/snr-head-verify --head-package head.gguf \
    --input-f32 block39.f32 --output-f32 logits.f32 --threads 2

# 3. where the shards are: the reference, then copy its two last files to the laptop
build-snr-reference/snr-block-reference --model /absolute/model-00001-of-00003.gguf \
    --ple-before-f32 ple-before.f32 --ple-after-f32 ple-after.f32 \
    --block39-f32 block39-reference.f32 --logits-f32 logits-reference.f32 --threads 2

# 4. laptop: the input of the head, then its output
cmp block39-reference.f32 block39.f32
python3 src/server/snr/reference/compare_logits.py --max-abs 0 \
    --reason 'same input bits, GGML revision, kernels, threads and row shape' \
    logits-reference.f32 logits.f32
```

- The program opens no connection. It prints the number of rows, the vocabulary, the type of the
  projection and the time, but no logit or token ID.
- The input is 1 to 4096 rows of 4 streams. The output has `V` FP32 values per row, in the same order and
  in the machine's byte order: 993,280 bytes per row for the 248,320 entries of the embedding. It is a new
  file of mode 0600, which appears only when complete, and never replaces an existing one.
- **Logits are as sensitive as the text**: the next token can be read from them. Keep the files local. The
  reference file comes from REDS only because its tokens are synthetic.
- If step 4 is not exact, see the [limits](../../server/snr/docs/QWEN4_FFN.md#comparison-of-the-logits)
  before giving another one.

### Projection on a local GPU

`OutputHead::place` can copy the output projection to a CUDA device. `output.weight` is almost the whole
head: 540 MB of Q8_0 for the REDS model. The norm, the gate and the mean of the streams stay on the CPU, with
the same operations. Each row then sends 2048 values to the device and reads `V` logits back.

**Status: run on the real weights on a laptop RTX 4060, within the chosen limits on one 16-token test.** The
logits are close to those of the CPU, not identical. See the
[recorded result](../../server/snr/docs/QWEN4_FFN.md#observed-local-cuda-projection-2026-12-29). Two synthetic
prompts were then generated with it, and gave the tokens and the text of the CPU runs: see the
[generations](../../server/snr/docs/QWEN4_FFN.md#observed-generation-with-the-local-cuda-projection-2026-12-29).
The CPU remains the default.

The CUDA library comes from a second build of the same llama.cpp tree. The CPU build in `build` is neither
modified nor replaced, and still provides every CPU operation:

```bash
# 1. the CUDA library only, in a new directory; 89 is the architecture of an RTX 4060.
#    The host compiler is the one of the recorded build, with CUDA 12.0: adapt it to the toolkit
cmake -S "$LLAMA" -B "$LLAMA/build-cuda" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12
cmake --build "$LLAMA/build-cuda" --target ggml-cuda -j4

# 2. the client, in a new directory too
cmake -S src/client/snr -B build-snr-head-cuda -DCMAKE_BUILD_TYPE=Release \
  -DSNR_TOKENIZER_ROOT="$LLAMA" -DSNR_HEAD_CUDA_BUILD="$LLAMA/build-cuda"
cmake --build build-snr-head-cuda --target snr-head-test snr-generate-client
ctest --test-dir build-snr-head-cuda -R '^snr_head(_cuda)?$' --output-on-failure --no-tests=error

# 3. libggml-base and libggml-cpu must come from build, only libggml-cuda from build-cuda
ldd build-snr-head-cuda/snr-head-verify | grep ggml

# 4. the same rows as on the CPU
build-snr-head-cuda/snr-head-verify --head-package head.gguf \
    --input-f32 block39.f32 --output-f32 logits-cuda.f32 --threads 2 \
    --backend cuda --device 0 --memory-limit 1024

# 5. the errors against the CPU reference; a limit and its reason come after, see below
python3 src/server/snr/reference/compare_logits.py logits-reference.f32 logits-cuda.f32
```

- `SNR_HEAD_CUDA_BUILD` is empty by default. CMake refuses the CPU build itself, and a build of another
  source directory. It does not detect sources changed between the two builds.
- The `ggml commit` line of the configuration is not a proof of the GGML revision: for an unpacked archive
  inside the SPEARKA checkout, it gives the SPEARKA commit.
- **The separate build isolates libraries, nothing else.** It is not a security boundary: the CUDA library and
  the driver run in the process of the client, with its rights and its private data.
- `total_ms` of `snr-head-verify` is the time of all the rows: the CPU part of the head, the projection, and
  the reading, writing and `fsync` of the files. It excludes the opening of the package and the copy of the
  weights to the device.
- **There is no fallback to the CPU.** A program built without CUDA, a missing device, an unsupported type or
  too little memory is an error, before any row.
- The weights are copied once. The input, the output and the graph are allocated with them and serve every
  row. Closing the head frees them.
- The memory check counts this buffer and 256 MiB for the kernels of the backend, against
  `--memory-limit` if it is given, and always against the free memory of the device. The 256 MiB are an
  estimate, not a measurement. The CUDA context may take memory of its own.
- The mean stream is checked before it is sent, and the logits after they are read. A refused row leaves the
  results unchanged.
- **An error of the CUDA runtime ends the program**, because GGML aborts. No output gets its final name, but a
  temporary file `.snr-head-*` or `.snr-*` may remain beside it, and it holds private values: delete it.
- The kernels round differently from the CPU, so `--max-abs 0` does not apply: see the
  [limits](../../server/snr/docs/QWEN4_FFN.md#logits-of-a-projection-on-cuda).

`snr_head_cuda` compares F32, BF16 and Q8_0 products with scalar ones, over nine rows, and checks that the
mean stream is exactly that of the CPU. It exists only with `SNR_HEAD_CUDA_BUILD`, uses
the device `SNR_HEAD_TEST_DEVICE` (default 0), and is reported as skipped if there is none. `snr_head` needs
no device.

## Native dual-GPU checkpoint candidate (2027-01-01)

Build with `SNR_HEAD_CUDA_BUILD` as above. In generation sessions select
`--checkpoints --backend cuda --device 0 --memory-limit 60000 --blocks 40`
for the worker, `--head-backend cuda --head-device 0 --head-memory-limit 2048
--hc-cuda` for the local GPU, and `--prefill-batch 32` for the v6 transport.
The equivalent harness settings are `SPEARKA_SNR_CHECKPOINTS=1`,
`SPEARKA_SNR_BACKEND=cuda`, `SPEARKA_SNR_HEAD_BACKEND=cuda`,
`SPEARKA_SNR_HC_CUDA=1` and `SPEARKA_SNR_PREFILL_BATCH=32`. The worker and
client must be built from compatible sources. Explicit CUDA is strict and no
protocol downgrade is performed. The 8-row v5 contract remains unchanged.

For portable deployments set both `SPEARKA_SNR_BACKEND=auto` and
`SPEARKA_SNR_HEAD_BACKEND=auto` (native options `--backend auto` and
`--head-backend auto`). Each endpoint prefers CUDA; an unavailable device,
unsupported placement or insufficient GPU memory falls back to CPU before
any activation. The head and HC pre-mixers roll back together. The worker
checks the same memory limit for its CPU plan and may use `--worker-threads`.
The actual backend is logged and confirmed in the hello. CPU/GPU state is
not switched during a session; a fatal CUDA runtime error ends that session.
Explicit `cpu` and `cuda` remain deterministic policies.

All 80 HC pre-mixers keep their weights and a reusable one-token graph on one
local CUDA device (531,870,720 bytes on the tested model), separately from the
541,345,792-byte output projection. The HC budget is 1 GiB with another GiB free
at preflight; the head retains its own limit. HC post-mixing, the PLE, embedding,
tokenization and sampling stay on CPU. The 11 GiB PLE table is memory-mapped;
only selected rows are needed, so the table must not be uploaded in full.
This is an isolated native candidate, not a new release or GPU Docker image.
See [the numerical and performance record](../../server/snr/docs/VALIDATION.md#dual-gpu-checkpoints-2027-01-01).

## Greedy generation (snr-generate-client)

The client generates text from one prompt, with all the main blocks. For each token, prompt included,
it looks up the embedding, runs the hyper-connections and the PLE locally, asks the worker for the
attention and MoE of each block, then computes the logits with the local output head. The connection and
the sequence are the same from the first prompt token to the last decoded one.

**Status: run on two synthetic prompts with the real weights, without a comparison with the original
model.** See the
[recorded generation](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-greedy-generation-2026-12-29).
The exact results are those of fixed tokens.

```bash
cmake -S src/client/snr -B build-snr-generate -DCMAKE_BUILD_TYPE=Release \
  -DSNR_TOKENIZER_ROOT=/path/to/compatible/llama.cpp
cmake --build build-snr-generate --target snr-generate-client snr-generation-test \
  snr-speculative-test snr-long-context-test snr-idle-session-test snr-block-client snr-token-client
ctest --test-dir build-snr-generate \
  -R '^snr_(generation|speculative|long_context|grouped_transport|generate_client|conversation|block_client|check_generation)$' \
  --output-on-failure --no-tests=error
```

`snr-generate-client` also needs the shared `libllama-common` of that tree, and the headers of its
`common` directory.

Five tests must run. `snr_conversation` covers the [conversations](#conversations---chat).
`snr_check_generation` covers the [self-check](#self-check-of-a-generation).
`snr_generation` checks the loop with a scripted model. `snr_generate_client` runs
the client, `snr_ssh.py` and `compare_generation.py` with a synthetic model of 2 blocks and 16 tokens and
a mock worker. They cover neither the real worker, SSH and weights, nor the quality of a text.

```bash
# 1. laptop: a synthetic prompt; without a newline at the end, unless it is wanted
printf '%s' 'The capital of France is' > prompt.txt

# 2. laptop: the generation, with the packages of the 40 blocks
packages=(); for n in $(seq 0 39); do packages+=(--hc-package "hc/$n.gguf"); done
python3 src/client/snr/snr_ssh.py --mode generate --host USER@REDS_HOST \
    --client ./build-snr-generate/snr-generate-client \
    --worker /absolute/remote/snr-block-server \
    --shard /absolute/model-00001-of-00003.gguf \
    --shard /absolute/model-00002-of-00003.gguf \
    --shard /absolute/model-00003-of-00003.gguf \
    --memory-limit 40000 --context 64 \
    --client-package client.gguf --head-package head.gguf \
    "${packages[@]}" --ple-package ple.gguf \
    --prompt-file prompt.txt --sampling greedy --max-new-tokens 16 \
    --output-text client.txt --output-tokens client.tokens --output-logits client-logits.f32

# 3. where the shards are: the reference on the same synthetic prompt; then copy its files.
#    This puts the prompt there: only where the rules of the deployment allow it
build-snr-reference/snr-generate-reference --model /absolute/model-00001-of-00003.gguf \
    --prompt-file prompt.txt --sampling greedy --max-new-tokens 16 --context 64 \
    --output-text reference.txt --output-tokens reference.tokens \
    --output-logits reference-logits.f32 --threads 2

# 4. laptop
python3 src/server/snr/reference/compare_generation.py reference.tokens client.tokens \
    --logits reference-logits.f32 client-logits.f32 \
    --max-abs 0 --reason 'same GGML revision, kernels, threads and row shape'
```

- **Prompt**: 1 byte to 8 MiB of UTF-8 without a NUL. No chat template is applied, unless
  [`--chat`](#conversations---chat) is given. The model metadata
  decide whether BOS or EOS is added. The text of a control token is plain text, unless
  `--parse-special` is given.
- **Sampling**: `greedy` selects the largest logit, the lowest token on a tie. `harness` applies the
  last-64-token repetition penalty (1.05), top-k 20, top-p 0.8, then `--temperature 0..2`, which
  must be given. `--seed N` is an optional local unsigned 32-bit seed. No sampling settings or random
  state go to the worker. `--progress-file FILE` optionally exposes one opaque byte per selected token
  locally as it is selected; it is not a transactional text output. The separate
  `--prefill-progress-file FILE` emits one opaque byte per successfully completed
  input position, after each prefill batch. Neither file is sent to the worker.
- **Stop**, in this order: an end-of-generation token of the model metadata, `--max-new-tokens`, then a
  full `--context`. The prompt must fit in the context.
- **Packages**: one `--hc-package` for each main block, in order. A shorter prefix is refused, as are
  packages whose PLE EOS or dimensions differ from those of the client package, and a tied head.
- **Worker**: the block worker, unchanged, over SNBK version 3. `snr_ssh.py` starts it with the number
  of HC packages and the same context.
- **Backends**: `snr_ssh.py --backend cpu|cuda|auto` selects that of the worker, `cpu` by default, and `--device N`
  its CUDA device. The client gets it as `--worker-backend`, compares it with the hello response, and stops
  before any activation if a forced backend differs; `auto` accepts the actual CPU or CUDA placement.
  `snr-block-client` does the same. `--head-backend cpu|cuda|auto`,
  `--head-device N` and `--head-memory-limit MIB` select the
  [local projection](#projection-on-a-local-gpu), on the CPU by default. They are never sent to the worker.

The outputs are optional, but at least one is required:

| Option | Content |
|---|---|
| `--output-text` | The generated text, without the prompt or the control tokens. The last character may be incomplete |
| `--output-tokens` | One line `prompt ID` or `generated ID` for each token, then `stop eog`, `stop max_tokens` or `stop context` |
| `--output-logits` | One row of FP32 logits for each decoded token, prompt included: 993,280 bytes per row. The last generated token is not decoded |

- They are new files of mode 0600, which appear together, only after the client and the worker both
  succeed. An existing file is never overwritten.
- No text, token ID or logit is sent or printed. The report gives counts and times only. **The worker
  still receives the activations in clear**, and could infer text from them: use synthetic prompts.
- After an error, the sequence cannot go on: start again.

### Bounded network prefill (SNBK v4)

For CPU block/generate runs, `--worker-threads 1..8` explicitly sets the worker
thread count; unset retains its default of two. CUDA rejects this setting. The
harness equivalent is `SPEARKA_SNR_WORKER_THREADS`. Only use spare CPU capacity.

The generation report includes HELLO, local prefill embedding and head durations.
For batches with at least two rows, `SNBK batch_phase` gives aggregate HC,
PLE and cut elapsed times over every block. The attention and MoE cut measurements
include transport and remote computation, not network-only latency. Single-row
prefill tails are included in row measurements, not batch phases. Timing logs
contain neither activation values nor prompts or token IDs.

`--prefill-batch 2..8` opts into v4 on both sides of the SSH transport (CPU worker only).
The explicit v4 context can hold up to 8192 positions (v3 keeps its 4096 limit);
this is a capacity limit, not a claim of long-context numerical qualification.
The client sends consecutive rows for the attention cut, processes their HC outputs locally,
then sends the MoE rows; only then does the batch traverse the next block. The worker still
computes each row in increasing position order for the state of that block. PLE history stays
local and ordered. Autoregressive decoding remains one row at a time. Both peers refuse an
inconsistent version, width, position, context or reply; all rows are finite-checked before
computing a batch. No token IDs, prompt, PLE, head or sampling settings travel in the frames.
Without this option, v3 remains compatible. The local head now projects only needed positions
unless the caller explicitly requests every logit, and SSH opens only after local validation and
an initial protocol byte. See the [real measurements](../../server/snr/docs/QWEN4_FFN.md#observed-batched-prefill-2026-12-30).

### Persistent branch-aware generation (SNBK v5 and later)

`--checkpoints` enables persistent CPU or CUDA sessions (harness:
`SPEARKA_SNR_CHECKPOINTS=1`). At complete prefill boundaries the client saves
geometric prefixes (about 64, 256, 1024 and 4096 positions) and local PLE
history. On each request it compares exact locally tokenized prefixes, restores
the longest available match and computes only the suffix. The worker keeps
per-block recurrent and full-attention state; no token IDs cross the wire.
With batched prefill the persistent window can reach 1,048,576 positions,
including the reply. Both peers must support the requested capacity. Long
inputs save a rolling checkpoint at the last batch boundary before the tail,
starting at 8192 positions. Restoring this point truncates the active attention
cache and restores the recurrent state and local PLE. Returning to an independent
snapshot invalidates this point. All snapshots share a 1 GiB host budget.
The worker plans active caches separately from snapshot memory. For the tested
40-block Q8 model at maximum capacity, the plan required 64,093,278,720 bytes.
See [qualification results](../../server/snr/docs/VALIDATION.md). No checkpoints
survive worker loss. v4 only reuses append-only prefixes. The released 40-block
CPU session restored 4096 of 4982 positions and completed a second task in
340.65 s versus 1701.84 s for the first. See the [complete data path and
qualification](../../../doc/source/model/backends.rst) for exact measurements,
configuration and limits.

### Conversations (`--chat`)

With `--chat`, for the client and for `snr_ssh.py --mode generate`, the prompt file is a JSON conversation:

```json
{"version": 1, "messages": [
  {"role": "system", "content": "Be brief."},
  {"role": "user", "content": "First question"},
  {"role": "assistant", "content": "First answer"},
  {"role": "user", "content": "Second question"}]}
```

- Version 1 is a legacy text-only diagnostic envelope: an optional system message,
  then user and assistant alternate from a user to a user message.
- The harness uses version 2, with `messages` and a separate `tools` array of
  OpenAI-format function declarations. Native assistant `tool_calls` contain
  function name, object-valued arguments and call ID; results retain the `tool`
  role and `tool_call_id`. System and user messages retain their roles. A
  generation request ends with a user or tool message. The model's own template,
  not harness-written XML, renders these structures. All remain local.
- The template is `tokenizer.chat_template` of the client package, which `snr-client-model-export` copies
  from the model. The Jinja engine of the llama.cpp tree runs it. **There is no other template to fall
  back on**: a package without one, or a template that cannot render the conversation, is an error.
- Thinking is off, through the template's own `enable_thinking` switch. A template that still opens
  a `<think>` section is refused, and so is a system message that the template would ignore.
- **A message cannot hold a control token.** Those of the template become tokens; `<|im_end|>` typed in a
  message stays ordinary text. A token that the vocabulary marks as user-defined rather than control
  is still read as this token.
- The conversation is never shortened. If its tokens do not fit in `--context`, the client gives their
  number and stops before the first frame.
- The rendering is local. The worker and SNBK are unchanged, and get activations only.

`snr_conversation` checks the exact tokens of conversations rendered by the
`Qwen4-35B-A3B.jinja` file of the llama.cpp tree, with a synthetic vocabulary of one token per byte and
expected values written by hand. The native tool transcript test also checks the template extracted from the real package during qualification.

### Self-check of a generation

`check_generation.py` checks one run on the laptop, from its token and logits files. It needs neither the
model nor the network:

```bash
python3 src/client/snr/check_generation.py client.tokens client-logits.f32
```

Status 0 means that each generated token is the largest logit of the row it was chosen from, the lowest
index on a tie, that every value is finite, and that there is exactly one row per decoded token. It
prints counts and the SHA-256 of the logits, but no token ID, logit or text, even in an error.

**It is not an independent model oracle.** The logits come from the run under test: wrong logits with a
consistent choice pass. Only step 4 above compares the run with the original model.

Both recorded generations pass, with 12 generated tokens of 12 each and all values finite: see the
[recorded generation](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-greedy-generation-2026-12-29).

### Use from SPEARKA

SPEARKA uses native SNR exclusively through `src/client/models/model_inference.cpp`.
SPEARKA starts `snr_ssh.py` as a separate program: its own build needs none of the libraries above, and
no inference server is contacted, even after an error.

The session gives it the context that the harness composed, tools included. Two diagnostics run without the
harness, a text-only chat and one raw prompt:

```bash
spearka-chat
spearka-chat eval snr-chat --system-file system.txt
spearka-chat eval snr-turn --prompt-file prompt.txt --output-text answer.txt
```

All need a client built from this version, for `--worker-backend` and [`--chat`](#conversations---chat): an
older one answers `invalid client option`.

The settings, a full example and the limits are in
[the model backends page](../../../doc/source/model/backends.rst), section "The SNR mechanism".

## Reproducing the tests

These are procedures, not results; recorded results are in
[QWEN4_FFN.md](../../server/snr/docs/QWEN4_FFN.md) and
[VALIDATION.md](../../server/snr/docs/VALIDATION.md).

**V0 and QFF1, CPU loopback, synthetic weights.** The tests are registered by the server build, which
also builds the clients. It needs the common library above and a GGML source tree:

```bash
cmake -S src/server/snr -B build-snr-ffn -DCMAKE_BUILD_TYPE=Release -DGGML_SOURCE_DIR=/path/to/ggml
cmake --build build-snr-ffn
ctest --test-dir build-snr-ffn -R '^snr_(ffn_)?integration$' --output-on-failure --no-tests=error
```

Two tests must run. Both use the CPU backend, even in a CUDA build.

**QFF1 with real weights.** Follow [QWEN4_FFN.md](../../server/snr/docs/QWEN4_FFN.md) for the loopback
and SSH runs. When reading the report of `snr-ffn-client`:

- `max_abs` is meaningful only with `verified=1`. The reference is the unsplit graph on the worker's
  CPU, so it shares the worker's GGML and weights.
- `p50_ms` and `p95_ms` cover a whole split, local SwiGLU included, without a breakdown by phase.
  There is no warm-up: the first request is counted.
- `bytes_per_split` is computed from the frame sizes, not measured; it excludes the reference
  requests and the TCP/SSH overhead.

**Token client.** No CTest covers it or the exporter. By hand, with synthetic text:

```bash
snr-client-model-export client.gguf SHARD1 SHARD2 SHARD3   # all shards, in order
printf '%s' 'synthetic text' > input.txt
snr-token-client client.gguf < input.txt > rows.f32; echo "status=$?"
stat -c %s rows.f32
```

Expect status 0 and a size of 8192 times the token count on stderr. This checks the output shape
only. `tests/token_integration.py` checks the values, locally and without a GPU:

```bash
python3 src/client/snr/tests/token_integration.py --package client.gguf \
    --tokenizer /path/to/compatible/llama.cpp/build/bin/llama-tokenize \
    --client ./build-snr-token/snr-token-client
```

It compares every value with its own Q8_0 reader of the package. The token IDs come from
`llama-tokenize`, which must be from the same llama.cpp build as the client: they are not an
independent reference. Record the llama.cpp revision and the package digest with the result.

## Historical qualification gaps (30 December 2026)

The following is the retained historical record, not the 0.8.0 status. The current CPU
agentic and persistence results are in the [native inference documentation](../../../doc/source/model/backends.rst).
Full CUDA and activation confidentiality remain unqualified.


The path from local text through local embeddings to the REDS worker and back has run from the laptop
with the worker's CPU backend: see the
[2026-12-28 result](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-dataflow-2026-12-28).
Still missing:

- **The same path on CUDA.** It was not launched: only 443 MiB of GPU memory was free at the
  precheck, and no inference service was stopped to make room.
- **Block 0 beyond one CPU test.** The whole of block 0, split between the laptop and REDS with real
  weights and the CPU backend, matches the original llama.cpp graph exactly on 6 synthetic rows: see
  the [block-0 result](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-block-0-2026-12-28).
  Other inputs, longer sequences and CUDA have not been compared.
- **Blocks 0 and 1 beyond one CPU test.** With the PLE and real weights, the chain matches the llama.cpp
  graph exactly after block 1, on the 16 synthetic fixture tokens: see the
  [blocks 0 and 1 result](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-blocks-0-and-1-2026-12-29).
  Other inputs, longer sequences and CUDA have not been compared.
- **Blocks 0 to 3 beyond one CPU test.** The chain of four blocks matches the llama.cpp graph exactly
  after block 3, on the 16 synthetic fixture tokens: see the
  [blocks 0 to 3 result](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-blocks-0-to-3-2026-12-29).
  The QSA selection needs more than 2,051 tokens, so it dropped none.
- **The 40 main blocks beyond one CPU test.** The chain matches the llama.cpp graph exactly after
  block 39, on the 16 synthetic fixture tokens: see the
  [40 blocks result](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-all-40-main-blocks-2026-12-29).
  Other inputs, longer sequences, the QSA selection and CUDA have not been compared.
- **Logits beyond one CPU test.** The local output head gives exactly the llama.cpp logits, on the 16
  synthetic fixture tokens: see the
  [logits result](../../server/snr/docs/QWEN4_FFN.md#observed-local-output-head-and-logits-2026-12-29).
- **The generated tokens.** Two synthetic prompts ran with the real weights and pass the
  [self-check](#self-check-of-a-generation), but the original model did not run on
  them, since prompts must not be sent to REDS: see the
  [generation result](../../server/snr/docs/QWEN4_FFN.md#observed-laptopreds-greedy-generation-2026-12-29).
- **The provider of SPEARKA beyond one raw turn.** `eval snr-turn` ran once with the real weights, and gave the
  text of the client run by hand: see the
  [native turn](../../server/snr/docs/QWEN4_FFN.md#observed-native-spearka-turn-2026-12-29).
- **The chat beyond one conversation.** [`eval snr-chat`](#use-from-spearka) ran two synthetic turns on the real
  model, with the CPU worker, without a comparison with the original model: see the
  [chat](../../server/snr/docs/QWEN4_FFN.md#observed-native-spearka-chat-2026-12-29).
- **The output projection on a local GPU beyond one test.** On a laptop RTX 4060, it gives the largest logit of
  the CPU on the 16 fixture rows, with small errors: see the
  [CUDA projection result](../../server/snr/docs/QWEN4_FFN.md#observed-local-cuda-projection-2026-12-29). Two
  [generations](../../server/snr/docs/QWEN4_FFN.md#observed-generation-with-the-local-cuda-projection-2026-12-29)
  used it, with the largest logit of the CPU runs on all 33 rows. Those runs are not an independent reference,
  and no end-to-end speedup was measured.
- **The blocks on the REDS GPU.** Block 0 passed the independently calibrated mixed original CUDA
  reference on eight holdout positions on 30 December. More blocks require sufficient free VRAM and
  independent calibration; full CUDA inference is not qualified.
  See the [CUDA evidence](../../server/snr/docs/QWEN4_FFN.md).
- **The QSA selection on the real model.** The
  [real-weight checker](../../server/snr/docs/QWEN4_FFN.md#observed-real-weight-qsa-selection-2026-12-30)
  passed its scalar selection checks on 2,063 synthetic hidden rows on REDS CPU, pruning pools at 12
  positions. The score bounds did not uniquely decide the pruned rankings, and this is not an independent
  comparison with the original model.
- **Local sampling and liveness (30 December).** A fresh 40-block CPU laptop–REDS run on the existing
  five-token synthetic prompt used `--sampling harness --temperature 0.25 --seed 42`,
  context 64 and max 12. It returned exit 0, 12 tokens (max_tokens), 12 opaque progress bytes,
  3,973,120 finite logits, 61 bytes of text and 16 decoded positions. An independent Python scalar
  selection over the recorded logits/history and standard MT19937 draws matched 12/12 choices;
  two choices differed from raw argmax. This checks the local sampler, not the original model oracle.
  The real run logged row p50 996.423 ms, p95 1049.52 ms, total 15941.5 ms; prefill 5127.43 ms,
  decode 11490.9 ms; 10,526,752/10,526,776 bytes sent/received excluding hello. A single run,
  not a speed benchmark. Private artifacts in `build/snr-phase4-489b7443/sampling-progress-20261230`:
  logits SHA256 `b68f2d0a6ce6420e3b6dce89efedb8538666feeb1e0b434fb4e1933f145fc172`,
  tokens `9499c483b2352f67a4f124ff3e4c226d3e4fe4971acd0b9480e30290061e81d1`,
  progress `fb3a85cd297aacb976a843a7a21df19eec92701e4e67a41d1a406e0498c7d307`.
  Targeted client CTest 5/5 and host CTest 3/3 (654 backend checks, zero failures) exercised
  local-only sampling options, liveness, cancellation after a live tick, wrong progress count and
  cleanup. No prompts, token IDs or sampling state on the SNBK wire.
- **The SPEARKA agent on the real model.** The session gives this client its context and its tools, and reads the
  tool calls from the text, but only mock programs have tested that native path. Local per-token liveness
  ticks and harness sampling are implemented and tested with synthetic fixtures and a real split raw
  generation, not yet validated in real agentic generation. Final text is transactional, and 4,096 tokens are little for an agent.
- **Confidentiality.** Keeping text and token IDs local does not stop a worker from inferring them
  from activations, and this has not been evaluated. A session sends the activations of the project's context:
  use only a worker trusted with it, or synthetic data.
