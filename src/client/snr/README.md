# SNR client

Client-side programs of the experimental SPEARKA Neural Runtime. They are not yet the SPEARKA agent
inference adapter: no program here generates text. Worker, tests and architecture:
[src/server/snr](../../server/snr/README.md).

## Targets

| Target | Function | Input | Built |
|---|---|---|---|
| `snr-client` | V0 linear graph, 1024 × 1024, checked against a scalar reference computed in the client | Synthetic | Always |
| `snr-ffn-client` | [QFF1](../../server/snr/docs/QWEN4_FFN.md): remote gate/up projections, local SwiGLU, remote down projection | Synthetic | Always |
| `snr-token-client` | Local tokenization and embedding lookup; no network code | Text on stdin | Only with `SNR_TOKENIZER_ROOT` |

`snr_ssh.py` connects `snr-ffn-client --stdio` to a remote `snr-ffn-server --stdio` over one SSH
session. Shared contracts: `src/include/common/snr/wire.hpp` (V0) and `ffn.h` (QFF1).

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
- Input is 1 to 65536 bytes and at most 4096 tokens. No special token is added, and special-token
  text is not interpreted. A trailing newline is part of the text.
- libllama loads the vocabulary only, without GPU layers. Each embedding row is read from the file
  and dequantized locally.
- Standard output is raw FP32 in the machine's byte order, 2048 values (8192 bytes) per token, in
  token order. The token count goes to stderr; token IDs are not printed.
- Exit status is 1 on error. Rows may already have been written: discard the output.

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
only. Checking the values requires comparing the token IDs and rows with an independent tokenizer
and Q8_0 reader on the same shards; the tree has no tool for that. Record the llama.cpp revision and
the package digest with the result.

## Not demonstrated

- **Client package on the laptop.** The recorded run took place on REDS. The laptop still needs the
  package and a llama.cpp that implements `qwen4exp`.
- **Complete distributed block.** QFF1 covers only the shared-expert projections of block 0. It has
  no normalization, residuals, attention, state or routed experts.
- **Text to worker.** `snr-ffn-client` generates its own synthetic input; nothing connects the
  output of `snr-token-client` to it. There is no output head, sampling or detokenization either.
- **Confidentiality.** Keeping text and token IDs local does not stop a worker from inferring them
  from activations, and this has not been evaluated. Send only synthetic data.
