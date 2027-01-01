# SNR — Secure & eNergy-aware Reasoning

## Native worker in SPEARKA 0.8.0

SNR is the sole inference mechanism of the harness. The native client on the
laptop retains text, token IDs, the tokenizer, embeddings, hyper-connections,
PLE, output head and sampling. The REDS worker executes the two numerical cuts
(attention and MoE) **inside each of the 40 main Qwen4 Transformer blocks**;
30 use recurrent linear attention and 10 full attention. The model weights
are provisioned before inference, not uploaded by the client. The worker is
not a conversation server and has no HTTP listener or tool execution API.

Implementation map:

- [`block_server.cpp`](block_server.cpp): one worker process per SSH connection,
  GGUF loading, block allocation, execution and checkpoint lifetime.
- [`block_plan.cpp`](block_plan.cpp): validate the supported fixed model graph and
  weight roster. [`linear_attn.cpp`](linear_attn.cpp),
  [`full_attn.cpp`](full_attn.cpp) and [`moe.cpp`](moe.cpp) implement the
  attention and expert stages with the pinned GGML kernels.
- [`block.h`](../../include/common/snr/block.h) and
  [`block.cpp`](../../common/snr/block.cpp): bounded SNBK framing, handshake,
  request order, dimensions, block/position and checkpoint validation.
- [`snr_ssh.py`](../../client/snr/snr_ssh.py) and
  [`generate_client.cpp`](../../client/snr/generate_client.cpp): local
  orchestration, persistent SSH transport and exact prefix selection.

SNBK v5/v6 keeps the CPU or CUDA worker alive for multiple requests. Attention and MoE
receive and return FP32 rows (2048 elements, 8192 bytes per row), with one to
eight consecutive rows per v5 prefill batch (up to 32 with explicitly negotiated v6). Decoding uses single rows. The client
sends two such cuts per block; no prompt, token ID, local PLE history or output
logit is transmitted. SSH encrypts the wire in both directions and verifies the
remote host; numerical inputs remain visible to the authenticated worker.

The worker retains each block's recurrent state or full-attention cache.
CHECKPOINT captures their exact valid state in one of four connection-local
slots under a shared 1 GiB checkpoint budget. RESTORE selects a saved prefix
or slot zero (empty); invalid suffix rows are cleared. The client restores its
local PLE state separately. The checkpoints are in memory and do not survive
connection loss. This is not persistent-to-disk storage or privacy protection
against the worker operator.

See the [current integration, protocol and measured qualification](../../../doc/source/model/backends.rst),
[client build and run instructions](../../client/snr/README.md), and the
[validation record](docs/VALIDATION.md). All 40 blocks are qualified on CPU;
the isolated full CUDA worker now passes exact checkpoint restoration on the 89-token fixture; GPU image deployment remains pending. No llama-server is deployed by SPEARKA.

## Historical PoC 0.1 / 0.2 (retained for reproduction)

An experimental Linux C++20 client/server component in the SPEARKA repository under `src/server/snr/`, with its own optional CMake build and GGML dependency. The server supports only an immutable synthetic 1024 × 1024 linear graph. The client uses a persistent binary connection, sends synthetic vectors, checks every returned value against an independent reference and measures request/response latency.

**Not an LLM server.** V0 remains the synthetic linear baseline. The separate [PoC 0.2 Qwen4 shared-expert FFN](docs/QWEN4_FFN.md) loads a real three-way GGUF and splits SwiGLU between laptop and REDS. No actual client data, full LLM or confidentiality guarantee.

See [architecture](docs/ARCHITECTURE.md), [diagram](docs/architecture.svg) and [validation](docs/VALIDATION.md).

## Prerequisites

Linux x86-64, C++20 compiler, CMake >= 3.16 (or the minimum required by pinned GGML), make, Python 3 for tests, curl, tar, sha256sum. For CUDA, compatible NVIDIA GPU, driver and CUDA toolkit. Use the current approved REDS toolchain; no root commands.

## SPEARKA source tree

SNR is intentionally isolated from the production server and existing client code. The reference client and future client-side runtime live in `src/client/snr/`; shared protocol definitions live in `src/include/common/snr/`. The future SPEARKA model adapter can call the client runtime from `src/client/models/`.

From the SPEARKA checkout root:

```bash
cd src/server/snr
./scripts/fetch-ggml.sh deps
./scripts/build.sh cpu
./scripts/benchmark.sh cpu
```

Or, from the checkout root, explicitly enable this component in the top-level build (the default remains OFF):

```bash
cmake -S . -B build-snr -DSPEARKA_BUILD_SNR=ON \
  -DGGML_SOURCE_DIR="$PWD/src/server/snr/deps/ggml-1b7fc2e968acd728a254926a97e673ce375e0942"
cmake --build build-snr --target snr-server snr-client
ctest --test-dir build-snr -R '^snr_integration$' --output-on-failure
```

The top-level build places the programs in SPEARKA's configured `bin/` directory. The commands below use the isolated subproject, which avoids changing existing build outputs.

## Mathematical kernels

GGML is the numerical backend, not the llama-server HTTP or conversation runtime.
The standalone pinned GGML revision below is the first tested baseline. A compatible,
approved checkout of llama.cpp's `ggml/` tree can be selected explicitly instead:
```bash
# from the SPEARKA repository root; record/check the llama.cpp revision first
cmake -S src/server/snr -B build-snr-llama-ggml \
  -DGGML_SOURCE_DIR="$PWD/llama.cpp-next/ggml"
cmake --build build-snr-llama-ggml
ctest --test-dir build-snr-llama-ggml --output-on-failure
```
Compatibility requires testing the exact revision; do not copy or fork optimized kernels
without a measured need. Existing upstream licensing and notices remain applicable.

## Local build and test (CPU, from src/server/snr)

```bash
./scripts/fetch-ggml.sh deps
./scripts/build.sh cpu
./scripts/benchmark.sh cpu
```

Pinned GGML upstream revision: `1b7fc2e968acd728a254926a97e673ce375e0942`. The download script verifies the observed pinned GitHub archive SHA-256; inspect upstream and apply your software supply-chain process before production adoption. No dependency code is embedded in this bundle.

Expected: both client runs and malformed-frame integration tests pass. The benchmark returns actual RTT statistics, not token throughput.

## REDS deployment (manual until bridge available)

1. Use this component under `src/server/snr/` from the canonical SPEARKA develop checkout on an approved build/compute host (use an isolated build directory). Do not change the active inference service or its configuration.
2. Read-only preflight: `./scripts/probe-reds.sh`.
3. Obtain GGML (script above or use an independently verified checkout of the same revision).
4. Run CPU tests and verify logs.
5. After reserving an appropriate GPU and confirming CUDA toolchain compatibility:

```bash
./scripts/build.sh cuda
# Replace the example index with the actually reserved GPU index.
CUDA_VISIBLE_DEVICES=0 ./scripts/benchmark.sh cuda
```

The CTest integration uses CPU even for a CUDA-enabled build; the explicit benchmark validates numerical correctness against the selected CUDA device. This script starts only a loopback listener, runs the benchmark, and terminates that exact process.

## Laptop-to-REDS experiment

On the reserved compute host, create an SSH session to a user-owned account and start a loopback-only worker using the actually reserved GPU:

```bash
CUDA_VISIBLE_DEVICES=0 ./build-cuda/snr-server --backend cuda --device 0 --port 39127
```

On your laptop, forward port 39127 using the actual approved SSH account/host (if required, apply the institution's jump-host policy):

```bash
ssh -N -L 39127:127.0.0.1:39127 user@reds-host
```

In a separate local terminal, build client only (Linux or WSL):

```bash
cmake -S src/client/snr -B build-snr-client -DCMAKE_BUILD_TYPE=Release
cmake --build build-snr-client
./build-snr-client/snr-client --port 39127 --rounds 100
```

Run comparisons via CPU and CUDA and record p50/p95 and error. If the selected port is occupied, use a different port on both ends. Do not forward to 0.0.0.0. No raw client code or prompts in any benchmark.

**Threat-model note:** a loopback listener is accessible to other users/processes on the same remote OS. SSH authenticates and encrypts the network path, but does not authenticate SNR clients individually or hide activations from the host. Only run on approved systems, with synthetic data. Production-grade authentication, authorization, quotas, lifecycle and confidentiality are future work.

## Stop the worker

Ctrl+C in the foreground session; for scripted runs, the benchmark script automatically terminates only the process it started.


## Automatic native block placement

The native `snr-block-server` supports `--backend cpu` (default), `cuda`
(strict), and `auto`. With `auto` it checks CUDA device availability, protocol
support, model/graph/state memory and free VRAM before allocating the worker.
If CUDA placement is unavailable or a recoverable placement allocation fails,
it releases partial GPU allocations and tries the CPU plan once. The same
`--memory-limit` must cover that plan; `--threads` controls CPU execution.
The actual backend is announced in the SNBK hello and remains fixed for the
life of the session. Checkpoint semantics and the 40-block model are unchanged.
Invalid GGUF/model data, insufficient host memory, and fatal runtime errors
are not silently retried. The production transport remains authenticated SSH.
