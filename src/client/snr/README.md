# SNR client

Client-side reference implementation of TensorLink. It sends only synthetic numeric vectors to the
experimental SNR worker, checks results against an independent scalar reference, and measures request
latency. It is not yet the SPEARKA agent inference adapter.

A client-only build needs a Linux C++20 compiler and CMake, not GGML or CUDA:

```bash
# from the SPEARKA checkout root
cmake -S src/client/snr -B build-snr-client -DCMAKE_BUILD_TYPE=Release
cmake --build build-snr-client
./build-snr-client/snr-client --port 39127 --rounds 100
```

Shared wire format and synthetic test contract: `src/include/common/snr/wire.hpp`.
Worker, tests and architecture: [src/server/snr](../../server/snr/README.md).
Future client-side model placement, tokenization and sampling will be implemented here.
No unencrypted production data should be sent through the experimental protocol.

PoC 0.2 adds snr-ffn-client: it sends a synthetic hidden activation, receives two real shared-expert projections, evaluates SwiGLU locally, and sends the resulting 512 floats for the remote down projection. See [QFF1](../../server/snr/docs/QWEN4_FFN.md). The client still has no GGML/CUDA dependency.
