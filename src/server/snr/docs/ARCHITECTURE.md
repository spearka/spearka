# SPEARKA Neural Runtime (SNR)
## Historical architecture proposal — draft 0.1 • 2026-12-27

This preserved design proposal describes the original PoC and future research, not the deployed 0.8.0 protocol. For the implemented client–worker split, SNBK v5 and security boundary see the [current architecture and integration](../../../../doc/source/model/backends.rst) and [worker README](../README.md).

**Purpose:** a client-controlled, heterogeneous neuronal runtime, delivering verifiable inference and minimizing the sensitive material exposed to remote compute nodes. This is a design proposal and initial PoC, not a certified privacy-preserving product.

### 1. Goals and non-goals

- Preserve the SPEARKA harness, tools, local repository, chat history and sensitive context at the client.
- Treat the remote host as a numerical accelerator, not a chat endpoint: no tokenization, chat templating, sampling, or tool execution in the worker.
- Reuse GGML for tensor primitives and existing CPU/CUDA kernels; implement placement, protocol, lifecycle and security boundaries independently from llama-server.
- Start with one dense toy graph; subsequently support one pinned GGUF Qwen architecture, then its MoE offload.
- Assess numerical fidelity, prefill/decode latency, memory usage, bandwidth and actual privacy leakage separately.
- Not in scope for V0: full LLM inference, tensor/model loading over the wire, arbitrary operation execution, production authentication, multi-tenant isolation, formal confidentiality, training, automatic migration, model serving API compatibility.

### 2. Logical architecture

![SNR architecture overview](architecture.svg)

The local runtime is a library plus optional loopback OpenAI-compatible adapter, in front of existing SPEARKA consumers. Its public interface is text and structured tool messages; its worker-facing interface is strictly typed tensors and predefined graph IDs.

| Layer / component | Location | Responsibility |
|---|---|---|
| SPEARKA harness & tool router | Client | Agent loop, filesystem/tools, policy, execution approval |
| Local inference adapter | Client | Preserve existing LLM interface; never expose worker API as chat |
| Context/privacy manager | Client | Local history, chat formatting, classification, retention, pseudonymization when appropriate |
| Model manifest | Both | Architecture and immutable GGUF/checkpoint digest, tensor types/shapes, graph partition IDs, backend capability requirements |
| Tokenizer & embedding lookup | Client | Map text to token IDs and initial embeddings using exact tokenizer and weights |
| Graph compiler | Client / trusted provisioning | Define graphs and partition boundary tensors; issue only approved program IDs |
| Neural graph scheduler | Client | Placement decision, admission, transfer batching, timeout and failure policy |
| Local execution backend | Client | GGML CPU/CUDA/Metal/Vulkan where supported; output norm/head, sampling and detokenization |
| State manager | Client primarily | Own conversation and decode metadata; control KV lifetime, model/version/session binding |
| TensorLink | Client / worker | Versioned bounded binary frames, authentication and channel protection, strict shape validation |
| Compute admission | Worker | Verify peer, session, model digest, graph ID, quotas and tensor contract |
| Remote execution engine | Worker | Run preapproved GGML subgraphs; persist immutable weight buffers, reuse workspace |
| State vault | Worker, optional | Per-session sensitive KV for contiguous block offload, isolation, explicit destruction |
| Telemetry | Both | Durations, sizes, error counters; no tokens, prompts, activations, or raw logits in logs |

**Trust boundary:** the client owns the user text and can revoke network access. Worker allocations remain sensitive. A server without a tokenizer is not incapable of reconstructing text: publicly known weights and observed hidden-state vectors may permit inversion.

### 3. Data path

**Provisioning (offline):** choose exact model revision and quantization, verify the digest and license; create a signed manifest binding graph IDs, tensor layout, dtype, shape, weights, numerical reference, version, and approved remote execution environment. Load and verify worker weights once. Do not allow clients arbitrary paths, weight uploads or executable graph definitions.

**Session start:** authenticate the worker; negotiate supported protocol, model identity, backend device, capacity, caps, isolation level and optional TEE attestation. Client evaluates confidentiality policy before releasing even one activation. No silent fallback to a weaker endpoint. Allocate bounded session state; bind context to the client identity and graph manifest.

**Prefill:**
1. Format and tokenize locally; build attention masks and position metadata.
2. Embedding lookup and local prefix layers.
3. Send approved boundary tensors in batches, not the prompt or token IDs.
4. Worker executes contiguous blocks or expert subgraphs using resident weights.
5. Return final activation; client computes suffix layers, final norm/logits where applicable, updates caches and samples.

**Decode:** repeat for each sampled token. The prefix/suffix maintain local KV; worker contiguous attention blocks may require remote, per-session KV. If all attention resides locally and only MoE experts are remote, all KV can remain local; expert routing and activations are still sensitive. Client detokenizes and streams output locally. Remote side sees timing, sizes, graph ID, possibly routed experts, and activations, unless additionally protected.

**Close/abort:** stop generating, destroy the worker context, invalidate its handle, reset sensitive buffers where supported, tear down session keys, retain only aggregate telemetry. Do not claim complete zeroization merely from deallocation; validate relevant host and device behavior, including crash paths.

### 4. Placement modes

| Mode | Data crossing boundary | Strength / cost |
|---|---|---|
| LOCAL | None | Full input confidentiality vis-à-vis worker; local memory requirement |
| SPLIT_BLOCK | Intermediate activations, position metadata; optional remote KV | One contiguous remote region offers few synchronization points; inversion risk |
| SPLIT_EXPERT | Expert indices, expert inputs/outputs | Local attention / all KV possible; many per-layer round trips, routing leakage |
| CONFIDENTIAL | Encrypted transit terminating inside verified CPU/GPU TEE | Protection against host operator in supported threat model; trust guest software and hardware, hardware prerequisites |
| CRYPTOGRAPHIC (research) | Shares or encrypted representations | Only with a justified protocol and threat model; substantial cost, not claimed in V0 |

The scheduler must separate placement from security: these modes are not interchangeable guarantees. A privacy policy declares allowed modes and trust roots; failure fails closed. Replacing a tokenizer or simply encrypting transport does not protect against a worker that consumes plaintext activations.

### 5. Scheduling and performance

For a contiguous remote partition P, approximate per-token service cost as:

    T(P) = T_local_prefix + T_local_suffix + T_remote +
           N_roundtrips * RTT + bytes_up / upload_Bps +
           bytes_down / download_Bps + T_queue + T_copy

A D-dimensional activation at 16 bits is 2D bytes (before framing). Example, D=4096, a single 8192-byte vector each way is 16 KiB per decoded token; prefill across 4096 tokens is up to 32 MiB in one direction for that boundary. This example is illustrative, not a statement of Qwen's actual hidden dimension.

- Prioritize one contiguous remote block in V1 over remote experts on every layer.
- Profile prefill separately (throughput/batching) and decode separately (inter-token latency).
- Minimize crossings; group fixed graphs; keep weights resident; preallocate context and scratch, bound batch size; avoid repeated GPU synchronization. Later evaluate FP16/BF16, quantized activation transport with numerical and privacy validation.
- Select partitions using device memory and profile: local RAM/VRAM and remote VRAM must cover weights, KV, and workspace; active MoE parameter count is not total weight storage.
- Model queue and admission pressure; support backpressure, cancellation, bounded queues and per-tenant fairness prior to multi-client deployment.
- For long WAN RTT, evaluate speculative verification with a local draft model only after measuring quality/acceptance and extra leakage; never assume faster than local/remote baseline.
- Runtime choice per session initially; repartition only at safe synchronization points with explicitly authorized state movement. Do not move private KV by default.

### 6. Security model & controls

| Adversary | Controls | Residual risk |
|---|---|---|
| Network observer / MITM | SSH tunnel V0; production mTLS with authenticated endpoints, version negotiation and replay-resistant session protocol | Length/timing metadata |
| Untrusted local client to worker | Loopback, minimal allowlist, exact sizes/IDs, bounded inputs; production authentication, quotas, fuzzing | PoC lacks per-user authentication; any remote host local user may connect |
| Worker admin / compromised OS | Approved confidential VM + GPU state and workload attestation, independently verified secret release | TEE trust, firmware, side channels, guest software |
| Honest-but-curious worker | Keep plaintext/tokens local; evaluate activation and routing leakage empirically; cryptographic protocols or TEE for stronger claims | Plain activations can reveal text |
| Active/malicious worker | Validate outputs, model/graph identity, attested code; explore verifiable computation or spot checks | Numerical checks alone do not prove general integrity |
| Cross-tenant / stale allocations | Future per-tenant ACL, process/device isolation, lifecycle, scrub and reset tests | Shared GPU requires explicit threat evaluation |
| Malformed input / DoS | Fixed parser, bounded frame, no file paths, finite numbers, read timeouts; production hard wall-clock deadlines, rate limits and fuzzing | V0 single-client serial loop; slow clients may monopolize |

Important: the V0 tensor protocol is not cryptographically protected by itself. Only synthetic data is appropriate. Production needs mutual authentication, authorization of graph execution, pinned identities, authenticated encryption (standard libraries; never homegrown crypto), transcript binding, and a threat assessment. The SSH encryption terminates on the host; privileged host processes can still observe SNR plaintext activations. Confidential computation requires compatible CPU/GPU, correctly configured protected VM, and a verified workload as well as hardware attestation. The worker can still refuse service or send incorrect results.

**C++ hardening:** RAII for resources; checked size arithmetic; fixed-width fields; no raw pointer or struct serialization; bounded dispatch; explicit non-finite handling; compiler hardening, sanitizers, unit/integration and fuzz tests; dependency SBOM and signed releases. V0 is single-threaded per connection; future asynchronous scheduling needs race/lifetime testing.

**Privacy evaluation:** on approved synthetic corpus, measure exact token reconstruction, edit distance, prompt attribute inference, routing inference and membership inference at each partition boundary, with attacker knowledge of public weights. Report utility and throughput alongside leakage. No customer material leaves the client before a privacy policy authorizes the measured design.

### 7. TensorLink V0 protocol implemented

TCP loopback only (127.0.0.1), Linux, port 39127 by default. Forward over SSH, never expose directly. One connection sequential, no concurrent requests. Frame header (24 bytes, unsigned big-endian):

| Offset | Type | Field |
|---:|---|---|
| 0 | u32 | Magic 0x534e5230 (SNR0) |
| 4 | u32 | Version = 1 |
| 8 | u32 | Opcode |
| 12 | u32 | Payload bytes, max 4096 |
| 16 | u64 | Positive increasing request ID |

Operations:
- 1 PING: empty request; response four u32 = input dimension, output dimension, backend (1 CPU / 2 CUDA), synthetic model ID (1).
- 2 LINEAR: exactly 1024 IEEE-754 F32 values encoded big-endian; result same size. Compute y = W x for fixed 1024 x 1024 deterministic synthetic W.
- Response opcode = request opcode OR 0x80000000; echoes ID. Invalid frames, invalid shapes, NaN/Inf, duplicate IDs or unsupported operations terminate connection without reflecting payload.
- Only immutable compiled graph. No generic GGML RPC graph, pointer, buffer, filename, model download or shell execution exposed.
- Header + tensor bytes in both directions = 8240 application bytes per LINEAR round; TCP/SSH overhead excluded.
- Socket per-operation read/write timeout: 5 s; not an absolute deadline. Positive request sequence only prevents duplicate/out-of-order IDs within the connection; it is not authentication or cryptographic anti-replay.

### 8. Evolution of the protocol

V1 design (not implemented): negotiate Hello + authenticated worker identity, model fingerprint, approved compiled segment, tensor spec, per-session nonce/ID, feature flags, caps, and policy. Use message types OPEN_SESSION, EXECUTE_SEGMENT, CLOSE_SESSION, CANCEL, HEALTH. Keep parser separate from GPU execution and bound tensor count, dimensionality, dtype, serialized size, frame lengths, quotas, and cancellation. Prefer standard hardened TLS transport and explicit request identity over custom cryptographic code; optional TEE endpoint attestation. Never enable arbitrary kernel or file execution through the worker.

### 9. Code and deployment boundaries

    spearka/
      src/client/snr/               client runtime / reference client
        CMakeLists.txt
        client.cpp
        README.md
      src/include/common/snr/       protocol and tensor contract shared by both
        wire.hpp
      src/server/snr/               remote worker
        CMakeLists.txt
        server.cpp
        tests/integration.py
        scripts/                    pin, preflight, build and benchmark
        docs/                       architecture and validation

Linux C++20 PoC with isolated, optional subprojects inside SPEARKA. The reference client and eventual local runtime reside in src/client/snr; an adapter in src/client/models can call that runtime. The default C++11 build and inference service remain unchanged. Use upstream GGML directly or the GGML source subtree from an approved pinned llama.cpp checkout, rather than importing the HTTP server or duplicating kernel code. A GO decision on any copied kernel needs a specific feature/performance requirement, upstream provenance and license tracking.

No change to running llama-server or SPEARKA configuration, no root, no system service, no firewall opening. GPU execution is explicit (no automatic fallback) and must use a reserved/available device. A standalone client-only build needs no GGML.

### 10. Roadmap and measurable gates

| Gate | Work | Acceptance |
|---|---|---|
| V0 numerical worker | Fixed LINEAR graph, local/loopback, CPU then CUDA on REDS | Independent reference max abs error <= 1e-3; malformed frames rejected; no service change; report mean/p50/p95 RTT |
| V0.2 transfer | Using approved test GPU and SSH forwarded port, larger batch shapes & profiling | Measure local vs actual remote transport, weight residency, GPU memory and compute; compare CPU/CUDA; reproducible evidence |
| V1 contiguous split | Inspect actual GGUF/Qwen model manifest; local prefix, remote contiguous block, local head | Identical model fingerprint; logits tolerance versus reference, deterministic greedy decoding on reference corpus, prefill and decode performance |
| V1.1 scheduler | Profile placement and enforce privacy policy | Measured RTT/VRAM trade-offs; failures never silently downgrade privacy mode |
| V2 MoE | Local attention/router and remote selected experts | Quantify expert routing leakage and synchronization overhead versus contiguous block |
| V3 confidential | Attested worker / cryptographic research | Explicit threat model and independent validation; adversarial reconstruction study; no unsupported privacy claim |
| SPEARKA integration | Local adapter, config capability discovery | Existing agent behavior preserved; opt-in endpoint, no silent fallback |

Baseline benchmark matrix: same model revision/quantization, prompt lengths 128/512/4096, deterministic sampling, decode 128/512, local CPU/GPU, conventional llama-server, contiguous SNR split, MoE where implemented; capture TTFT, prefill tok/s, decode tok/s, p50/p95 inter-token latency, network bytes, CPU/GPU memory, utilization, exact or approximate output parity, and privacy attacks. PoC LINEAR RTT is not token/s and must never be marketed as LLM performance.

### 11. Research references

- GGML: https://github.com/ggml-org/ggml
- llama.cpp RPC limitations / POC: https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc
- Fan et al., *What Does the Server See? Understanding Privacy Leakage from Large Language Models in Split Inference*, https://arxiv.org/abs/2605.23158
- NVIDIA Confidential Computing trust and threat model: https://docs.nvidia.com/confidential-computing/virtual-machines/threat-model

All model-specific dimensions, actual REDS hardware, CUDA compatibility and measured network costs must be verified on the real target before making deployment claims.

## Resident shared worker (SNBK v11)

The SSH connection still carries the unchanged SNBK activation protocol.
A short-lived `snr-block-server --connect SOCKET` proxy relays the stream
through a private Unix socket to one resident `--listen SOCKET` daemon.
The daemon validates an exact local configuration handshake before opening
a connection state. The model's immutable weights, hyper-connections and
reusable compute graphs exist once. Each connection has its own full-attention
FP16 cache, host recurrent metadata, CUDA recurrent device slots and checkpoint
slots. The client retains its private block 0, PLE, tokenization and head.
The default FIFO gate covers one compute/control frame, not socket I/O. When switching
connections, recurrent tensors are copied device-to-device into/out of their
private slots, so the graph can retain its resident tensor addresses.
Full-attention sequences are never shared and grow on demand, preserving
their exact FP16 rows and zero padding. The aggregate budget accounts for
private slots, cache growth and the transient allocation during growth.

`scripts/snr-shared-worker` manages the one daemon under a file lock and
starts it on demand with operator-supplied arguments. Socket access defaults
to the service account only. There is no public TCP listener, cross-user
prefix cache, session ID in the activations, eviction of another connection,
or fallback to an unshared worker. The same code automatically places the
resident model on the CPU if CUDA initialization or preflight fails.


### Experimental selective decode batching

A CUDA listener with `--decode-batch 2|3` can combine consecutive queued
one-row frames without crossing a control or prefill barrier. Each layer
uses per-connection recurrent and full-attention state; only the dispatch
of independent scalar expert graphs is grouped. This avoids the numerical
changes observed with vector-shaped quantized matmuls. At a frame boundary
all resident slots again belong to one active connection. The next batch
starts with the current owner when possible. Independent graph inputs and
outputs are transferred asynchronously and synchronized before returning.
The additional graphs are allocated within the existing device graph budget.

Default batching is disabled; the optional bounded gather window defaults
to zero. CPU falls back to the existing serial path. There is no mixed
prefill/decode batching yet. A failing grouped frame is fail-closed for
the participating connections. See `research/snr/results.md` for the
preliminary measured tradeoffs and `tests/shared_decode_batch.py` for the
synthetic live benchmark.
