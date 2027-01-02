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


## Current qualification update - 2026-12-30

The SNR path is the default native inference path of the SPEARKA harness; the historical backend remains an explicit compatibility choice and is not an implicit fallback. The deployed harness was built from commit abf017ece2548baf383bfbd07fe21f7bc6a11b32. Its Docker image builds the common library before the SNR stage, passes SNR_COMMON_LIBRARY, copies the pinned llama.cpp runtime manifest, and passed the real controller build and maintenance tests.

Qualification evidence recorded for this state:
- all 40 Qwen4-35B-A3B blocks, including PLE, recurrent attention, and classical/QSA blocks, were exercised on synthetic laptop-REDS CPU runs and matched the pinned llama.cpp reference at the final residual stream for the recorded positions;
- head/logits, local greedy sampling, detokenisation, and synthetic autoregressive generation were exercised; the independent original autoregressive oracle remains unavailable because prompts must not be transferred to REDS;
- the harness executed a real synthetic terminal tool call and a two-turn history/session check through the deployed SNR default;
- targeted QSA boundary and full-attention tests passed 2/2, including the long-context selection boundary;
- official host regression tests passed: client_test_snr_backend 609/609, client_test_model_io 32/32, and client_test_session_handover 112/112;
- laptop CUDA head projection was compared with the CPU reference and matched argmax rows within the predeclared tolerance; this is a projection-only acceleration result, not an end-to-end CUDA claim;
- REDS CUDA runtime remains blocked by naturally occupied VRAM and an explicit PolicyKit refusal to stop the existing SPEARKA inference service. No service was stopped and no REDS CUDA runtime pass is claimed.

SNR transports activations and associated metadata needed for computation. It is not cryptographic confidentiality: a cooperating or compromised endpoint may reconstruct information from activations, shapes, timing, masks, and repeated observations. Validation data is synthetic only; no client prompts or identifiers are sent on the wire.

## Release 0.8.0 — 2027-01-01

The preceding sections preserve earlier PoC qualification snapshots, including
historical options and gaps that no longer describe the release. SNR is now the
sole inference mechanism. The full 40-block CPU graph is qualified; the full
CUDA worker and confidentiality against activation reconstruction are not.

- Independent append-only reuse: 80/91 positions retained, prefill 26.45 s to
  3.52 s (7.52x), identical tokens and logits.
- Independent divergent prefix: 64/89 positions restored, prefill 30.50 s to
  8.11 s (3.76x), all 248,320 logits identical (max absolute error and RMS 0).
- Local native RAG: three 1024-element embeddings, cosine similarity 1 against
  the recorded reference.
- Real spearka-chat: both tasks completed. The second request restored
  4096 of 4982 positions. Prefill 1629.08 s to 285.25 s
  (5.71x), wall time 1701.84 s to 340.65 s (5.00x). Different prompts
  in the same session, not a controlled identical-prompt benchmark.
- Isolated project image: 1 successful real read_file event(s),
  completed task and exact fixture response, unchanged fixture digest.
- Candidate CI: 233/233; actual Maintenance Controller replacement and
  persistent host_command continuity verified; project image native embedding
  smoke passed, legacy SPEARKA inference service retired on REDS.

See the [current architecture and configuration](../../../../doc/source/model/backends.rst).

## Dual-GPU checkpoints — 2027-01-01

Isolated candidate after 0.8.0; real model Qwen4-35B-A3B Q8_0, all 40 main
blocks (30 recurrent, 10 full attention), pinned GGML `489b7443e861`.
Laptop RTX 4060 8 GiB; REDS RTX PRO 6000 Blackwell Server Edition 96 GiB.
No production worker or other GPU workload was stopped.

Matched fixture: 89-token final prompt, greedy one-token generation. Warm
session evaluates 86 tokens, then an unrelated five-token prompt, then restores
64 of the final 89 tokens and evaluates 25. The cold run evaluates all 89.
Context 512; times exclude model load, record prefill including transport.

| Placement | Cold (s) | Restored (s) |
| --- | ---: | ---: |
| Prior CPU v5, 8 rows | 30.5046 | 8.1108 |
| CUDA worker and CUDA head v5 | 30.4366 | 8.8148 |
| CUDA with resident recurrent state | 24.7676 | 8.41756 |
| CUDA with HC pre-mixers | 25.4222 | 8.55145 |
| CUDA with reusable worker graphs | 23.4317 | 8.1158 |
| CUDA with v6, 32 rows | 16.8499 | 3.57219 |

Each GPU configuration: exact warm/cold tokens, text and all 248,320 F32
logits (max absolute error and RMS both zero). GPU-resident recurrent states and
reusable worker graphs preserve the previous same-placement logits exactly;
v6 also preserves the v5 logits exactly. CPU versus GPU changes rounding
(the selected token 1368 was unchanged on this fixture); this is not a full
independent cross-device numerical qualification. The v6 result is 4.717x
faster with restoration, and 1.81x cold / 2.27x restored versus the CPU baseline.
Individual times are measurements, not multi-run medians.

Memory: HC 531,870,720 B, head 541,345,792 B, server reusable graphs
156,741,120 B. One-second GPU telemetry peaked at 1,295 MiB / 9% utilization
on the client and 42,498 MiB / 99% on the shared server (including another
project); do not interpret these as isolated per-process utilization averages.
The client waits for the remote stages; the 32-row frames amortize SSH latency.
The CPU image remains unchanged. Native GPU `spearka-chat` tool qualification
and GPU-ready Docker delivery are separate deployment gates.


### Automatic CPU fallback (2027-01-01)

Isolated worker/client builds and the harness configuration test passed.
The native v6 40-block workflow was exercised with the same 89-token
fixture and CPU reference, without replacing the deployed worker.

| Requested placement | Actual client / worker | Outcome |
| --- | --- | --- |
| auto, nonexistent device 63 | CPU / CPU | Exact warm/cold tokens, text and 248,320 logits; exact prior CPU logits |
| auto, head limit 1 MiB, worker limit 35,000 MiB | CPU / CPU | Exact prior CPU logits |
| auto, valid device 0 and adequate limits | CUDA / CUDA | Three-token prompt, one generated token, successful v6 session |

In the first case the restored prefix was 64 tokens (25 newly evaluated),
with prefill 36.8925 s cold and 9.85064 s restored (3.745x). The second
case refused the 773 MiB head plan and the 35,665 MiB CUDA worker plan; the
CPU plan fit. These are deliberately constrained placement budgets, not
measurements of a smaller physical GPU. Automatic selection is fixed before
the first activation and never changes the placement of a live checkpoint.


### Grouped transport candidate benchmark (2027-01-01)

Isolated client and worker, same 40-block Q8_0 model, same synthetic 97-token
prompt and 32 generated tokens, context 512, greedy, automatic placement
selects CUDA on both endpoints. The HC packages were exported from the
existing REDS shards without transferring model data from the laptop.
The grouped worker negotiates SNBK v8; v6 is the matched reference.

| Metric | Original v6, batch 32 | Grouped v8, batch 128 |
| --- | ---: | ---: |
| Prefill (s) | 15.6183 | 2.42987 |
| Decode (s) | 24.0215 | 2.11273 |
| End-to-end wall including model load (s) | 51.43 | 16.28 |
| Sent + received protocol bytes | 167951512 | 12589400 |

These are single-run measurements, not a full qualification. The grouped
benchmark reached 39.92 prompt tokens/s and 15.15 generated tokens/s
using the session's reported token count; matched gains are 6.43x and
11.37x. These short-context figures are not guarantees for long prompts.
The grouped protocol reduces 80 stage round trips to three per token or
batch; raw text, token IDs, input embeddings, PLE and logits stay local,
but four-stream residuals after PLE are visible to the remote worker.
No deployment or qualification claim is made by this benchmark.

### Local first block and batched prefill candidate (2027-01-01)

Same 97-token input, 32 generated tokens, context 512, greedy Q8_0
fixture, batch limit 128, CUDA on both peers, separate sequential sessions.
No other project or deployed container was changed. One vectorized trial
overlapped the authorized block-0 transfer and was excluded; the clean trial
ran after the transfer and SHA-256 verification.

| Candidate | Prefill (s) | Decode (s) | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| v8 scalar grouped | 2.42987 | 2.11273 | 39.92 | 15.15 |
| v8 vectorized | 2.15784 | 2.14126 | 44.95 | 14.94 |
| v9 scalar local block 0 | 2.30325 | 1.71058 | 42.12 | 18.71 |
| v9 vectorized | 2.16948 | 1.74606 | 44.71 | 18.33 |

v9 transfers 8,390,872 protocol bytes (v8: 12,589,400) and uses one
stage round trip instead of three. All 32 generated tokens, the text
and all final FP32 logits match v8 scalar byte-for-byte. The vectorized
candidates match one another but differ from the scalar reference, so
vectorization remains explicitly opt-in and is not qualified.
The v9 scalar warm session restored a 64-token prefix following an
unrelated request. Prefill took 0.81639 s instead of 2.30325 s cold
(2.82x); all tokens, text and final logits were identical.
A separate v9 smoke request with a 1 MiB head limit selected local CPU
for the HC, head and complete block 0, and CUDA on the worker; it
completed 97 input and 2 generated tokens.
The server CPU fallback is unchanged but has not been requalified in
v9. The server conservatively budgets all 40 blocks although it loads
only 39 in v9. The local checkpoint stores block 0's recurrent history
and delta state plus PLE history; the server snapshots blocks 1--39.
The authorized standalone package contains 21 block-0 tensors
(910,142,208 tensor bytes; package SHA-256
82257697d0fcca920b10a1cd98532d9ea70050d0fe33f1136fa4babfef651f90).
Evidence: build/qualification-20270101-gpu/grouped/{benchmark,vector-clean,
local-first,local-first-vector,local-first-warm,local-first-cpu-fallback}.
Isolated native benchmarking only: no claim of qualified Docker, real
harness tool calls or production deployment for this candidate.

### Fused worker, lookup trials and native tool result (2027-01-01)

On REDS, compile the worker with `-DCMAKE_BUILD_TYPE=Release`. The earlier
isolated build had an empty build type. With the same 97/32 fixture the
original v9 worker delivered 18.71 generated tokens/s. Release alone
delivered 27.22, the contiguous FP32 scatter loop 28.16 and the combined
HC/recurrent CUDA graph 28.60. Final logits matched byte for byte. These
single-run steps include network and host variance.

| Evaluation | Ordinary v9 | Initial lookup | Two-token lookup, device rollback |
| --- | ---: | ---: | ---: |
| 3 x 128 responses, aggregate tok/s | 27.43 | 24.74 | 27.15 |
| Separate 479-token embedded C set, tok/s | 27.51 | n/a | 26.06 |

The older worker on the second set, with the same updated client, achieved
22.43 tok/s. Lookup retained 30/40 proposed tokens on the first set and
40/92 on the second. All three responses in each set had byte-identical
tokens, text and final logits compared with ordinary v9. Keep speculation
disabled by default. These rates use the session's generated count, including
the first selection from prefill. The 479-token v9 set gives 27.34 tok/s
when counting only the 476 subsequent decoding steps.

Native spearka-chat, automatic CUDA placement, 40 blocks, 8192 context:
the live transport initially checked the grouped block count before deriving
it from the HC packages. The corrected path executed read_file in a private
fixture and returned its unique first line. The first turn evaluated 6011
prompt tokens in 113.555 s and produced 26 tokens in 0.825 s. The second
restored 4096 out of 6134, evaluated the other 2038 in 34.997 s and produced
44 in 1.397 s. The log records a successful tool result and completed turn.
For v10, deliberately selecting absent CUDA device 63 on both endpoints
resulted in a CPU/CPU session and a completed two-token response.
Evidence is under build/qualification-20270101-gpu/grouped, including
chat-fused-fixed, cpu-trial, fusion-long, spec-device and the holdout runs.

### Persistent long context on REDS (2027-01-01, develop)

The Qwen4 GGUF advertises 1,048,576 positions. The native client and a
Release CUDA worker negotiated SNBK v9 at that capacity with 128-row
prefill, greedy decoding and automatic placement on both machines. Block
0, PLE and the output head were local. REDS ran blocks 1 through 39.
The conservative worker plan included 36,914,450,944 bytes of weights
and 26,910,392,320 bytes of state. The 65,536 MiB operator limit covered
that plan. Available memory and the model's own limit still apply.

Three checks cover different properties of the extended window.

- The protocol test advances through all 1,048,576 positions with 128-row
  frames. It rejects overrun, a batch crossing the end and a rolling restore
  after an independent branch restore. This test uses no model weights.
- An isolated CUDA probe used the real full-attention weights of each of
  blocks 3, 7, 11, 15, 19, 23, 27, 31, 35 and 39. Starting with a zero-filled
  cache it computed the final two positions, checked finite output and
  confirmed refusal of the next position. This checks addressing at the
  upper bound. It cannot establish recall after a million real input tokens.
- On a controlled 8,522-token input (including repeated text), the native
  client used 173,761.468 ms of cold prefill. After a different prompt with
  a shared prefix it restored 8,448 positions and evaluated 74 in 1,665.913 ms,
  including the restore. The 104.3x ratio is specific to this prefix. The
  token files, output text and last FP32 logits matched byte for byte.
  A subsequent independent four-token prompt reused zero positions.

Evidence is under `build/qualification-20270101-gpu/grouped/ctx` in
`long`, `reuse` and `boundary.log`. Local qualification files remain outside Git.

### Native spearka-chat with read_file (2027-01-01, develop 31da2ee3)

The live read-only harness used the v9 profile above and the default tool
round limit. A real C++ excerpt and a local header with four constants
exercised the rolling checkpoint. After a separate 714-token classifier
call, the first coding call used 10,687 prompt tokens (207.218 s) and
generated a 26-token read_file request (0.876 s). The trace confirms a
successful read of window.h. The answer returned all four correct values
and the turn completed.

A fresh SNR process received the exact same local post-tool frame, including
the tool output. This control did not execute the tool a second time.
Both paths produced identical prompt and output token files, text and
993,280 bytes of final FP32 logits.

| After read_file | Reused | New | Prefill incl. restore | Output | Decode | Output/s | Output/s incl. prefill |
|---|---:|---:|---:|---:|---:|---:|---:|
| Live session | 10,624 | 246 | 5.686 s | 88 | 3.074 s | 28.62 | 10.05 |
| Empty cache | 0 | 10,870 | 238.181 s | 88 | 3.852 s | 22.84 | 0.36 |

The 97.74% prefix hit gave a 41.89x prefill speedup and a 27.63x speedup
including generation. Timings exclude process startup. The live model call
took 8.807 s on the harness trace. The full session took 243.01 s including
the classifier and initial coding call. Evidence is in ctx/chat-normal,
including turns.jsonl, trace.jsonl, control/warm-3 and control/requests/request-1.

A separate three-round limit experiment in ctx/chat performed two searches
and a successful read_file. Reaching the limit removed the tool definitions
from the start of the system message. Zero of 27,060 tokens were reusable.
That run ended with round_budget_exhausted and is excluded from the speedup.

### Historical REDS comparison

The retired SPEAR serve.log contains two Qwen4-35B-A3B Q8_0 runs with three
slots of 1,048,576 positions. Filter completed untruncated requests to 8,192
through 12,288 prompt positions (release token count minus generated count
plus one), 128 through 512 new input tokens and 64 through 128 output tokens.
Across 28 distinct requests, 2,603 output tokens took 24.233 s of generation
and 26.977 s including prefill. The resulting rates are 107.41 and 96.49
output tokens/s. Per-request medians were 153.17 and 132.07. Rates use output
count divided by seconds on both systems. These are server timings and omit
legacy client overhead. Prompt content, concurrent load and GPU state were
not matched. This historical comparison cannot isolate the transport cost.

### Compact vectorized prefill, SNBK v11 (2027-01-01)

Candidate built and tested in `build/qualification-20270101-gpu/grouped/prefill-v4`.
The isolated worker was compiled on REDS; the client used CUDA for block 0
and the output head. The 1,048,576-position capacity and 40-block checkpoint
scheme are unchanged.

| Cold prefill | Input tokens | Seconds | Input tokens/s |
|---|---:|---:|---:|
| v9 scalar, batch 128 | 8,522 | 173.761 | 49.05 |
| Vectorized, full return, batch 128 | 8,522 | 65.593 | 129.92 |
| v11 vectorized, compact return, batch 128 | 8,524 | 43.335 | 196.70 |

The compact run's second request reused 8,448 of 8,522 positions and
prefilled 74 in 0.424 s. The two full-return and compact vectorized
paths produced byte-identical generated tokens, text and final FP32
logits for the corresponding prompt and warm session. This is not a
claim of equivalence to the scalar path: vectorized arithmetic can
change logits and generated tokens. A 512-row trial was slower than
128 rows. Compact return reduced the measured protocol transfer from
564.4 MB to 284.9 MB over the two-request fixture.

A separate native spearka-chat session executed a real read_file call
and correctly reported all four constants in the fixture. The first
coding call prefilled 10,682 positions in 62.875 s and generated
26 tokens in 0.865 s. After the successful tool call, it reused
10,624 of 10,865 positions, prefilled only 241 in 1.366 s, generated
78 tokens in 3.073 s, and completed the turn. The earlier scalar
fixture used 10,687 positions in 207.218 s and its post-tool prefill
took 5.686 s; the prompts differ slightly. Prefill and decode times
are reported separately; this change does not claim a 90 tokens/s
decode rate.

A separate end-to-end replay of the operator's browser-navigation request
used the ordinary Docker launcher, the 1M profile, 48 existing conversation
messages and 11 RAG files. The original history was not changed. Its main
request evaluated 29,668 prompt tokens in 169.007 s, generated 262 tokens
in 10.869 s (24.0 decode tokens/s excluding the first selection), and
the session took 203.97 s in total. The turn finished without a tool call
but claimed that a page had been opened and repeated historical commit
information. This is a failed agentic qualification, not a successful
browser test. The experimental profile must not be promoted on that
result; browser actions require actual current-turn tool evidence.

### Native Qwen4 tool messages and idle session recovery (2027-01-01)

The previous browser failure was not a missing tool: trace showed both
browser_list and browser_call offered. The old chat-completion interface
carried separate native tool declarations, assistant tool calls and tool
results with IDs, while SNR had flattened these into text. The deployed
GGUF template differs slightly from the reference Jinja file and supports
native tool roles and result ordering. The new local v2 request preserves
those structures and lets the actual GGUF template render them.

The targeted synthetic transcript test against the actual template passed,
including isolation of control-token spellings in a tool result.
client_test_snr_backend passed. A real CUDA request with only browser
tools produced a valid browser_list call (296 input, 15 output tokens).
The full operator history replay then generated browser_call with
browser_navigate to the actual repository. Its first main prefill used
29,827 positions in 172.368 s; 85 output tokens took 3.351 s. The
browser relay reported success, with a GitLab sign-in redirect. The model
could not resume because the worker timed out waiting for the next header.

The persistent worker now waits for the first byte of a new request;
partial frames retain the existing 30-second transfer deadline. A
separate real 40-block CUDA session with SNBK v11 and 1,048,576 capacity
held a completed request idle for 40.0002 seconds and then received a
synthetic browser tool response. The same session reused 310 of 336
positions, prefilled 26 in 0.495 s and generated a valid second browser
tool call. This specifically qualifies the previously failing idle
interval; it does not imply a successful authenticated GitLab visit.

The final full replay with both corrections executed browser_navigate on
the correct OpenCN-NG repository URL and the actual browser tool returned
success. The second main model request reused 29,910 of 30,060 positions
(99.50%), with 150 new positions prefilled in 0.860 s. It generated 67
tokens in 2.854 s. The overall Docker session was 223.18 s and the turn
completed normally. The model accurately reported GitLab's sign-in
redirect and requested that the operator authenticate before showing
the commit. No historical commit was presented as current evidence.
Navigation, post-tool model continuation and 40-block persistence are
qualified by this live run; authenticated access to the repository
remains dependent on the operator's GitLab browser session.

The new protocol was also checked with independently unavailable CUDA
devices at the two ends, using the normal Docker launcher. The 40-block
v11 session with 1M context completed four generated tokens when the
client selected CPU and REDS selected CUDA, and again when the client
selected CUDA and REDS selected CPU. Neither test changed the unrelated
GPU process. The model-free snr_idle_session test passed after a
31-second delay. The HTML documentation built with warnings as errors.

### Standalone browser navigation (2027-01-01)

The operator's authenticated repeat used the usual Docker launcher, actual
project and saved history (50 messages). Dedicated standalone navigation
context avoids injecting project RAG, old conversation payload and recalled
trajectory into this turn; other requests keep their normal context.
The model was instructed to click the actual resource link.

The first main request dropped from 29,828 input positions in the operator's
previous run to 13,848 (53.6% fewer). The cold prefill dropped from 192.972 s
to 97.953 s, with different GPU load and a different prompt. The model
executed a read-only Git remote inspection, browser_list, browser_navigate,
browser_snapshot and browser_click. Each result succeeded; the session
snapshot contains the actual commit-detail URL and title with SHA f448b44f.
It completed in 258.62 s including browser actions and post-turn work.
The last inference reused 22,324 of 22,681 positions, prefilled 357 in
2.595 s and generated 139 tokens. The full repository snapshot added 6,476
new positions; further prompt and snapshot reduction remains useful.
The click is qualified, and existing cursor code is enabled with its
default 2-second pause, but no screen recording was made to independently
certify visual cursor visibility.

### Interactive startup background prefill (2027-01-01)

Real Docker project chat, same Chrome navigation request and 50-message
history as the cold experiment above, v11, 40 blocks, 1,048,576 context,
batch 128, CUDA on both peers. A 60-second typing interval was simulated
after the prompt was ready. Native transport reported 4,608 complete prefix
positions from a candidate of 4,678 in 25.8396 s. The first main request
contained exactly 13,848 positions in both runs. The warm request restored
4,608 and evaluated 9,240 new prefill positions in 57.8996 s (cold:
97.9533 s), saving 40.0537 s on the request path (40.9%, 1.69x).
Both generated 55 tokens and returned identical terminal and browser_list
calls. The next request restored 13,902 of 15,668 positions and evaluated
1,766 in 10.1381 s. This is elapsed prefill, not a claim of faster GPU
kernels; model loading and the candidate work occur before submission.
The background candidate has no generation or tool dispatch and is local-only.
The new client-side transport test passed, including private candidates
and live control framing (client_test_snr_backend).

Artifacts: build/qualification-20270101-gpu/grouped/bg-prefill-v1/real
and bg-prefill-v1/test.log. The previous cold recording is retained.

The real project chat reached the commit-detail page and returned the correct
commit SHA. Its final request restored 22,324 of 22,681 positions and
prefilled 357 in 2.0137 s. The prompt was ready 6.02 s after launcher start;
the complete run exited 0 in 203.34 s including the 60-second idle period.
These end-to-end timings are not directly comparable with the earlier
run because live browser results and post-turn work vary.

A separate native live chat test forced unavailable device 63 with auto
placement independently on both peers, batch 128 and a 2048-position test
context. Both selected CPU, with the same 40-block architecture. Background
prefill evaluated 64 positions in 4.926 s; the real 141-position prompt
reused all 64, evaluated 77 in 5.810 s, and answered 4 to the arithmetic
question. Exit 0. The context and default production placement are unchanged.
Artifact: bg-prefill-v1/cpu.

### Shared resident weights (2027-01-01)

Isolated CUDA worker on REDS, SNBK v11, 40 blocks (local block 0),
1,048,576 negotiated positions, batch 128, three admitted SSH connections,
64-position initial physical caches to exercise growth. One daemon held
34,898 MiB after loading. For distinct synthetic prompts A/B/C, compare
two successive requests from each client alone, with two clients and
with three clients. All ten matched concurrent request pairs had
byte-identical token files and FP32 last-logits files to their respective
single-client references. The second requests reused 213 of 236
positions. The first request generated 32 tokens per client; per-client
generation rates were 17.0–17.5 tok/s alone, 15.2–16.8 with two,
12.6–15.5 with three. All clients used CPU placement on the same laptop
to avoid local GPU contention; the server was CUDA. Aggregate first
request throughput including remaining prefill (32/64/96 tokens divided
by the slowest matching request wall time) was approximately 10.6,
17.1 and 21.3 tok/s. These are short-prompt measurements, not maximum
server-only decode throughput.

Three concurrent 10,061-position prompts prefilled 8,192 positions
each in the background, then generated 32 tokens each. The 10,115-position
follow-ups reused 10,092 positions, evaluating 23 new prefill tokens
in 0.31–0.39 s. Server VRAM sampled with three warm caches was 36,282 MiB.
Cache growth from 64 to 12,288 positions passed. Admission rejected a
mismatched worker configuration and a fourth connection, then admitted
a new connection after one closed. The context limit is unchanged;
three filled 1M caches cannot fit on this GPU.

Forced unavailable remote device 63 selected CPU in a separate daemon
with a 2048-position test context. Two simultaneous clients both completed
two requests; their token and logits files were byte-identical to their
own CPU single-client references. The managed launcher started this daemon
on demand; it was subsequently stopped without affecting the other services.
The dense/QSA cache-growth and alternating recurrent-slot fixtures passed.

Artifacts: build/qualification-20270101-shared/{bench.log,summary.json,
long.log,long-summary.json,cpu.log,unit-test.log}. Reproducible opt-in
synthetic test: src/server/snr/tests/shared_sessions.py.

The managed production daemon was then started with initial capacity 4096
and the full 1,048,576-position profile. In a real project Docker
`spearka-chat` session, both placements selected CUDA. Startup prefill
computed 4608 positions; the first request's different tool view reused
256 of 16664 positions. The actual `read_file README.md` call succeeded.
Its follow-up restored 16689 of 17265 positions, evaluated only 576
in 3.4685 s. The answer abbreviated the source title "Welcome to
OpenCN Framework" as "OpenCN Framework"; this is an answer-level
imprecision, not an exact title quotation. The session exited 0; the shared daemon remained resident. The affected legacy
single-stream worker fixture also passed, and Sphinx built without warnings.

### Experimental selective decode batching (2027-01-02)

The real 40-block model, with block 0 local, ran on an isolated REDS CUDA
worker. Two and three synchronized synthetic residual streams (32 rows
per session and checkpoint replay) matched FIFO byte-for-byte with V3
independent scalar graphs. Controlled remote service throughput was
40.32 to 47.99 rows/s for two and 75.63 to 83.91 rows/s for three.
The alternative vector MoE batch was not numerically equivalent and
was rejected. Real native SNR clients (CPU on one laptop) also had
exactly matching tokens and final logits for ten requests in each mode.
The 8 ms gather window slowed the first requests; zero-wait coalescing
did not establish a consistent end-to-end speedup. Default remains FIFO.
CPU and CUDA compilation and the affected MoE and direct-worker tests
passed. See `research/snr/results.md` for full preliminary measurements,
method and limitations. Production configuration unchanged.
