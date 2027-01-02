# Existing results and qualification evidence

These observations precede the continuous-batching experiment. They must
be verified against the retained logs and configuration before inclusion in
a publication. They are not new measurements or a controlled comparison
with centralized inference.

| Experiment | Observation | Limitation |
| --- | --- | --- |
| Initial 40-block state persistence | 26.45 s to 3.52 s prefill (7.52x); exact numerical output in qualification | Recover dataset, model revision, hardware and method from original log |
| Background prefill, real Chrome interaction (b0591f4e) | cold 97.953 s, warm 57.90 s; 4,608 reused tokens | 60 s simulated idle before warm request; latency hidden, not eliminated |
| Native read_file in shared worker (5b0ff326) | 16,689/17,265 prompt tokens reused (96.66%); 576 new in 3.4685 s | Tool succeeded, answer title imprecise; functionality and numerical equivalence differ |
| Shared weights, synthetic short runs (5b0ff326) | Ten concurrent/isolated request pairs matched generated tokens and final FP32 logits byte-for-byte | Same hardware/model/partition; not an arbitrary cross-backend identity claim |
| Shared weights, short decoding | Single clients 17.0–17.5 tok/s; dual 15.2–16.8 each; triple 12.6–15.5 each | Clients CPU on one laptop, server CUDA; compare matched traces |
| Shared weights, VRAM at sampling barrier | 34,898 MiB idle; 35,200 single; 35,332 dual; 35,454 triple | Snapshot, not peak |
| Concurrent long synthetic contexts | Three 10,061-token prompts; 8,192 prefilled each; subsequent 10,092 reused of 10,115; 23 new in 0.31–0.39 s | Logical config supports 1,048,576 positions; not a simultaneous physical 1M-token evaluation |
| CPU fallback | Two simultaneous CPU clients matched CPU standalone references | Forced unavailable CUDA device; 2,048 context |

Sources: qualification directories `build/qualification-20270101-shared`
(`summary.json`, `long-summary.json`, logs), background-prefill and initial
persistence qualification; commit `5b0ff326`, `b0591f4e`. Preserve the original
artifacts locally and curate sanitized aggregates for the public artifact.

## Baseline for batching

Reference: resident worker at 5b0ff326, one compute frame at a time with FIFO
admission, shared immutable weights, per-session mutable state. A new
scheduler must be compared against identical model, local/remote split,
sampling, prefill size, hardware and workloads. Existing qualified logs are
the historical baseline; repeat only the minimum paired workload necessary
for this new comparison. The subsequent pilots are reported below.

## Continuous batching — initial experiments, 2027-01-02

These are new, small, non-repeated experiments, not publication-ready
statistics. REDS RTX PRO 6000 (CUDA), 40-block model, 39 remote stages,
32,768 logical positions, 64 initial physical positions, 3 admitted
sessions, 50,000 MiB memory limit for the isolated worker. The production
worker and an unrelated GPU process remained resident. No user text
was sent in the synthetic experiment.

| Variant | Sessions | Serial FIFO rows/s | Batched rows/s | Numerics |
| --- | ---: | ---: | ---: | --- |
| V1 vector MoE | 2 | 40.74 | 43.37 | Different residuals |
| V1 vector MoE | 3 | 75.78 | 87.39 | Different residuals |
| V2 grouped scalar graphs | 2 | 73.05 | 77.16 | Byte-exact |
| V2 grouped scalar graphs | 3 | 75.90 | 81.76 | Byte-exact |

Workload: server-local, two or three deterministic independent synthetic
streams, 32 residual rows per session, synchronized arrivals, checkpoint
at position four and one replay (outside timing). Each V1/V2 batched
worker reported 33 dual and 33 triple batches. V1 relative L2 difference
across all output residuals was 0.412–0.453; V2 matched all 165
outputs including replay byte-for-byte against FIFO. V1 was rejected.
Independent scalar graphs used a different dispatch strategy without
changing the per-row matmul shape. Absolute timings varied across
experiments and GPU background load was uncontrolled. These rows/s
are remote-layer service throughput, not end-to-end generated tokens/s.

The initial V1 end-to-end run (two CPU clients, different server context
cap) produced identical tokens and final logits to earlier saved references
but did not form any actual batches (84 single frames, zero dual/triple).
It was slower than the historical baseline. The three-client run was
interrupted during local loading; not a valid observation. A small gather
window alone does not guarantee batching on asynchronous clients.

Raw evidence on the operator host: `build/qualification-20270102-batching`.
Isolated REDS artifacts: `snr-batching-v1-qualification` and
`snr-batching-v2-qualification` under the SPEARKA server directory.
Keep synthetic residual files and machine-specific logs out of Git;
publish sanitized aggregates after repeated matched tests.

### V3: owner-aware state switching and asynchronous independent graph I/O

| Sessions | FIFO remote rows/s | Batched remote rows/s | Change |
| --- | ---: | ---: | ---: |
| 2 | 40.32 | 47.99 | +19.0% |
| 3 | 75.63 | 83.91 | +10.9% |

All 165 controlled output rows including checkpoint replay again matched
FIFO byte-for-byte. The daemon recorded 33 dual and 33 triple batches.
Graph allocations were 206,034,688 bytes versus 151,372,288 for FIFO
(about 52.1 MiB additional, within the existing 256 MiB graph budget).

A paired end-to-end experiment used the existing native SNR real-model
transport with two/three CPU clients on the same laptop, CUDA on REDS,
context 32768 and the same short prompts as the previous qualification.
First requests: 182 prompt positions, 64 reused, 32 generated per client;
follow-ups: 236 prompt positions, 213 reused, 12 generated per client.
The aggregate rate is total generated tokens divided by the slowest
matching request's wall time, including remaining prefill.

| Mode | 2 clients first | 3 clients first | 2 clients follow-up | 3 clients follow-up |
| --- | ---: | ---: | ---: | ---: |
| FIFO | 16.35 | 17.74 | 19.01 | 19.00 |
| 8 ms gather | 14.65 | 16.65 | 13.77 | 26.38 |
| 0 ms opportunistic | 16.35 | 18.61 | 15.34 | 27.30 |

Units: end-to-end aggregate generated tok/s, not server-only rows/s.
Each run's ten request comparisons matched the historical token IDs and
last FP32 logits exactly; FIFO also matched. The 8 ms run formed 31 dual
batches and 148 singles; the 0 ms run formed 5 dual batches and 200 singles.
No triple batch formed in these asynchronous clients. The non-repeated
results and varying background GPU workload cannot establish sustained
end-to-end acceleration, particularly for the short follow-ups. Additional
clients on different workstations, more repetitions, long context and mixed
arrival experiments are needed. Do not activate batching by default.

Evidence: local `build/qualification-20270102-batching/v3-real-*`;
server `snr-batching-v3-qualification`, `worker-batched.log`,
`worker-real-batched.log`, `worker-real-opportunistic.log`, JSON and binary
synthetic outputs. The production daemon was not replaced or stopped.


## Replay across batch widths

The [width-switch experiment](replay-protocol.md) exercises nine controlled
original/replay width pairs per target stream. Both variants passed all 36
same-width continuation checks. V1 reproduced 60 of 108 target rows relative
to the original continuation and 12 relative to serial FIFO. V3 reproduced
108 of 108 by both criteria. Each cell groups dependent rows. These are
server-side synthetic checks, separate from the timing pilots above.
