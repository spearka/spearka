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
for this new comparison. No batching results yet.
