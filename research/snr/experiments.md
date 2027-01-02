# Experimental protocol (working plan)

## Hypotheses and primary endpoints

- H1: exact-prefix state reuse reduces incremental prefill after tools;
  primary: TTFT after tool output and fraction of tokens reprocessed.
- H2: anticipatory prefill hides first-request latency without changing
  results; primary: wall time from submission to first token, conditioned
  on idle time; also total work and wasted speculative prefill.
- H3: selective batching improves aggregate useful decode throughput
  for 2–3 users without violating state isolation or admission budgets;
  primary: aggregate generated tokens / common elapsed decode interval
  and per-client p95 inter-token latency. A change in floating-point
  reduction order must be assessed rather than silently declared exact.
- H4: local text/token handling gives a different exposure surface;
  measure raw payloads and reconstructability under a specified attacker.

## Baselines and ablations

B0 centralized inference with identical model/quantization/prompt template
and sampling, separate isolated reference only (do not reintroduce an
alternative provider to deployed SPEARKA). Where formats or kernels differ,
report the difference and compare functional results rather than bytes.
B1 SNR original distributed partition; B2 one network round-trip/token;
B3 B2 + state persistence; B4 B3 + background prefill;
B5 resident shared weight FIFO; B6 session-aware batching.
Use a controlled single-user run when comparing to B0; no claimed single
token throughput on different models or hardware.

## Workloads

- Deterministic fixed-length decode and repeated prefix continuations.
- Synthetic distinct per-session sentinels; unequal prompt lengths,
  staggered arrivals, independent checkpoints, restore/continue, disconnect.
- Real agentic read_file, search/retrieval, code navigation and compile
  diagnostic tasks from sanitized embedded software projects. Score
  actual tool execution and task success independently from text output.
- Short prompts, 8k, 16k, 32k, 64k and progressively larger admitted contexts;
  do not require simultaneous full 1M allocation. Report admission failures.
- 1, 2, 3 users on the real infrastructure; larger simulated or real
  populations only where capacity permits. CPU fallback and a smaller GPU.

## Method

Freeze git SHA, model files/hashes (no weight redistribution), quantization,
compiler/GGML versions, device/backend, CPU/GPU/VRAM/RAM, driver, thread
count, OS, network RTT and bandwidth. Record context cap and physical
allocation, prefill/SNR protocol version, local vs remote stage map,
checkpoint policy, batching limits, seeds, sampling and max generated tokens.
Use fixed deterministic greedy runs for numerical checks and representative
model settings for task success. Keep each experiment's raw report, logs,
timestamp, exit status and exact command (redact tokens/private paths).
Record warm and cold runs separately; start timing after the defined
warm barrier for decode-only measurements. Run at least five repetitions
for final publication conditions, randomize baseline/variant order, show
median/interquartile range and p95 where sample size permits. Record
uncertainty intervals and per-run data; avoid cherry-picked peaks.

## Metrics

- TTFT, prefill tokens/s, decode tokens/s per user and aggregate,
  distribution of inter-token latency and time to completed agentic task.
- Prefix hit lengths, reprocessed tokens, checkpoint bytes and restore time.
- CUDA and CPU utilization; resident parameters, per-session states,
  peak VRAM and RAM, rejection and fairness.
- Bytes per token, exchanges per token, RTT; subtract neither client
  overhead nor queue time from user-visible timing.
- Energy per completed useful task (sample GPU power and CPU energy
  counters where available; document measurement limitations).
- Greedy token sequence identity, per-step logit max absolute error,
  relative L2 error and top-k agreement; real tool/task success.

## Confidentiality

Threat model: network observer (encrypted transport), honest-but-curious
server with intermediate representations and possibly model knowledge,
malicious peer session, local endpoint compromise (out of scope unless
separately tested). Confirm which raw fields never leave the client; measure
input reconstruction on synthetic/public text as a function of split
depth and representations. Compare random/chance and direct-embedding
baselines; publish no proprietary prompts. SSH is not a defense against
server-side activation inversion. Do not infer confidentiality from
session isolation alone.

## Acceptance gates for the new scheduler

1. No misaligned state positions, cross-session histories, or protocol changes.
2. Compare new variant against stored byte-exact references where applicable:
   same token outputs and numerical tolerance declared before benchmarking.
   If not bit-exact, explicitly retain the strict serial mode and report drift.
3. Checkpoint/restore, concurrent mixed arrivals, CPU fallback, memory
   rejection, cleanup, and single-session path unaffected.
4. Demonstrate improved aggregate decoding without an unacceptable single
   client regression. Report negative results as well.
5. Test in isolated build and worker; activate on production only on evidence.
