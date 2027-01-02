# Session-aware continuous batching — proposed design

## Reference (5b0ff326)

One resident shared-weight worker services connections through a FIFO
compute-frame gate. Each connection owns its recurrent states, full-attention
cache, checkpoints and capacity reservation. The current grouped multi-row
path describes a single causal sequence, never independent users. Sharing
weights does not itself batch their computation.

## First experiment

Target CUDA decode frames first (one ready token per connection). Keep
prefill frames, CPU fallback and checkpoints on the qualified serial path.
A bounded gather window may combine consecutive compatible ready decode
frames, not delay a single request indefinitely. Queue barriers for
checkpoint, restore, open, release and memory growth cannot be bypassed.
No client protocol or transport change.

For every block, process each session's recurrent/full attention using its
own state and positions. Only stateless row-wise operations (such as
hyper-connection projection/post-processing or routed experts) may use
a joint token-major buffer. Scatter outputs to the original owners before
the next block. Never feed rows from distinct sessions as consecutive
tokens into a recurrent mixer or causal attention mask.

A minimal first variant can retain the scalar attention path (including
its fused CUDA graph), batch only the independent MoE rows, and retain
scalar HC postprocessing if that minimizes numerical change. Compare
against single-row graph execution; a different reduction order can
alter logits. A precise per-layer activation/slot ownership invariant
is needed to avoid swapping all 39 remote stages at each layer. At frame
boundaries the active-session and checkpoint invariants must remain intact.

## Scheduler invariants

- At most one in-flight frame per session; no buffer survives its owner.
- Every request admitted in order; non-batchable operations are barriers.
- A batch holds disjoint causal histories, with an explicit row-owner map.
- Backend access serialized under the coordinator; no races on shared
  device graphs or thread-local error state.
- Failed partial batches must not leave another session in an ambiguous
  state. Admission failures must not corrupt other sessions.
- CPU uses the existing path. Disabled batching gives the reference behavior.
- Bound maximum batch, gather delay, state memory and transient workspace;
  measure queuing and accepted batch size, no prompts in metrics.

## Evaluation

First measure actual one/two/three-user throughput against baseline logs and
inspect token/logit parity; if the feature does not improve throughput,
profile MoE, recurrent slot switching, host/device transfers and scheduler
waits before extending its scope. Longer heterogeneous prefill/decode mixes
are a later phase. Qualification does not imply activation in production.
