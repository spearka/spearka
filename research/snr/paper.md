# SNR: Stateful Distributed Neural Inference for Agentic LLMs on Heterogeneous Computing Architectures

> Background notes. The current [manuscript](SNR-white-paper.tex) and
> [replay protocol](replay-protocol.md) report the batch-width experiment.


**Working title — not for submission.** Dr Daniel Rossier, REDS Institute, HEIG-VD.

## Draft abstract

Agentic language-model applications alternate between token generation,
retrieval, external tool execution, and renewed generation. For embedded
software development, the underlying prompts may include proprietary
source code, hardware specifications, and interaction state. Sending all
text to a centralized inference service is one deployment option, but
it entails a different trust boundary and can repeat expensive prompt
processing. We study a stateful split-inference architecture in which
tokenization, model input processing, final output projection and sampling
remain on the client, while a resource-rich server executes the remaining
model stages. The SPEARKA Neural Runtime (SNR) preserves full-attention caches and recurrent states
over a hybrid Transformer, including across tool calls, and supports
heterogeneous CPU/GPU execution. The shared-weight server separates
immutable parameters from per-session state. A proposed session-aware
scheduler explores selective batching of stateless operations without
combining independent causal histories. We will evaluate functionality,
latency, throughput, memory, communication overhead and leakage under a
specified threat model, using reproducible agentic workloads and
centralized and split-inference baselines. Preliminary qualification
motivates this study; final comparative claims remain to be measured.

## Candidate contributions (subject to literature review and evaluation)

1. A stateful split-inference design for hybrid Transformer models under
   interactive agentic continuation, with explicit recurrent and full-attention
   state ownership and an exact-prefix continuation invariant.
2. A client/server scheduling and prefill strategy spanning user think time,
   tool boundaries, and heterogeneous compute resources.
3. A shared-weight execution architecture and evaluation of session-aware
   selective batching, separate state histories, and memory admission.
4. A reproducible evaluation of latency, useful throughput, privacy exposure,
   and resource cost on embedded software engineering tasks.

None of split inference, checkpointing, prefix caching, sharing weights or
continuous batching is individually claimed as novel.

## Outline

1. Introduction: workloads, local control, research questions, contributions.
2. Related work: distributed inference, hybrid-state caching, LLM serving,
   agentic execution, representation inversion.
3. System model: client, server, network, immutable weights, private state;
   exact computation and confidentiality assumptions.
4. Architecture: model partition, transport, local sampling, checkpoint
   invariants, background prefill, scheduling, CPU/GPU placement and admission.
5. Implementation: native SPEARKA/SNR; model and quantization, hardware,
   versions, protocol and measurement instrumentation.
6. Evaluation: matched baseline and ablations, interaction workloads, long
   context, concurrent sessions, latency/throughput/energy and leakage.
7. Limitations: model dependence, physical context capacity, network RTT,
   scheduling accuracy, activation inversion, generalization.
8. Conclusion and artifact availability.

## Suggested figures

- Trust-boundary diagram: local token IDs and text, remote activations;
  mark server sees intermediate representations in plaintext during execution.
- State timeline across prompt, generation, tool call, result append and resume.
- Per-layer schedule of two independent sessions with stateless batched compute
  and isolated recurrent/attention operations.
- TTFT vs prefix reuse and time available for background preparation.
- Aggregate useful throughput vs concurrency with per-user p95 latency.
- VRAM vs active session count/context length, plus explicit admission boundary.

## Claim discipline

Use “privacy-aware” or “local text/token retention,” not “cryptographically
private inference.” SSH protects transport, not activations from the server.
Do not equate matching logits with perfect task performance; measure both.
Do not claim full one-million-token residency from configuration alone.
No comparative speedup over centralized serving until matched measurements.
