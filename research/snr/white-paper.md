# SNR — Stateful Distributed Neural Inference for Embedded Software Engineering

> Background notes. The current [manuscript](SNR-white-paper.tex) and
> [replay protocol](replay-protocol.md) report the batch-width experiment.


**REDS Institute (HEIG-VD) — working draft, 2 January 2027**

Publication status: not approved for external dissemination. Written by Dr Daniel Rossier, REDS Institute, HEIG-VD. This technical white paper is intended to evolve
alongside the academic study in [paper.md](paper.md).

## Motivation

SPEARKA is a specification-driven agentic platform for embedded software
development. Its workloads involve source code, hardware specifications,
technical standards, local tools and iterative conversations. A conventional
centralized inference service receives tokenizable text and returns generated
text. Running a large model entirely on each workstation, however, creates
substantial memory and compute requirements.

The SPEARKA Neural Runtime (SNR) explores another deployment point: client-managed interaction and local
text processing with distributed neural execution on heterogeneous hardware.
The objective is to reduce redundant inference and communication, preserve
continuity when an agent executes tools, and share expensive model weights
among concurrent users.

## Architecture and trust boundary

The client retains tokenization, the token embedding lookup, PLE, block 0,
the output projection, sampling, tools and the conversation. The grouped
server evaluates blocks 1–39 of the reference 40-block hybrid model.
The protocol exchanges intermediate FP32 residuals with four streams and
returns the final residual; the optimized generation path uses one
application-level exchange per token. The SSH transport encrypts the
exchanges in transit. The server necessarily sees intermediate activations
during computation; these may reveal information about the inputs, even
without direct text or token IDs. That exposure is a research question rather
than a claim of cryptographic privacy.

In the reference architecture, 30 blocks use linear attention and 10
full attention. Incremental continuation relies on both exact recurrent
state and the full attention history. The distributed states must correspond
to the same token prefix across client and server. A checkpoint or restore
is valid only at a consistent position. When an agent appends a tool result,
the engine can reuse the matching prefix and evaluate the suffix instead
of replaying the entire conversation.

## From single user to a shared inference service

Native execution can select CUDA where memory permits and fall back to CPU.
The resident shared-weight worker loads one copy of the server parameters.
Each connection retains its own recurrent states, attention caches and
checkpoint history. Physical cache capacity grows under an aggregate memory
budget; the logical 1M-token cap does not imply that every session can
occupy 1M positions simultaneously.

Background prefill uses stable context during the time the user is preparing
a request. It is an optimization of perceived latency, not a reduction in
all computation. A prefix can be retained only if its tokens agree exactly
with the final request.

Continuous batching is the next optimization: multiple independent ready
frames should use shared stateless kernels where efficient, without mixing
their causal histories. This work remains experimental until its throughput
and numerical fidelity are demonstrated.

## Preliminary evidence

See [results.md](results.md) for measured figures and limitations. The earlier
qualification observed 7.52x prefill acceleration through state reuse, and
a real native read_file interaction reused 16,689 of 17,265 prompt tokens
after the tool result. Three concurrent sessions have been demonstrated
with shared weights and independent state. These measurements describe
specific workloads; they are not a comprehensive comparison against a
centralized inference engine or proof of privacy.

## Next steps and reproducibility

Before external publication: record the release commit and hardware, publish
the workload and numerical methods, distinguish real and synthetic tests,
measure matched baselines, report negative results and resource limits,
and review the representation leakage threat model. The bibliography and
experimental protocol are in [related-work.md](related-work.md) and
[experiments.md](experiments.md). A later peer-reviewed paper may focus on
the specific contribution supported by the comparative evidence.
