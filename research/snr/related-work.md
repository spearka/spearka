# Related work — initial review

> Background notes. The current [manuscript](SNR-white-paper.tex) and
> [replay protocol](replay-protocol.md) report the batch-width experiment.


The review is preliminary, not a claim of exhaustive novelty.

| Work | Relevance and required differentiation |
| --- | --- |
| Petals (Borzunov et al., 2022), arXiv:2209.01188 | Local embeddings and output processing with distributed Transformer stages; SNR must distinguish its hybrid state and agentic workload mechanisms. |
| Orca (Yu et al., OSDI 2022) | Iteration-level scheduling and selective batching. SNR's proposed scheduler should be compared against this prior design conceptually; batching itself is not novel. |
| vLLM/PagedAttention (Kwon et al., 2023), arXiv:2309.06180 | KV-cache memory management and high-throughput serving; useful centralized reference where the installed model is supported. |
| SGLang (Zheng et al., NeurIPS 2024), arXiv:2312.07104 | Reuse of common prefixes in structured model programs, including agents. Distinguish state distribution and specific hybrid-state handling. |
| Split-and-Denoise (Mai et al., ICML 2024) | Local embeddings plus perturbation/denoising for privacy. SNR without a defense has a weaker guarantee. |
| Privacy-Aware Split Inference with Speculative Decoding (Cunningham, 2026), arXiv:2602.16760 | Particularly close: local embedding/unembedding, activation exchange, lookahead over WAN, inversion evaluation. Compare architecture and avoid claiming a new primitive. |
| Sparse Prefix Caching for Hybrid and Recurrent LLM Serving (Shirokikh & Nikolenko, 2026), arXiv:2605.05219 | Exact recurrent-state checkpoints and suffix replay. Distinguish scheduling and distributed checkpoint ownership, not the underlying idea of sparse checkpointing. |
| Tail-Replay (Liu et al., 2026), arXiv:2608.30310 | Approximate recovery of recurrent states by short suffix replay; contrast exactness and resource usage. |
| What Does the Server See? (Fan et al., 2026), arXiv:2605.23158 | Direct activation inversion and split-depth-dependent leakage. Mandatory related work for privacy claims. |

## Next review steps

Search ACM DL, IEEE Xplore, USENIX, proceedings.mlr.press, NeurIPS and
arXiv for hybrid-state cache placement, split inference, speculative
decoding across networks, fine-grained partitioning, and agentic runtimes.
Record search dates, queries, inclusion criteria and full-text reading notes.
Check the peer-review/publication status of preprints before submission.
Compare precise assumptions and experiments, not merely abstracts.

## Open differentiation hypotheses

- Exact local/remote state synchronization at tool boundaries for a hybrid
  model, rather than ordinary server-side prefix caching.
- Anticipatory prefill using stable context during interactive idle time,
  while preserving exact token-prefix matching and invalidation.
- Scheduling selective batching on a split hybrid model with independent
  recurrent device slots and per-session cache admission.
- A measured privacy/latency/energy tradeoff for embedded-development agents.
