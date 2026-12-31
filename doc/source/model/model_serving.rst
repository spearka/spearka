.. _model_serving:

Model serving
=============

SPEARKA runs native SNR, not an HTTP chat-completions server. The local
ModelInference component opens an SSH stream to the native block worker.
The local client owns tokenizer, token embeddings, PLE, hyper-connections,
output head and sampling; the worker computes attention and MoE blocks.

The 40-block Qwen4-35B-A3B Q8_0 reference has 30 linear-attention blocks
and 10 complete-attention blocks. Linear-attention recurrent state and
complete-attention KV caches are retained by the worker for the lifetime
of a session. Tokenized prefixes are checked before reusing any state;
only new positions are evaluated. Divergence invalidates the state.

Context and limits
------------------

The context comes from ``SPEARKA_SNR_CONTEXT``: up to 4096 tokens without
batched prefill or 8192 with the explicit CPU v4 protocol. The user's prompt,
system context, tools, history and reply must all fit in that window.
The old HTTP server context limits are not native SNR limits.

The qualified 40-block CPU benchmark used context 512 and showed exact
native results with 80 of 91 positions reused (7.52x prefill speedup).
It is not an end-to-end harness speedup and does not qualify CUDA.

Deployment and control
----------------------

Install immutable model shards and the pinned GGML dependencies using
:ref:`runtime_bootstrap`. Configure the remote worker and local packages
as in :ref:`snr_backend`. There is no alternate inference provider to select
and no shared generation service to manage.

See :ref:`inference_host` for setup and :ref:`backends_smoke_test` for
qualification. Retrieval and embeddings are independent of the generation
worker.
