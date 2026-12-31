.. _inference_host:

Setting up an inference host
============================

A native SNR deployment separates the operator machine and the worker host.
The model's text and token IDs remain local. The remote worker receives
activations, which can still expose information and must not be treated
as cryptographic protection. Use a trusted host and synthetic qualification
fixtures until the confidentiality risk has been qualified.

Prepare the runtime
-------------------

On the inference host, from the same SPEARKA revision as the client:

.. code-block:: sh

   ./scripts/bootstrap-runtime.sh --root ~/spearka-runtime --dry-run
   ./scripts/bootstrap-runtime.sh --root ~/spearka-runtime
   ./scripts/bootstrap-runtime.sh --root ~/spearka-runtime --verify

The bootstrap pins the dependencies and weight shards from
``server/runtime/manifest.json``, builds ``snr-block-server``, and prepares
the native retrieval encoder and worker. See :ref:`runtime_bootstrap`.
No shared listening text-generation server or systemd service is required.

Configure the client
--------------------

Give ``SPEARKA_SNR_HOST`` as an explicit SSH account and hostname, with
the normal SSH agent and known hosts. Use the worker's absolute path and
the colon-separated shard paths written to ``config/snr.conf`` on that host.
Copy these *settings*, not the model shards, to the client's local.conf.

Export the local tokenizer/embedding, output head, PLE and hyper-connection
packages using the native export tools in ``src/server/snr``. Configure
the local paths, memory limit, context, block count and sampling in
:ref:`snr_backend`. CPU is the full-block reference. Do not use an unqualified
CUDA worker for the full model.

Launch and verify
-----------------

Run ``spearka-chat`` normally, or start a container with ``spearka`` and launch
``spearka-chat`` from its shell. The process opens its own worker over SSH,
keeps it while the chat session lives and closes it when the session ends.
Claude CLI remains independent inside the container.

For retrieval, ``spearka-embed-native`` computes the registered GGUF vectors.
The optional remote indexing worker uses SSH and remains independent of SNR.
Do not remove unrelated model installations or existing vector indices.

Run the real multi-turn qualification described in :ref:`backends_smoke_test`.
