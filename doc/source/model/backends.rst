.. _backends:

Native SPEARKA inference
########################

:term:`SNR` (SPEARKA Neural Runtime) is the only text-generation mechanism
of SPEARKA. The harness uses ModelInference directly: there is no selectable
chat provider and no HTTP inference endpoint. Claude Code is a separate
executable in the container.

.. _backend_ports:

The worker is launched over an authenticated SSH channel by the client; there
is no public chat inference port. Retrieval-Augmented Generation (:term:`RAG`) uses its independent native embedding
endpoint.

.. _snr_backend:

The SNR mechanism
*****************

SNR generates text using the distributed native runtime.
The tokenizer, the embedding, the per-layer embeddings (:term:`PLE`) and the
output head always run on this machine. Hyper-connections (:term:`HC`) run
locally except in the explicitly selected grouped placement described below. The attention and the mixture of experts (:term:`MoE`) run on a remote worker, reached
over SSH. No inference server is involved, and an SNR failure never selects another mechanism.

It serves the session, and two diagnostics: a text-only chat and one raw prompt.

In a session
============

The harness composes the system
text, the rules, the skills, the retrieved passages, the history and the tools
the mode allows; ModelInference adds nothing, searches nothing and looks nothing up.

- The conversation goes to the local client through a private request pipe. The worker
  receives no text, no token ID and no name: activations and protocol control metadata.
- The local request uses structured chat messages and a separate list of offered
  tools. ``src/client/models/snr_tools.cpp`` preserves the system, user, assistant
  and tool roles, the assistant's function calls, their result identifiers and
  JSON parameter schemas. The client's model-provided chat template renders the
  native Qwen tool declarations, calls and results, with thinking off. In particular,
  a tool result is not a user message, and a recalled answer is not a new tool
  observation. This restores the representation used by the former chat-completion
  interface without restoring a server-side inference provider.
- A tool call is read from the answer only when tools were offered and the model
  ended the answer itself. A malformed call, a tool that was not offered, or text
  after a call fails the turn, and no call of that answer runs. The guards of the
  harness then judge the call as they judge any other.
- The persistent window includes both input and output. With batched prefill
  and checkpoints, matching peers can use up to **1,048,576 tokens** if the
  model and the worker memory budget permit it. The original v3 and v4
  modes retain their limits of 4,096 and 8,192 tokens respectively.
  A serialized local request can hold up to 8 MiB of UTF-8.
- An incomplete configuration refuses the session with status 1.

Reading the progress line
-------------------------

A running SNR call counts evaluated tokens. This includes fresh input
and decode steps. The last token can be selected without another step.
Use the completed call's measurements to distinguish the phases.

* **prefill** counts the new input tokens.
* **cached** counts the prompt tokens reused from the preceding state.
* **generated** counts selected output tokens. The rate uses only the
  generation time reported by the runtime.

A tool result starts another model call. Even a high generation rate can
coexist with a long wait for input processing. The figures belong to one
call, while the interactive timer can span several calls.

How-to questions about the current project
-------------------------------------------

For a standalone how-to that explicitly names the current directory,
the chat keeps the project rules and retrieval results and leaves old
conversation turns out of the prompt. Referencing an earlier answer
retains conversational context. This selection leaves saved history
unchanged. The classifier distinguishes an explanation of how to create
something from an instruction to create it.

The coding loop checks for consecutive identical read or search batches.
After three rounds and at least three distinct successful file reads it
asks for a documented usage example. After the fourth round it requests
a concise procedure, allowing a final check. Once dispatch closes, the
prompt may still carry tool declarations for prefix reuse. No further
tool is executed in this phase. A model that insists on calling tools
gets one attempt without the declarations, which may invalidate the cache.

An exact copy of the harness's incomplete-turn report is replaced in
assistant history sent to the model. If the model emits that report as
its answer, the loop can request one correction within its budget.
Only the harness can issue that report from its tool log.

.. warning::

   The harness starts considering compression at seven eighths of the
   configured window (917,504 tokens at 1,048,576). Its output reservation
   can lower this threshold. Replays keep the historical rule, half of
   what the reservation leaves. Mock tests exercise the malformed-call cases. The real 0.8.0 CPU
   qualification additionally checks an executed read_file call and its final
   answer in the project image; it is not a claim about all possible tools.

Client–worker data path
=======================

The deployed Qwen4 model is partitioned at two cuts **inside each of its 40
main Transformer blocks**, not into one client prefix and one server suffix.
There are 30 linear-attention blocks and 10 full-attention blocks. The
client orchestrates the sequence; the worker never drives generation.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Component
     - Placement and responsibility
   * - ``ModelInference`` and harness
     - Client: compose context, local request pipe, interpret structured tool
       calls, execute approved tools and integrate their results.
   * - ``snr-generate-client``
     - Client: template, tokenization, embedding lookup, local hyper-connections,
       PLE, output normalization and projection, sampling and decoding.
       Owns the exact token sequence, local weights and PLE history.
   * - ``snr_ssh.py``
     - Client: bind the native client's binary stream to one authenticated
       encrypted SSH session, separately from the text request pipe.
   * - ``snr-block-server``
     - Server: load the fixed GGUF shards, execute attention and MoE stages
       with GGML, own per-block recurrent state and full-attention caches.
       One worker process serves one connection; there is no HTTP listener.

In the original split, for each new prompt position (or a negotiated batch),
local embedding lookup starts the graph. For every block in order, the
client applies the attention hyper-connection, sends the FP32 input row to
attention, receives the result and applies the local post-attention
hyper-connection. It then applies the MoE hyper-connection, sends the MoE
input row, receives the result, combines the streams and applies the local
PLE stage as required by the model. After all blocks the local output head
produces logits; the local sampler selects the next token. Autoregressive
decode advances one position at a time. RAG embeddings and retrieval stay
local and are not requests to the block worker.

Native model responses preserve Qwen tool-call delimiters for the harness
parser. The harness computes its context-compression threshold against the
actual native generation limit and its response cap, not a larger generic
output reservation. The resulting structured calls still pass through the
normal tool router, argument validation and permission policy. Tool
execution and its results are local; subsequent model turns encode the
results as ordinary local prompt tokens.

SNBK wire contract
------------------

SNBK identifies the graph and protocol at HELLO and agrees on the
configured block count, backend and context. Each frame has a 32-byte
header (magic, version, operation, payload size, request ID, block index,
position). ATTENTION and MOE transfer one or more FP32 rows of width 2048;
each row is 8192 bytes. In the 40-block configuration, two cuts per block
mean 640 KiB of activation payload in each direction per newly evaluated
position (1.25 MiB total), excluding headers, SSH overhead and control
frames. Batching amortizes request latency; cached positions need no such
activation transfer. The worker checks the expected operation, monotonic
request ID, bounds, sequence position, dimensions and finite values;
incompatible or malformed exchanges fail rather than falling back.
CHECKPOINT and RESTORE control frames address a bounded slot and position,
not a text or token sequence. Slot zero is the empty state.

The SSH transport uses strict host-key checking, batch mode and disables
port forwardings. The worker receives numerical values after SSH decrypts
them; transport encryption is not encryption-in-use. The server can see
activations, positions, lengths, timing and its own intermediate states.
Although prompt text, token identifiers and logits are not serialized to
SNBK, semantic reconstruction from activations has not been ruled out.
Trust the worker accordingly; this is not a cryptographic privacy claim.

Grouped placement (SNBK v8)
===========================

This optional placement reduces the 80 sequential remote stage exchanges
per newly evaluated position to three. Block 0 uses the original two cuts;
the client then applies PLE at block 1 and sends four FP32 residual streams
(32 KiB per position). The worker runs blocks 1 through 39, including their
hyper-connections, and sends the final four streams back for the local output
head. The protocol negotiates v8 explicitly, with up to 128 rows per prefill
batch; v7 adds the same wider limit without changing the original split.
The 64, 256, 1024 and 4096 token checkpoint boundaries are preserved even
with large batches. The worker still snapshots all 40 block states; the
client retains the matching PLE state and token prefix.

Set ``SPEARKA_SNR_REMOTE_HC_DIR`` to the absolute remote directory containing
HC packages ``1.gguf`` through ``39.gguf`` exported from the worker's own
model shards. Set ``SPEARKA_SNR_CHECKPOINTS=1``, ``SPEARKA_SNR_BLOCKS=40`` and
optionally ``SPEARKA_SNR_PREFILL_BATCH=128``. Both peers must support v8.
Unset the remote directory to retain the original split. Automatic CPU/CUDA
placement remains independent on the two machines. The worker accounts for
an additional 1 GiB HC allocation budget before selecting a device.

**Local first block (experimental v9):** Set
``SPEARKA_SNR_LOCAL_BLOCK`` to a readable standalone GGUF containing only the
original block 0 tensors with matching architecture metadata, in addition to
the grouped configuration. The client executes block 0 attention, experts,
hyper-connections and PLE, and the worker executes blocks 1--39. One
round trip per token or batch replaces three; four-stream residuals are
still exchanged after PLE over the same authenticated SSH connection.
A prefix checkpoint stores the local recurrent state, PLE history and
remote 39-block state together. Automatic local placement uses the same
CUDA/CPU policy; inadequate GPU memory is handled before the first activation.
The worker's preflight still conservatively budgets all 40 blocks.

**Vectorized prefill (experimental v11):** With local block 0 and
``SPEARKA_SNR_VECTORIZED_PREFILL=1``, both peers negotiate SNBK v11.
Hyper-connections and the recurrent, full-attention and MoE operations
can process batches on CUDA; the client still computes PLE locally.
A compact prefill operation sends the entire batch of four-stream
residuals but returns only the final row required for next-token
selection. Every position is evaluated and all 40 blocks are still
checkpointed. Single-token decode retains the same distributed split.
This option requires matching client and worker versions, is
incompatible with speculative decoding, and is disabled by default.
The supported batch limit is 512; 128 is recommended for the tested
hardware because 512 was slower and required more suffix replay.
Floating-point batching changes logits and can change generated tokens
relative to scalar execution. Fixed-batch vectorized compact prefill
was verified against the equivalent full-return vectorized path.

**Privacy trade-off:** grouped placement discloses the full four-stream
intermediate residual and executes downstream hyper-connections on the
worker. Text, token IDs, input embeddings, PLE and logits remain local;
SSH still encrypts the transport, not the worker's computation. The
original split remains available for a narrower exposure of model states.
There is no automatic downgrade to a different split on failure.

State persistence
=================

A live ModelInference instance retains its native worker, local packages,
KV caches and recurrent linear-attention state.
Between requests the checkpoint-capable worker waits for a new frame without
a fixed idle timeout. A partial frame still has a 30-second transfer deadline.
An agent tool may run longer than 30 seconds without discarding the live
model state. Closing the authenticated connection ends the worker. Each request is tokenized
locally; a verified prefix reuses evaluated positions and the client computes
only the suffix. With checkpoints enabled on CPU or CUDA, four independent
snapshots cover roughly 64, 256, 1024 and 4096 positions. For long prompts
a rolling checkpoint is taken before the final prefill batch, starting at
position 8192. The client keeps the exact tokens, PLE history and any local
recurrent state. The worker saves the recurrent states and records how much
of the current attention cache is valid. A restore clears discarded rows
without copying the entire long KV cache. Restoring an independent snapshot
or resetting the session invalidates the rolling checkpoint. A divergent
request can still require a longer replay if it changes an earlier prefix.

A live 40-block v11 chat places its four snapshots differently. One serves the
classifier, one holds the latest exchange, and two keep the stable start of the
prompt for the two latest phases of work, since each phase has its own
instructions. Turns that alternate between reading and editing then reuse both.
Until a second phase appears, its slot holds the start common to all phases.
The prompt is ordered for this: shared instructions, then the rules of the
phase, then the git snapshot, the retrieved passages and the request.

The checkpoint snapshots share a 1 GiB host budget separate from model
weights and active caches. No token IDs or text cross the wire. State is
lost when the worker connection closes.
The template includes the active tool definitions at the beginning of the
system message. Removing tools at the configured round limit can invalidate
the entire prefix, even after a successful tool call. Check the recorded
``cached_prompt_tokens`` to see how much of a request was actually restored.
Version 4 supports only append-only reuse and still resets on divergence.

The full 40-block Qwen4 reference contains 30 linear-attention blocks and 10
full-attention blocks. The controlled CPU reference measurement with 91
prompt tokens reused 80; only 11 required prefill. Prefill decreased from
26,450.3 ms to 3,515.69 ms (7.52x, 86.7 percent less time). This is a native
runtime measurement, not a full harness end-to-end speedup.

A second, branch-aware CPU qualification (SNBK v5, all 40 blocks) ran a
prompt, an unrelated five-token prompt, then a new prompt sharing the first
64 tokens. The new 89-token prompt required only 25 new prefill tokens.
All 248,320 final logits, selected tokens and output text were bit-for-bit
identical to an independent cold request. Prefill, including checkpoint
restore, decreased from 30,504.6 ms to 8,110.8 ms (3.76x). Both timings exclude
loading the worker weights.

The first two-turn real harness trial (40 blocks, CPU v4) did not establish
an end-to-end speedup: its completed coding-core calls had zero cached
tokens. The subsequent v5 real harness session qualified branch-aware reuse; see
the measured complete tasks below.


The text-only chat
==================

.. code-block:: console

   $ spearka-chat eval snr-chat --system-file system.txt
   SNR chat, experimental: text only. No tools, retrieval, corpus or saved history.
   The worker receives activations in clear: use synthetic text only. /help lists the commands.
   snr>

This diagnostic is not the session, and no launch leads to it. It opens no corpus
and no stored conversation, offers no tool, and never runs what the model writes.

- ``--system-file FILE`` gives a system text, 1 to 65536 bytes of UTF-8. **Any
  other option is refused**, with status 2, rather than ignored.
- The messages of the user and the answers form the history, in memory only.
  ``/reset`` forgets it and keeps the system text; ``/exit`` or Ctrl-D leaves.
  A line that starts with ``/`` or ``!`` is a command and is never sent: put a
  space before it to send it.
- The local client renders the conversation with the chat template of its
  package, ``tokenizer.chat_template``, with thinking off. Without a usable
  template the turn fails: no other one is used.
- When the conversation no longer fits, the turn fails with the number of tokens
  and the limit. Nothing is shortened: use ``/reset``. A message that got no
  answer is not kept in the history.
- Ctrl-C cancels the running turn and returns to the prompt. ``SIGTERM`` and a
  closed terminal end the chat, with status 130.
- Control characters in an answer are replaced before they reach the terminal.

Compatible append-only turns reuse the worker state. With SNBK v5, a
divergent prefix can restore a matching checkpoint; otherwise the client
resets to an empty sequence. An explicit reset forgets the conversation. ``SPEARKA_SNR_CONTEXT`` holds the template, the system
text, the history and the answer: 64 tokens are enough for a trial only.

One raw prompt
==============

.. code-block:: console

   $ spearka-chat eval snr-turn --prompt-file prompt.txt --output-text answer.txt
   SNR turn backend=snr input_tokens=5 output_tokens=12 stop=max_tokens

The prompt is used as it is, without a chat template. The answer goes to a new
file of mode 0600. An existing file is never overwritten. The command prints
counts and the stop reason, but no text.

.. _snr_docker_auto:

Automatic placement with Docker
===============================

Use the usual ``spearka`` command on the host and ``spearka-chat`` in its
shell. The worker and the client make independent placement decisions.
For a local Linux x86-64 Docker engine, add the following to the host's
``~/.config/spearka/local.conf`` alongside the model settings below.
Adjust the directory to the installed pair of matching SNR clients.

.. code-block:: sh

   export SPEARKA_SNR_CLIENT="$SPEARKA_STATE_DIR/snr/bin/snr-generate-client"
   export SPEARKA_SNR_CUDA_CLIENT="$SPEARKA_STATE_DIR/snr/bin/snr-generate-client-cuda"
   export SPEARKA_SNR_HEAD_BACKEND=auto
   export SPEARKA_SNR_HC_CUDA=1
   export SPEARKA_SNR_BACKEND=auto

Both binaries must live under the configured state directory or mounted
checkout. Keep their GGML libraries in a sibling ``lib/`` directory resolved
via ``$ORIGIN/lib``. The CPU client must start without NVIDIA libraries.
Use a CUDA-capable worker with CPU support on the remote machine.

Before opening the shell, the launcher checks the selected NVIDIA device,
the host driver and CUDA 12 libraries, and the CUDA client in a read-only
container without network access. If the check fails in ``auto`` mode,
the shell uses the CPU client. If the check succeeds, the launcher passes
the selected card, the control and UVM devices, and read-only libraries.
Native SNR checks available memory when loading the model. A CPU fallback
on either machine leaves the other machine's placement unchanged. Start
a new shell to repeat device detection after a hardware change.

Configuration
=============

There is no default for a machine or a package, nor for the memory of the worker
and the size of a run. Set these variables in ``~/.config/spearka/local.conf``,
with ``export``. A missing or invalid one stops the command with its name, before
any connection.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Variable
     - Meaning
   * - ``SPEARKA_SNR_HOST``
     - ``USER@HOST`` of the worker; SSH uses your own keys and known hosts
   * - ``SPEARKA_SNR_WORKER``
     - absolute remote path of ``snr-block-server``
   * - ``SPEARKA_SNR_SHARDS``
     - absolute remote paths of the model shards, in order, separated by ``:``
   * - ``SPEARKA_SNR_MEMORY_LIMIT``
     - MiB the worker may use; it refuses to load more
   * - ``SPEARKA_SNR_CLIENT``
     - local ``snr-generate-client``; the container supplies its bundled CPU client
   * - ``SPEARKA_SNR_CUDA_CLIENT``
     - optional path on the Docker host to the matching CUDA client.
       See :ref:`snr_docker_auto`.
   * - ``SPEARKA_SNR_CLIENT_PACKAGE``
     - local package of the tokenizer and the embedding
   * - ``SPEARKA_SNR_HEAD_PACKAGE``
     - local package of the output head
   * - ``SPEARKA_SNR_PLE_PACKAGE``
     - local package of the PLE
   * - ``SPEARKA_SNR_HC_DIR``
     - local directory of the hyper-connection packages, ``0.gguf`` for block 0,
       ``1.gguf`` for block 1, and so on
   * - ``SPEARKA_SNR_BLOCKS``
     - number of main blocks of the model, 2 to 40
   * - ``SPEARKA_SNR_CONTEXT``
     - total positions including the reply. Up to 1048576 with checkpoints and
       batched prefill, 8192 in v4 or 4096 in v3. Set both peers to the same
       capacity. The SNR session ignores ``SPEARKA_CTX``.
   * - ``SPEARKA_SNR_PREFILL_BATCH``
     - 2 to 8 for v4. With checkpoints, 2 to 8 selects v5, 9 to 32 selects v6
       and 33 to 128 selects v7. Grouped protocols also support up to 128;
       v11 additionally supports up to 512, with 128 recommended.
   * - ``SPEARKA_SNR_CHECKPOINTS``
     - set to ``1`` for exact prefix restoration on CPU or CUDA.
   * - ``SPEARKA_SNR_BACKGROUND_PREFILL``
     - interactive checkpointed coding chat starts a background prefill by
       default. Set to ``0`` to disable it or ``1`` to enable it also for
       non-interactive input. Replay never starts the worker.
   * - ``SPEARKA_SNR_REMOTE_HC_DIR``
     - opt in to grouped execution (v8) with all 40 blocks.
   * - ``SPEARKA_SNR_LOCAL_BLOCK``
     - path to the local block 0 package for grouped execution (v9).
   * - ``SPEARKA_SNR_SPECULATIVE``
     - experimental v10 lookup trials with local block 0. Disabled by default.
   * - ``SPEARKA_SNR_VECTORIZED_PREFILL``
     - experimental CUDA batching; local block 0 selects compact SNBK v11.
       Incompatible with speculative decoding.
   * - ``SPEARKA_SNR_WORKER_THREADS``
     - optional 1 to 8 CPU worker threads; unset retains the worker default (2).
       Refused for CUDA, and never sent to the local client. Set only within available CPU capacity.
   * - ``SPEARKA_SNR_MAX_NEW_TOKENS``
     - largest number of generated tokens, 1 to 4096
   * - ``SPEARKA_SNR_SAMPLING``
     - ``greedy`` (exact argmax) or ``harness`` (local sampling with the harness settings)
   * - ``SPEARKA_SNR_SEED``
     - optional unsigned 32-bit seed for harness sampling only; otherwise seeded locally
   * - ``SPEARKA_SNR_TIMEOUT``
     - seconds allowed for one run (default 3600)
   * - ``SPEARKA_SNR_TRANSPORT``
     - another ``snr_ssh.py`` than the bundled transport or the one of this checkout
   * - ``SPEARKA_SNR_BACKEND``
     - ``cpu`` (default), ``cuda`` (strict) or ``auto``, for the worker
   * - ``SPEARKA_SNR_DEVICE``
     - CUDA device of the worker, 0 to 63 (default 0)
   * - ``SPEARKA_SNR_HEAD_BACKEND``
     - ``cpu`` (default), ``cuda`` (strict) or ``auto``, for the output projection on this machine
   * - ``SPEARKA_SNR_HC_CUDA``
     - optional ``1`` places all HC pre-mixers on the same local CUDA device as the head.
       Requires ``SPEARKA_SNR_HEAD_BACKEND=cuda`` or ``auto``; the pre-mixer weights and reusable graphs
       have a separate 1 GiB allocation budget. Unset or ``0`` keeps CPU HC.
   * - ``SPEARKA_SNR_HEAD_DEVICE``
     - local CUDA device, 0 to 63 (default 0)
   * - ``SPEARKA_SNR_HEAD_MEMORY_LIMIT``
     - MiB the output projection may use on the local device (default: only the
       free memory limits it)

Local paths are absolute. The backend also needs ``python3`` and ``ssh``.

In a container
--------------

The launcher ``spearka`` passes SNR configuration to the container.
It opens a shell even without an SNR allocation, so independent tools
remain available; ``spearka-chat`` itself requires valid SNR settings.
It never selects an alternative inference provider.

The image packages the CPU ``snr-generate-client`` and transport, using a
separate shared build of the pinned llama.cpp revision; the same pinned shared libraries also support the native embedding encoder. The image supplies the executable and
transport defaults. The model packages are not in the image. Configure
their paths on the host inside the already-mounted state directory or the
SPEARKA checkout. The launcher translates those paths, refuses paths outside
these mounts (including symlinks escaping them), and does not add a bind.
The worker path and shards are paths on REDS and are not translated.
The existing SSH agent forwarding and read-only known hosts are used; there
is no new key mount and strict host-key checking stays enabled. The bundled
client is CPU-only. To probe a matching CUDA companion automatically, use
:ref:`snr_docker_auto`.

The native CPU integration has been qualified in real ``spearka-chat`` sessions
and the deployed project image. Two completed turns on all 40 blocks restored
4096 of 4982 positions on the second request (886 evaluated). Observed prefill
was 1629.08 s then 285.25 s (5.71x); complete task wall time was
1701.84 s then 340.65 s (5.00x). These are two different requests in the
same session, not a matched-prompt numerical comparison. A real ``read_file``
call and its final answer passed in the isolated project image. The CUDA candidate passed the numerical persistence qualification. With a
matched pair of external clients and an updated chat executable, the local
project image also generated tokens on both GPUs and with either side on
CPU. These measurements describe the local installation.

Shared server weights (multiple users)
======================================

The optional resident SNBK v11 worker serves several simultaneous SSH
connections from one set of model weights and reusable GPU graphs. On the
server, each connection owns its full-attention cache, recurrent state,
positions and checkpoint slots. The recurrent GPU tensors are copied
device-to-device between private slots and the shared graph; by default a
FIFO scheduler admits one compute frame at a time. Network I/O does not
hold the compute gate. No prompt, token ID or user identifier is added to the
SNBK network protocol. The client still owns block 0, its tokenizer, PLE,
head, sampling and local checkpoints.

In shared mode the declared context remains 1,048,576 positions per
connection, while the server initially allocates only 4096 cache positions
and grows geometrically. The aggregate cache/device budget includes all sessions
and transient cache growth; private host checkpoint slots have a separate
per-connection budget. An admission or growth that cannot fit is
refused without evicting another user's state. With auto placement the
resident model is loaded on CUDA if it fits, otherwise on the CPU. A live
CUDA daemon is not silently replaced or duplicated on CPU when it fills.

For a private shared deployment on the inference host, install the
``snr-block-server`` binary and ``src/server/snr/scripts/snr-shared-worker``
under an operator-owned directory (mode 0700). Put the daemon arguments in
``worker.args``, one argument per line, including the ordered ``--shard``
paths, ``--backend auto``, ``--protocol 11``,
``--vectorized-prefill 1``, ``--blocks 40``, ``--context 1048576``,
``--memory-limit`` and the corresponding HC directory. Optionally set
``--max-sessions 3`` and ``--initial-context 4096`` there.
The service account can run the following commands on the server:

.. code-block:: console

   ./snr-shared-worker --shared-start
   ./snr-shared-worker --shared-status
   ./snr-shared-worker --shared-stop

The last command interrupts serving connections; use it only during
maintenance. Set ``SPEARKA_SNR_WORKER`` on each client to the absolute path
of ``snr-shared-worker``. The other SNR settings must match the daemon.
If the daemon is not running the first proxy starts it under a file lock;
subsequent SSH connections reuse it. A private Unix socket and an exact
model-configuration handshake prevent accidentally connecting different
models. The qualification uses separate client sessions under the existing
SSH service account; provisioning distinct UNIX accounts requires an
explicit server authorization policy, not a public socket.

On REDS, one CUDA daemon with no active client used 34,898 MiB; three
simultaneous clients with about 10,000 input positions each used 36,282 MiB
at the end of background prefill. In short matched tests the three clients'
two successive requests each produced byte-identical logits and token IDs
to the corresponding single-client runs. Three complete 1M-position
contexts cannot fit simultaneously on the current 96 GiB device; the
actual admissible aggregate depends on allocated caches, device memory
and the configured limit.

Experimental continuous decode batching
----------------------------------------

A CUDA shared listener can opt into ``--decode-batch 2`` or
``--decode-batch 3`` in its private ``worker.args``. The default is
``--decode-batch 1`` (the qualified FIFO path). Each batch can coalesce
ready one-row frames from distinct connections; prefill, admission,
checkpoint, restore and release are FIFO barriers. Recurrent and full
attention remain per-connection, and the MoE dispatch groups independent
scalar graphs rather than changing their quantized matmul shapes. CPU
placement automatically uses the serial path. No client settings or wire
format change.

By default the scheduler does not intentionally wait for future frames.
``--batch-wait-us`` optionally sets a bounded gather window (0–10000
microseconds); a larger window can worsen interactive latency. The
experimental feature is not enabled by default because direct synchronized
server tests show gains, but asynchronous end-to-end client tests have
not established a consistent improvement. If one batch fails during
computation, its participating streams close rather than continuing with
partially advanced states. Other sessions retain their own state.

Background prefill at chat startup
==================================

Once the interactive session has opened, the native inference process starts
without waiting for the first question. It loads the local and remote weights
using their independently selected CUDA/CPU placements. While the operator
types, it tokenizes two local candidates for the usual coding tool view and the
invariant system prefix. Only their common token prefix is eligible, with
a ceiling of 8192 positions and a complete prefill batch at each boundary.
No answer is generated and no speculative tool can execute.

The first real request stops background work at the next batch boundary.
The native session checks exact token identity against the actual rendered
conversation, retains the longest valid available state and restores both
peers on divergence. Checkpoints include all 40 blocks, including local block
0 where configured; unshared positions are recomputed normally. Project
retrieval, the actual objective, history and turn-specific permissions still
come from the real request. A different tool view or a preliminary classifier
can reduce or eliminate prefix reuse; loading the model in advance still
avoids initial placement and weight loading on the request path.
The candidate file is private to the client. The SNBK worker sees the same
activation protocol, not the candidate text or token IDs.

In the matched real Chrome navigation experiment (13848 input tokens,
CUDA on both peers), 4608 tokens were prefilled during the typing interval
in 25.84 s. Prefill after submission was 57.90 s versus 97.95 s without
background prefill: 40.05 s saved (40.9%, 1.69x). The first response made
the same two structured tool calls as the cold run. The benefit depends on
the available typing time, exact matching prefix and placement. A separate
live test forcing unavailable CUDA devices on both peers selected CPU
automatically, prefilled and restored 64 positions across the same 40 blocks.

CUDA
====

The worker and the local output head select their backend separately. Both use
the CPU by default.

- ``cpu`` forces CPU execution. ``cuda`` requires CUDA and fails before
  inference if placement is unavailable. ``auto`` prefers CUDA and falls back
  to CPU independently on the worker and the local client if the device is
  unavailable, unsupported or its memory budget is insufficient.
- Automatic placement checks the budget and cleans up failed allocations
  before the first activation. The worker announces the actual backend in
  the hello response; the client checks it against the requested policy.
  On the client the head and optional HC pre-mixers fall back together.
- ``SPEARKA_SNR_MEMORY_LIMIT`` must also accommodate the CPU model if the
  worker falls back. An insufficient CPU budget fails explicitly. Device
  settings require ``cuda`` or ``auto``. No mid-session backend switch is
  attempted: a fatal CUDA runtime error terminates the session.
- To enable automatic placement at both ends, set
  ``SPEARKA_SNR_BACKEND=auto``, ``SPEARKA_SNR_HEAD_BACKEND=auto`` and optionally
  ``SPEARKA_SNR_HC_CUDA=1``. Both native programs must support this policy.
- SNBK v5/v6 supports all 40 blocks on CUDA with an explicit device memory limit;
  older protocols retain their four-block limit. The 30 recurrent states and ten
  attention caches stay on the worker device. Checkpoints transfer exact state to
  bounded host-memory slots; restore returns it to the same placement.
- The CUDA head projection and optional 80 HC pre-mixers keep weights and reusable
  one-row graphs on the local GPU. HC post-mixers, tokenization, embeddings, PLE
  and sampling stay local on CPU. The 11 GiB PLE table is mapped and accessed by
  selected rows, not uploaded to an 8 GiB device.
- The CUDA kernels round differently from CPU. CPU and GPU logits need not be
  bit identical; exact checkpoint restoration is tested within a fixed placement.
  The same rows in v5 and v6 give identical results on the qualified GPU configuration.
- The bundled production Docker image is still CPU-only. Use the isolated native CUDA
  build for qualification; do not enable CUDA on a CPU-only image.

The 1 January 2027 test of 89 tokens on the RTX 4060 Laptop and RTX PRO 6000
Blackwell compared a cold run against a divergent session restoring 64 tokens.
All 248,320 logits, generated tokens and text matched bit for bit. The v6
32-row run took 16.85 s cold and 3.57 s with restoration, versus the recorded
CPU 30.50 s and 8.11 s on the same fixture. See the worker validation record.

A complete run
==============

``src/client/snr/README.md`` explains how to build ``snr-generate-client`` and to
prepare the packages. With the worker and the shards in place on the remote
host:

.. code-block:: bash

   # ~/.config/spearka/local.conf
   export SPEARKA_SNR_HOST=user@worker.example
   export SPEARKA_SNR_WORKER=/absolute/remote/snr-block-server
   export SPEARKA_SNR_SHARDS=/models/m-00001-of-00002.gguf:/models/m-00002-of-00002.gguf
   export SPEARKA_SNR_MEMORY_LIMIT=40000
   export SPEARKA_SNR_CLIENT=/absolute/snr-generate-client
   export SPEARKA_SNR_CLIENT_PACKAGE=/absolute/client.gguf
   export SPEARKA_SNR_HEAD_PACKAGE=/absolute/head.gguf
   export SPEARKA_SNR_PLE_PACKAGE=/absolute/ple.gguf
   export SPEARKA_SNR_HC_DIR=/absolute/hc
   export SPEARKA_SNR_BLOCKS=40
   export SPEARKA_SNR_CONTEXT=64
   export SPEARKA_SNR_MAX_NEW_TOKENS=12
   export SPEARKA_SNR_SAMPLING=greedy

.. code-block:: console

   $ printf '%s' 'The capital of France is' > prompt.txt
   $ client/spearka-chat.sh eval snr-turn --prompt-file prompt.txt --output-text answer.txt

The launcher reads ``local.conf``. ``spearka-chat`` started directly takes the
variables from the environment only.

The same path without a remote host, on a mock ``ssh`` and a mock client, is the
test of the backend:

.. code-block:: console

   $ ctest --test-dir build \
       -R '^(client_test_(snr_backend|model_io)|shell_snr_launcher)$' \
       --output-on-failure --no-tests=error

What is not supported
=====================

A request the backend cannot honour is refused with the reason:

- **A system text, a history or tools with a raw prompt.** ``eval snr-turn`` takes
  one user text, of 1 to 65536 bytes.
- **Recording and replay in the diagnostics.** Both stop while ``SPEARKA_RECORD_TURNS`` or
  ``SPEARKA_REPLAY_TURNS`` is set.
- **Streaming text.** The common harness callback receives one liveness tick for each
  completed input position and each selected token, including EOG, via two private
  local progress files. Positions are reported only after a successful prefill batch.
  The files hold only opaque bytes, never IDs or text, are not sent to REDS, and are
  removed with the turn files. Each count must match the final generation report.
  The final text and tools are still delivered transactionally; partial text is not returned.
- **Sampling.** Explicit ``greedy`` ignores temperature. ``harness`` applies the
  repetition penalty 1.05 over the last 64 tokens (including prompt), top-k 20,
  top-p 0.8 on untempered scores, then ``SPEARKA_TEMP`` (default 0.25, range 0 to 2).
  A zero temperature selects the highest penalized logit. This is a local
  implementation of those settings, not a bitwise reproduction of a different
  server sampler. With an explicit seed, a given logits/history sequence is
  reproducible. ``SPEARKA_THINKING`` still does not change the local template.
  The native Docker launcher passes explicit ``SPEARKA_SNR_PREFILL_BATCH``,
  ``SPEARKA_SNR_SEED`` and ``SPEARKA_TEMP`` settings to the local harness;
  validation and sampling remain there, not on REDS.
- **``--model``.** The packages decide which model runs.

A run cut by ``SPEARKA_SNR_MAX_NEW_TOKENS`` or by the context ends as
``max_tokens``. Nothing is retried. Each run loads the weights on the worker again.

.. warning::

   The prompt, the token IDs and the logits stay on this machine, but the worker
   receives the activations in clear, including activations of the project's
   context. SSH protects the stream against a network observer, not against
   the worker itself. The split is not encryption or an anonymity guarantee.
   A worker with model knowledge or a candidate text dictionary can compare
   candidate activations and may recover token or semantic information; early
   activations, repeated queries and known inputs can be particularly revealing.
   Position, session length, tensor shape, timing and memory or logs on the
   worker are additional exposure.

   In particular, before the first attention cut, the client copies the token
   embedding into four identical residual streams, applies the block-0
   hyper-connection RMS normalization and learned gate, and sends the mixed
   2,048-element FP32 row. That operation has no position or sequence-history
   input: it is deterministic for a fixed token embedding and weights. This
   exposes equality patterns even though the original embedding row and token
   ID are not transmitted verbatim. Subsequent cuts are context-dependent;
   the omission of PLE, the output head and sampling from REDS is not an
   argument for non-invertibility. Each full 40-block decoded position contains
   80 such activation requests and 80 returned activation rows, or 655,360
   payload bytes each way (excluding protocol headers and SSH overhead).

   This is an architectural threat analysis, not measured reconstruction
   resistance. Until that risk is qualified, use synthetic fixtures only;
   do not send client data.

The prompt and the answer pass through a private temporary directory (mode 0700,
files of mode 0600), which is removed after a success, an error, a timeout,
Ctrl-C, ``SIGTERM`` or a closed terminal (``SIGHUP``). If it cannot be removed,
its path is printed on the error output. Killing SPEARKA with ``SIGKILL`` leaves
it, as ``spearka-snr-*`` in the temporary directory, and does not stop the
transport.

Delegating a task to Claude Code
********************************

``/claude [--timeout <seconds>] <task>`` is not a backend: it hands one task to
the Claude Code of the image, through its managed launcher, and prints what
came back. Only the operator's line starts it. Neither the local model nor the
Anthropic backend is involved, and the answer enters neither the history nor
the model's context.

``/claude`` runs in ``--auto`` mode only. The command policy holds an
authorization of its own for it, apart from the one that judges the commands of
the terminal: it accepts ``/usr/local/bin/claude``, the options below and one
task, and refuses any other program, option or argument. It requires
``filesystem:read``, ``workspace:write`` and ``network``, which auto mode grants;
a session without network therefore refuses the delegation. This authorization
adds nothing to what the terminal may run, and gives no host, Docker or SSH
right. In ``--safe`` and ``--ask`` modes ``/claude`` is refused and nothing is
started.

The task is one argument of the launcher, after ``--``, never read by a shell.
The options are fixed:

- ``--permission-mode default``: the permissions of Claude Code are never
  skipped. Nobody can answer a question under ``-p``, so a call that would ask
  one is denied.
- ``--tools Read,Edit,Write,Glob,Grep``: the only built-in tools it has. It has
  no ``Bash``, so it neither builds nor tests.
- ``--allowedTools "Edit(*),Write(*)"``: edits are approved in advance, in the
  working directory only, which is the primary root of the workspace.
- ``--disallowedTools "mcp__*"``: no MCP tool, the corpus index of the image
  included.

A delegation has no time limit by default: it runs until Claude Code exits or
until Ctrl-C. ``--timeout <seconds>`` (1 to 86400) sets a deadline for one
delegation. Either the deadline or Ctrl-C stops the whole process group, and the
output read until then is not kept. Nothing is retried. The commands of the
terminal and the tools of the model keep their own deadlines.

.. warning::

   SPEARKA authorizes the start of the subprocess, not what it does next. The
   tool calls of the subprocess go through the controls of Claude Code, which
   are **not equivalent** to the guards of the harness: the command policy does
   not see them, and the audit trail records the delegation, not each call. The
   launcher and the hooks configured for Claude Code are programs, which the
   tool restriction does not cover. Review the changes before keeping them.

The outcome is ``refused``, ``not approved``, ``not started``, ``timed out``,
``interrupted``, ``signalled``, ``failed`` or ``exited``. What the subprocess
prints is its own statement: even with status 0, the contract is reported as
not evaluated, and a contract armed with ``/contract`` stays armed.

This step covers the authorization and its tests, which run a fake launcher.
The task contract is not integrated yet: no effective contract can validate a
delegation. That is left to a later step.

The ``stop_reason`` contract
****************************

On the normative and general runtime this contract is enforced twice — once in
the backend, once in the agent loop — and it is deliberately unforgiving, because a tool call that survives an
ambiguous stop reason is a tool call nobody authorized.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Backend observation
     - Result
   * - ``tool_use`` **and** at least one valid call
     - ``TOOL_USE``
   * - ``tool_use`` with no calls
     - ``ERROR``
   * - calls present but ``end_turn``
     - ``ERROR``, and **no** tool call is exposed
   * - calls present but ``max_tokens``
     - ``ERROR``, and no tool call is exposed
   * - calls present but ``refusal``
     - ``ERROR``, and no tool call is exposed
   * - ``pause_turn``
     - ``ERROR`` — SPEARKA uses client tools only
   * - ``model_context_window_exceeded``
     - ``ERROR``

On the loop side, only ``TOOL_USE`` carrying at least one call can reach tool
execution.  ``END_TURN`` and ``REFUSAL`` require zero tool calls;
``MAX_TOKENS``, ``ERROR`` and ``OTHER`` execute nothing at all.  Even the
forced final synthesis turn refuses a fresh tool request.

The coding core applies the equivalent rule to ``finish_reason``: a tool call
cut by the output limit is dropped and asked for again, never executed, and an
invalid tool-call payload is never guessed at.

.. _backends_smoke_test:

Qualification
*************

A controlled session must execute the real ``spearka-chat`` binary on the full
40-block worker, submit successive requests in one session and record their
metrics. A mock cannot qualify physical state reuse. Use
``--record FILE --trace --trace-file FILE`` to retain evidence. Measure
``cached_prompt_tokens``, ``prefill_tokens``, ``prefill_ms`` and generation time;
a changed prefix requires a safe reset.

.. seealso::

   :ref:`Configuration reference <configuration>` · :ref:`Model serving
   <model_serving>` · :ref:`Setting up an inference host <inference_host>`
