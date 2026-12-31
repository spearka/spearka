.. _backends:

Model backends
##############

SPEARKA talks to a model through a provider-neutral interface. Everything below
the application layer — the runtime, the tool lifecycle, the guards — imports
no provider and behaves identically whichever backend is selected. This page
is the client side: which endpoint the client talks to, on which port, and
what it sends. The server behind the endpoint is :ref:`model_serving`.

Three providers serve sessions:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - ``--provider``
     - Talks to
   * - ``snr``
     - the native runtime: a remote SNR block worker, over SSH (the default,
       :ref:`snr_backend`)
   * - ``openai-compatible``
     - any OpenAI-compatible chat-completions endpoint, ``llama-server``
       included; an explicit choice
   * - ``anthropic``
     - the Anthropic API

A provider that cannot be used is an error with its reason. No other provider
ever takes its place.

The OpenAI-compatible path covers a locally served model, a model served on
another machine, and hosted endpoints that speak the same protocol. What
changes between them is a URL.

.. note::

   The coding core needs SNR or an OpenAI-compatible endpoint: it keeps its own
   OpenAI-format history and gives it to the backend as it is. The Anthropic
   backend serves normative and general questions only.

Selecting a backend
*******************

Five backends, mutually exclusive, are chosen at launch. Launched without a
backend flag, an interactive session lists them and preselects ``snr``. The one
used last — remembered in ``active-backend.conf`` in the state directory
(:doc:`/operations/directory_layout`) — is only marked. A flag skips the picker,
and so does ``SPEARKA_CHAT_PROVIDER`` (with ``SPEARKA_CHAT_MODEL``), which a flag
overrides. Off a terminal, ``snr`` is used whatever was used last. Listing never
probes — no SSH, no ``curl`` — so a server that is down is still selectable.

``--provider openai-compatible`` without a server flag or an endpoint takes the
server used last, else ``local``.

.. code-block:: console

   $ spearka-chat                              # the native SNR runtime
   $ spearka-chat --local                      # the locally served model
   $ spearka-chat --remote                     # a rented pod over an SSH tunnel
   $ spearka-chat --reds                       # a configured shared GPU server
   $ spearka-chat --provider anthropic --model claude-sonnet-5

.. list-table::
   :header-rows: 1
   :widths: 16 14 34 36

   * - Backend
     - Flag
     - Endpoint
     - Prepared by the launcher
   * - ``snr``
     - none, or ``--provider snr``
     - none: ``SPEARKA_SNR_*``
     - no inference server
   * - ``local``
     - ``--local``
     - ``127.0.0.1:8080``
     - starts ``llama-server`` if absent
   * - ``remote``
     - ``--remote``
     - ``127.0.0.1:8081`` → pod
     - opens the tunnel, uploads and starts the serve script
   * - ``reds``
     - ``--reds``
     - ``127.0.0.1:8082`` → REDS
     - **tunnel only** — see below
   * - ``anthropic``
     - ``--provider anthropic``
     - api.anthropic.com
     - nothing local

``reds`` is deliberately not the pod path. The pod is ephemeral — RunPod
reassigns its SSH port on every restart, which is why that branch re-prompts
for host and port, uploads a serve script and starts vLLM over ``tmux``. The
REDS server is a stable host, so none of that applies, and the launcher
**installs, uploads and starts nothing there**: it opens the tunnel, checks
that something answers, and otherwise says so and stops. Start the inference
server on that machine yourself. ``local.conf`` carries the host (``REDS_HOST``, an
``~/.ssh/config`` alias is preferred — it already holds the user, key and auth
quirks, else ``SPEARKA_REDS_KEY`` names the key), the remote port
(``REDS_PORT``: ``SPEARKA_SERVER_PORT`` on that host; the profile uses 8010) and
the model id to advertise (``REDS_MODEL``).

.. _backend_ports:

Ports and endpoints
*******************

The local ports differ so a laptop model, the pod tunnel and the REDS tunnel
can be up at once.

.. list-table::
   :header-rows: 1
   :widths: 10 34 56

   * - Port
     - What answers there
     - Where it is set
   * - 8080
     - on the client machine, the ``llama-server`` that ``spearka-chat
       --local`` starts or reuses
     - ``client/spearka-chat.sh`` (``SPEARKA_API_BASE`` and the
       ``SPEARKA_SERVER_PORT`` it passes to ``serve.sh``); also the default
       ``SPEARKA_API_BASE`` of ``src/client/cli/chat_settings.cpp`` and the port
       fallback of ``server/inference/serve.sh``
   * - 8081
     - on the client machine, the local end of the tunnel to a rented pod,
       whose vLLM listens on 8080
     - ``client/spearka-chat.sh``, ``--remote`` branch
   * - 8082
     - on the client machine, the local end of the SSH tunnel to the
       inference host
     - ``client/spearka-chat.sh``, ``--reds`` branch;
       ``scripts/docker/spearka-docker.sh`` (default ``SPEARKA_API_BASE``, and
       its own ``--reds`` tunnel)
   * - 8010
     - on the inference host, ``llama-server`` bound to ``127.0.0.1``,
       reached only through the tunnel
     - host side: ``SPEARKA_SERVER_PORT`` in ``<runtime>/config/server.conf``,
       written by ``scripts/bootstrap-runtime.sh`` from the
       ``server_defaults`` of ``server/runtime/manifest.json``; client side:
       ``REDS_PORT`` in ``~/.config/spearka/local.conf`` (8010 when unset)

How the inference host is built and its tunnel opened by hand is
:ref:`inference_host`.

Pointing at an endpoint directly
********************************

Any endpoint can be addressed without touching a configuration file. The
provider must be named: an endpoint alone is refused, since neither ignoring it
nor using it would tell which model answers.

.. code-block:: console

   $ spearka-chat --provider openai-compatible \
                --api-base https://inference.example.org/v1 \
                --model qwen4 \
                --ctx 32768

or through the environment, which is what ``local.conf`` in the
configuration directory is for:

.. code-block:: bash

   # ~/.config/spearka/local.conf — this machine only, outside the checkout
   export SPEARKA_CHAT_PROVIDER=openai-compatible
   export SPEARKA_API_BASE="http://localhost:8080/v1"
   export SPEARKA_MODEL_NAME="qwen4"
   export SPEARKA_CTX=32768

.. note::

   ``SPEARKA_MODEL_NAME`` matters for some servers and not others. A
   llama.cpp server ignores the model name in the request; a vLLM server
   matches it against its own ``--served-model-name`` and rejects a
   mismatch.

The context window
******************

``--ctx`` (``SPEARKA_CTX``) tells the client how much room it has. It is not a
request to the server — it is what the client budgets against, and setting it
above what the server actually serves produces requests the server refuses
whole.

When ``SPEARKA_CTX`` is not set, the client asks the endpoint at startup —
llama.cpp's ``/props`` (``n_ctx``, per slot) or vLLM's ``/v1/models``
(``max_model_len``) — and uses what it reports. If neither answers, it falls
back to 32768 and says so. The startup line names the source::

   context window: 524288 (server /props)
   context window: 32768 (default: server did not report a window — /props: URLError; ...)

Two settings interact with it. The reply cap (``--max-tokens``,
``SPEARKA_MAX_TOKENS``) is reserved out of the window, so a long edit completes
instead of being truncated mid-call. ``SPEARKA_CONTEXT_FRACTION`` is the
fraction of the window the prompt may occupy before compaction (default
0.95).

These two, and the sampling settings below, govern the normative and general
runtime. The :term:`coding core` (:doc:`/reasoning/implementation`) reserves its own
output budget, sends no sampling parameters of its own, and does not compact:
it stops at half the window and asks for a summary. A backend whose real
context cap sits far below the core's output reservation -- the SNR worker's --
states its own threshold instead, computed against the cap it really has, so a
call that fits is not dropped before its tool calls run; the core honours it
only up to what its reservation leaves (:ref:`snr_backend`). One coding-core response
is capped at ``SPEARKA_RESPONSE_MAX_TOKENS`` (:ref:`configuration`), so a reply
that degenerates into a repeating tool call ends as truncated instead of
running to the full reservation.

Sampling
********

Sampling is a client-side decision. ``--temp`` (``SPEARKA_TEMP``) defaults to
``0.25``. A low temperature gives more conservative, more consistent edits; a
model that falls into repetition at a low temperature wants it raised rather
than lowered, and a stream circuit-breaker truncates a loop when it happens
anyway.

Alongside the temperature, the normative and general runtime sends
``top_p`` 0.8, ``top_k`` 20, a repetition penalty of 1.05 and disables the
model's thinking mode. ``SPEARKA_SAMPLING=server`` sends none of them, so the
server's own configuration applies — which is what the coding core always
does.

Thinking
********

How much the model may reason before it answers is the operator's choice,
made per session with ``--thinking`` (``SPEARKA_THINKING``). It applies to every
call of the :term:`coding core`:

``unrestricted`` (default)
   The request says nothing about thinking; the server's chat template and
   configuration decide.

``off``
   The chat template's ``enable_thinking`` is set to false: the model answers
   or calls a tool without reasoning first.

``bounded``
   ``thinking_budget_tokens`` is sent with every call, and llama.cpp closes the
   reasoning once that many tokens are spent; the answer or the tool call
   follows it. The budget is ``--thinking-budget`` (``SPEARKA_THINKING_BUDGET``)
   and has no default: ``bounded`` without a budget does not start.

The budget bounds the reasoning of one call. It is neither the reply cap
(``SPEARKA_RESPONSE_MAX_TOKENS``, reasoning and answer together, whose cut is
reported as truncated) nor the context window. A call whose reasoning
reached the budget is reported on the console as it happens, and so is a
server that let the reasoning run past it. A profile that cannot be
applied — an unknown name, a budget without ``bounded``, ``bounded`` on the
Anthropic backend, whose requests always disable thinking — stops the session
at startup instead of being replaced by another. The startup banner names the
profile in force.

The normative and general runtime is not concerned: it disables thinking
unless ``SPEARKA_SAMPLING=server`` (`Sampling`_).

Sessions started from ChatGPT cannot pass ``--thinking``: their profile is the
one the operator gives the bridge, which states it in every session's
environment::

   spearka-connect restart --auto --thinking bounded --thinking-budget 4096
   spearka-connect restart --thinking unrestricted

``spearka-connect`` keeps the profile in ``$SPEARKA_STATE_DIR/connect/thinking``,
so a restart of the bridge or of the container keeps it until another is
named, and ``spearka-connect status`` shows it.

What each call measured
***********************

Every coding-core call is a ``model_call_started`` / ``model_call_finished``
span in the trace, with the task and session it belongs to. The finished
event carries what llama.cpp reported for the call: time to first token,
prompt and cached prompt tokens, prefill and generation time and throughput,
generated tokens split into reasoning, answer and tool call, the stop reason,
the thinking profile, whether the budget was reached, whether the call was
cancelled or timed out, and the running totals of the task. A value the
server did not report is ``null`` and named in ``unavailable``; none is
estimated. The split asks the server for ``timings_per_token``, which changes
no token; ``SPEARKA_TOKEN_TIMINGS=0`` leaves it out for a server that refuses
it. No reasoning or answer text is written to the trace. ``--record`` keeps
the same measurements beside each recorded turn.

A call the operator cancels closes its stream at the next token, which frees
the server's slot at once.

Recording and replaying
***********************

Two flags make a backend optional:

.. code-block:: console

   $ spearka-chat --record turns.jsonl        # write down every model turn
   $ spearka-chat --replay turns.jsonl        # answer from the recording

On replay, the tools, the files and the gates all run for real; only the model
is a recording. A change to the platform can therefore be judged in minutes and
at no inference cost. A turn that needs more rounds than were recorded simply
ends.

Every flag and variable above, with its default, is listed in the
:ref:`configuration reference <configuration>`.

.. warning::

   Credentials belong in the environment or in ``~/.config/spearka/local.conf``,
   never in a tracked file.

The provider interface
**********************

``src/client/models/model_backend.cpp`` normalises providers behind one interface,
so the chat never branches on which model is answering.

``OpenaiCompatibleBackend``
   The local ``llama-server``, and any OpenAI-compatible endpoint including
   the remote vLLM pod.

``AnthropicBackend``
   Optional, selected with ``--provider anthropic``.  Thinking is explicitly
   disabled.  It serves the normative and general runtime only, not the coding
   core.  See `Authenticating against
   Anthropic`_ below.

``SnrBackend``
   The default, in ``src/client/models/snr_backend.cpp``.  It serves both
   runtimes: see :ref:`snr_backend`.

For the normative and general runtime, all of them produce a ``ModelTurn``
(the coding core reads the OpenAI-compatible reply directly, with its
``finish_reason``, as a raw turn from ``complete_messages``):

.. code-block:: c++

   class ModelTurn {
   public:
       const char *text;
       Vec *tool_calls;              /* of ModelToolCall *; never NULL */
       enum stop_reason stop_reason; /* TOOL_USE | END_TURN | MAX_TOKENS | REFUSAL | ERROR | OTHER */
       sp_val *usage;                /* dict of token counts, or NULL */
       const char *error;            /* what went wrong, or NULL */
   };

Prompt caching on the Anthropic path
************************************

Tokens are free on the local server and charged on the remote one, so only
the Anthropic backend caches.  The adapter marks what it has *observed* to
repeat rather than what a caller promises, which is why the canonical turn did
not have to grow a field for it:

``tools``
   The final schema carries a breakpoint once the whole list arrives unchanged
   from the previous call.  One mark caches every schema before it.

``system``
   The longest common prefix of this call's system text and the previous
   one's, cut back to a line break, becomes a cached first block; the rest
   follows uncached.  ``ContextEngine`` composes the stable layers first --
   system rules, project rules, selected memory -- so the shared opening is a
   real prefix and not a coincidence.

A first call marks nothing: there is no prior turn to compare against, and a
cache write costs more than an uncached read.  Below roughly 1500 tokens
nothing is marked either, because a breakpoint under the model's minimum
cacheable prefix is silently ignored.  When the provider reports them,
``cache_creation_input_tokens`` and ``cache_read_input_tokens`` join
the turn's ``usage``, which is what makes the mechanism checkable in a trace
rather than believed.

Roles sharing one backend instance simply miss: an Explorer turn between two
Main turns shares no long prefix with either, the comparison yields nothing,
and the call goes out uncached.

**The ceiling is deliberate.** The conversation is never cached, because the
system block ends with the layers that are rebuilt every turn -- the
``WorkingState`` projection, the retrieved chunks, the summaries -- and a
prefix cache stops at the first byte that moved.  Caching the messages too
would mean moving those layers out of ``system`` and behind the conversation,
which changes what *every* backend sends, including the local one all the
published measurements were taken on.  That trade has not been measured, so it
has not been made.

Authenticating against Anthropic
********************************

The client (``src/client/models/anthropic_client.cpp``) resolves its credential in
one fixed order:

.. code-block:: text

   ANTHROPIC_API_KEY → ANTHROPIC_AUTH_TOKEN → OAuth profile (~/.config/anthropic)

An exported ``ANTHROPIC_API_KEY`` is sent as the API key.  Otherwise
``ANTHROPIC_AUTH_TOKEN`` is sent as a bearer token.  Otherwise the profile
``ant auth login`` wrote is used — the one ``ANTHROPIC_PROFILE`` names, else
the active one, under ``ANTHROPIC_CONFIG_DIR`` when that is set — and its
signed-in session is refreshed and written back when it expires.

.. note::

   Workload identity federation is not supported: a profile of type
   ``oidc_federation`` is refused with a message that asks for
   ``ANTHROPIC_API_KEY`` or ``ANTHROPIC_AUTH_TOKEN`` instead.

When nothing resolves and the run is interactive, the harness *offers* to open
a browser session:

.. code-block:: console

   $ spearka-chat --provider anthropic
   No Anthropic credential found (no ANTHROPIC_API_KEY, no `ant` session).
   Open a browser to sign in now?
     ❯ 1. Yes, run `ant auth login` (Enter)
       2. No, abort

Three properties matter here.  It is a **proposal**, never automatic: opening a
browser is an outward-facing side effect, and this harness does not take those
implicitly.  It requires a **terminal** — a piped or cron run fails closed with
the manual instructions instead of blocking on a prompt nobody can answer.  And
the login runs as an ordinary supervisor-side subprocess, deliberately **outside
the tool path**: it needs the network, a browser, and write access to
``~/.config/anthropic``, which the tool policy does not grant together.  It belongs
to the same class of setup actions as starting the model server.

Every failure is closed: declining, a missing ``ant`` binary (the message
carries the install URL), and a login that ends without a credential all raise
``ModelBackendConfigurationError`` rather than continuing unauthenticated.

The ``ant`` CLI is not part of SPEARKA; install it from
https://github.com/anthropics/anthropic-cli/releases and put the binary on
``PATH``.  ``ant auth status`` shows which source is active — worth checking
first when a profile appears to be ignored, since a stale exported
``ANTHROPIC_API_KEY`` silently outranks it.

.. _snr_backend:

The SNR backend
***************

The default provider generates text with the SPEARKA Neural Runtime.
The tokenizer, the embedding, the hyper-connections, the PLE and the output head
run on this machine. The attention and the MoE run on a remote worker, reached
over SSH. No inference server is involved: SPEARKA contacts none in this mode,
and never uses one instead when SNR fails.

It serves the session, and two diagnostics: a text-only chat and one raw prompt.

In a session
============

The session is the same as with any provider. The harness composes the system
text, the rules, the skills, the retrieved passages, the history and the tools
the mode allows; the backend adds nothing, searches nothing and looks nothing up.

- The conversation goes to the local client through a private file. The worker
  receives no text, no token ID and no name: only activations.
- The local client takes texts only. ``src/client/models/snr_tools.cpp`` therefore
  writes the tools offered at the top of the system text, and the earlier calls
  and results in the messages, in the XML form of the Qwen models. The local
  client then applies the chat template of its package, with thinking off.
- A tool call is read from the answer only when tools were offered and the model
  ended the answer itself. A malformed call, a tool that was not offered, or text
  after a call fails the turn, and no call of that answer runs. The guards of the
  harness then judge the call as they judge any other.
- The window is ``SPEARKA_SNR_CONTEXT``: 4096 tokens in v3, or up to 8192 with
  an explicit CPU v4 prefill (``SPEARKA_SNR_PREFILL_BATCH``); one conversation
  is at most 65536 bytes. What does not fit fails with the reason: the backend
  shortens nothing.
- An incomplete configuration refuses the session with status 1.

.. warning::

   8192 tokens are little for an agent. The coding core reserves an output
   budget of its own and, against a window that small, derives its summary
   threshold from the worker's real cap rather than from that reservation: the
   backend states ``context - context / 8`` (7168 at the v4 cap), and the core
   honours it only up to what its own reservation leaves, so the guard can
   never be widened past the derived threshold. A prompt that fits is answered,
   its tool calls included, instead of being dropped for a summary before they
   run. The other providers and the replays keep the historical rule, half of
   what the reservation leaves. The form of the tool calls was tested with mock
   programs only, not with the real model: this is not a PASS of the real loop.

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

Each turn starts the worker again and decodes the whole conversation, so turns
are slow and get slower. ``SPEARKA_SNR_CONTEXT`` holds the template, the system
text, the history and the answer: 64 tokens are enough for a trial only.

One raw prompt
==============

.. code-block:: console

   $ spearka-chat eval snr-turn --prompt-file prompt.txt --output-text answer.txt
   SNR turn backend=snr_backend input_tokens=5 output_tokens=12 stop=max_tokens

The prompt is used as it is, without a chat template. The answer goes to a new
file of mode 0600. An existing file is never overwritten. The command prints
counts and the stop reason, but no text.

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
     - tokens the worker can hold, prompt included: 1 to 4096 in v3, or 1 to 8192
       with explicit CPU v4 prefill; ``SPEARKA_CTX`` does not apply
   * - ``SPEARKA_SNR_PREFILL_BATCH``
     - optional 2 to 8, CPU worker only; explicitly selects SNBK v4 on both peers,
       grouping consecutive prompt positions without changing FP32 values. Unset uses v3.
       Requires a v4 worker; no implicit downgrade or fallback.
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
     - ``cpu`` (default) or ``cuda``, for the worker
   * - ``SPEARKA_SNR_DEVICE``
     - CUDA device of the worker, 0 to 63 (default 0)
   * - ``SPEARKA_SNR_HEAD_BACKEND``
     - ``cpu`` (default) or ``cuda``, for the output projection on this machine
   * - ``SPEARKA_SNR_HEAD_DEVICE``
     - local CUDA device, 0 to 63 (default 0)
   * - ``SPEARKA_SNR_HEAD_MEMORY_LIMIT``
     - MiB the output projection may use on the local device (default: only the
       free memory limits it)

Local paths are absolute. The backend also needs ``python3`` and ``ssh``.

In a container
--------------

The launcher ``spearka`` selects SNR when no provider or endpoint has been
configured. An existing ``REDS_HOST`` or ``SPEARKA_API_BASE`` configuration is
treated as an explicit legacy selection, not a fallback. Set
``SPEARKA_PROVIDER=snr`` in the host's local.conf to migrate it; a native
``SPEARKA_SNR_HOST`` also selects SNR unless a different provider was named.
An explicit ``--reds USER@HOST`` or ``--endpoint URL`` selects the compatibility
provider. An SNR refusal never opens one of these endpoints.

The image packages the CPU ``snr-generate-client`` and transport, using a
separate shared build of the pinned llama.cpp revision; the statically built
embedding server is unchanged. The image supplies the executable and
transport defaults. The model packages are not in the image. Configure
their paths on the host inside the already-mounted state directory or the
SPEARKA checkout. The launcher translates those paths, refuses paths outside
these mounts (including symlinks escaping them), and does not add a bind.
The worker path and shards are paths on REDS and are not translated.
The existing SSH agent forwarding and read-only known hosts are used; there
is no new key mount and strict host-key checking stays enabled. The bundled
client is CPU-only; CUDA needs an explicitly configured compatible build and
a device already available in the container.

This package and agentic integration are not yet a qualified 0.8.0 release:
real model tool calls and context, streaming, multi-turn performance and the
REDS CUDA path still need their end-to-end validation.

CUDA
====

The worker and the local output head select their backend separately. Both use
the CPU by default.

- **There is no fallback.** If a program was built without CUDA, or if the device
  or its memory is missing, the turn fails with the reason.
- The client compares the backend that the worker announces with
  ``SPEARKA_SNR_BACKEND``. If they differ, it stops before it sends any
  activation.
- A device or a memory limit without ``cuda`` is refused.
- **The CUDA worker accepts at most 4 blocks for now**, and a turn needs all the
  main blocks. With a 40-block model, ``SPEARKA_SNR_BACKEND=cuda`` therefore fails.
- With ``SPEARKA_SNR_HEAD_BACKEND=cuda``, only the output projection runs on the
  local device. The tokenizer, the embedding, the hyper-connections, the PLE and
  the choice of the token stay on the CPU. ``snr-generate-client`` must be built
  for it: see ``src/client/snr/README.md``.
- CUDA rounds differently from the CPU, so two logits that are very close may give
  another token.

.. warning::

   The CUDA worker has computed block 0 on REDS, and the mixed original graph has
   independently reproduced its result to FP32 rounding scale. An eight-position
   numerical holdout passed predeclared limits; this qualifies the tested
   block-0 configuration only, not the whole model. The local output projection was checked with
   the real weights, on a laptop RTX 4060: one test of 16 tokens, then
   two short generations with the client run by hand. The logits are within the
   chosen limits of the CPU ones but not identical to them, and the generated tokens
   were the same. See ``src/server/snr/docs/QWEN4_FFN.md``. Keep
   ``cpu`` for a result that must be compared with the recorded ones.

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
       -R '^(client_test_(snr_backend|model_io|backend_select)|shell_snr_launcher)$' \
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

Smoke test
**********

Against the inference host's tunnel, one request the way the OpenAI-compatible
backend sends it, with no tool offered:

.. code-block:: text

   $ curl -s http://127.0.0.1:8082/v1/chat/completions \
       -H 'Content-Type: application/json' \
       -d '{"model": "qwen4", "messages": [
             {"role": "system", "content": "Reply with exactly the token requested, nothing else."},
             {"role": "user", "content": "Reply with exactly: SPEARKA-BACKEND-OK"}]}' \
     | jq -r '.choices[0] | "\(.finish_reason) | \(.message.content | gsub("^\\s+|\\s+$"; "")) | \(.message.tool_calls // [])"'
   stop | SPEARKA-BACKEND-OK | []

That three-part answer — ``stop`` (which the backend reads as ``end_turn``),
the exact token, no tool call — is the quickest confirmation that serving and
the backend contract are both healthy.

.. seealso::

   :ref:`Configuration reference <configuration>` · :ref:`Model serving
   <model_serving>` · :ref:`Setting up an inference host <inference_host>`
