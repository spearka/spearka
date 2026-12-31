# Native SNR inference

SPEARKA inference is provided by the native SNR components in
`src/client/snr` and `src/server/snr`. There is no shared text-generation
HTTP server, model selector, or alternative provider within `spearka-chat`.

Use `scripts/bootstrap-runtime.sh` to prepare the pinned libraries, worker
and model shards on the inference machine. Configure the worker path, shards,
client packages, context and resource limits in the client's local.conf
using the `SPEARKA_SNR_*` variables. The chat process owns a persistent SNR
session; it starts the worker over SSH and releases it when the session ends.

RAG is separate: the native embedding encoder and relay serve retrieval
vectors only. Claude Code and other tools may be run separately from the
container shell; they are not inference mechanisms of SPEARKA.

Existing unrelated services and model files are not removed by migration.
