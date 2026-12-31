#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# Serve the local GGUF models through SPEARKA's native embedding encoder.
# The existing RAG API is preserved; no general-purpose inference server is started.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
MANIFEST="${SPEARKA_RUNTIME_MANIFEST:-$HERE/../runtime/manifest.json}"
MODELS="${SPEARKA_EMBED_MODELS_DIR:-}"
HOST="${SPEARKA_EMBED_HOST:-$(jq -r .embedding.endpoint.host "$MANIFEST")}"
PORT="${SPEARKA_EMBED_PORT:-$(jq -r .embedding.endpoint.port "$MANIFEST")}"
RUN="${SPEARKA_EMBED_RUN_DIR:-${XDG_RUNTIME_DIR:-/tmp}/spearka-embed-$(id -u)}"
URL="http://$HOST:$PORT"
NATIVE="${SPEARKA_EMBED_NATIVE_BIN:-$(command -v spearka-embed-native || true)}"
DETACH=0
case "${1:-}" in
    --detach) DETACH=1 ;;
    -h|--help) echo "serve-embed.sh [--detach]: native SPEARKA RAG endpoint"; exit 0 ;;
    "") ;;
    *) echo "serve-embed.sh: unknown option: $1" >&2; exit 78 ;;
esac
die() { echo "serve-embed.sh: $*" >&2; exit 78; }
[ -r "$MANIFEST" ] || die "missing manifest"
[ -d "$MODELS" ] || die "SPEARKA_EMBED_MODELS_DIR is not a directory"
[ -x "$NATIVE" ] || die "missing spearka-embed-native (SPEARKA_EMBED_NATIVE_BIN)"
native_answering() {
    curl -sf -m 3 "$URL/health" 2>/dev/null | jq -e '.native_embedding == true' >/dev/null
}
if [ "$DETACH" = 1 ] && native_answering; then
    echo "$URL"
    exit 0
fi
# Never adopt or stop a legacy or foreign server at the configured port.
if curl -sf -m 3 "$URL/v1/models" >/dev/null 2>&1; then
    die "port already serves a different endpoint; deploy the native runtime first"
fi
mkdir -p "$RUN"
chmod 700 "$RUN"
CMD=(python3 -I "$HERE/serve-embed-native.py" --manifest "$MANIFEST" --models "$MODELS"
    --encoder "$NATIVE" --host "$HOST" --port "$PORT" --preload "${SPEARKA_EMBED_PRELOAD:-}"
    --threads "${SPEARKA_EMBED_THREADS:-4}")
if [ "$DETACH" = 0 ]; then
    exec "${CMD[@]}"
fi
setsid "${CMD[@]}" > "$RUN/native-embed.log" 2>&1 < /dev/null &
pid=$!
for _ in $(seq 1 120); do
    if native_answering; then
        echo "$URL"
        exit 0
    fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
done
tail -n 12 "$RUN/native-embed.log" >&2
die "native endpoint did not answer at $URL"
