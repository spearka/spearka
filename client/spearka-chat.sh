#!/bin/bash
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# Start a SPEARKA session through its native SNR inference mechanism.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/../scripts/common/spearka-bin.sh"
CONFIG_DIR="$(spearka_config_dir)"
STATE_DIR="$(spearka_state_dir)"
[ ! -r "$CONFIG_DIR/local.conf" ] || spearka_source "$CONFIG_DIR/local.conf" || true
CHAT="$(spearka_program spearka-chat)" || exit 1

# Administrative commands and help need neither inference nor embeddings.
case "${1:-}" in
    --help|-h) exec "$CHAT" --help ;;
    ""|-*) ;;
    *) exec "$CHAT" "$@" ;;
esac

[ ! -r "$SCRIPT_DIR/../scripts/common/banner.sh" ] || . "$SCRIPT_DIR/../scripts/common/banner.sh"

# Retrieval is independent of SNR; start only the native embedding service
# when no explicit embedding endpoint was configured.
if [ -z "${SPEARKA_EMBED_URL:-}" ] && [ ! -s "$CONFIG_DIR/active-embed-url.conf" ]; then
    : "${SPEARKA_EMBED_MODELS_DIR:=$(spearka_user_dir "${XDG_CACHE_HOME:-$HOME/.cache}")/models}"
    if [ -d "$SPEARKA_EMBED_MODELS_DIR" ]; then
        EMB="$(cat "$CONFIG_DIR/active-embedder.conf" 2>/dev/null || echo BAAI/bge-m3)"
        case "$EMB" in store-default|chroma-default|"") EMB=BAAI/bge-m3 ;; esac
        if [ -z "${SPEARKA_EMBED_NATIVE_BIN:-}" ]; then
            SPEARKA_EMBED_NATIVE_BIN="$(spearka_program spearka-embed-native 2>/dev/null || true)"
        fi
        if [ -x "$SPEARKA_EMBED_NATIVE_BIN" ] &&
           URL="$(SPEARKA_EMBED_NATIVE_BIN="$SPEARKA_EMBED_NATIVE_BIN" \
                  SPEARKA_EMBED_MODELS_DIR="$SPEARKA_EMBED_MODELS_DIR" SPEARKA_EMBED_PRELOAD="$EMB" \
                  "$SCRIPT_DIR/../server/scripts/serve-embed.sh" --detach)"; then
            export SPEARKA_EMBED_URL="$URL"
        else
            echo "(no native embedding endpoint: retrieval is unavailable this session)" >&2
        fi
    fi
fi

# Preserve the historical vector store directory, without rebuilding an
# existing index. Do not index in a session where embeddings are unavailable.
DB_PATH="${SPEARKA_DB_PATH:-$STATE_DIR/vector-store}"
[ -z "${SPEARKA_DB_PATH:-}" ] && [ ! -e "$DB_PATH" ] && [ -f "$STATE_DIR/chromadb/vector-store.sqlite3" ] &&
    DB_PATH="$STATE_DIR/chromadb"
if [ ! -d "$DB_PATH" ] && { [ -n "${SPEARKA_EMBED_URL:-}" ] || [ -s "$CONFIG_DIR/active-embed-url.conf" ]; }; then
    echo "First launch — indexing the corpus..."
    "$CHAT" corpus index
fi

exec "$CHAT" "$@"
