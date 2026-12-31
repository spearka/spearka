#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# spearka-chat.sh runs a session on SNR unless an inference server is asked for,
# and starts no server or tunnel for it. Usage: test_snr_launcher.sh ROOT
set -u

ROOT="$1"
TMP="$(mktemp -d)" || exit 1
trap 'rm -rf "$TMP"' EXIT
FAILED=0

mkdir -p "$TMP/bin" "$TMP/path" "$TMP/config" "$TMP/state/vector-store"

# The picker answers as the test says; anything else is the session.

cat > "$TMP/bin/spearka-chat" <<'EOF'
#!/bin/bash
if [ "${1:-} ${2:-}" = "setup backend-select" ]; then
    printf '%s\n' "$SNR_TEST_TOKEN"
    exit 0
fi
printf '%s\n' "$*" >> "$SNR_TEST_LOG"
EOF
chmod 700 "$TMP/bin/spearka-chat"

# The stubs also protect the machine when a server would be started. curl says
# that the local server is up, so that the explicit choice starts nothing.

for name in curl ssh scp sudo setsid systemd-run llama-server; do
    printf '#!/bin/bash\necho "%s" >> "$SNR_TEST_FORBIDDEN"\n[ "%s" = curl ]\n' "$name" "$name" \
        > "$TMP/path/$name"
    chmod 700 "$TMP/path/$name"
done

# launch TOKEN [NAME=VALUE...] -- ARG... runs the launcher; STATUS is its status.

launch() {
    local token="$1" settings=()
    shift
    while [ "$1" != -- ]; do settings+=("$1"); shift; done
    shift
    : > "$TMP/log"
    : > "$TMP/forbidden"
    env -u SPEARKA_API_BASE -u SPEARKA_CHAT_PROVIDER -u SPEARKA_CHAT_MODEL -u SPEARKA_DB_PATH \
        PATH="$TMP/path:$PATH" SNR_TEST_LOG="$TMP/log" SNR_TEST_FORBIDDEN="$TMP/forbidden" \
        SNR_TEST_TOKEN="$token" SPEARKA_EMBED_URL=http://127.0.0.1:9 \
        SPEARKA_BIN_DIR="$TMP/bin" SPEARKA_CONFIG_DIR="$TMP/config" \
        SPEARKA_STATE_DIR="$TMP/state" SPEARKA_SERVER_LLAMA_BIN="$TMP/path/llama-server" \
        "${settings[@]}" \
        bash "$ROOT/client/spearka-chat.sh" "$@" > "$TMP/out" 2>&1 < /dev/null
    STATUS=$?
}

fail() {
    echo "FAILED: $1" >&2
    sed 's/^/    /' "$TMP/out" >&2
    FAILED=1
}

# session EXPECTED: the program got these arguments, once.

session() {
    [ "$STATUS" -eq 0 ] && [ "$(cat "$TMP/log")" = "$1" ] ||
        fail "expected '$1', got status $STATUS and '$(cat "$TMP/log")'"
}

nothing_started() {
    [ ! -s "$TMP/forbidden" ] && [ ! -e "$TMP/state/llama-server.log" ] ||
        fail "started or contacted: $(cat "$TMP/forbidden")"
}

refused() {
    [ "$STATUS" -eq 1 ] && [ ! -s "$TMP/log" ] && grep -q -- "$1" "$TMP/out" ||
        fail "expected a refusal naming '$1', got status $STATUS"
    nothing_started
}

# The default, also when a server was used last.

echo local > "$TMP/state/active-backend.conf"
launch snr -- --auto
session "--auto --provider snr"
nothing_started

launch snr -- --provider snr
session "--provider snr"
nothing_started

launch snr SPEARKA_API_BASE=http://127.0.0.1:9/v1 -- --provider=snr
session "--provider=snr"
nothing_started

# An endpoint or a server flag never decides against the provider in silence.

launch snr SPEARKA_API_BASE=http://127.0.0.1:9/v1 --
refused "--provider openai-compatible"
launch snr -- --api-base http://127.0.0.1:9/v1
refused "--provider openai-compatible"
launch snr -- --provider snr --local
refused "no inference server"

# The picker's answer is never guessed.

launch "" --
refused "Refusing to guess"

# The explicit choice of a server, by a flag, the environment or the menu.

launch local -- --local --auto
session "--auto --provider openai-compatible"
grep -q "llama-server already running" "$TMP/out" || fail "--local did not look for its server"
launch local --
session "--provider openai-compatible"
launch snr SPEARKA_API_BASE=http://127.0.0.1:9/v1 SPEARKA_CHAT_PROVIDER=openai-compatible -- --auto
session "--auto --provider openai-compatible"
nothing_started

# A command needs no backend.

launch snr -- eval snr-turn --prompt-file p --output-text t
session "eval snr-turn --prompt-file p --output-text t"
nothing_started

# Native selection in the real Docker launcher, on isolated fixtures. No
# Docker, SSH or endpoint probe is performed by these cases.
for fn in snr_container_path snr_backend_args backend; do
    eval "$(sed -n "/^$fn() {/,/^}/p" "$ROOT/scripts/docker/spearka")"
    declare -F "$fn" >/dev/null || fail "missing Docker function $fn"
done
for name in ${!SPEARKA_SNR_@}; do unset "$name"; done
unset SPEARKA_TEMP
STATE="$TMP/state"
SOURCE="$TMP/source"
SOURCE_AT=/opt/llm/spearka
REDS_HOST=
ENDPOINT=
MODEL_NAME=qwen4
PROVIDER=
mkdir -p "$STATE/hc packages" "$SOURCE"
backend || fail "unconfigured Docker default should select SNR"
[ "$PROVIDER" = snr ] && [ "${BACKEND[*]}" = "-e SPEARKA_CHAT_PROVIDER=snr" ] ||
    fail "Docker default was not SNR"

# An explicitly configured legacy endpoint remains compatible.
PROVIDER=
ENDPOINT=http://127.0.0.1:9/v1
backend || fail "legacy endpoint"
[ "$PROVIDER" = openai-compatible ] || fail "legacy endpoint provider"
printf '%s\n' "${BACKEND[@]}" | grep -Fxq "SPEARKA_API_BASE=$ENDPOINT" ||
    fail "legacy endpoint not forwarded"

# A native configuration takes priority, the worker and shards stay remote,
# and only already-bound local package paths are translated.
PROVIDER=
export SPEARKA_SNR_HOST=user@synthetic
export SPEARKA_SNR_WORKER=/remote/snr-worker
export SPEARKA_SNR_SHARDS=/remote/a.gguf:/remote/b.gguf
export SPEARKA_SNR_CONTEXT=8192 SPEARKA_SNR_PREFILL_BATCH=8 SPEARKA_SNR_WORKER_THREADS=8
export SPEARKA_SNR_SAMPLING=harness SPEARKA_SNR_SEED=42 SPEARKA_TEMP=0.5
export SPEARKA_SNR_HC_DIR="$STATE/hc packages"
touch "$SOURCE/head.gguf"
export SPEARKA_SNR_HEAD_PACKAGE="$SOURCE/head.gguf"
backend || fail "native Docker config"
[ "$PROVIDER" = snr ] || fail "legacy endpoint hid native config"
for setting in SPEARKA_CHAT_PROVIDER=snr "SPEARKA_SNR_HOST=user@synthetic" \
               "SPEARKA_SNR_WORKER=/remote/snr-worker" \
               "SPEARKA_SNR_SHARDS=/remote/a.gguf:/remote/b.gguf" \
               "SPEARKA_SNR_CONTEXT=8192" "SPEARKA_SNR_PREFILL_BATCH=8" "SPEARKA_SNR_WORKER_THREADS=8" \
               "SPEARKA_SNR_SAMPLING=harness" "SPEARKA_SNR_SEED=42" "SPEARKA_TEMP=0.5" \
               "SPEARKA_SNR_HC_DIR=/state/hc packages" \
               "SPEARKA_SNR_HEAD_PACKAGE=/opt/llm/spearka/head.gguf"; do
    printf '%s\n' "${BACKEND[@]}" | grep -Fxq "$setting" || fail "missing $setting"
done
printf '%s\n' "${BACKEND[@]}" | grep -q '^SPEARKA_API_BASE=' &&
    fail "legacy endpoint leaked into native SNR"

# An outside path, including via symlink, must never lead to a host bind
# or a fallback to the previously configured inference server.
touch "$TMP/outside.gguf"
ln -s "$TMP/outside.gguf" "$STATE/escape.gguf"
export SPEARKA_SNR_HEAD_PACKAGE="$STATE/escape.gguf"
if backend; then fail "outside path was accepted"; fi
[ "$PROVIDER" = snr ] && [ "${BACKEND[*]}" = "-e SPEARKA_CHAT_PROVIDER=snr" ] ||
    fail "native refusal selected a server"
case "$WHY" in *SPEARKA_SNR_HEAD_PACKAGE*) ;; *) fail "refusal did not name path" ;; esac

# The SNR stage derives from the harness build (common library), not from
# llama-build. It must explicitly copy both the pinned checkout and manifest
# before invoking the packager. This is a wiring check, not an image build.
for dockerfile in Dockerfile Dockerfile.harness; do
    stage="$(sed -n '/^FROM .* AS snr-build$/,/^FROM /p' "$ROOT/docker/$dockerfile")"
    for required in 'FROM build AS snr-build' \
        'COPY --from=llama-build /llama.cpp /llama.cpp' \
        'COPY --from=llama-build /src/server/runtime/manifest.json /src/server/runtime/manifest.json' \
        'RUN bash /tmp/package-snr.sh /llama.cpp /snr-source /snr-out /src/server/runtime/manifest.json'; do
        printf '%s\n' "$stage" | grep -Fxq "$required" ||
            fail "$dockerfile: SNR stage missing $required"
    done
done
bash -n "$ROOT/docker/package-snr.sh" || fail "SNR packager syntax"

[ "$FAILED" -eq 0 ] && echo "snr launcher: ok"
exit "$FAILED"
