#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# spearka-chat.sh starts only native SNR and never selects a chat server. Usage: test_snr_launcher.sh ROOT
set -u

ROOT="$1"
TMP="$(mktemp -d)" || exit 1
trap 'rm -rf "$TMP"' EXIT
FAILED=0

mkdir -p "$TMP/bin" "$TMP/path" "$TMP/config" "$TMP/state/vector-store"

# The real application validates its own native arguments; the launcher
# must transparently invoke it exactly once without a selection command.

cat > "$TMP/bin/spearka-chat" <<'EOF'
#!/bin/bash
printf '%s\n' "$*" >> "$SNR_TEST_LOG"
EOF
chmod 700 "$TMP/bin/spearka-chat"

# Stubs detect any historical server provisioning or tunnel invocation.

for name in curl ssh scp sudo setsid systemd-run llama-server; do
    printf '#!/bin/bash\necho "%s" >> "$SNR_TEST_FORBIDDEN"\n[ "%s" = curl ]\n' "$name" "$name" \
        > "$TMP/path/$name"
    chmod 700 "$TMP/path/$name"
done

# launch [NAME=VALUE...] -- ARG... runs the launcher; STATUS is its status.

launch() {
    local settings=()
    while [ "$1" != -- ]; do settings+=("$1"); shift; done
    shift
    : > "$TMP/log"
    : > "$TMP/forbidden"
    env -u SPEARKA_API_BASE -u SPEARKA_CHAT_PROVIDER -u SPEARKA_CHAT_MODEL -u SPEARKA_DB_PATH \
        PATH="$TMP/path:$PATH" SNR_TEST_LOG="$TMP/log" SNR_TEST_FORBIDDEN="$TMP/forbidden" \
        SPEARKA_EMBED_URL=http://127.0.0.1:9 \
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

# Stale state cannot select a provider.
echo local > "$TMP/state/active-backend.conf"
launch -- --auto
session "--auto"
nothing_started

# Administrative commands bypass native inference provisioning.
launch -- eval snr-turn --prompt-file p --output-text t
session "eval snr-turn --prompt-file p --output-text t"
nothing_started

# A historical argument must never start a service. Its rejection belongs
# to the C++ native configuration validator, not the shell launcher.
launch -- --local
session "--local"
nothing_started

# Native selection in the real Docker launcher, on isolated fixtures. No
# Docker, SSH or endpoint probe is performed by these cases.
for fn in snr_container_path snr_args; do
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
snr_args || fail "shell without a native allocation"
[ "${#BACKEND[@]}" -eq 0 ] || fail "unconfigured launcher forwarded provider settings"

# A native configuration takes priority, the worker and shards stay remote,
# and only already-bound local package paths are translated.
PROVIDER=
export SPEARKA_SNR_HOST=user@synthetic
export SPEARKA_SNR_WORKER=/remote/snr-worker
export SPEARKA_SNR_SHARDS=/remote/a.gguf:/remote/b.gguf
export SPEARKA_SNR_CONTEXT=8192 SPEARKA_SNR_PREFILL_BATCH=8 SPEARKA_SNR_CHECKPOINTS=1 SPEARKA_SNR_WORKER_THREADS=8
export SPEARKA_SNR_SAMPLING=harness SPEARKA_SNR_SEED=42 SPEARKA_TEMP=0.5
export SPEARKA_SNR_HC_DIR="$STATE/hc packages"
touch "$SOURCE/head.gguf"
export SPEARKA_SNR_HEAD_PACKAGE="$SOURCE/head.gguf"
snr_args || fail "native Docker config"
for setting in "SPEARKA_SNR_HOST=user@synthetic" \
               "SPEARKA_SNR_WORKER=/remote/snr-worker" \
               "SPEARKA_SNR_SHARDS=/remote/a.gguf:/remote/b.gguf" \
               "SPEARKA_SNR_CONTEXT=8192" "SPEARKA_SNR_PREFILL_BATCH=8" "SPEARKA_SNR_CHECKPOINTS=1" "SPEARKA_SNR_WORKER_THREADS=8" \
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
if snr_args; then fail "outside path was accepted"; fi
[ "${#BACKEND[@]}" -eq 0 ] ||
    fail "native refusal selected a server"
case "$WHY" in *SPEARKA_SNR_HEAD_PACKAGE*) ;; *) fail "refusal did not name path" ;; esac

# The SNR stage derives from the harness build (common library), not from
# the pinned source stage. It must explicitly copy both the pinned checkout and manifest
# before invoking the packager. This is a wiring check, not an image build.
for dockerfile in Dockerfile Dockerfile.harness; do
    stage="$(sed -n '/^FROM .* AS snr-build$/,/^FROM /p' "$ROOT/docker/$dockerfile")"
    for required in 'FROM build AS snr-build' \
        'COPY --from=llama-source /llama.cpp /llama.cpp' \
        'COPY --from=llama-source /src/server/runtime/manifest.json /src/server/runtime/manifest.json' \
        'RUN bash /tmp/package-snr.sh /llama.cpp /snr-source /snr-out /src/server/runtime/manifest.json'; do
        printf '%s\n' "$stage" | grep -Fxq "$required" ||
            fail "$dockerfile: SNR stage missing $required"
    done
done
bash -n "$ROOT/docker/package-snr.sh" || fail "SNR packager syntax"

[ "$FAILED" -eq 0 ] && echo "snr launcher: ok"
exit "$FAILED"
