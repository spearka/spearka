#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# spearka-chat.sh --provider snr goes straight to the program: no embedding
# endpoint, tunnel, backend picker or llama-server. Usage: test_snr_launcher.sh ROOT
set -u

ROOT="$1"
TMP="$(mktemp -d)" || exit 1
trap 'rm -rf "$TMP"' EXIT
FAILED=0

mkdir -p "$TMP/bin" "$TMP/path" "$TMP/config" "$TMP/models"

cat > "$TMP/bin/spearka-chat" <<'EOF'
#!/bin/bash
printf '%s\n' "$*" >> "$SNR_TEST_LOG"
EOF
chmod 700 "$TMP/bin/spearka-chat"

# None of these programs may run; the stubs also protect the machine if one does.

for name in curl ssh scp sudo setsid systemd-run llama-server; do
    printf '#!/bin/bash\necho "%s" >> "$SNR_TEST_FORBIDDEN"\nexit 1\n' "$name" > "$TMP/path/$name"
    chmod 700 "$TMP/path/$name"
done

# check ARG... runs the launcher, which must pass these arguments on, once.

check() {
    : > "$TMP/log"
    : > "$TMP/forbidden"
    env -u SPEARKA_API_BASE -u SPEARKA_EMBED_URL \
        PATH="$TMP/path:$PATH" SNR_TEST_LOG="$TMP/log" SNR_TEST_FORBIDDEN="$TMP/forbidden" \
        SPEARKA_BIN_DIR="$TMP/bin" SPEARKA_CONFIG_DIR="$TMP/config" \
        SPEARKA_STATE_DIR="$TMP/state" SPEARKA_EMBED_MODELS_DIR="$TMP/models" \
        SPEARKA_SERVER_LLAMA_BIN="$TMP/path/llama-server" \
        bash "$ROOT/client/spearka-chat.sh" "$@" > "$TMP/out" 2>&1 < /dev/null
    if [ "$(cat "$TMP/log")" != "$*" ]; then
        echo "FAILED: '$*' reached the program as: $(cat "$TMP/log")" >&2
        FAILED=1
    fi
    if [ -s "$TMP/forbidden" ] || [ -e "$TMP/state/llama-server.log" ]; then
        echo "FAILED: '$*' started: $(cat "$TMP/forbidden")" >&2
        FAILED=1
    fi
}

check --provider snr
check --provider=snr
check --provider snr --system-file system.txt
check --provider anthropic --provider snr
check eval snr-turn --prompt-file p --output-text t

[ "$FAILED" -eq 0 ] && echo "snr launcher: ok"
exit "$FAILED"
