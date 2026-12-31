#!/bin/bash
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# Build the pinned CPU tokenizer, GGUF and GGML libraries used by native SNR
# and native embeddings. No HTTP inference server or executable is built.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${SPEARKA_RUNTIME_MANIFEST:-$HERE/../runtime/manifest.json}"
SRC="$(realpath -m "${1:?usage: build-snr-dependencies.sh SOURCE_DIR}")"
REV="$(jq -er '.llama_cpp.revision' "$MANIFEST")"
URL="$(jq -er '.llama_cpp.repository' "$MANIFEST")"
BUILD="$SRC/build"
MARKER="$BUILD/spearka-native-revision"
if [ -r "$MARKER" ] && [ "$(cat "$MARKER")" = "$REV" ] &&
   [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" = "$REV" ] &&
   [ -r "$BUILD/bin/libllama.so" ] && [ -r "$BUILD/bin/libllama-common.so" ] &&
   [ -r "$BUILD/bin/libggml-cpu.so" ]; then
    printf '%s\n' "$SRC"
    exit 0
fi
[ -d "$SRC/.git" ] || git clone -q "$URL" "$SRC" >&2
git -C "$SRC" fetch -q origin "$REV" >&2
git -C "$SRC" checkout -q --detach "$REV" >&2
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_CUDA=OFF \
    -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF >&2
cmake --build "$BUILD" --target llama llama-common -j"${SPEARKA_SNR_BUILD_JOBS:-4}" >&2
printf '%s\n' "$REV" > "$MARKER"
printf '%s\n' "$SRC"
