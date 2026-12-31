#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# Package the native CPU client with the exact llama revision of the image.
# The native RAG encoder uses the same shared libraries. No model is copied.

set -euo pipefail
llama="${1:?pinned llama.cpp checkout}"
source="${2:?SPEARKA source}"
out="${3:?package output}"
manifest="${4:?runtime manifest}"
root=/opt/spearka/snr/pinned
build=/snr-client-build
jobs="${SPEARKA_SNR_BUILD_JOBS:-4}"
common="${SPEARKA_SNR_COMMON_LIBRARY:-/build/src/common/libspearkacommon.a}"

revision="$(jq -er '.llama_cpp.revision' "$manifest")"
[ "$(git -C "$llama" rev-parse HEAD)" = "$revision" ]
mkdir -p "$root"
git -C "$llama" archive HEAD | tar -xf - -C "$root"

cmake -S "$root" -B "$root/build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_CUDA=OFF \
    -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF
cmake --build "$root/build" --target llama llama-common -j"$jobs"

test -f "$common"
cmake -S "$source/src/client/snr" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DSNR_TOKENIZER_ROOT="$root" \
    -DSNR_STANDALONE_BIN_DIR="$build/bin" \
    -DSNR_COMMON_LIBRARY="$common"
cmake --build "$build" --target snr-generate-client spearka-embed-native -j"$jobs"

install -D -m 0755 "$build/bin/snr-generate-client" \
    "$out/opt/spearka/snr/bin/snr-generate-client"
install -D -m 0755 "$build/bin/spearka-embed-native" \
    "$out/opt/spearka/snr/bin/spearka-embed-native"
install -D -m 0644 "$source/src/client/snr/snr_ssh.py" \
    "$out/opt/spearka/snr/snr_ssh.py"
mkdir -p "$out$root/build/bin"
cp -a "$root/build/bin/"libllama*.so* "$root/build/bin/"libggml*.so* \
    "$out$root/build/bin/"
printf '%s\n' "$revision" > "$out/opt/spearka/snr/llama-revision"

# The client has an absolute RPATH at the same path used in the image.
# Verify its dependency closure before the package leaves the build stage.
ldd "$out/opt/spearka/snr/bin/snr-generate-client" > "$build/ldd.log"
cat "$build/ldd.log"
! grep -q 'not found' "$build/ldd.log"
for lib in llama llama-common ggml-base ggml-cpu; do
    grep -Eq "lib$lib\\.so[^ ]* => $root/build/bin/" "$build/ldd.log"
done

ldd "$out/opt/spearka/snr/bin/spearka-embed-native" > "$build/embed-ldd.log"
! grep -q "not found" "$build/embed-ldd.log"
