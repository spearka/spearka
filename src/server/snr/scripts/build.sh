#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
rev=1b7fc2e968acd728a254926a97e673ce375e0942
backend="${1:-cpu}"
ggml="${2:-$PWD/deps/ggml-$rev}"
case "$backend" in cpu) cuda=OFF;; cuda) cuda=ON;; *) echo 'usage: build.sh cpu|cuda [ggml-source]'; exit 2;; esac
cmake -S . -B "build-$backend" -DCMAKE_BUILD_TYPE=Release -DGGML_SOURCE_DIR="$ggml" -DSNR_CUDA="$cuda"
cmake --build "build-$backend" --parallel "${SNR_JOBS:-4}"
ctest --test-dir "build-$backend" --output-on-failure
