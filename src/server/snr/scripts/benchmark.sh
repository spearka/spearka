#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
backend="${1:-cpu}"
port="${SNR_PORT:-39127}"
rounds="${SNR_ROUNDS:-100}"
case "$backend" in cpu|cuda) ;; *) echo 'usage: benchmark.sh cpu|cuda'; exit 2;; esac
if [[ "$backend" == cuda && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo 'Set CUDA_VISIBLE_DEVICES to an approved reserved device explicitly.' >&2; exit 2
fi
log="$(mktemp)"
trap 'rm -f -- "$log"' EXIT
"./build-$backend/snr-server" --backend "$backend" --port "$port" --device 0 >"$log" 2>&1 &
pid=$!
cleanup() { kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; cat "$log"; rm -f -- "$log"; }
trap cleanup EXIT
for i in $(seq 1 100); do
  if grep -q 'listening=' "$log"; then break; fi
  if ! kill -0 "$pid" 2>/dev/null; then echo 'server initialization failed' >&2; exit 1; fi
  sleep 0.1
done
if ! grep -q 'listening=' "$log"; then echo 'server did not start' >&2; exit 1; fi
"./build-$backend/snr-client" --port "$port" --rounds "$rounds"
