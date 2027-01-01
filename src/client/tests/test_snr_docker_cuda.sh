#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# Check Docker placement without using a GPU or starting a container.
set -euo pipefail

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
STATE="$tmp/state"
SOURCE=""
IMAGE=fixture
for name in ${!SPEARKA_SNR_@}; do unset "$name"; done
for fn in snr_container_path snr_cuda_probe snr_args; do
    eval "$(sed -n "/^$fn() {/,/^}/p" "$1/scripts/docker/spearka")"
    declare -F "$fn" >/dev/null
done

die() { echo "$*" >&2; exit 1; }
has() { printf '%s\n' "${BACKEND[@]}" | grep -Fx -- "$1" >/dev/null; }

mkdir -p "$STATE/bin" "$tmp/outside"
touch "$STATE/bin/cpu" "$STATE/bin/cuda"
chmod 700 "$STATE/bin/cuda"
SPEARKA_SNR_CLIENT="$STATE/bin/cpu"
SPEARKA_SNR_CUDA_CLIENT="$STATE/bin/cuda"
SPEARKA_SNR_BACKEND=auto
SPEARKA_SNR_HEAD_BACKEND=auto
SPEARKA_SNR_HEAD_DEVICE=3
SPEARKA_SNR_HC_CUDA=1
SPEARKA_SNR_HEAD_MEMORY_LIMIT=2048

# Never let a companion library directory escape an existing bind.
ln -s "$tmp/outside" "$STATE/bin/lib"
docker() { die 'unexpected Docker access'; }
if snr_cuda_probe "$SPEARKA_SNR_CUDA_CLIENT"; then die 'accepted outside lib'; fi

# The device belongs to docker run, never to the environment used by exec.
snr_cuda_probe() {
    [ "$1" = "$STATE/bin/cuda" ] || die 'wrong companion'
    [ "$SPEARKA_SNR_HEAD_DEVICE" = 3 ] || die 'lost host device'
    SNR_DEVICES=(--device=/dev/nvidia3:rw)
}
snr_args
has SPEARKA_SNR_CLIENT=/state/bin/cuda
has SPEARKA_SNR_HEAD_DEVICE=0
has SPEARKA_SNR_HC_CUDA=1
has SPEARKA_SNR_BACKEND=auto
[ "${SNR_DEVICES[*]}" = --device=/dev/nvidia3:rw ]
[[ "${BACKEND[*]}" != *--device=* ]]

# Failed probe must discard CUDA-only flags and keep the remote preference.
snr_cuda_probe() { return 1; }
snr_args 2>"$tmp/stderr"
has SPEARKA_SNR_CLIENT=/state/bin/cpu
has SPEARKA_SNR_HEAD_BACKEND=cpu
has SPEARKA_SNR_HC_CUDA=0
has SPEARKA_SNR_BACKEND=auto
[[ "${BACKEND[*]}" != *HEAD_DEVICE=* && "${BACKEND[*]}" != *HEAD_MEMORY_LIMIT=* ]]
[ "${#SNR_DEVICES[@]}" = 0 ]
[ "$SPEARKA_SNR_HEAD_BACKEND" = auto ]
[ "$SPEARKA_SNR_HEAD_DEVICE" = 3 ]
grep -q 'CPU client' "$tmp/stderr"

SPEARKA_SNR_HEAD_BACKEND=cuda
if ( snr_args ) 2>"$tmp/strict"; then die 'strict CUDA silently fell back'; fi
grep -q 'unavailable' "$tmp/strict"
