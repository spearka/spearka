#!/usr/bin/env bash
# Read-only preflight: do not install packages, alter services or allocate VRAM.
set -u
echo '=== SNR REDS preflight ==='
hostname
uname -sr
printf 'Logical CPU count: '; nproc
free -h | head -2
for tool in cmake c++ nvcc; do
  if command -v "$tool" >/dev/null 2>&1; then "$tool" --version | head -4
  else printf '%s: not found\n' "$tool"; fi
done
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free,utilization.gpu --format=csv
else
  echo 'nvidia-smi: not found'
fi
echo 'Reserve/confirm a permitted idle GPU before SNR CUDA execution; do not infer an exclusive reservation from a memory snapshot.'
