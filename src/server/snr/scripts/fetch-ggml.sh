#!/usr/bin/env bash
set -euo pipefail
rev=1b7fc2e968acd728a254926a97e673ce375e0942
sum=599f23a93a771419598462322a404708e2d41a243600f31dca6fd79bb43d7c5a
dest="${1:-deps}"
mkdir -p "$dest"
if [[ -e "$dest/ggml-$rev" ]]; then
  echo "Destination exists; use a fresh directory or explicitly verify the existing checkout." >&2
  exit 1
fi
archive="$(mktemp "$dest/ggml-$rev.XXXXXX.tar.gz")"
trap 'rm -f -- "$archive"' EXIT
curl -fL --retry 2 --connect-timeout 15 -o "$archive" "https://github.com/ggml-org/ggml/archive/$rev.tar.gz"
printf '%s  %s\n' "$sum" "$archive" | sha256sum -c -
tar -xzf "$archive" -C "$dest"
printf 'GGML source: %s/ggml-%s\n' "$dest" "$rev"
