#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# The entrypoint reports a selection. Only verification can trust one.
set -eu
chat="$1"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export SPEARKA_APP_DIR="$2/client" SPEARKA_STANDARDS_ROOT="$tmp/store"
export SPEARKA_STATE_DIR="$tmp/state" SPEARKA_CONFIG_DIR="$tmp/config"
mkdir -p "$tmp/state" "$tmp/config" "$tmp/store"
check() { "$chat" standard check "$@"; }

[[ "$(check --startup)" == "standards: none in this image"* ]]
mkdir -p "$tmp/store/FIXTURE/1"
echo '{}' > "$tmp/store/FIXTURE/1/manifest.json"
# A first binding must still reject invalid canonical data.
[[ "$(check --startup)" == *"could not be bound"* ]]
binding="$tmp/store/.active-binding.json"
[ ! -e "$binding" ]
echo '{"active":{"standard_id":"FIXTURE","revision":"1"}}' > "$binding"
cp "$binding" "$tmp/before"
[[ "$(check --startup)" == "standards: 1 configured,"* ]]
[[ "$(check)" == *"could not be bound"* ]]
cmp "$binding" "$tmp/before"
