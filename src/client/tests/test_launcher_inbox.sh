#!/bin/bash
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# The launcher's opt-in proposal inbox: absent means no channel, an opt-in
# binds only the one dedicated private directory, every inconsistency is a
# refusal, and no protected state, credential or executable is exposed.
#
# The launcher is never run: bash -n checks its syntax, and a harness loads
# its maintenance_inbox function with die, flush_notices and notice stubbed,
# over fixture HOMEs. No docker, no container, no mount.

set -u
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
script="$repo/scripts/docker/spearka"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }

[ -f "$script" ] || fail "the launcher is missing: $script"

# The launcher keeps its syntax checked on its own.

bash -n "$script" || fail "the launcher does not pass bash -n"

# ── the fixture harness ───────────────────────────────────────────────────
# harness CASE: the real launcher's maintenance_inbox, loaded into a harness
# that stubs the launcher's own helpers, run in a fixture HOME. It prints the
# mounts and the environment it would give docker, or stops on the refusal.

harness="$tmp/harness.sh"
{
    printf '%s\n' '#!/bin/bash' 'set -u'
    printf '%s\n' 'die() { echo "spearka: $*" >&2; echo "REFUSED: $*"; exit 1; }'
    printf '%s\n' 'flush_notices() { :; }'
    printf '%s\n' 'notice() { :; }'
    printf '%s\n' 'BINDS=()'
    printf '%s\n' 'ENVS=()'
    # The function itself, taken from the launcher and nothing else.
    sed -n '/^maintenance_inbox() {$/,/^}$/p' "$script"
    printf '%s\n' 'maintenance_inbox'
    printf '%s\n' 'if [ ${#BINDS[@]} -gt 0 ]; then for bind in "${BINDS[@]}"; do echo "BIND $bind"; done; fi'
    printf '%s\n' 'if [ ${#ENVS[@]} -gt 0 ]; then for env in "${ENVS[@]}"; do echo "ENV $env"; done; fi'
    printf '%s\n' 'exit 0'
} > "$harness"

run_case() {
    local name="$1"
    local home="$tmp/home-$name"
    mkdir -p "$home"
    ( cd "$home" && HOME="$home" bash "$harness" 2>&1 )
}

# A case that must refuse: the harness stops on die, its status is non-zero.

refused() {
    local name="$1" pattern="$2" out status

    out="$(run_case "$name")"
    status=$?
    [ $status -ne 0 ] || fail "case '$name' must be refused: $out"
    printf '%s\n' "$out" | grep -q "REFUSED:.*$pattern" ||
        fail "the refusal of '$name' must say '$pattern': $out"
}

# ── the fixture directories ───────────────────────────────────────────────

fixture() {
    local name="$1"
    mkdir -p "$tmp/home-$name/.local/state/spearka-maintenance"
    mkdir -p "$tmp/home-$name/.local/state/spearka-proposals"
    chmod 700 "$tmp/home-$name/.local/state/spearka-maintenance"
    chmod 700 "$tmp/home-$name/.local/state/spearka-proposals"
}

# ── positive: the opt-in is there, consistent, private ────────────────────

fixture positive
printf '%s\n' "$tmp/home-positive/.local/state/spearka-proposals" \
    > "$tmp/home-positive/.local/state/spearka-maintenance/inbox-config"
chmod 600 "$tmp/home-positive/.local/state/spearka-maintenance/inbox-config"

out="$(run_case positive)" || fail "a consistent opt-in must succeed: $out"
printf '%s\n' "$out" | grep -qx -- \
    "BIND type=bind,source=$tmp/home-positive/.local/state/spearka-proposals,target=/run/spearka-maintenance-inbox" ||
    fail "the opt-in must bind only the dedicated directory: $out"
printf '%s\n' "$out" | grep -qx -- "BIND --mount" ||
    fail "the opt-in must use the mount form: $out"
printf '%s\n' "$out" | grep -qx -- "ENV -e" ||
    fail "the opt-in must pass the environment by name: $out"
printf '%s\n' "$out" | grep -qx -- "ENV SPEARKA_PROPOSAL_INBOX=/run/spearka-maintenance-inbox" ||
    fail "the opt-in must set SPEARKA_PROPOSAL_INBOX to the container path: $out"

# The protected state, its parent, the home and the rest of the launcher's
# mounts are not carried by the channel.

printf '%s\n' "$out" | grep -q 'spearka-maintenance/' &&
    fail "the channel must not expose the protected state: $out"
printf '%s\n' "$out" | grep -qE 'credentials|id_rsa|\.ssh|/opt/spearka/bin|inbox-config' &&
    fail "the channel must expose neither credentials nor executables: $out"

# ── absent: no configuration means no channel ─────────────────────────────

out="$(run_case absent)" || fail "no configuration must succeed without a channel: $out"
[ -z "$out" ] || fail "no configuration must expose nothing: $out"

# ── negative: the configuration names another directory ───────────────────

fixture elsewhere
printf '%s\n' "/somewhere/else" \
    > "$tmp/home-elsewhere/.local/state/spearka-maintenance/inbox-config"
chmod 600 "$tmp/home-elsewhere/.local/state/spearka-maintenance/inbox-config"

refused elsewhere 'dedicated directory'

# ── negative: the configuration is not a private regular file ─────────────

fixture loose
printf '%s\n' "$tmp/home-loose/.local/state/spearka-proposals" \
    > "$tmp/home-loose/.local/state/spearka-maintenance/inbox-config"
chmod 644 "$tmp/home-loose/.local/state/spearka-maintenance/inbox-config"

refused loose 'mode 600'

# ── negative: the dedicated directory is missing ──────────────────────────

mkdir -p "$tmp/home-missing/.local/state/spearka-maintenance"
chmod 700 "$tmp/home-missing/.local/state/spearka-maintenance"
printf '%s\n' "$tmp/home-missing/.local/state/spearka-proposals" \
    > "$tmp/home-missing/.local/state/spearka-maintenance/inbox-config"
chmod 600 "$tmp/home-missing/.local/state/spearka-maintenance/inbox-config"

refused missing 'missing'

# ── negative: the dedicated directory is not private ──────────────────────

fixture open
printf '%s\n' "$tmp/home-open/.local/state/spearka-proposals" \
    > "$tmp/home-open/.local/state/spearka-maintenance/inbox-config"
chmod 600 "$tmp/home-open/.local/state/spearka-maintenance/inbox-config"
chmod 755 "$tmp/home-open/.local/state/spearka-proposals"

refused open 'mode 700'

# ── negative: the configuration is a link ─────────────────────────────────

fixture linked
printf '%s\n' "$tmp/home-linked/.local/state/spearka-proposals" \
    > "$tmp/home-linked/.local/state/spearka-maintenance/target"
chmod 600 "$tmp/home-linked/.local/state/spearka-maintenance/target"
ln -s "$tmp/home-linked/.local/state/spearka-maintenance/target" \
    "$tmp/home-linked/.local/state/spearka-maintenance/inbox-config"

refused linked 'link'

# ── the opt-in is applied after the arrays it fills are initialized ───────

calls="$(grep -c '^maintenance_inbox$' "$script")"
[ "$calls" -eq 1 ] || fail "maintenance_inbox must be called once: $calls"

envs_line="$(grep -n '^ENVS=()' "$script" | cut -d: -f1)"
binds_line="$(grep -n '^BINDS=()' "$script" | cut -d: -f1)"
call_line="$(grep -n '^maintenance_inbox$' "$script" | cut -d: -f1)"
[ "$envs_line" -lt "$call_line" ] ||
    fail "ENVS must be initialized before maintenance_inbox is called"
[ "$binds_line" -lt "$call_line" ] ||
    fail "BINDS must be initialized before maintenance_inbox is called"

# ── negative: the configuration names a relative path ─────────────────────

fixture relative
printf '%s\n' "some/relative/path" \
    > "$tmp/home-relative/.local/state/spearka-maintenance/inbox-config"
chmod 600 "$tmp/home-relative/.local/state/spearka-maintenance/inbox-config"

refused relative 'absolute path'

echo "launcher inbox: opt-in, absent, and refusals checked"