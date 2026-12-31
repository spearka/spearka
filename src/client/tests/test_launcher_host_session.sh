#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# The launcher's --host-session, on its own code with a session host of
# fixture: no docker. The real host refuses to run in a container, where this
# test runs too.

set -u
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
launcher="$repo/scripts/docker/spearka"
tmp="$(readlink -f "$(mktemp -d)")"
trap 'rm -rf "$tmp"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }

# The launcher's functions, then what it would give docker.

{
    cat <<'BODY'
set -eu
die() { echo "REFUSED: $*"; exit 1; }
BINDS=()
[ -z "${TEST_BIND:-}" ] || BINDS+=(-v "$TEST_BIND:/fixture")
ENVS=()
STATE=/a/state
SOURCE=/a/checkout
BODY
    sed -n '/^add_exit_cleanup() {$/,/^}$/p' "$launcher"
    sed -n '/^HOST_SESSION_DIR=""$/,/^start_host_session$/p' "$launcher"
    cat <<'BODY'
echo "BINDS ${BINDS[*]}"
echo "ENVS ${ENVS[*]}"
echo "PID $HOST_SESSION_PID"
echo "DIR $HOST_SESSION_DIR"
[ -z "$HOST_SESSION_DIR" ] || stat -c 'MODE %a' "$HOST_SESSION_DIR" "${HOST_SESSION_DIR%/*}"
BODY
} > "$tmp/run.sh"
grep -q '^start_host_session$' "$tmp/run.sh" || fail "no start_host_session in the launcher"

home="$tmp/home"
mkdir -p "$home/.local/bin"

run_launcher() {
    HOST_SESSION="$1" HOME="$home" PATH=/usr/bin:/bin bash "$tmp/run.sh" > "$tmp/out" 2>&1
}

value() { sed -n "s/^$1 //p" "$tmp/out"; }

# Off: nothing is started, mounted or made.

run_launcher 0 || fail "a run without the option failed: $(cat "$tmp/out")"
[ -z "$(value BINDS)$(value ENVS)$(value PID)$(value DIR)" ] || fail "off, yet: $(cat "$tmp/out")"
[ ! -e "$home/.local/state" ] || fail "off, yet a directory was made"

# A session the bridge drives has none, whatever the configuration says.

SPEARKA_BRIDGE_SESSION=abc run_launcher 1 || fail "a bridge session failed: $(cat "$tmp/out")"
[ -z "$(value BINDS)$(value PID)" ] || fail "a bridge session was given a host: $(cat "$tmp/out")"

# A home or controller-state bind is refused before a host is created.
TEST_BIND="$home" run_launcher 1 && fail "home bind accepted"
grep -q 'REFUSED:.*exposes maintenance-controller' "$tmp/out" ||
    fail "no explanation: $(cat "$tmp/out")"
[ ! -e "$home/.local/state" ] || fail "unsafe bind created host state"
mkdir -p "$home/.local/state/spearka-maintenance"
TEST_BIND="$home/.local/state/spearka-maintenance" run_launcher 1 &&
    fail "maintenance-state bind accepted"
grep -q 'REFUSED:.*exposes maintenance-controller' "$tmp/out" || fail "state bind not checked"
ln -s "$home" "$tmp/home-alias"
TEST_BIND="$tmp/home-alias" run_launcher 1 && fail "symlink to home accepted"
grep -q 'REFUSED:.*exposes maintenance-controller' "$tmp/out" || fail "symlink not checked"

# Derive the working-directory selection from the real launcher, without Docker.
mkdir -p "$tmp/checkout"
(
    cd "$home" || exit 1
    HOME="$home" SOURCE="$tmp/checkout" SOURCE_AT=/opt/llm/spearka HOST_SESSION=1
    CORPUS= TREE= PROJECT_TREE= PROJECT_PRIVATE= REGISTRY= HOST_SESSION_LAUNCH_ROOT=
    BINDS=(-v "$SOURCE:$SOURCE_AT")
    eval "$(sed -n '/^# Where the work happens:/,/^# The cross compilers/{ /^# The cross compilers/d; p; }' "$launcher")"
    [ "$WORKDIR" = "$SOURCE_AT" ] && [ "$LAUNCH_ROOT" = "$SOURCE_AT" ] &&
        [ "$HOST_SESSION_LAUNCH_ROOT" = "$SOURCE" ] && [ "${#BINDS[@]}" = 2 ]
) || fail "home supervision must use only the checkout work tree"

# On, without the program: refused, and the message says what installs it.

run_launcher 1 && fail "a missing program was accepted"
grep -q 'REFUSED:.*install-maintenance.sh' "$tmp/out" || fail "no advice: $(cat "$tmp/out")"

# On: a private directory, mounted read-only, and a host that ends with the run.

cat > "$home/.local/bin/spearka-session" <<'EOS'
#!/bin/bash
echo "$*" > "$HOME/arguments"
echo "$SPEARKA_STATE_DIR $SPEARKA_SOURCE $SPEARKA_SESSION_SOCKET" > "$HOME/environment"
echo "listening on $3/host.sock"
exec sleep 60
EOS
chmod +x "$home/.local/bin/spearka-session"
run_launcher 1 || fail "the host was not started: $(cat "$tmp/out")"
dir="$(value DIR)"
[ "$(cat "$home/arguments")" = "--auto --container $dir" ] || fail "arguments: $(cat "$home/arguments")"
[ "$(cat "$home/environment")" = "/a/state /a/checkout $dir/host.sock" ] ||
    fail "environment of the host: $(cat "$home/environment")"
[ "$(value BINDS)" = "--mount type=bind,source=$dir,target=/run/spearka-session,readonly" ] ||
    fail "mounts: $(value BINDS)"
[ "$(value ENVS)" = "-e SPEARKA_SESSION_SOCKET=/run/spearka-session/host.sock" ] || fail "environment: $(value ENVS)"
[ "$(value MODE | sort -u)" = 700 ] || fail "modes: $(value MODE)"
case "$dir" in
    "$home/.local/state/spearka-maintenance"*) fail "the protected state is mounted" ;;
esac
! kill -0 "$(value PID)" 2>/dev/null || fail "the host outlives the run"
[ ! -e "$dir" ] || fail "the directory outlives the run"

# A host that does not start ends the run, with its reason.

printf '#!/bin/sh\necho deliberate refusal\nexit 1\n' > "$home/.local/bin/spearka-session"
run_launcher 1 && fail "a host that did not start was accepted"
grep -q 'REFUSED:.*deliberate refusal' "$tmp/out" || fail "no reason: $(cat "$tmp/out")"
[ -z "$(ls -A "$home/.local/state/spearka-sessions")" ] || fail "a directory is left"

echo "launcher --host-session: off by default, private, read-only, ends with the run"
