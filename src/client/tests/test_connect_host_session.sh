#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# spearka-connect --host-session and the container of a session, on the real
# scripts with a bridge, a tunnel-client and a launcher of fixture: no docker
# and no network. Only the test for being in a container is replaced, so that
# both sides are checked wherever this runs.

set -u
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
tmp="$(readlink -f "$(mktemp -d)")"
[ -n "$tmp" ] || exit 1
trap 'connect host stop >/dev/null 2>&1; rm -rf "$tmp"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }

src="$tmp/src"
home="$tmp/home"
mkdir -p "$src/src/include/client/bridge" "$src/client" "$src/docker" "$src/scripts/docker" \
    "$tmp/app/bin" "$tmp/bin" "$tmp/state" "$tmp/host" "$tmp/container" "$home"
: > "$src/src/include/client/bridge/chatgpt_bridge.h"
cp "$repo/docker/spearka-chat-container" "$src/docker/"
git -C "$src" init -q

grep -q '^in_container() {' "$repo/docker/spearka-connect" || fail "no in_container in spearka-connect"
sed 's/^in_container() {.*/in_container() { false; }/' "$repo/docker/spearka-connect" > "$tmp/host/spearka-connect"
sed 's/^in_container() {.*/in_container() { true; }/' "$repo/docker/spearka-connect" > "$tmp/container/spearka-connect"

# The fixtures.

printf '#!/bin/sh\necho "%s"\n' "$tmp/app" > "$src/docker/spearka-chat-source"
cat > "$tmp/app/bin/spearka-chat" <<EOF
#!/bin/bash
printf '%s\n' "\$@" > "$tmp/bridge.args"
sleep 60
EOF
cat > "$tmp/bin/tunnel-client" <<'EOF'
#!/bin/bash
while [ $# -gt 0 ]; do
    [ "$1" != --url-file ] || echo '{"mcp_url": "http://fixture"}' > "$2"
    shift
done
sleep 60
EOF
cat > "$tmp/bin/curl" <<'EOF'
#!/bin/sh
echo '{"result": {"supportedVersions": [], "tools": [{}]}}'
EOF
cat > "$src/scripts/docker/spearka" <<EOF
#!/bin/bash
printf '%s\n' "\$@" > "$tmp/launcher.args"
env > "$tmp/launcher.env"
EOF
chmod +x "$src"/docker/* "$src/scripts/docker/spearka" "$tmp"/bin/* "$tmp/app/bin/spearka-chat"

connect() {
    local side="$1"
    shift
    PATH="$tmp/bin:$PATH" HOME="$home" SPEARKA_SOURCE="$src" SPEARKA_STATE_DIR="$tmp/state" \
        SPEARKA_CONNECT_RUN="$tmp/run" SPEARKA_BRIDGE_PORT=1 SPEARKA_CONNECT_LOCAL_PROXY=1 \
        SPEARKA_BRIDGE_TOKEN=fixture bash "$tmp/$side/spearka-connect" "$@" > "$tmp/out" 2>&1
}

# given ARG: the bridge was started with it.

given() { grep -qxF -- "$1" "$tmp/bridge.args"; }

# group_runs PGID: a process of the group still runs. kill -0 also finds the
# dead ones nobody has reaped, which stay where process 1 is not an init.

group_runs() {
    local file line state pgrp _

    for file in /proc/[0-9]*/stat; do
        { read -r line < "$file"; } 2>/dev/null || continue
        read -r state _ pgrp _ <<< "${line##*) }"
        [ "$pgrp" = "$1" ] || continue

        case "$state" in
            Z|X) ;;
            *) return 0 ;;
        esac
    done

    return 1
}

# In a container without a session host it is refused, and nothing is started.

unset SPEARKA_SESSION_SOCKET
connect container start --host-session && fail "accepted without a session host"
grep -q 'spearka --host-session' "$tmp/out" || fail "no reason: $(cat "$tmp/out")"
connect host start --host-session=host.sock && fail "a relative socket was accepted"
[ ! -e "$tmp/bridge.args" ] || fail "refused, yet a bridge was started"

# On the host: the account's socket, the loopback, the mode the operator gave.

connect host start --auto --no-net-watch --host-session || fail "start: $(cat "$tmp/out")"
given "--host-session=$home/.local/state/spearka-maintenance/session/host.sock" ||
    fail "the socket is not given: $(cat "$tmp/bridge.args")"
given --spearka-arg=--auto || fail "the mode is not given"
[ "$(grep -A1 -x -- --host "$tmp/bridge.args" | tail -n 1)" = 127.0.0.1 ] || fail "not on the loopback"
given "$src/docker/spearka-chat-container" || fail "the sessions would run on the host"
grep -q 'runs nothing' "$tmp/out" || fail "the missing activation is not said: $(cat "$tmp/out")"

# The Maintenance Controller recognizes the bridge by this command line
# (src/client/maintenance/host_bridge.cpp): the two change together.

[ "$(tr '\0' '\n' < "/proc/$(cat "$tmp/run/bridge.pid")/cmdline" | head -n 8 | paste -sd ' ')" = \
    "flock -n -E 75 $tmp/state/connect/bridge.lock $tmp/app/bin/spearka-chat bridge serve" ] ||
    fail "the bridge does not hold its lock the way the controller looks for"

# A refused restart leaves the bridge up; one without the option drops the
# tool and keeps the mode.

connect host restart --host-session=host.sock && fail "a relative socket was accepted by restart"
connect host status || fail "a refused restart stopped the bridge: $(cat "$tmp/out")"
connect host restart --no-net-watch || fail "restart: $(cat "$tmp/out")"
! grep -q host-session "$tmp/bridge.args" || fail "the option was kept"
given --spearka-arg=--auto || fail "the mode was lost"

# stop ends the watcher too: one left behind would start the tunnel again.

connect host start || fail "start with the watcher: $(cat "$tmp/out")"
watcher="$(cat "$tmp/run/supervise.pid")"
group_runs "$watcher" || fail "the watcher is not recorded by its process group"
connect host stop || fail "stop: $(cat "$tmp/out")"
! group_runs "$watcher" || fail "the watcher outlives stop"

# Explicit operator-owned persistent channel. The user manager and host
# endpoint are fixtures: no service, remote grant, or network is created.
export TEST_UNIT="$tmp/dedicated-unit" TEST_UNIT_LOG="$tmp/dedicated.log"
export TEST_SOCKET="$home/.local/state/spearka-maintenance/session/host.sock"
mkdir -p "$home/.local/bin"
cat > "$home/.local/bin/spearka-session" <<'EOF'
#!/bin/bash
[ "$#" = 6 ] && [ "$1" = --socket ] && [ "$2" = "$TEST_SOCKET" ] &&
    [ "$3" = --timeout ] && [ "$4" = 2 ] && [ "$5" = -- ] &&
    [ "$6" = true ] && [ -S "$TEST_SOCKET" ] && [ ! -e "$TEST_UNIT.unready" ]
EOF
cat > "$tmp/bin/systemctl" <<'EOF'
#!/bin/bash
[ "$1" = --user ] && [ "$3" = spearka-connect-host-session.service ] || exit 1
case "$2" in
    show)
        [ "$5" = --value ] || exit 1
        case "$4" in
            --property=LoadState)
                if [ -f "$TEST_UNIT" ]; then echo loaded; else echo not-found; fi ;;
            --property=ActiveState)
                if [ -f "$TEST_UNIT" ]; then echo active; else echo inactive; fi ;;
            --property=Transient) echo yes ;;
            --property=Description)
                if [ -f "$TEST_UNIT.foreign" ]; then echo foreign; else
                    echo 'SPEARKA connect dedicated operator session host'; fi ;;
            --property=ExecStart)
                printf '{ path=%s ; argv[]=%s --auto ; ... }\n' \
                    "$HOME/.local/bin/spearka-session" "$HOME/.local/bin/spearka-session" ;;
            *) exit 1 ;;
        esac ;;
    stop)
        echo stop >> "$TEST_UNIT_LOG"
        rm -f "$TEST_UNIT" "$TEST_SOCKET" ;;
    *) exit 1 ;;
esac
EOF
cat > "$tmp/bin/systemd-run" <<'EOF'
#!/bin/bash
printf '%s\n' "$@" >> "$TEST_UNIT_LOG"
[ ! -e "$TEST_UNIT.refused" ] || exit 1
[ ! -e "$TEST_UNIT" ] || exit 1
: > "$TEST_UNIT"
mkdir -p "$(dirname "$TEST_SOCKET")"
python3 -c 'import os, socket; p=os.environ["TEST_SOCKET"]; os.chdir(os.path.dirname(p)); s=socket.socket(socket.AF_UNIX); s.bind(os.path.basename(p)); s.close()'
EOF
chmod +x "$home/.local/bin/spearka-session" "$tmp/bin/systemctl" "$tmp/bin/systemd-run"

connect host host-session-status && fail "missing service reported ready"
[ ! -e "$TEST_UNIT_LOG" ] || fail "status created a service"
SPEARKA_BRIDGE_SESSION=abc connect host host-session-start && fail "bridge session activated host"
[ ! -e "$TEST_UNIT_LOG" ] || fail "bridge session reached systemd"
connect host start --no-net-watch || fail "ordinary bridge start: $(cat "$tmp/out")"
[ ! -e "$TEST_UNIT_LOG" ] || fail "ordinary start activated a host"
: > "$TEST_UNIT.refused"
connect host restart --persistent-host-session --no-net-watch && fail "refused service accepted"
connect host status || fail "service refusal stopped a working bridge"
rm "$TEST_UNIT.refused"
: > "$TEST_UNIT"
: > "$TEST_UNIT.foreign"
connect host host-session-start && fail "foreign service adopted"
connect host host-session-stop && fail "foreign service stopped"
! grep -qx stop "$TEST_UNIT_LOG" || fail "foreign service reached stop"
rm "$TEST_UNIT" "$TEST_UNIT.foreign"
mkdir -p "$(dirname "$TEST_SOCKET")"
: > "$TEST_SOCKET"
connect host host-session-start && fail "an existing endpoint was displaced"
rm "$TEST_SOCKET"
connect host restart --persistent-host-session --no-net-watch ||
    fail "persistent restart: $(cat "$tmp/out")"
given "--host-session=$TEST_SOCKET" || fail "wrong persistent endpoint"
grep -qxF -- "--working-directory=$src" "$TEST_UNIT_LOG" || fail "unsafe dedicated workdir"
grep -qxF -- "--setenv=SPEARKA_SOURCE=$src" "$TEST_UNIT_LOG" || fail "missing dedicated checkout"
grep -qxF -- "--setenv=SPEARKA_STATE_DIR=$tmp/state" "$TEST_UNIT_LOG" || fail "missing dedicated state"
grep -qxF -- "--property=Restart=no" "$TEST_UNIT_LOG" || fail "unexpected automatic grant renewal"
before="$(wc -l < "$TEST_UNIT_LOG")"
connect host host-session-start || fail "idempotent activation: $(cat "$tmp/out")"
connect host host-session-status || fail "dedicated status: $(cat "$tmp/out")"
connect host status --persistent-host-session || fail "persistent bridge status: $(cat "$tmp/out")"
[ "$(wc -l < "$TEST_UNIT_LOG")" = "$before" ] || fail "duplicate service action"
: > "$TEST_UNIT.unready"
connect host host-session-status && fail "unresponsive endpoint reported ready"
connect host restart --persistent-host-session && fail "unresponsive endpoint accepted"
connect host status || fail "unresponsive host stopped bridge"
rm "$TEST_UNIT.unready"
connect host stop || fail "bridge stop: $(cat "$tmp/out")"
connect host start --no-net-watch || fail "bridge without host: $(cat "$tmp/out")"
connect host status --persistent-host-session && fail "a bridge without the dedicated socket passed persistent status"
connect host stop || fail "bridge stop: $(cat "$tmp/out")"
connect host host-session-status || fail "dedicated host ended with bridge"
SPEARKA_BRIDGE_SESSION=abc connect host host-session-stop && fail "bridge session revoked host"
connect host host-session-stop || fail "explicit revocation: $(cat "$tmp/out")"
connect host host-session-status && fail "revoked host reported active"
connect host host-session-stop || fail "idempotent revocation"
[ "$(grep -cx stop "$TEST_UNIT_LOG")" = 1 ] || fail "duplicate service stop"
connect host start --persistent-host-session --host-session=/other.sock && fail "conflicting socket accepted"

# From a container that has a session host, the command is run there, and what
# the container runs is stopped only once that host answers.

cat > "$tmp/bin/spearka-session" <<'EOF'
#!/bin/bash
[ ! -e "$TEST_DOWN" ] || exit 125
command="${@: -1}"
printf '%s\n' "$command" >> "$TEST_LOG"
case "$command" in
    root=*) exec sh -c "$command" ;;
    *host-session-start) [ ! -e "$TEST_UNIT.refused" ] || exit 125 ;;
esac
EOF
chmod +x "$tmp/bin/spearka-session"
export TEST_DOWN="$tmp/down" TEST_LOG="$tmp/session.log" SPEARKA_SESSION_SOCKET=/run/spearka-session/host.sock
connect container start --no-net-watch || fail "a bridge in the container: $(cat "$tmp/out")"
: > "$tmp/down"
connect container restart --host-session && fail "a host that does not answer was accepted"
connect container status || fail "the bridge was stopped for a host that does not answer"
rm "$tmp/down"
SPEARKA_LAUNCH_ROOT="$home" connect container restart --host-session &&
    fail "home launch root accepted"
grep -q 'not maintenance-safe.*nothing was stopped' "$tmp/out" ||
    fail "no isolation explanation: $(cat "$tmp/out")"
connect container status || fail "unsafe restart stopped the bridge"
export SPEARKA_LAUNCH_ROOT="$src"
: > "$TEST_UNIT.refused"
connect container restart --persistent-host-session && fail "dedicated preflight refused but restart accepted"
connect container status || fail "failed dedicated preflight stopped bridge"
rm "$TEST_UNIT.refused"
connect container restart --auto --spearka-arg "a 'b" --host-session || fail "from a container: $(cat "$tmp/out")"
connect container status && fail "the bridge of the container still runs"
printf '%s\n' '#!/bin/sh' 'printf "%s\n" "$@"' > "$src/docker/spearka-connect"
chmod +x "$src/docker/spearka-connect"
[ "$(SPEARKA_SOURCE="$src" sh -c "$(tail -n 1 "$tmp/session.log")" | paste -sd '|')" = \
    "restart|--auto|--spearka-arg|a 'b|--host-session" ] || fail "command: $(cat "$tmp/session.log")"
# The new option first performs the independent activation and forwards the
# explicit restart only after the host answers that preflight.
connect container start --no-net-watch || fail "container restart fixture"
connect container restart --persistent-host-session --no-net-watch ||
    fail "persistent forwarding: $(cat "$tmp/out")"
connect container status && fail "persistent move left the old bridge running"
grep -q 'host-session-start' "$tmp/session.log" || fail "no dedicated preflight"
[ "$(SPEARKA_SOURCE="$src" sh -c "$(tail -n 1 "$tmp/session.log")" | paste -sd '|')" = \
    "restart|--persistent-host-session|--no-net-watch" ] || fail "persistent forwarding arguments"
unset SPEARKA_SESSION_SOCKET

# A session's container: the state at its place there, the launcher's own
# options apart from the session's.

session() {
    env SPEARKA_STATE_DIR="$tmp/state" SPEARKA_BRIDGE_SESSION=abc \
        SPEARKA_RECORD_TURNS="$tmp/state/bridge/sessions/abc/turns.jsonl" \
        SPEARKA_APP_DIR=/x "$src/docker/spearka-chat-container" "$@"
}

session --auto || fail "the session's launcher failed"
[ "$(paste -sd ' ' "$tmp/launcher.args")" = "--state $tmp/state -- --auto" ] ||
    fail "launcher: $(cat "$tmp/launcher.args")"
grep -qx 'SPEARKA_RECORD_TURNS=/state/bridge/sessions/abc/turns.jsonl' "$tmp/launcher.env" ||
    fail "the recording is not where the container has the state"
grep -q '^SPEARKA_DOCKER_ARGS=.*-e SPEARKA_RECORD_TURNS -e SPEARKA_BRIDGE_SESSION' "$tmp/launcher.env" ||
    fail "the session's variables are not passed"
grep -q '^SPEARKA_DOCKER_ARGS=.*--label spearka.bridge-session=abc' "$tmp/launcher.env" ||
    fail "the container is not labelled as the one of a session"
! grep -q '^SPEARKA_APP_DIR=' "$tmp/launcher.env" || fail "the bridge's programs are given to the container"
session || fail "a session without an option failed"
[ "$(tail -n 1 "$tmp/launcher.args")" = --safe ] || fail "no option opens a shell"

echo "spearka-connect --host-session: host only, never kept, sessions in a container"
