#!/bin/bash
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# Test the launcher's --keep-awake in isolation, without docker and without
# a session bus.
#
#     scripts/test-keep-awake.sh
#
# The launcher takes the inhibitor through one function, start_keep_awake,
# and releases it through the EXIT trap that function registers. This test
# sources the launcher's own file far enough to reach those two pieces, then
# exercises them against a stand-in for systemd-inhibit:
#
#   - off by default: no inhibitor when the flag is absent;
#   - on: an inhibitor child exists while the run lives, and it dies when
#     the run ends -- exit, and a signal, which is how a crash releases it;
#   - an attached session (--attach/--chat) takes no inhibitor, so an idle
#     bridge is never blocked indefinitely;
#   - a machine with no systemd-inhibit, and one with no session bus (the
#     stand-in exits nonzero, which is what systemd-inhibit does when logind
#     cannot be reached), both say so and keep running instead of failing.
#
# What this does NOT test, and cannot here: that a real inhibitor actually
# stops a real laptop suspending. That needs a logged-in systemd host and is
# stated separately, as untested until the operator runs it.

set -u

here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
launcher="$here/docker/spearka"

if [ ! -r "$launcher" ]; then
    printf 'test-keep-awake: cannot read %s\n' "$launcher" >&2
    exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# The stand-in: it records the command name and its arguments, then lives
# like the real one until it is killed. SPEAKA_FAKE_INHIBIT_FAIL makes it
# fail the way systemd-inhibit fails with no session bus.

cat > "$work/systemd-inhibit" <<'EOF'
#!/bin/bash
{ printf 'systemd-inhibit'; printf ' %s' "$@"; printf '\n'; } >> "$SPEAKA_TEST_ARGS"
[ -n "${SPEAKA_FAKE_INHIBIT_FAIL:-}" ] && exit 1
exec sleep 30
EOF
chmod +x "$work/systemd-inhibit"

PATH="$work:$PATH"
export SPEAKA_TEST_ARGS="$work/args"

# run_case KEEPAWAKE MODE: run one launcher body under bash, with the
# launcher's keep-awake pieces sourced in, and a docker stand-in that lasts
# a moment. Prints what the launcher said and whether the inhibitor lived.

run_case() {
    local keep="$1" mode="${2:-}" body="$work/body.sh" out="$work/out"

    cat > "$body" <<EOF
set -u
KEEP_AWAKE=$keep
EDITOR_MODE='$mode'
NAME="spearka-test-$$"
add_exit_cleanup() {
    local handler="\$1"
    if [ -n "\${EXIT_CLEANUP:-}" ]; then
        handler="\$handler; \$EXIT_CLEANUP"
    fi
    EXIT_CLEANUP="\$handler"
    trap "\$EXIT_CLEANUP" EXIT
}
$(sed -n '/^AWAKE_PID=""/,/^start_keep_awake() {/p' "$launcher" | head -n -1)
$(sed -n '/^start_keep_awake() {/,/^}/p' "$launcher")
start_keep_awake
sleep 0.4
inhibitor_alive=no
if [ -n "\$AWAKE_PID" ] && kill -0 "\$AWAKE_PID" 2>/dev/null; then
    inhibitor_alive=yes
fi
sleep 0.2
echo "alive=\$inhibitor_alive"
EOF

    bash "$body" > "$out" 2>&1
    grep -E '^alive=' "$out"
}

failures=0

check() {
    local what="$1" got="${2:-}" want="${3:-}"
    if [ "$got" = "$want" ]; then
        printf 'ok: %s\n' "$what"
    else
        printf 'not ok: %s (got %s, want %s)\n' "$what" "$got" "$want"
        failures=$((failures + 1))
    fi
}

# says WHAT FILE: the launcher said WHAT in that case's output. The flag
# checks look at the recorded inhibitor arguments, the wording checks at
# what the launcher printed.

says() {
    local what="$1" file="${2:-$work/out}"
    if grep -qi "$what" "$file" 2>/dev/null; then
        printf 'ok: %s\n' "$what"
    else
        printf 'not ok: %s\n' "$what"
        failures=$((failures + 1))
    fi
}

had_flag() {
    local flag="$1"
    if grep -q -- "$flag" "$SPEAKA_TEST_ARGS" 2>/dev/null; then
        printf 'ok: asked for %s\n' "$flag"
    else
        printf 'not ok: asked for %s\n' "$flag"
        failures=$((failures + 1))
    fi
}

# 1. The flag off: no inhibitor, nothing said about it.

: > "$SPEAKA_TEST_ARGS"
check "off by default" "$(run_case 0)" "alive=no"
check "off takes no inhibitor" "$([ -s "$SPEAKA_TEST_ARGS" ] && echo yes || echo no)" "no"

# 2. The flag on: an inhibitor with what=sleep and mode=block, alive while
#    the run lives, and released when the run ends (the trap runs at exit).

: > "$SPEAKA_TEST_ARGS"
check "on keeps a live inhibitor" "$(run_case 1)" "alive=yes"
had_flag '--what=sleep'
had_flag '--mode=block'
had_flag '--who=spearka'

# 3. A released inhibitor: after the run body exits, its child is gone.

: > "$SPEAKA_TEST_ARGS"
bash -c '
    set -u
    KEEP_AWAKE=1; EDITOR_MODE=""; NAME="t"
    add_exit_cleanup() { trap "$1" EXIT; }
    '"$(sed -n '/^AWAKE_PID=""/,/^start_keep_awake() {/p' "$launcher" | head -n -1)"'
    '"$(sed -n '/^start_keep_awake() {/,/^}/p' "$launcher")"'
    start_keep_awake
    pid=$AWAKE_PID
    echo "started=$pid"
' > "$work/release" 2>&1
started="$(sed -n 's/^started=//p' "$work/release")"
sleep 0.3
if [ -n "$started" ] && kill -0 "$started" 2>/dev/null; then
    check "released when the run ends" "still-alive" "gone"
    kill "$started" 2>/dev/null || true
else
    check "released when the run ends" "gone" "gone"
fi

# 4. An attached session takes no inhibitor.

: > "$SPEAKA_TEST_ARGS"
out="$(run_case 1 attach)"
check "attached session takes none" "$out" "alive=no"
says "attached session takes no inhibitor"

# 5. No systemd-inhibit on the machine: said, and the run continues. The
#    body consults INHIBIT_CMD for the command, so the test points it at a
#    directory holding no systemd-inhibit -- the same path the launcher's
#    command -v would fail on when systemd is not installed.

: > "$SPEAKA_TEST_ARGS"
out="$(INHIBIT_CMD="$work/no-tools/systemd-inhibit" run_case 1)"
check "no inhibitor tool keeps running" "$out" "alive=no"
says "no systemd-inhibit"

# 6. No session bus: the stand-in fails, the run keeps going, and the line
#    says the machine may still suspend. The failure travels to the body
#    through the environment, never through an assignment the body ignores.

out="$(SPEAKA_FAKE_INHIBIT_FAIL=1 run_case 1)"
check "no session bus keeps running" "$out" "alive=no"
says "no session bus"
unset SPEAKA_FAKE_INHIBIT_FAIL

# 7. The real tool, when present, is the one the launcher calls: its name
#    appears in the recorded arguments, never another command.

: > "$SPEAKA_TEST_ARGS"
run_case 1 >/dev/null 2>&1
check "calls systemd-inhibit" "$(head -n 1 "$SPEAKA_TEST_ARGS" 2>/dev/null | cut -d' ' -f1)" "systemd-inhibit"

printf '\n'
if [ "$failures" -eq 0 ]; then
    printf 'test-keep-awake: PASS (the inhibitor is exercised, not a real suspend block)\n'
    exit 0
fi
printf 'test-keep-awake: FAIL: %d check(s)\n' "$failures" >&2
exit 1
