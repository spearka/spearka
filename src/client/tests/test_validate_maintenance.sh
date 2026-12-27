#!/bin/bash
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# The standalone maintenance validator: every verdict it can give, and that
# a PASS is only ever the standalone component's own.
#
# Run from the CMake test suite; it takes the path of the checkout.

set -u
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
script="$repo/scripts/validate-maintenance.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }

[ -x "$script" ] || fail "the validator is not executable: $script"

# A copy of the validator that builds a component named by its first
# argument, so the failure and skip paths are exercised on the real script
# and not on a re-implementation of it.

fake="$tmp/validator.sh"
{
    printf '%s\n' '#!/bin/bash'
    printf 'component="%s"\n' "$tmp/component"
    sed 's|^component="\$repo/src/client/maintenance"$|component="$SPEARKA_TEST_COMPONENT"|' "$script"
} > "$fake"
chmod +x "$fake"

# ── PASS: the real component, in a scope of its own ───────────────────────
# The build directory the validator makes under build/ is ignored by git;
# this check leaves it to the validator's own --keep or cleanup.

out="$tmp/pass.log"
"$script" >"$out" 2>&1
status=$?
[ "$status" -eq 0 ] || fail "a healthy component must pass, got $status: $(tail -n 3 "$out")"
grep -q '^validate-maintenance: PASS:' "$out" || fail "no PASS verdict: $(tail -n 3 "$out")"
grep -q 'not a full-harness validation' "$out" ||
    fail "the verdict must say what it is not: $(tail -n 3 "$out")"

# ── FAIL: a component that does not configure ─────────────────────────────

mkdir -p "$tmp/component"
printf 'message(FATAL_ERROR "deliberate configure failure")\n' > "$tmp/component/CMakeLists.txt"
out="$tmp/fail.log"
SPEARKA_TEST_COMPONENT="$tmp/component" "$fake" >"$out" 2>&1
status=$?
[ "$status" -ne 0 ] || fail "a component that does not configure must not pass"
grep -q '^validate-maintenance: FAIL: step .configure. exited' "$out" ||
    fail "the failure must name its step and status: $(tail -n 3 "$out")"
grep -q 'deliberate configure failure' "$out" ||
    fail "the failure must carry the component's own words: $(tail -n 3 "$out")"

# A run stops at the step that failed: no test is run on a component that
# did not build, and the run is not repeated.

grep -c '^validate-maintenance: step: test$' "$out" | grep -q '^0$' ||
    fail "a failed configure must not reach the test step"

# ── FAIL: a timeout ends the run with the step's status ───────────────────

printf 'project(t)\nenable_testing()\nadd_test(NAME slow COMMAND sleep 30)\n' > "$tmp/component/CMakeLists.txt"
out="$tmp/timeout.log"
SPEARKA_VALIDATE_TIMEOUT=2 SPEARKA_TEST_COMPONENT="$tmp/component" "$fake" >"$out" 2>&1
status=$?
[ "$status" -ne 0 ] || fail "a step over its timeout must not pass"
grep -q '^validate-maintenance: FAIL: step .test. exited 124' "$out" ||
    fail "the timeout must be reported as the step's status: $(tail -n 3 "$out")"

# ── SKIP: a toolchain that is not there ───────────────────────────────────

mkdir -p "$tmp/bin"
for tool in bash cat command date dirname grep ln mktemp mkdir printf readlink rm rmdir sed tail timeout; do
    path="$(command -v "$tool" 2>/dev/null)" && ln -sf "$path" "$tmp/bin/$tool"
done
# cmake, ctest, cc and c++ are deliberately absent from this PATH.

out="$tmp/skip.log"
env -i PATH="$tmp/bin" HOME="$tmp" "$script" >"$out" 2>&1
status=$?
[ "$status" -ne 0 ] || fail "a missing toolchain must not pass"
grep -q '^validate-maintenance: SKIP:' "$out" || fail "no SKIP verdict: $(tail -n 3 "$out")"
grep -q 'cmake' "$out" || fail "the SKIP must name what is missing: $(tail -n 3 "$out")"

# ── an unknown option is refused, not guessed ─────────────────────────────

out="$tmp/option.log"
"$script" --nonsense >"$out" 2>&1
status=$?
[ "$status" -ne 0 ] || fail "an unknown option must be refused"
grep -q 'SKIP: unknown option' "$out" || fail "the refusal must say why: $(tail -n 3 "$out")"

# ── what the validator did not touch ──────────────────────────────────────
# A standalone PASS is no whole-harness validation: the full build stays a
# separate command, and the validator never runs it nor reports for it. The
# source is checked for the whole-tree configure it must not contain, and
# for the component scope it must build.

if grep -qE 'cmake[[:space:]]+-S[[:space:]]+"?\$repo"([[:space:]]|$)' "$script"; then
    fail "the validator must not configure the whole tree"
fi
grep -q 'src/client/maintenance' "$script" ||
    fail "the validator must build the maintenance component"
grep -q 'ctest --test-dir "\$build"' "$script" ||
    fail "the validator must test the component it built"

echo "validate-maintenance: every verdict checked"