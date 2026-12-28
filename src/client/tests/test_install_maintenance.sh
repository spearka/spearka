#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# The installer of the host's maintenance programs, on a small component in a
# repository of its own: it installs the commit, and nothing on a failure.

set -u
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }

[ -x "$repo/scripts/install-maintenance.sh" ] || fail "the installer is not executable"

# The three programs are scripts here: what is tested is the installer.

checkout="$tmp/checkout"
component="$checkout/src/client/maintenance"
mkdir -p "$checkout/scripts" "$component" "$checkout/src/include/client/maintenance" "$tmp/tmp"
cp "$repo/scripts/install-maintenance.sh" "$checkout/scripts/"
touch "$checkout/src/include/client/maintenance/session.h"
cat > "$component/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.16)
project(component LANGUAGES NONE)
enable_testing()
add_test(NAME component COMMAND sh ${CMAKE_SOURCE_DIR}/check.sh)
install(PROGRAMS spearka-session spearka-maintenance spearka-deploy DESTINATION bin)
EOF
echo 'exit 0' > "$component/check.sh"
for program in spearka-session spearka-maintenance spearka-deploy; do
    printf '#!/bin/sh\necho first\n' > "$component/$program"
done

in_git() {
    git -C "$checkout" -c user.name=test -c user.email=test@localhost \
        -c core.hooksPath=/dev/null -c commit.gpgsign=false "$@"
}
in_git init -q && in_git add -A && in_git commit -q -m first || fail "no test repository"

prefix="$tmp/prefix"
out="$tmp/out"

# run_installer ARGS...: with a temporary directory of its own.

run_installer() {
    TMPDIR="$tmp/tmp" "$checkout/scripts/install-maintenance.sh" "$@" >"$out" 2>&1
}

# expect_installed WORD: the three programs, and only them, print WORD.

expect_installed() {
    for program in spearka-session spearka-maintenance spearka-deploy; do
        [ "$("$prefix/bin/$program")" = "$1" ] || fail "$program is not the $1 one: $(cat "$out")"
    done
    [ "$(ls -A "$prefix/bin" | wc -l)" = 3 ] || fail "left in bin: $(ls -A "$prefix/bin")"
    [ -z "$(ls -A "$tmp/tmp")" ] || fail "temporary files are left"
}

run_installer --prefix "$prefix" || fail "the installation failed: $(cat "$out")"
expect_installed first
grep -q 'uncommitted' "$out" && fail "a clean checkout was called modified"

# Uncommitted files are said to be left out, and are.

for program in spearka-session spearka-maintenance spearka-deploy; do
    printf '#!/bin/sh\necho second\n' > "$component/$program"
done
run_installer --prefix="$prefix" || fail "a modified checkout was refused: $(cat "$out")"
grep -q 'uncommitted changes are left out' "$out" || fail "the changes were not reported"
expect_installed first

# A failed test installs nothing; the same programs are then installed.

echo 'echo deliberate failure; exit 1' > "$component/check.sh"
in_git commit -q -a -m broken
run_installer --prefix "$prefix" && fail "a failed test was installed"
grep -q 'deliberate failure' "$out" || fail "the failure does not show: $(cat "$out")"
expect_installed first

echo 'exit 0' > "$component/check.sh"
in_git commit -q -a -m second
run_installer --prefix "$prefix" || fail "the update failed: $(cat "$out")"
expect_installed second

run_installer --nonsense && fail "an unknown option was accepted"
run_installer --prefix relative && fail "a relative prefix was accepted"
run_installer --prefix && fail "a missing prefix was accepted"

echo "install-maintenance: installs the commit, and nothing on a failure"
