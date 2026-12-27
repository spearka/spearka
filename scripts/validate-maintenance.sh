#!/bin/bash
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# Verify the maintenance controller on its own, without the whole harness.
#
#     scripts/validate-maintenance.sh
#     scripts/validate-maintenance.sh --keep
#
# The maintenance component is standalone by design: `cmake -S
# src/client/maintenance` configures, builds and tests it against the
# standard library alone -- no system library, no docker. A host that cannot
# build the whole harness (the libraries the harness links are missing) can
# still validate the controller, and a maintenance-only change should be
# checked in that scope rather than against a build that cannot run here.
#
# This script makes that scope explicit, bounded and repeatable:
#
#   - a FRESH build directory under the tree's build/ (ignored by git, and
#     distinct from build/harness, which a full-harness validation owns);
#     --keep keeps the build and prints its path instead of removing it;
#   - each step's REAL exit status is captured and reported as a structured
#     line (stage, status, log), so a failure names where it stopped;
#   - every step runs under a timeout, so a hung build or test ends the run
#     with the step's status instead of an unanswered wait;
#   - the run ends on one verdict and then stops: PASS, FAIL or SKIP. A SKIP
#     is a missing or broken toolchain or a component that does not build
#     standalone; it is terminal, never a PASS, and a run is never repeated
#     with the same inputs hoping for a different answer.
#
# A PASS here means the STANDALONE maintenance component built and tested.
# It is NOT a whole-harness validation: that one (`cmake -S . -B build &&
# cmake --build build && ctest --test-dir build`) needs the system libraries
# the harness links -- libcurl, libpcre2-8, sqlite3, libxml-2.0, openssl,
# bdw-gc -- and stays separate and necessary before a deployment. This script
# never runs it and never reports its result.

set -u

here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
repo="$(cd "$here/.." && pwd)"
component="$repo/src/client/maintenance"

keep=0
while [ $# -gt 0 ]; do
    case "$1" in
        --keep)    keep=1; shift ;;
        -h|--help) sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)         printf 'validate-maintenance: SKIP: unknown option: %s\n' "$1" >&2; exit 1 ;;
    esac
done

# The git hooks and the file-system monitor a checkout may name are turned
# off, as the controller turns them off for the copy it builds.

export GIT_CONFIG_COUNT=2
export GIT_CONFIG_KEY_0=core.fsmonitor
export GIT_CONFIG_VALUE_0=false
export GIT_CONFIG_KEY_1=core.hooksPath
export GIT_CONFIG_VALUE_1=/dev/null

timeout_s="${SPEARKA_VALIDATE_TIMEOUT:-1800}"
case "$timeout_s" in
    ''|*[!0-9]*) timeout_s=1800 ;;
esac

# ── the verdict, reported once, then the run stops ────────────────────────

verdict=SKIP
detail=""

report() {
    printf 'validate-maintenance: %s: %s\n' "$1" "$2" >&2
}

# finish prints the one verdict and exits: 0 only for a PASS.

finish() {
    report "$verdict" "$detail"
    [ "$verdict" = PASS ]
}

# ── the tools ─────────────────────────────────────────────────────────────
# A missing or broken toolchain is a SKIP that names it, never a guess.

missing=""
for tool in cmake ctest cc c++ timeout; do
    command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"
done
[ -d "$component" ] || missing="$missing component"

if [ -n "$missing" ]; then
    detail="toolchain or component incomplete:$missing (a SKIP is not a validation)"
    finish
    exit $?
fi

# ── the build ─────────────────────────────────────────────────────────────
# A fresh directory every run: a cache from another tree or another scope is
# what made a reconfigured build/harness validate the wrong thing. The logs
# stay under build/ for a failure; the build itself is removed unless kept.

stamp="$(date +%Y%m%d-%H%M%S)-$$"
build="$repo/build/validate-maintenance-$stamp"
logs="$repo/build/validate-logs"
mkdir -p "$logs" || { detail="cannot create $logs"; verdict=FAIL; finish; exit $?; }

jobs="$(nproc 2>/dev/null || printf 4)"

# run_step STAGE CMD...: run one step under the timeout, keep its real exit
# status, and on any failure stop with a structured FAIL. A step's status is
# read before anything can overwrite $?.

run_step() {
    stage="$1"
    shift
    report step "$stage"
    timeout "$timeout_s" "$@" >"$logs/$stamp-$stage.log" 2>&1
    status=$?
    if [ "$status" -ne 0 ]; then
        verdict=FAIL
        detail="step '$stage' exited $status; log: $logs/$stamp-$stage.log"
        tail -n 20 "$logs/$stamp-$stage.log" >&2
        finish
        exit $?
    fi
}

run_step configure cmake -S "$component" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DSPEARKA_WERROR=ON
run_step build cmake --build "$build" -j "$jobs"
run_step test ctest --test-dir "$build" --output-on-failure --no-tests=error

# A validated component leaves no build behind: what the run proved is the
# exit statuses above.

verdict=PASS
detail="standalone maintenance built and tested (not a full-harness validation)"
if [ "$keep" = 1 ]; then
    detail="$detail; build kept at $build"
else
    rm -rf "$build"
fi
finish
exit $?