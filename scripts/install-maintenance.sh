#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# Build, test and install the host's maintenance programs.
#
#     scripts/install-maintenance.sh                 into ~/.local/bin
#     scripts/install-maintenance.sh --prefix DIR    into DIR/bin
#
# It installs spearka-session, spearka-maintenance and spearka-deploy, and
# starts none of them. Run it again when a commit changes them: spearka-deploy
# does not.
#
# What it installs is the commit the checkout is on, never its uncommitted
# files. Nothing is replaced unless the build and its tests pass.

set -euo pipefail

die() { printf 'install-maintenance: %s\n' "$*" >&2; exit 1; }

repo="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
prefix="${HOME:-}/.local"
programs=(spearka-session spearka-maintenance spearka-deploy)
sources=(src/client/maintenance src/include/client/maintenance)

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)   [ -n "${2:-}" ] || die "--prefix takes a directory"
                    prefix="$2"; shift 2 ;;
        --prefix=*) prefix="${1#*=}"; shift ;;
        -h|--help)  sed -n '5,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)          die "unknown option: $1" ;;
    esac
done

case "$prefix" in
    /.local) die "HOME is not set: give --prefix DIR" ;;
    /*)      ;;
    *)       die "--prefix takes an absolute directory: $prefix" ;;
esac

for tool in git tar cmake ctest c++; do
    command -v "$tool" >/dev/null 2>&1 || die "$tool is not installed"
done

# The file-system monitor a checkout may name is a program: it is not run.

commit="$(git -c core.fsmonitor=false -C "$repo" rev-parse --verify HEAD)" \
    || die "$repo is not a git checkout"
if [ -n "$(git -c core.fsmonitor=false -C "$repo" status --porcelain -- "${sources[@]}")" ]; then
    echo "install-maintenance: uncommitted changes are left out" >&2
fi

work="$(mktemp -d)"
staged=()
trap 'rm -rf "$work" "${staged[@]}"' EXIT

echo "install-maintenance: commit ${commit:0:12}"
mkdir "$work/source"
git -C "$repo" archive "$commit" -- "${sources[@]}" | tar -x -C "$work/source"

# run_step STAGE CMD...: the output is shown only when the step fails.

run_step() {
    local stage="$1"
    shift
    echo "install-maintenance: $stage"
    "$@" >"$work/log" 2>&1 || { cat "$work/log" >&2; die "$stage failed, nothing was installed"; }
}

run_step configure cmake -S "$work/source/src/client/maintenance" -B "$work/build" \
    -DCMAKE_BUILD_TYPE=Release
run_step build cmake --build "$work/build" -j "$(nproc)"
run_step test ctest --test-dir "$work/build" --output-on-failure --no-tests=error
run_step stage cmake --install "$work/build" --prefix "$work/stage"

# Each program is renamed into place: one that is running keeps its own file.

mkdir -p "$prefix/bin"
for program in "${programs[@]}"; do
    staged+=("$prefix/bin/.$program.$$")
    install -m 755 "$work/stage/bin/$program" "$prefix/bin/.$program.$$"
done
for program in "${programs[@]}"; do
    mv -f "$prefix/bin/.$program.$$" "$prefix/bin/$program"
    echo "   $prefix/bin/$program"
done

case ":${PATH:-}:" in
    *":$prefix/bin:"*) ;;
    *) echo "install-maintenance: $prefix/bin is not in PATH" >&2 ;;
esac
