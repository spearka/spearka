#!/bin/bash
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# The reproducible build contract, checked without docker: the build stage of
# Dockerfile.harness declares its base image and its dev packages as ARGs,
# runs the tests a build stage can run, and build-tiered.sh carries the
# machine's choices through to docker build. Nothing here builds an image;
# it checks the plan and the refusals the two make before docker runs.
#
# Run from the CMake test suite; it takes the path of the checkout.

set -e
repo="${1:?usage: $0 /path/to/spearka-checkout}"
dockerfile="$repo/docker/Dockerfile.harness"
script="$repo/scripts/docker/build-tiered.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }

[ -f "$dockerfile" ] || fail "no $dockerfile"
[ -f "$script" ] || fail "no $script"

# ── the Dockerfile: the build contract is declared in one place ───────────

grep -q '^ARG SPEARKA_BUILD_BASE=ubuntu:24.04$' "$dockerfile" ||
    fail "the build stage must declare its base image as an ARG"

grep -q '^FROM ${SPEARKA_BUILD_BASE} AS build$' "$dockerfile" ||
    fail "the build stage must build FROM the declared base"

# The dev packages are one ARG, so a machine can state a different set and
# the review sees the whole list at one place. Every package the root CMake
# links through pkg-config must be named, or the build stage cannot link.
grep -q '^ARG SPEARKA_BUILD_DEPS=' "$dockerfile" ||
    fail "the dev packages must be declared as one ARG"

# Unquoted, ARG takes the first word for the value and the others for further
# arguments: only a quoted list is read as one.

deps="$(sed -n 's/^ARG SPEARKA_BUILD_DEPS="\(.*\)"$/\1/p' "$dockerfile")"
for pkg in build-essential cmake pkg-config libcurl4-openssl-dev \
        libpcre2-dev libsqlite3-dev libxml2-dev libssl-dev libgc-dev \
        git jq python3; do
    case " $deps " in
        *" $pkg "*) ;;
        *) fail "SPEARKA_BUILD_DEPS is missing $pkg" ;;
    esac
done

# An ARG declared ahead of FROM is empty inside the stage: without a second
# declaration there, apt-get installs nothing and succeeds.

stage="$(sed -n '/ AS build$/,/^FROM .* AS llama-build$/p' "$dockerfile")"
grep -q '^ARG SPEARKA_BUILD_DEPS$' <<<"$stage" ||
    fail "the build stage must name SPEARKA_BUILD_DEPS again after FROM"

# The shell tests read the scripts they check from the checkout.

for dir in scripts docker client; do
    grep -q "^COPY --from=repo $dir/ /src/$dir/\$" <<<"$stage" ||
        fail "the build stage must have $dir/, which its tests read"
done

# The build runs the tests a build stage can run, and an empty selection is
# an error, never a silent pass.
grep -q -- '-DSPEARKA_BUILD_TESTS=ON' "$dockerfile" ||
    fail "the build stage must register the test suite"
grep -q -- 'ctest --test-dir /build --output-on-failure --no-tests=error' "$dockerfile" ||
    fail "the build stage must run the suite and fail on an empty selection"
grep -q -- "-R '\^(shell_|checkout_migration|client_maintenance|node_)'" "$dockerfile" ||
    fail "the selection must name the tests a build stage can run"

# The build stage links C++20; the tree's CMake sets the standard, and the
# stage must not lower it.
grep -q -- '-DCMAKE_BUILD_TYPE=Release' "$dockerfile" ||
    fail "the build stage must build Release"

# ── build-tiered.sh: the machine's choices travel to docker ───────────────

bash -n "$script" || fail "build-tiered.sh has a syntax error"

grep -q 'BUILD_ARGS+=(--build-arg "SPEARKA_BUILD_BASE=\$SPEARKA_BUILD_BASE")' "$script" ||
    fail "the script must carry SPEARKA_BUILD_BASE as a --build-arg"
grep -q 'BUILD_ARGS+=(--build-arg "SPEARKA_BUILD_DEPS=\$SPEARKA_BUILD_DEPS")' "$script" ||
    fail "the script must carry SPEARKA_BUILD_DEPS as a --build-arg"

# The harness targets are the only ones that take the build args; the base
# and project images build FROM the runtime and must not silently ignore a
# machine's package set for their own code stages.
grep -A6 'docker build -f "$REPO/docker/Dockerfile.harness"' "$script" |
    grep -q '"${BUILD_ARGS\[@\]}"' ||
    fail "the harness build must pass the build args"

# ── the plan: what a build would run, built from the real script ──────────
# A fake docker records every call, so the plan is the real script's, not a
# re-implementation. The script refuses to run without a checkout and a
# data tree; both exist here. Docker is the only thing absent.

plan() {
    local tier="$1" log="$tmp/docker.log"
    : >"$log"
    mkdir -p "$tmp/bin"
    cat >"$tmp/bin/docker" <<EOF
#!/bin/bash
printf '%s\n' "\$*" >> "$log"
exit 0
EOF
    chmod +x "$tmp/bin/docker"
    ( export PATH="$tmp/bin:$PATH"
      # The staging tools are not built here; the harness tier needs none.
      export SPEARKA_BIN_DIR="$repo/bin"
      "$script" "$tier" ) >"$tmp/plan.log" 2>&1
}

if [ -x "$repo/bin/spearka-tools" ] && [ -x "$repo/bin/spearka-chat" ]; then
    plan harness
    grep -q -- '--target runtime' "$tmp/docker.log" ||
        fail "the harness plan must build the runtime"
    grep -q -- '-f .*Dockerfile.harness' "$tmp/docker.log" ||
        fail "the harness plan must use the harness Dockerfile"
else
    # The programs are not built in this scope; the plan is still checked
    # for what it does before docker: the tier is refused when unknown.
    ( PATH="$tmp/bin:$PATH" "$script" nonsense ) >"$tmp/plan.log" 2>&1 &&
        fail "an unknown tier must be refused"
    grep -q "tier must be harness, code, base or project" "$tmp/plan.log" ||
        fail "the refusal must name the tiers"
fi

# ── a build arg the script never passes is not silently dropped ───────────
# SPEARKA_BUILD_BASE is read by build-tiered.sh from the environment the
# same way every other setting is (local.conf, then the flag); check the
# script reads it, so an unset value means the Dockerfile's default.

grep -q 'SPEARKA_BUILD_BASE' "$script" ||
    fail "the script must read SPEARKA_BUILD_BASE"

# ── the refusals: an unknown tier and an unknown option ───────────────────
# The script dies before any docker call; the refusal names what it took.

out="$tmp/refusals.log"
( PATH="$tmp/bin:$PATH" "$script" nonsense ) >"$out" 2>&1 &&
    fail "an unknown tier must be refused"
grep -q "tier must be harness, code, base or project" "$out" ||
    fail "the tier refusal must name the tiers: $(tail -n 2 "$out")"
grep -q '^build-tiered: ' "$out" ||
    fail "the refusal must come from the script itself"

out="$tmp/option.log"
( PATH="$tmp/bin:$PATH" "$script" code --nonsense ) >"$out" 2>&1 &&
    fail "an unknown option must be refused"
grep -q "unknown option" "$out" ||
    fail "the option refusal must say why: $(tail -n 2 "$out")"

echo "build contract: every check passed"