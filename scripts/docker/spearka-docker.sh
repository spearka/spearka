#!/bin/bash
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
#
# Run the SPEARKA harness container against local checkouts.
#
#   scripts/docker/spearka-docker.sh [--state DIR]
#                          [--mount DIR]... [-- <harness args>]
#
# Every tree is bound at its OWN ABSOLUTE PATH, not remapped under a common
# root. That is not a preference: CMake caches, bitbake stamps and the
# toolchain paths they record are absolute, so a tree mounted elsewhere builds
# against compilers that are not there. ib.md states the same rule for
# dbuild.sh -- "-v $(pwd):$(pwd), the SAME absolute path, not /src". An
# identity mount keeps the container and the host in agreement, and makes the
# working directory need no translation at all.
#
# --mount adds a tree that is not a registered corpus but that a build needs;
# ~/soo/so3/build/tmp/toolchains is the standard example.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
# The release this is: "[spearka vX.Y.Z] <script> <args>" on stderr, once.
[ -r "$HERE/../common/banner.sh" ] && . "$HERE/../common/banner.sh"
REPO="$(cd "$HERE/../.." && pwd)"
APP="${SPEARKA_APP:-$REPO/client}"
. "$REPO/scripts/common/spearka-bin.sh"
CONFIG_DIR="$(spearka_config_dir)"
# The workstation image: private, because this mode mounts the host's own
# registry and trees. No build ever produced the bare spearka:1.0 this was.
IMAGE="${SPEARKA_IMAGE:-spearka:$("$REPO/scripts/spearkaversion.sh")-private}"
STATE="${SPEARKA_STATE_DIR:-$(spearka_state_dir)}"
EXTRA=()
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --endpoint|--reds|--local|--remote) echo "spearka-docker: configure native SPEARKA_SNR_* instead of $1" >&2; exit 1 ;;
        --state)    STATE="$2"; shift 2 ;;
        --mount)    EXTRA+=("$2"); shift 2 ;;
        --)         shift; ARGS=("$@"); break ;;
        *)          ARGS+=("$1"); shift ;;
    esac
done

# The state lived in ~/.spear/state before it followed the XDG layout the
# programs use. Moved once when the new place is free; otherwise said, since
# two states cannot be merged here.

if [ -d "$HOME/.spear/state" ] && [ "$STATE" != "$HOME/.spear/state" ]; then
    if [ ! -e "$STATE" ]; then
        mkdir -p "$(dirname "$STATE")" && mv "$HOME/.spear/state" "$STATE" &&
            echo "spearka: moved the state from ~/.spear/state to $STATE" >&2
    else
        echo "spearka: ~/.spear/state is no longer used; the state is $STATE" >&2
    fi
fi
mkdir -p "$STATE"

# Configuration is shared with the native launcher. Forward only the
# operator's existing SSH agent and known hosts, never a new key mount.
[ ! -r "$CONFIG_DIR/local.conf" ] || spearka_source "$CONFIG_DIR/local.conf" || true
SSH_MOUNTS=()

# git: the host's ssh-agent by its socket, known hosts read-only, and the
# host's git identity. SPEARKA_DOCKER_SSH_AGENT=0 keeps the agent out.
if [ "${SPEARKA_DOCKER_SSH_AGENT:-1}" != 0 ] && [ -S "${SSH_AUTH_SOCK:-}" ]; then
    SSH_MOUNTS+=(-v "$(readlink -f "$SSH_AUTH_SOCK"):/run/spearka/ssh-agent.sock"
                 -e SSH_AUTH_SOCK=/run/spearka/ssh-agent.sock)
fi
GIT_SSH="ssh -o StrictHostKeyChecking=accept-new"
if [ -r "$HOME/.ssh/known_hosts" ]; then
    SSH_MOUNTS+=(-v "$(readlink -f "$HOME/.ssh/known_hosts"):/run/spearka/known_hosts:ro")
    GIT_SSH="$GIT_SSH -o GlobalKnownHostsFile=/run/spearka/known_hosts"
fi
SSH_MOUNTS+=(-e "GIT_SSH_COMMAND=${GIT_SSH_COMMAND:-$GIT_SSH}")
for field in name email; do
    value="$(git config --global --get "user.$field" 2>/dev/null || true)"
    for var in "GIT_AUTHOR_${field^^}" "GIT_COMMITTER_${field^^}"; do
        [ -n "${!var:-}" ] || [ -z "$value" ] || export "$var=$value"
        [ -z "${!var:-}" ] || SSH_MOUNTS+=(-e "$var")
    done
done

# Mount set: every registered corpus at its own path, the repository itself,
# the cross-toolchains, and whatever --mount named. Derived from the registry
# so a corpus added on the host needs no change here.
#
# The WORKING TREE is not the same list as the corpora. Corpora are components
# -- so3, u-boot, avz -- while the build system that drives them sits in the
# umbrella above: env.sh, scripts/build.sh, build/tmp/toolchains. Mounting
# only the corpora left the model unable to see build.sh at all, so it went
# spelunking in CMake caches instead. Corpus is what retrieval indexes; the
# workspace is what the tools need present. Toolchains are mounted read-only,
# separately -- not here.

MOUNT_TREES="$(spearka_program spearka-chat)" || exit 1
mapfile -t TREES < <(SPEARKA_APP_DIR="$APP" "$MOUNT_TREES" corpus mount "$PWD")
MOUNTS=()
for tree in "${TREES[@]}" "${EXTRA[@]}"; do
    [ -d "$tree" ] && MOUNTS+=(-v "$tree:$tree")
done
# Read-only, and at their own paths like everything else. /usr/local/bin is
# where ib.md tells the operator to symlink each cross-toolchain's bin/, and
# those symlinks point into /opt/toolchains -- so one without the other is
# useless. Without both, the SO3 kernel build dies on "aarch64-none-elf-gcc:
# not found" while the compiler is mounted two directories away. Read-only
# because a toolchain is read by a build, never written by one.
for ro in /usr/local/bin /opt/toolchains; do
    [ -d "$ro" ] && MOUNTS+=(-v "$ro:$ro:ro")
done
[ ${#MOUNTS[@]} -gt 0 ] || { echo "no tree to mount" >&2; exit 1; }
echo "mounting ${#MOUNTS[@]} trees at their own paths · state $STATE · native SNR" >&2

# The worker and shards are remote paths. Translate only local packages
# already granted through /state or an identity-mounted tree.
SNR_ENVS=()
for name in HOST WORKER SHARDS MEMORY_LIMIT BLOCKS CONTEXT MAX_NEW_TOKENS SAMPLING PREFILL_BATCH SEED WORKER_THREADS \
            BACKEND DEVICE HEAD_BACKEND HEAD_DEVICE HEAD_MEMORY_LIMIT TIMEOUT; do
    var="SPEARKA_SNR_$name"
    [ -z "${!var:-}" ] || SNR_ENVS+=(-e "$var=${!var}")
done
[ -z "${SPEARKA_TEMP:-}" ] || SNR_ENVS+=(-e "SPEARKA_TEMP=$SPEARKA_TEMP")
state_real="$(readlink -f -- "$STATE")"
for name in CLIENT CLIENT_PACKAGE HEAD_PACKAGE PLE_PACKAGE HC_DIR TRANSPORT; do
    var="SPEARKA_SNR_$name"; value="${!var:-}"
    [ -n "$value" ] || continue
    [ -r "$value" ] || { echo "spearka-docker: unreadable $var" >&2; exit 1; }
    real="$(readlink -f -- "$value")"; mapped=""
    case "$real" in "$state_real"/*) mapped="/state/${real#"$state_real"/}" ;; esac
    if [ -z "$mapped" ]; then
        for tree in "${TREES[@]}" "${EXTRA[@]}"; do
            [ -d "$tree" ] || continue
            actual="$(readlink -f -- "$tree")"
            case "$real" in "$actual"/*) mapped="$tree/${real#"$actual"/}"; break ;; esac
        done
    fi
    [ -n "$mapped" ] || { echo "spearka-docker: $var is outside the mounted trees" >&2; exit 1; }
    SNR_ENVS+=(-e "$var=$mapped")
done

# The registry itself: the host's, so the paths inside it are the paths that
# exist, and read-write, so that /corpus add declares a tree on this machine;
# the harness rewrites it in place, as a bind of one file requires.
# SPEARKA_DOCKER_REGISTRY_MOUNTS=0 binds it read-only. The image ships one as a
# fallback for a machine that has none. SPEARKA_CORPUS_ROOT (set below) points
# at the mounted repository rather than the image's own copy of the harness:
# the corpora registered relatively live in the repository, and the image
# carries only the harness.
REGISTRY_MODE=""
[ "${SPEARKA_DOCKER_REGISTRY_MOUNTS:-1}" != 0 ] || REGISTRY_MODE=":ro"
[ -f "$CONFIG_DIR/projects.json" ] && MOUNTS+=(
    -v "$CONFIG_DIR/projects.json:/opt/spearka/client/projects.json$REGISTRY_MODE")

# -t only when there IS a terminal: docker refuses to allocate one otherwise,
# which would make the container unusable from a script or a CI job.
TTY=(-i); [ -t 0 ] && TTY=(-i -t)

# Keep the host terminal's palette capability and opt-out in the container.
# Forward only these display settings, and only for an interactive launch.
TERMINAL_ENV=()
if [ -t 0 ]; then
    for var in TERM COLORTERM NO_COLOR; do
        if [[ -v $var ]]; then
            TERMINAL_ENV+=(-e "$var=${!var}")
        fi
    done
fi

# Docker, not the harness, confines and bounds the session and its commands:
# no capability, no privilege gain, the user's own uid, and limits for the
# whole container. --memory holds the harness too, which maps its vector
# index: a large corpus alone exceeds a per-command bound. local.conf sets
# SPEARKA_DOCKER_MEMORY, SPEARKA_DOCKER_PIDS, SPEARKA_DOCKER_CPUS, SPEARKA_DOCKER_NETWORK
# (host by default) and
# SPEARKA_DOCKER_ARGS, further docker run options split on blanks.

MEMORY="${SPEARKA_DOCKER_MEMORY:-8g}"
LIMITS=(--memory "$MEMORY" --memory-swap "$MEMORY" --pids-limit "${SPEARKA_DOCKER_PIDS:-256}"
        --cpus "${SPEARKA_DOCKER_CPUS:-8}")
# shellcheck disable=SC2206
DOCKER_ARGS=(${SPEARKA_DOCKER_ARGS:-})

# The image itself is read-only: what a session writes goes to its state, the
# mounted trees, or the tmpfs below, which programs built there must be able
# to run from. SPEARKA_DOCKER_READ_ONLY=0 lifts it.

ROOTFS=()
[ "${SPEARKA_DOCKER_READ_ONLY:-1}" = 0 ] || ROOTFS=(--read-only --tmpfs /tmp:exec --tmpfs /var/tmp:exec
    --tmpfs /run/spearka-browser/requests:mode=1777)

exec docker run --rm "${TTY[@]}" \
    "${TERMINAL_ENV[@]}" \
    --cap-drop ALL --security-opt no-new-privileges \
    "${ROOTFS[@]}" "${LIMITS[@]}" \
    --network "${SPEARKA_DOCKER_NETWORK:-host}" \
    --user "$(id -u):$(id -g)" \
    "${SNR_ENVS[@]}" \
    -e "SPEARKA_STATE_DIR=/state" \
    -e "SPEARKA_CORPUS_ROOT=$REPO" \
    -e "HOME=/state/home" \
    -v "$STATE:/state" \
    -w "$PWD" \
    "${MOUNTS[@]}" "${SSH_MOUNTS[@]}" \
    "${DOCKER_ARGS[@]}" \
    "$IMAGE" "${ARGS[@]}"
