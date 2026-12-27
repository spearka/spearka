#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Operator-only, offline rename of SPEAR checkout directories, with rollback."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def run(*args):
    return subprocess.run(args, check=True, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE).stdout.strip()


def exists(path):
    return path.exists() or path.is_symlink()


def alias(old, new):
    return old.is_symlink() and os.readlink(old) == new.name and new.is_dir() and not new.is_symlink()


def status(old, new):
    if alias(old, new):
        return "renamed"
    if old.is_dir() and not old.is_symlink() and not exists(new):
        return "pending"
    if not exists(old) and not exists(new):
        return "absent"
    if not exists(old) and new.is_dir() and not new.is_symlink():
        return "canonical-only"
    raise RuntimeError(f"collision or unexpected path type: {old} / {new}")


def git_check(path, required=False):
    if not exists(path / ".git"):
        if required:
            raise RuntimeError(f"not a Git checkout: {path}")
        return
    if not (path / ".git").is_dir() or (path / ".git").is_symlink():
        raise RuntimeError(f"not a primary Git checkout: {path}")
    top = Path(run("git", "-C", str(path), "rev-parse", "--show-toplevel"))
    if top.resolve() != path.resolve():
        raise RuntimeError(f"unexpected Git root: {path}")
    dirty = run("git", "--no-optional-locks", "-C", str(path), "status", "--porcelain=v1")
    print(f"  Git status entries: {len(dirty.splitlines()) if dirty else 0}")
    print(run("git", "-C", str(path), "worktree", "list"))


def repair(path):
    if (path / ".git").is_dir():
        run("git", "-C", str(path), "worktree", "repair")
        run("git", "-C", str(path), "rev-parse", "--show-toplevel")


def overlaps(left, right):
    return left == right or left in right.parents or right in left.parents


def check_docker_idle(roots):
    if not shutil.which("docker"):
        return
    containers = run("docker", "ps", "-q").splitlines()
    if not containers:
        return
    mounts = run("docker", "inspect", "--format",
                 "{{range .Mounts}}{{println .Source}}{{end}}", *containers)
    for raw in mounts.splitlines():
        if raw and any(overlaps(Path(raw).resolve(), root.resolve()) for root in roots):
            raise RuntimeError("running Docker container has an overlapping mount; stop it first")


def move_no_clobber(source, destination):
    if exists(destination):
        raise RuntimeError(f"destination exists: {destination}")
    subprocess.run(["mv", "-T", "--no-clobber", "--", str(source), str(destination)],
                   check=True)
    if exists(source) or not destination.is_dir():
        raise RuntimeError(f"rename was not completed: {source}")


def restore(old, new):
    if old.is_symlink():
        if not alias(old, new):
            raise RuntimeError(f"refusing to remove unexpected alias: {old}")
        old.unlink()
    if exists(old):
        raise RuntimeError(f"rollback destination exists: {old}")
    try:
        move_no_clobber(new, old)
    except Exception:
        if not exists(old) and new.is_dir():
            old.symlink_to(new.name, target_is_directory=True)
        raise
    try:
        repair(old)
    except Exception:
        move_no_clobber(old, new)
        old.symlink_to(new.name, target_is_directory=True)
        repair(new)
        raise


def rename(old, new):
    move_no_clobber(old, new)
    try:
        # Before the link: through it git finds the worktrees sound, and leaves
        # them on the former name.

        repair(new)
        old.symlink_to(new.name, target_is_directory=True)
    except Exception:
        restore(old, new)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="/opt/llm", help="parent directory (e.g. /opt/llm or HOME)")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--apply", action="store_true", help="rename, keeping exact former-path symlinks")
    actions.add_argument("--rollback", action="store_true", help="undo this migration's exact symlinks and renames")
    parser.add_argument("--offline", action="store_true",
                        help="operator confirms that all affected jobs, services and tunnel are stopped")
    parser.add_argument("--include-data", action="store_true",
                        help="also include spear-state and spear-images; leave runtime and archives untouched")
    args = parser.parse_args()
    if (args.apply or args.rollback) and not args.offline:
        parser.error("--apply and --rollback require an explicit --offline acknowledgement")

    parent = Path(args.parent).resolve(strict=True)
    if not parent.is_dir():
        raise RuntimeError("parent must be a directory")
    suffixes = ["", "-private"] + (["-state", "-images"] if args.include_data else [])
    pairs = [(parent / ("spear" + suffix), parent / ("spearka" + suffix)) for suffix in suffixes]
    states = []
    for i, (old, new) in enumerate(pairs):
        state = status(old, new)
        states.append(state)
        print(f"{old} -> {new}: {state}")
        if i == 0 and state == "absent":
            raise RuntimeError("no SPEAR or SPEARKA checkout at this parent")
        if i < 2 and state != "absent":
            git_check(old if state == "pending" else new, required=(i == 0))

    if not (args.apply or args.rollback):
        print("Read-only plan; no directories changed.")
        return
    check_docker_idle([path for pair in pairs for path in pair])
    os.chdir(parent)
    changed = []
    try:
        if args.apply:
            for (old, new), state in zip(pairs, states):
                if state == "pending":
                    rename(old, new)
                    changed.append((old, new))
        else:
            for (old, new), state in reversed(list(zip(pairs, states))):
                if state == "renamed":
                    restore(old, new)
                    changed.append((old, new))
    except Exception as exc:
        print(f"Migration interrupted: {exc}; reversing completed operations.", file=sys.stderr)
        for old, new in reversed(changed):
            try:
                if args.apply:
                    restore(old, new)
                else:
                    rename(old, new)
            except Exception as err:
                print(f"Manual recovery required for {old}: {err}", file=sys.stderr)
        raise
    print(f"{'Rollback' if args.rollback else 'Migration'} completed: {len(changed)} directories.")
    print("Verify launcher paths, Git worktrees and fresh builds before restarting any service.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"rename-checkouts: {exc}", file=sys.stderr)
        sys.exit(1)
