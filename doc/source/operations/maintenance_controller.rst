.. _maintenance_controller:

Maintenance Controller (PoC)
============================

The Maintenance Controller is an independent Linux host executable written
in C++20, under src/client/maintenance. It is not a privileged helper,
network service, general shell or remote-execution tool. The chat may
emit a structured proposal to stdout; only the host operator starts the
controller, with a separately supplied exact commit and container ID.
The terminal confirmation is a usability control, NOT isolation. Keep
the controller and Docker socket outside the agent/container. Do not map
a host command socket or automatically consume proposals.

Request format
--------------

From a chat build::

    spearka-chat maintenance request FULL_GIT_COMMIT [--include-data]

The protocol has a fixed version, fixed operation, full lowercase Git
object ID, and one data-selection flag. It contains no commands, script
names, paths or credentials. Copy the proposal to an operator-owned file
if desired; --request FILE checks it against the independently supplied
parameters. Request generation has no host-side effect.

Runbook (laptop host only)
-------------------------

Review the candidate Git commit, all configuration and hooks used by
Git/CMake/the launcher, and the migration runbook. Back up the main and
private trees/state; stop other jobs and ensure no other process will
change the checkout or Docker state during maintenance. This PoC assumes
a trusted local Linux project at a parent such as /opt/llm, a clean
main checkout named spear, a clean candidate sibling worktree, an
absent canonical spearka, the local Docker socket /var/run/docker.sock,
and an operator with normal Docker permissions.
The container, if provided, must bind the old source, have a state mount,
and carry the project editor label (current or legacy) for the parent.
Otherwise use the already-offline mode after stopping the appropriate
container yourself. Root, container execution, nonlocal Docker
endpoints and noninteractive apply are refused.

Build the controller independently of the harness/runtime dependencies::

    cd /opt/llm/spearka-maintenance-worktree
    cmake -S src/client/maintenance -B /tmp/spearka-maintenance-build
    cmake --build /tmp/spearka-maintenance-build -j 4
    ctest --test-dir /tmp/spearka-maintenance-build --output-on-failure

Keep this trusted executable outside both the container and the
directories being migrated. Inspect local containers with
docker ps --no-trunc. Run the read-only plan from the host::

    /tmp/spearka-maintenance-build/spearka-maintenance plan \
      --parent /opt/llm --candidate /opt/llm/spearka-maintenance-worktree \
      --commit FULL_REVIEWED_GIT_COMMIT --container FULL_CONTAINER_ID

If separately approved, use --include-data to include state and
image directories. Omit --container only if affected containers are
already stopped. To execute, repeat with apply instead of plan.
Type the full confirmation displayed by the controller in the host
terminal. This is deliberately not an automatic agent approval.

Before stopping anything, the controller checks Git ancestry, clean
trees and running Docker mounts, runs the existing migration dry-run,
and builds/tests the candidate in a fresh ignored build directory.
The full harness build requires the normal development dependencies on
the laptop. The controller then stops the selected bridge/tunnel and
container only, checks overlapping mounts again, invokes the existing
offline rename with compatibility symlinks and worktree repair, and
fast-forwards main to the pinned commit. It builds/tests the canonical
checkout in a new staging directory, preserves the previous bin directory
as build-maintenance-previous-<old commit prefix>, publishes the
staged binaries, then invokes the normal project's launcher and
spearka-connect start and status. This is a source-mode harness
redeployment using the configured image, not a rebuild/push of that image.
The process stops at the first failed stage. Local status is not proof
of external MCP connectivity or REDS SSH connectivity.

Limitations and recovery
------------------------

The fixture tests simulate Docker and Git commands; they exercise the
actual controller sequencing in temporary directories, including
prebuild failure and restart failure. Real host/container compatibility
must be tested during an operator-approved window. This PoC uses the
existing checkout migration script's rollback and preserves the prior
Git object and binary tree; it intentionally does not reset Git,
delete user files, or automatically undo a post-merge failure. Record
the displayed stage and commit IDs (optionally use a host terminal log).
After stopping affected jobs/containers, follow the checkout migration
runbook for path recovery and review how to restore the prior main and
binaries before restarting. Do not blindly rerun apply on a partially
migrated tree. Fresh build directories left by failed prebuilds must be
reviewed and moved aside before retrying.

No changes to SSH policy, tunnel credentials, Docker permissions, or
the REDS server are performed. Once the external tunnel reconnects,
verify the new harness and explicitly authorized SSH target separately.
