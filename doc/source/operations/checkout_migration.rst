.. _checkout_migration:

Controlled checkout rename
##########################

The current canonical checkout is ``/opt/llm/spearka`` on a workstation
and the new source bind inside a fresh container is the same path.
``SPEARKA_SOURCE`` still overrides it. An existing installation using
``/opt/llm/spear`` remains readable while the canonical path is absent.
This compatibility is deliberate; the installed image root, registry
repository names and historical artifacts are not renamed by the launcher.

The migration is performed by the machine operator, outside an active
harness session. The laptop and inference server are separate maintenance
operations: first verify the checkout and service layout on each host.
Do not assume the inference server shares the workstation's directories.

Read-only plan
**************

From a trusted terminal on the machine being migrated, run the script from
the new, reviewed checkout, selecting the parent containing the old
checkout. By default the plan covers ``spear`` and ``spear-private``.
Use ``--include-data`` to include ``spear-state`` and ``spear-images``,
only when no process uses them. A typical workstation plan is::

   python3 scripts/rename-checkouts.py --parent /opt/llm
   python3 scripts/rename-checkouts.py --parent /opt/llm --include-data

The plan reports collisions, the Git root, worktree locations and the
number of local changes, never the contents of private configuration
files. In particular, it does not require a clean private checkout or
discard uncommitted work. Take and verify an appropriate backup before
the maintenance window. Inventory absolute paths in deployment
configuration, project registries, editor launchers and service units.
Do not perform a recursive replacement in state, model files or secrets.

Cutover and rollback
********************

#. Stop relevant sessions, supervisor, tunnel and containers in the
   normal operator-controlled manner. On a server, first confirm that no
   inference or background job uses the directories; do not stop an
   unrelated production service. The script does not stop any process.
#. From a terminal outside the directories being renamed, repeat the plan.
   The script refuses collisions and does not move a symlink or non-primary
   Git checkout. It also refuses an active Docker container with overlapping
   bind mounts and refuses to proceed if Docker inspection fails.
#. Apply only after the offline condition is verified::

      python3 /path/to/reviewed/spearka/scripts/rename-checkouts.py \
        --parent /opt/llm --apply --offline

   Add ``--include-data`` only for the separately agreed data migration.
   Each rename is within the same parent and preserves the files and their
   permissions. The former path is retained as a relative compatibility
   symlink, and ``git worktree repair`` reconnects the registered worktrees.
   The script attempts to reverse completed moves if an operation fails.
#. Point the operator's configuration at canonical locations. Inspect the
   private configuration and the project registry manually; do not rename
   a Git remote, registry account, TLS key, image tag or user name merely
   because its spelling contains SPEAR. For a pre-0.7 registry, retain its
   original container and account using explicit ``--name`` and ``--user``
   settings if the compatibility symlink will eventually be removed.
#. Configure a fresh CMake build directory rather than reusing a cache
   containing absolute paths from before the rename. Verify Git, launchers,
   local tests, the operator's permission policy, and the tunnel before
   restarting work. Then validate the remote inference service independently.

Rollback uses the same reviewed script, with the same parent and data
selection, after stopping the affected processes again::

   python3 /path/to/reviewed/spearka/scripts/rename-checkouts.py \
     --parent /opt/llm --rollback --offline

Only symlinks matching the exact intended former-path aliases are removed.
Unrelated existing canonical directories are left untouched. Verify worktrees
and configuration before restarting after rollback. Remove compatibility
aliases only at a later explicitly reviewed maintenance step after all
consumers have been verified. Do not delete the old archives or move the
inference runtime, configuration or other state automatically.
