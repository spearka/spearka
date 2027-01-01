.. _maintenance_controller:

Maintenance Controller
======================

The Maintenance Controller redeploys SPEARKA from outside the container it
runs in: it builds one reviewed commit, restarts the container with its bridge
and tunnel, and lets the sessions continue. The commit is the head of the
working branch, ``develop``, in the checkout itself. It can also come from a
candidate worktree, to which ``main`` is then moved; that form also renames
directories that still have their ``spear*`` names. It is a host program in C++20, under
``src/client/maintenance``. It is not a privileged helper, a network service,
a shell or a remote-execution tool.

The chat can only write a proposal to its own output::

    spearka-chat maintenance request FULL_GIT_COMMIT [--include-data]

The proposal holds a fixed operation, a full commit and one flag. The operator
starts the controller, and names the commit and the container; ``--request
FILE`` checks a proposal against them.

Trust
-----

An agent can write everything its container mounts, the candidate checkout
included. The controller therefore:

* keeps its journal, its authorizations and the copy it builds in
  ``~/.local/state/spearka-maintenance``, and refuses to run when a running
  container can reach that directory or the controller's own executable;
* builds and runs a fresh clone of the commit, never the candidate's files;
* turns off the git hooks and the file-system monitor a checkout may name.

Verifying the component on its own
----------------------------------

The maintenance component is standalone: it configures, builds and tests
against the standard library alone. A host that cannot build the whole
harness -- the libraries it links are missing -- can still check a
maintenance change in that scope, and a maintenance-only change should be
checked there rather than against a build that cannot run:

    scripts/validate-maintenance.sh          # fresh build, test, then remove
    scripts/validate-maintenance.sh --keep   # keep the build directory

Every step runs under a timeout, its real exit status is reported as a
structured line (``step``, ``status``, log path), and the run ends on one
verdict -- ``PASS``, ``FAIL`` or ``SKIP`` -- then stops: a SKIP is a missing
toolchain, never a PASS, and a run is never repeated with the same inputs.

**A PASS here is the standalone component only.** It is not a
whole-harness validation, which stays separate and necessary before a
deployment: ``cmake -S . -B build && cmake --build build && ctest
--test-dir build``, needing libcurl, libpcre2-8, sqlite3, libxml-2.0,
openssl and bdw-gc. The validator never runs it and never reports for it.

The commit itself is what the operator approves: review it. The confirmation
typed in the terminal is a step of the procedure, not an isolation.

Running it
----------

Install it from a reviewed commit; no container mounts ``~/.local``::

    scripts/install-maintenance.sh

It builds the commit the checkout is on, never its uncommitted files, tests it,
and only then puts ``spearka-maintenance``, ``spearka-deploy`` and
``spearka-session`` in ``~/.local/bin`` (``--prefix DIR`` for another place). It
starts none of them.

A commit on ``develop`` changes the source only: the SPEARKA that runs stays
the one deployed. That is two copies of the code, brought to the commit
together: the binaries of the checkout, which the bridge gives its sessions,
and the last layer of the image, which a ``spearka-chat`` typed in the
container runs. To deploy the commits made since::

    spearka-deploy

It shows them, asks once, and does the rest. It finds the container itself; a
terminal SPEARKA is open in is closed, which it says before it asks. Where
SPEARKA is closed, the new version is started to be checked, then stopped.
When the commits change the controller or ``spearka-session``, run
``scripts/install-maintenance.sh`` again: ``spearka-deploy`` does not.

Deploying without a question
----------------------------

``spearka-deploy --auto on`` makes a timer of the user's systemd look at
``develop`` every minute and deploy what is new; ``--auto off`` ends it, and
``--auto status`` tells. It is off by default, and only turned on by the
operator, who types the name of the branch in a terminal.

It removes the review. The agents in the container commit on ``develop``, and a
deployment builds and runs that code on the host with the operator's rights:
what an agent was misled into writing is then run there. The tests are no
protection, being the agent's too.

On its own the controller waits until the commit is two minutes old and the
checkout is clean, and does not try again a commit that failed. Each outcome is
a desktop notification, and ``journalctl --user -u spearka-deploy`` has the log.
While a turn runs it does nothing, and looks again a minute later
(:ref:`running_turns`).

Once the operator has turned it on, it also stops and replaces the SPEARKA
container that is open in a terminal, without asking. It is one the checks of a
manual deployment identify and accept; beside a bridge of the host there may be
several (:ref:`several_containers`). The new container starts in the background,
and the sessions of the bridge are resumed. The launcher of an open terminal
waits and goes on with the new version (:ref:`terminal_continuity`);
``spearka --attach`` joins the new container from another one. The jobs of a
shell are not resumed.

The standalone fixture covers finding, accepting and replacing such a container
with a simulated Docker. The proof on a real terminal is a supervised
deployment.

Rebuilding the entity base
--------------------------

A redeploy renews the code of the image, not its corpora, index, standards or
knowledge. To renew those too, the operator allows a rebuild **once**, on the
host, and names what it may run against::

    spearka-maintenance base-policy on --entity reds --corpora so3,so3-doc \
        --private /opt/llm/spearka-private --checkout /opt/llm/spearka \
        [--image spearka:1-base]

The operator types ``BASE-POLICY reds``. What is written goes to
``~/.local/state/spearka-maintenance/base-policy``, which no container reaches,
and is read again for every run: ``base-policy off`` ends the permission at
once, and ``base-policy show`` tells what it is.

The policy names the entity, the corpora, the private knowledge directory and
the checkout the base is built from. **None of these is taken from a request.**
A request names an operation and a commit; the controller decides what that
operation may do, and refuses a rebuild when no policy is there.

A request then asks for the rebuild with ``--rebuild-base``, and the operator
runs it as any other::

    spearka-chat maintenance request --rebuild-base FULL_COMMIT
    spearka-maintenance plan   --parent /opt/llm --commit FULL_COMMIT --rebuild-base
    spearka-maintenance apply  --parent /opt/llm --commit FULL_COMMIT --rebuild-base

The automatic deployment (``auto run``) reads the mailbox: a request the
operator drops in ``~/.local/state/spearka-maintenance/request`` is taken when
it names exactly the head of the branch and, for a rebuild, is covered by a
whole policy of the host. A request that is refused or stale is moved aside
without deploying anything; a request that is taken deploys or rebuilds as
asked, and the journal records what it was allowed to do.

The inbox is **not** a second mailbox. It is an opt-in channel for inert
proposals only. With no ``~/.local/state/spearka-maintenance/inbox-config``
the channel does not exist. With a private, canonical, absolute configuration
naming ``~/.local/state/spearka-proposals``, the launcher exposes that one
directory to the container and sets ``SPEARKA_PROPOSAL_INBOX`` to
``/run/spearka-maintenance-inbox``. It exposes neither the protected state,
its parent, a credential nor an executable, and a proposal still grants no
permission. The standalone fixture proves the launcher's opt-in and refusals,
not a laptop end-to-end run: that validation is still a separate bootstrap
step on real hardware.

The base is built **before** anything is stopped, from the corpora and the
knowledge the policy names, under a name of its own; it is given the name of
the one in use only once the code is built and tested, together with its
content image, on which the next deployments lay the code. The former ones stay
under the name of the base with ``-previous``. A project image already built
keeps the base it was built on, until it is built again. A failure at any point rolls the base back with the
rest, and the former version runs.

The chat can still only write the proposal. It cannot set the policy, choose
the corpora, the entity or the directories, or run any of this.

The unprivileged inbox
----------------------

A separate, private, pre-existing directory can carry inert proposals from
the chat to the host. This is disabled unless the operator creates
``~/.local/state/spearka-maintenance/inbox-config`` (mode 0600), containing
one canonical absolute host path to a directory (mode 0700) outside that
protected state. The launcher must expose only that directory and set
``SPEARKA_PROPOSAL_INBOX`` to its corresponding container path. The producer
never reads the host configuration. Native launcher wiring and laptop
end-to-end validation are separate bootstrap steps; the standalone fixture
does not test a laptop mount.

Once that transport is exposed, the producer uses::

    spearka-maintenance inbox [--rebuild-base] FULL_COMMIT

Only the two closed operations ``redeploy`` and ``rebuild_base`` are accepted.
A proposal is published only when its complete bytes have been written. The
host claims it exclusively, distinguishes no pending proposal from refusal
and receipt, rejects links and oversize files, and checks the exact branch
head. Data migration is not enabled through this channel.

The existing protected operator mailbox takes precedence. The host consumes
the external inbox only with protected opt-in, revalidates the base policy
for a rebuild, and creates an exclusive receipt in protected state keyed by
commit and operation. A repeated submission for that pair is refused. A
receipt proves local intake, not deployment or health checks. The existing
auto-deployment switch, preflight, authorization, rollback and host executable
boundary remain independent of proposals. A proposal cannot confer permission.

The manual ``spearka-maintenance propose`` command remains available and
prints a proposal for the operator's protected mailbox. Neither the host
state directory, its parent, the controller executable, Docker socket nor
SSH credentials may be exposed by the inbox.

.. _session_host:

The dedicated session host
--------------------------

The first host-native component of the maintenance work is ``spearka-session``,
a foreground process in C++20 under ``src/client/maintenance``. It is not a
daemon, listens on no network, and mounts no Docker socket, no credential and
no protected state. It exists only while its owner runs it with ``--auto``::

    spearka-session --auto

The owner's explicit opt-in is the only activation: it writes a private
activation file in ``~/.local/state/spearka-maintenance/session``, binds a
private Unix socket (mode 0600) in the same directory, and serves commands
through the ordinary shell of the account — no sudo, no elevation, no
per-operation filter and no question for each command. Ctrl-C ends it, kills
the command it is running and removes both files. A lock lets one host run at
a time; what a killed host left behind is replaced by the next one.

Alternatively, an operator can use ``spearka-connect restart
--persistent-host-session`` to run that same foreground program as the
transient user unit ``spearka-connect-host-session.service``. Its lifetime
is independent of containers and of bridge deployments, but not of the
user manager (no boot enablement). Its canonical socket and activation,
exclusive lock, peer checks and permissions are unchanged. The operator
can inspect or revoke that independent grant with ``spearka-connect
host-session-status`` or ``spearka-connect host-session-stop``. The
Maintenance Controller does not manage or stop that service.

Its client is the same program, used from another terminal of the same account
on the same machine::

    spearka-session --client \
        --socket ~/.local/state/spearka-maintenance/session/host.sock \
        [--timeout SECONDS] -- 'COMMAND'

The socket is always named, by its canonical path, which the host prints when
it starts. ``COMMAND`` is one argument, given to the shell of the host
unchanged. It runs in the directory the host was started in, with an empty
standard input, for 60 seconds unless told otherwise and 3600 at most. It is
killed with its process group at that limit, when the client goes away and
when the host is stopped. A background process that keeps an output open is
waited for until the limit: redirect its outputs to leave it running.
The host serves one client at a time.

The first line of the client's standard error is the report, and gives the
size in bytes of each output, which follow it on standard output and standard
error. Its stages are:

* ``refused``: nothing was attempted;
* ``attempted``: the shell could not be launched, nothing ran;
* ``started``: the command ran, and how it ended is not known;
* ``ended``: with the real exit code, or the signal.

The exit status is the one of the command, 128 plus the signal, or 125 when
there is none to give. 125 can also be the command's own: the report decides.
When no valid reply comes, the client says whether the command may have run;
it never tries another way to run it.

Host and client exchange one request and one reply on a connection, in the
framing of ``session_protocol.h``: a version, and sizes placed ahead of any
output, which must account for every byte. What a command prints cannot be
read as the report on it. A command is limited to 4096 bytes and each output
to 1 MiB; what exceeds it is dropped, and the report says so.

Nothing a client sends confers access. Each side asks the kernel for the user
of the other one, and refuses any but its own; each checks that the directory,
the socket and the activation are private to that user, the host again for
every request. Neither runs as root, and the host never runs inside a
container.

The user is the boundary: once the host is activated, every process of that
account that reaches the socket can run commands through it. The directory
above, like the state it is in, must never be mounted: a container gets a host
and a directory of its own.

.. _session_host_container:

From a container
----------------

A container reaches a host only when the operator starts it with::

    spearka --host-session

or, for every run, with ``SPEARKA_HOST_SESSION=1`` in ``local.conf``. The
launcher then runs ``spearka-session --auto --container DIR`` on the host, with
a directory made for this run in ``~/.local/state/spearka-sessions``, and mounts
that directory alone, read-only. The host ends with the launcher. Its commands
start in the directory ``spearka`` was typed in. The container keeps its user,
its capabilities and its other mounts.

In the container's shell, and in ``spearka-chat`` after a ``!``::

    spearka-session [--timeout SECONDS] -- 'COMMAND'

``COMMAND`` runs on the host with all the rights of the account: no sandbox, and
no question of its own. Whatever runs in that container can use it, Claude Code
and the model of ``spearka-chat`` included. For the model it is a command like
any other: refused in ``--safe`` and with ``--no-network``, asked for in
``--ask``, run in ``--auto``. A
session the bridge drives is refused by the client, and a container the bridge
starts for one is given no host. That guards against a
mistake and is not a barrier, so do not combine this option with a bridge whose
sessions run in ``--auto``.

It also reaches the controller's own state: the separation described at the top
of this page does not hold against a container started this way.

Checking it on a machine
------------------------

The standalone fixture covers the framing, both peer checks, refusals, bad and
truncated replies, the real exit and signal, the time limits and the
activation, over a private socket served by the function the host uses. The
listening loop of the host itself is not covered: the host refuses to run in
the container the fixture runs in. The fixture is **not** an end-to-end run.
On a new machine, do one outside any container:

#. Install from a reviewed commit, as in *Running it* above, which also
   installs ``spearka-session``.
#. In one terminal, in the directory the commands are meant for, run
   ``spearka-session --auto``, and leave it in the foreground.
#. In another, run the client on the socket the host printed, with ``-- 'printf
   hello; exit 3'``: the report must say ``ended, exit 3, stdout 5 bytes,
   stderr 0 bytes``.
#. End the host with Ctrl-C: the same client must then be refused.

One part of the harness uses this channel: the bridge ``spearka-connect
--host-session`` runs on the host (:ref:`bridge_host_session`). The launcher
does not. In a ``spearka-chat`` run on the host, outside any container, the
operator can type ``!spearka-session --client ...``: it is an ordinary command
of the account. A SPEARKA in a container has its own host, or none
(:ref:`session_host_container`).

Step by step
------------

``plan``, ``authorize`` and ``apply`` are the same work in separate commands::

    cd /opt/llm
    A="--parent /opt/llm --commit $(git -C spearka rev-parse develop)"
    C=$(docker ps -q --no-trunc --filter volume=/opt/llm/spearka-state)
    spearka-maintenance plan $A ${C:+--container $C}

``--branch NAME`` names another branch. The checkout must be on it, clean, and
the commit must descend from the one that is deployed, which the controller
records at the end of each run. The first time, name it with ``--previous
COMMIT``.

The container must bind the checkout and the state directory of the parent; no
other running container may use the directories. Without ``--container``, all
of them must be stopped already.

With ``--candidate WORKTREE``, a clean worktree beside the checkout holds the
commit and the checkout is on ``main``. ``--include-data`` renames the state
and image directories too, and goes with the renaming only.

``apply`` with the same options asks for one confirmation, then runs to the
end. To run without a question or a terminal, authorize the plan beforehand::

    spearka-maintenance authorize ... [--hours N]
    spearka-maintenance apply ... --preauthorized

An authorization serves once, for the same options, the same container and the
same version deployed, for 24 hours unless told otherwise.

The container is stopped: run the controller from another terminal than the
one of the container, and close the other jobs that use the directories.

What it does
------------

#. Clone the commit, dry-run the migration, build and test, check again. A
   failure here changes nothing.
#. Lay the code on the content of the image that is configured
   (``build-tiered.sh code``), under a name of its own.
#. Check that no turn runs and keep new ones out, in one operation
   (:ref:`running_turns`): a turn that runs defers the deployment. Then record
   the sessions the bridge drives, all idle, and put the conversations in a
   checkpoint (``CheckpointManager``).
#. Stop the bridge, the tunnel and the container, and check that no container
   uses the directories. Just before the container stops, a notice is written
   to the standard output of its first process, which is the terminal it was
   started in. This display is best effort: a shell joined with ``spearka
   --attach`` does not show it, and a failure to write it, or a terminal that
   does not take it within a few seconds, does not hold the deployment.
#. Check that the checkout is still the commit and nothing else, build and
   test, publish the binaries and give the new image its name; the former one
   stays as ``spearka-previous``. With a candidate, rename first with
   ``scripts/rename-checkouts.py`` where it is still to do (see
   :ref:`checkout_migration`), and fast-forward ``main``.
#. Start a background container of the parent directory with its bridge and
   tunnel (``spearka --attach spearka-connect start``), and check their status.
   The launcher used is the one of the commit, also for a rollback.
   ``spearka --attach`` joins that container, ``spearka --stop`` ends it.
#. Admit turns again and resume the sessions: each is started again in its
   directory with its own flags. Nothing is sent to it, since no request was cut.

A session resumed gets a new identifier, printed beside the former one. A
session is not continued when the bridge now gives other permission flags. A
chat opened by hand in the container is not started again by the controller, but
by the launcher of its terminal, as follows.

.. _terminal_continuity:

The terminal SPEARKA is open in
-------------------------------

``spearka`` stays in the foreground of its terminal while the container runs. When
a deployment stops that container, it says so and waits, then goes on in the same
terminal::

    spearka: SPEARKA is being updated to 1de45a1e0000. Waiting to resume in this terminal (Ctrl-C stops waiting)...
    spearka: SPEARKA is updated.
    spearka: resuming in container 0123456789ab.

It does so on one condition: a journal of the controller, in
``~/.local/state/spearka-maintenance``, names the full identifier of that container
and is on a step that stops it, or just after. No container can write there. After
``exit``, Ctrl-D, a crash or a refusal, ``spearka`` ends with the status it had.

What is opened again:

* ``spearka -- OPTIONS``, a ``spearka-chat`` started at once: the same command, with
  the same options;
* ``spearka``, then ``spearka-chat`` typed in the shell: a new shell, in which
  ``spearka-chat`` is opened with the options and in the directory it had. The
  shell notes them in ``terminals/`` of the state directory while the chat is in
  the foreground;
* ``spearka`` at its prompt, or running anything else: a new shell only, which says
  that what ran in the former one is not restored;
* ``spearka --attach``, with the shell or ``spearka-chat``: the same.

``spearka-chat`` loads its stored conversation, as at any start. One opened with
``--fresh`` was never stored, and starts empty again. What was typed in the prompt
and not sent is lost, and what is typed during the wait is dropped. No message is
sent again.

Where it is opened depends on the bridge. Beside a bridge of the host, the launcher
starts again with its own arguments, in a new container. Without one, the controller
accepts a single container (:ref:`several_containers`): the terminal joins the one
the controller started. That one must have the current directory, from the same
place on the host. A terminal started with ``--image``, ``--mount``,
``--import-file``, ``--toolchains`` or ``--corpus`` is not resumed there, nor one
whose ``--host-session`` it lacks: the launcher says so and ends.

The wait ends without resuming when the controller dies or leaves its rollback
unfinished, on Ctrl-C, and after 30 minutes (``SPEARKA_DEPLOY_WAIT``, in seconds).
After a rollback that succeeded, the terminal goes on with the former version.
Nothing is tried twice: another resumption needs another deployment that stops the
container then in use.

A session of the bridge, a launch without a terminal, ``--record``, ``--replay`` and a
command such as ``corpus`` are never resumed this way.

The launcher that runs is the one that waits: a terminal opened before this version
closes as it did. A copy of the launcher, in ``~/.local/bin`` or in a project, has to
be renewed first (``spearka --install``, ``spearka-init --refresh``). Without a
checkout bound in the container, the shell is the one of the image.

``test_launcher_terminal.py`` covers this on a pseudo-terminal, with a simulated
docker, controller and ``spearka-chat``. It does not show how a real docker ends a
terminal: watch the first deployment.

.. _running_turns:

Turns that run
--------------

No deployment interrupts a turn. One lock decides, ``turns.lock`` in the state
directory, a ``flock`` that the containers and the host share:

* a turn holds it shared, with others: a request to the model with its tools, a
  ``!`` command, ``/claude``, from a terminal, an editor or the bridge. The bridge
  takes it before it writes a message and keeps it until the prompt is back, and
  also while a session starts and during ``host_command``. ``claude`` typed in a
  container holds it for as long as it is open, even at its prompt, as nothing
  tells whether it works;
* the controller takes it alone, without waiting, just before it suspends the
  sessions, and keeps it until they are resumed or the run ends.

The kernel grants one or the other, so that no turn begins between the check and
the stop. It frees the lock of a process that dies: nothing is left to repair.
The file itself stays, and is empty.

**When a turn runs**, the deployment is deferred. Nothing is stopped, the commit
is not recorded as deployed nor as failed, and turns are admitted at once. The
journal says ``deferred``, and the log ``a turn is running`` or ``a session of the
bridge is not idle``. The timer tries again every minute. The lock is looked at
before the build too, so that a long turn does not cause a build each time; a
turn that begins during the build defers the deployment after it, and the next
attempt builds again. A request taken from the mailbox is kept by the journal.
By hand, ``spearka-deploy``, ``apply`` and ``resume`` end with the exit status 4:
run them again later. An authorization is not spent when the turn is seen before
the build; after it, authorize again.

**During a deployment**, a message or a new session is refused with ``SPEARKA is
being redeployed``, and nothing of it is sent. The local supervisor counts that as
a message it could not send, and parks.

**When it cannot be told** whether a session is idle, nothing is stopped: the
bridge does not answer, names another state, or the lock cannot be used.

Versions before the lock
~~~~~~~~~~~~~~~~~~~~~~~~

Three parts take part: the installed controller, the version deployed, and the
image of the containers. The controller recognizes the last two from the commit
deployed and from the ``claude`` launcher of each container.

* **New controller, former version running.** The bridge is asked for its
  sessions, and one that is not idle defers the deployment. A former bridge does
  not refuse a message that comes between this question and its stop, nor does it
  tell of a ``host_command`` that runs: send none meanwhile. What runs in a terminal of a former container cannot be seen. The
  timer therefore defers for as long as such a container is open; close it, or
  run ``spearka-deploy`` by hand once it is idle, which says so before it asks.
  An image that stays on a former version stays in this case.
* **Former controller, new commit.** It does not know the lock. ``bridge suspend``
  of the commit interrupts nothing and fails when a session is not idle: the
  deployment is rolled back, and that commit is marked as failed. A turn in a
  terminal is not seen, and is cut.

For the transition: turn the timer off (``spearka-deploy --auto off``), install the
controller from the commit (``scripts/install-maintenance.sh``), run
``spearka-deploy`` once everything is idle, then turn the timer on again.

A record written by a former version may hold a request that was cut. It is sent
back once, with a note to look at the present state first, except an operator
command (``!...``, ``/...``).

A bridge that runs on the host
------------------------------

A bridge started on the host (:ref:`bridge_host_session`) is found by the
controller itself: the process of the host that holds
``connect/bridge.lock`` of the state directory, and whose command line is the
one ``spearka-connect`` gives. It is stopped and started again on the host,
never in a container, by the ``spearka-connect`` of the commit, with the
permission mode, the thinking profile, the ``--host-session`` socket, the launch
directory and the watcher it had. ``host_command`` is not offered when it was
not. The journal and the authorization name these settings, so that ``resume``
and a rollback use them too. A container that ran beside it is stopped and
started again without a bridge; none is started where none ran.

``spearka-session --auto``, which the operator runs, is neither stopped nor
started. The session host of a container (``spearka --host-session``) ends with
that container, so maintenance refuses to stop it while the bridge depends on
that socket. Activate an independent host first, using ``spearka-connect
restart --persistent-host-session``. The controller checks actual command
execution through the existing socket both before stopping anything and after
restarting the bridge; a listed but unreachable socket is not success.
The probe is bounded. Run maintenance independently (for example through its
user systemd unit), not synchronously inside a ``host_command`` request to the
same single-command session host.

The deployment is refused before anything stops when:

* the bridge has an option that a restart would lose, such as
  ``--spearka-arg``, another port or another checkout;
* it is not the one recorded in the runtime directory (``SPEARKA_CONNECT_RUN``,
  else ``XDG_RUNTIME_DIR``): run the controller in a session that has the same;
* the key of the tunnel is not kept, or the directories are still to be renamed;
* a bridge holds the state directory and is found neither on the host nor in a
  container;
* the version deployed has no ``docker/spearka-chat-container``: a rollback
  could not start the bridge. That one deployment is done with the bridge
  stopped (:ref:`first_host_deployment`).

The containers of its sessions are known by the label
``spearka.bridge-session``. Those started before a version that sets it count as
other containers, and are stopped as such.

.. _several_containers:

Several containers
~~~~~~~~~~~~~~~~~~

Beside a bridge of the host, ``spearka-deploy`` accepts several SPEARKA
containers, terminals included. Each must bind the checkout and the state
directory, and have no label of another project. The plan, the journal and the
authorization hold their full identifiers. Each one that still runs is checked
again, told, then stopped, the background container last. One background
container is started in their place, also by a rollback; the launcher of each
terminal opens its own again (:ref:`terminal_continuity`). If one of them does not stop, those that still run are left as
they are.

A container that is not in the plan is never stopped: when it uses the
directories, the deployment is refused. A container that cannot be inspected
blocks too, unless a second list shows that it has ended. Without a bridge of
the host, any container could run the bridge: only one is accepted.
``--container`` still names one, and any other is then refused.

.. _first_host_deployment:

The first deployment to a bridge on the host
--------------------------------------------

The version deployed cannot run a bridge on the host, so nothing may depend on
one during this deployment. It is done offline: a failure puts the former version
back and starts nothing. The sessions of the bridge end and are not resumed.
Its stop cuts ``host_command`` too, so the work is done by a unit of the user's
systemd and never by a command sent through the bridge.

Commit first: the checkout must be clean, on ``develop``. Install the controller
of that commit (``scripts/install-maintenance.sh``), and check that
``spearka-deploy --auto status`` says ``off``. Note the settings of the bridge
with ``spearka-connect status``: they are given explicitly below.

Save this outside every mount, as ``~/.local/bin/spearka-first-host``, executable,
with the mode, thinking profile and socket the bridge had; leave out
``--host-session`` if ``host_command`` was not offered:

.. code-block:: bash

   #!/bin/bash
   connect=/opt/llm/spearka/docker/spearka-connect
   "$connect" stop || exit 1
   "$HOME/.local/bin/spearka-maintenance" apply "$@" --preauthorized
   status=$?

   # 3: deployed, with sessions left behind.

   [ "$status" = 0 ] || [ "$status" = 3 ] || exit "$status"
   exec "$connect" start --auto --thinking=unrestricted --net-watch \
       --host-session="$HOME/.local/state/spearka-maintenance/session/host.sock"

Then, in a terminal of the host. ``authorize`` checks the offline plan, so it
needs the bridge and the container stopped, and it asks the operator to type the
commit. What follows it asks nothing::

    cd /opt/llm
    spearka/docker/spearka-connect stop
    spearka --stop
    COMMIT=$(git -C spearka rev-parse develop)
    A="--parent /opt/llm --commit $COMMIT --previous FULL_COMMIT_DEPLOYED --image IMAGE"
    spearka-maintenance authorize $A
    systemd-run --user --collect --unit=spearka-first-host \
        --property=KillMode=process --setenv=SPEARKA_LAUNCH_ROOT=/opt/llm \
        ~/.local/bin/spearka-first-host $A

``IMAGE`` is the ``SPEARKA_IMAGE`` of ``local.conf``. ``KillMode=process`` lets the
bridge outlive the unit; ``SPEARKA_LAUNCH_ROOT`` is the directory its sessions
start in. ``journalctl --user -u spearka-first-host`` has the log. Afterwards
``spearka-maintenance status --commit $COMMIT`` must say ``complete`` and
``spearka-connect status`` must show the bridge and the tunnel ready. From then
on ``spearka-deploy`` handles the bridge of the host by itself.

When the unit fails, no bridge is started, and ``status`` tells what to do:

* ``refused``, or no journal: the checkout is as it was. Start the bridge on the
  host with the ``start`` line of the script and the same
  ``SPEARKA_LAUNCH_ROOT``;
* ``rolled-back``: the former version is in place, detached. It runs a bridge in
  a container only: ``spearka --attach spearka-connect start``, without
  ``host_command``. Before another attempt, stop it with ``spearka --stop`` and
  return with ``git switch develop``;
* ``running`` or ``rolling-back``: start nothing; repair what the log names, then
  run ``spearka-maintenance resume --commit $COMMIT``;
* ``complete``: only the last start failed. Read its log, then run it again.

Rollback and resume
-------------------

A failure from the suspension on is rolled back: the new container is
stopped, the former binaries, image, commit and names are put back, the former
version is started and its sessions continue. The working branch is never
moved: the checkout is detached on the former commit, and ``git switch
develop`` returns to the work. With a candidate, ``main`` goes back with ``git
reset --keep``. Both refuse rather than lose a local change; no file is deleted from a
checkout, and what is in the way is renamed ``*.aside-TIME``. A session left
behind does not cause a rollback: the exit status is then 3.

The journal names the step being run. After a crash or a power cut::

    spearka-maintenance status --commit FULL_GIT_COMMIT
    spearka-maintenance resume --commit FULL_GIT_COMMIT

``resume`` continues on that step, or continues the rollback, without a new
confirmation. Every step may be run twice. The lock of the turns is freed by the
crash: a turn begun since makes ``resume``, and the rollback, wait for it with the
exit status 4 and the journal as it is. When a rollback cannot finish, the
controller says which part failed; repair it, then run ``resume``.

Limits
------

Only the code of the image is renewed, not its corpora, index or standards,
and only on this machine: nothing is pushed to a registry. An image of another
name, or a base of the same version, keeps its code. Only turns are waited for: a
shell, an evaluation or a training started by hand in a container ends with it.
The tests simulate git, Docker and the launcher, with a
failure and an interruption at each command; the first run on a machine is
still to be watched. A local status says nothing of the access from ChatGPT
nor of an SSH target: verify both afterwards. Nothing is changed in the SSH
policy, the tunnel's credentials, Docker's permissions or the inference
server.
