/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <client/maintenance/propose.h>
#include <client/maintenance/request.h>
#include <string>
#include <vector>

namespace sp_maintenance {

/**
 * @brief What the operator allowed the host to rebuild.
 *
 * Every field is chosen on the host, by the operator, and nothing here is
 * taken from a request: a request names an operation and a commit, and the
 * controller decides what that operation may run against.
 */

struct BasePolicy {
    std::string entity;
    std::string corpora;
    std::string private_dir;
    std::string checkout;
    std::string image;
};

/**
 * @brief How the bridge that runs on the host was started.
 *
 * It is read from the running bridge, never chosen here: a deployment gives it
 * back what the operator gave, and adds nothing. An empty mode means that no
 * bridge runs on the host.
 */

struct HostBridge {
	std::string mode;
	std::string thinking;

	// The socket of the session host; "" when host_command is not offered.

	std::string session;

	// The directory sessions start in, and the one of the runtime records.

	std::string root;
	std::string run;
	bool watch = false;

	/**
	 * @brief Tells whether a bridge runs on the host.
	 *
	 * @return true when one does.
	 */

	bool on() const { return !mode.empty(); }

	/**
	 * @brief Compares every setting.
	 *
	 * @return true when all are the same.
	 */

	bool operator==(const HostBridge &) const = default;
};

struct Plan {
    std::string parent;
    std::string candidate;
    std::string container;
    Request request;

    // Without a candidate the commit is the head of this branch, in the
    // checkout itself, and "deployed" is the commit its binaries are from.

    std::string branch = "main";
    std::string deployed;

    // The image the launcher runs, brought to the commit too; "" leaves it.

    std::string image;

    // The directories still have their former names.

    bool rename = false;

    // What the operator allowed, when the request asks for a base rebuild.
    // Empty leaves the plan a redeploy, however the request reads.

    BasePolicy base;

    // Private to the host operator: no container may see these paths.

    std::string work;
    std::string program;

    // The bridge to stop and start again on the host, beside any container.

    HostBridge host{};

	// The other SPEARKA containers of the directories, only beside a bridge of
	// the host: they are stopped with "container", and not started again.

	std::vector<std::string> others{};
};

class Runner {
public:
    virtual ~Runner() = default;

    /**
     * @brief Runs a command and waits for it.
     *
     * @param args    The program, by its path, and its arguments.
     * @param output  Receives its standard output; null to show it.
     * @return true when it ended with status 0.
     */

    virtual bool run(const std::vector<std::string> &args,
                     std::string *output = nullptr) = 0;

    /**
     * @brief Gives where the processes of the machine are described.
     *
     * @return The process file system.
     */

    virtual std::string processes() const { return "/proc"; }
};

// What a run has reached. "step" names the step being run, so that a run cut
// short starts again on it: every step may be run twice.

struct Journal {
    Plan plan;
    std::string previous;
    std::string state;
    std::string step;

	// Set by execute() when it stopped for a running turn, to be run again
	// later; not written in the file.

	bool deferred = false;
};

// Journal states. A deferred run stopped nothing and starts over.

inline constexpr const char *DEFERRED = "deferred";

inline constexpr const char *RUNNING = "running";
inline constexpr const char *REFUSED = "refused";
inline constexpr const char *COMPLETE = "complete";
inline constexpr const char *ROLLING_BACK = "rolling-back";
inline constexpr const char *ROLLED_BACK = "rolled-back";

/**
 * @brief Tells whether a path is absolute, normalized and free of blanks and "|".
 *
 * @param path  The path.
 * @return true when it may be used in a plan.
 */

bool path_ok(const std::string &path);

/**
 * @brief Tells whether a name is that of an image, with its tag.
 *
 * The form is checked here; whether the image is on this machine is asked of
 * docker, by usable_image().
 *
 * @param image  The name.
 * @return true when it is well formed.
 */

bool image_ok(const std::string &image);

/**
 * @brief Tells whether an image is one the controller can bring to a commit.
 *
 * @param plan    Its image.
 * @param runner  Runs docker.
 * @return true when it is a tagged image of this machine.
 */

bool usable_image(const Plan &plan, Runner &runner);

/**
 * @brief Finds the containers that run SPEARKA on the directories of a plan.
 *
 * @param plan        The plan, with its bridge of the host; receives the container
 *                    to start again, "" when none runs, and the others.
 * @param runner      Runs docker.
 * @param background  Set when all are the launcher's background containers, cleared
 *                    when closing them closes somebody's terminal.
 * @param why         Receives the reason of a failure.
 * @return true when there is one at most, or a bridge of the host beside them.
 */

bool find_container(Plan &plan, Runner &runner, bool &background, std::string &why);

/**
 * @brief Checks the settings of a bridge of the host.
 *
 * @param host  The settings.
 * @return true when a bridge can be started with them.
 */

bool host_bridge_ok(const HostBridge &host);

/**
 * @brief Tells whether a bridge serves a state directory, wherever it runs.
 *
 * @param state  The state directory.
 * @param held   Receives the answer.
 * @return true when it could be told.
 */

bool bridge_held(const std::string &state, bool &held);

/**
 * @brief Reads the bridge of the host that serves a state directory.
 *
 * @param proc    The process file system.
 * @param state   The state directory.
 * @param source  The checkout.
 * @param host    Receives its settings; empty when no bridge runs on the host.
 * @param why     Receives the reason of a refusal.
 * @return true when there is none, or one that can be stopped and started again.
 */

bool read_host_bridge(const std::string &proc, const std::string &state, const std::string &source,
		      HostBridge &host, std::string &why);

/**
 * @brief Finds the bridge that runs on the host on the directories of a plan.
 *
 * @param plan    The plan; receives the bridge.
 * @param runner  The machine.
 * @param why     Receives the reason of a refusal.
 * @return true when there is none, or one that can be stopped and started again.
 */

bool find_host_bridge(Plan &plan, const Runner &runner, std::string &why);

/**
 * @brief Allows, or no longer allows, every commit of a branch to be deployed.
 *
 * @param plan  Its parent and branch, with a working directory.
 * @param on    Whether it is allowed.
 * @return true on success.
 */

bool save_automatic(const Plan &plan, bool on);

/**
 * @brief Tells whether every commit of a branch may be deployed.
 *
 * @param plan  Its parent and branch, with a working directory.
 * @return true when the operator allowed it.
 */

bool load_automatic(const Plan &plan);

/**
 * @brief Reads a rebuild policy of the host, or none.
 *
 * The policy is written by the operator, in the state directory the controller
 * keeps private, and is read again for every run: taking it away ends the
 * permission at once. It names the entity and the directories the base is
 * built from, and never anything the agent chose.
 *
 * @param path     The file.
 * @param policy   Receives it.
 * @param why      Receives the reason of a refusal.
 * @return true when the operator allowed a base rebuild on this host.
 */

bool load_base_policy(const std::string &path, BasePolicy &policy, std::string &why);

/**
 * @brief Writes a rebuild policy, and takes it away.
 *
 * @param path    The file.
 * @param policy  What to write; an empty entity takes it away.
 * @return true on success.
 */

bool save_base_policy(const std::string &path, const BasePolicy &policy);

/**
 * @brief Checks the form of a plan, without looking at the machine.
 *
 * @param plan  The plan.
 * @return true when every field is well formed.
 */

bool validate_plan(const Plan &plan);

/**
 * @brief Tells whether a directory still holds the former names.
 *
 * @param parent  The directory of the checkouts.
 * @return true when the checkout is under its former name, or there is none.
 */

bool needs_rename(const std::string &parent);

/**
 * @brief Remembers the commit that was deployed.
 *
 * @param plan  The plan that was applied.
 * @return true on success.
 */

bool save_deployed(const Plan &plan);

/**
 * @brief Gives the commit that is deployed.
 *
 * @param plan  A plan for the same directory.
 * @return The commit; "" when none was recorded.
 */

std::string load_deployed(const Plan &plan);

// What a pending request of the mailbox made of the read.

struct RequestOutcome {
    // Whether a request file was there at all.
    bool present = false;

    // Whether it was taken: well formed, naming exactly the head, and, for a
    // rebuild, covered by a whole policy of the host.
    bool taken = false;

    // What it asked for, when taken; for a rebuild, the policy it runs against.
    Request request;
    BasePolicy base;

    // Why it was refused, when present but not taken.
    std::string why;
};

/**
 * @brief Reads the one pending request of the mailbox of a state directory.
 *
 * The mailbox is the narrow channel the operator drops a request into, in the
 * state directory no container reaches; an agent cannot write it. A request is
 * taken when it is exactly one request of a closed operation, names exactly
 * the head given, and, for a rebuild, is covered by a whole policy of the host
 * read again here. A request that is refused, and one that is taken, are moved
 * aside, so that neither is read twice.
 *
 * @param state  The state directory.
 * @param head   The exact commit the branch is on.
 * @param why    Receives the reason of a refusal.
 * @return What the read made of it.
 */

RequestOutcome take_request(const std::string &state, const std::string &head, std::string &why);

// What a pending proposal of the inbox made of the read.

struct ProposalOutcome {
    // Whether a proposal file was there at all.
    bool present = false;

    // Whether it was taken: well formed, naming exactly the head, and, for a
    // rebuild, covered by a whole policy of the host.
    bool taken = false;

    // What it asked for, when taken; for a rebuild, the policy it runs against.
    Proposal proposal;
    BasePolicy base;

    // Why it was refused, when present but not taken.
    std::string why;
};

/**
 * @brief Reads the one pending proposal of the inbox of a state directory.
 *
 * The inbox is the narrow channel the operator drops a proposal into, in the
 * state directory no container reaches; an agent cannot write it. A proposal is
 * taken when it is exactly one proposal of a closed operation, names exactly
 * the head given, and, for a rebuild, is covered by a whole policy of the host
 * read again here. A proposal that is refused, and one that is taken, are moved
 * aside, so that neither is read twice.
 *
 * @param state  The state directory.
 * @param head   The exact commit the branch is on.
 * @param why    Receives the reason of a refusal.
 * @return What the read made of it.
 */

ProposalOutcome take_proposal(const std::string &state, const std::string &head, std::string &why);

/**
 * @brief Checks that a plan may be applied, without changing anything.
 *
 * @param plan      The plan.
 * @param runner    Runs git and docker.
 * @param previous  Receives the commit that is deployed.
 * @param why       Receives the reason of a refusal.
 * @return true when it may.
 */

bool preflight(const Plan &plan, Runner &runner, std::string &previous, std::string &why);

/**
 * @brief Tells whether no turn runs, before the work of a deployment is begun.
 *
 * It only spares a build: execute() decides again, and keeps new turns out.
 *
 * @param plan      The plan.
 * @param runner    Runs the commands.
 * @param deferred  A run of this commit was deferred: the copy it built is
 *                  asked about the sessions, for a bridge that takes no lock.
 * @param why       Receives what runs, or why it cannot be told.
 * @return true when nothing runs.
 */

bool turns_idle(const Plan &plan, Runner &runner, bool deferred, std::string &why);

/**
 * @brief Tells whether the containers of a plan take the lock of the turns.
 *
 * Those of a version before it work without a sign of it on the host.
 *
 * @param plan    The plan, with its containers and the commit deployed.
 * @param runner  Runs git and docker.
 * @return true when the version deployed and every container do.
 */

bool turns_gated(const Plan &plan, Runner &runner);

/**
 * @brief Runs the plan of a journal from the step it names.
 *
 * No turn is interrupted: one that runs when something is to be stopped defers
 * the run, and none can begin from then until the sessions are resumed. A
 * failure once the sessions are being suspended is rolled back before this
 * returns.
 *
 * @param journal  The journal, kept up to date on disk.
 * @param runner   Runs the commands.
 * @param why      Receives what went wrong, if anything.
 * @return true when the new version runs, even with sessions left behind.
 */

bool execute(Journal &journal, Runner &runner, std::string &why);

/**
 * @brief Writes the journal in the working directory of its plan.
 *
 * @param journal  The journal.
 * @return true on success.
 */

bool save_journal(const Journal &journal);

/**
 * @brief Reads the journal of a working directory.
 *
 * @param work     The directory.
 * @param journal  Receives the journal.
 * @return true when there is a valid one.
 */

bool load_journal(const std::string &work, Journal &journal);

/**
 * @brief Allows one plan to be applied once without a question.
 *
 * @param plan      The plan.
 * @param previous  The commit that is deployed.
 * @param expires   When it ends, in seconds since the epoch.
 * @return true on success.
 */

bool save_authorization(const Plan &plan, const std::string &previous, long long expires);

/**
 * @brief Uses up the authorization of a plan.
 *
 * @param plan      The plan.
 * @param previous  The commit that is deployed.
 * @param now       The time, in seconds since the epoch.
 * @param why       Receives the reason of a refusal.
 * @return true when it covers this plan; it is then spent.
 */

bool take_authorization(const Plan &plan, const std::string &previous, long long now,
                        std::string &why);

}