/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
#include "controller.h"
#include <client/maintenance/inbox.h>
#include <cerrno>
#include <cstdio>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <map>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace sp_maintenance {

namespace fs = std::filesystem;

static const char *journal_header = "SPEARKA-JOURNAL/2";
static const char *authorization_header = "SPEARKA-AUTHORIZATION/2";
static const char *deployed_header = "SPEARKA-DEPLOYED/1";
static const char *automatic_header = "SPEARKA-AUTOMATIC/1";
static const char *base_policy_header = "SPEARKA-BASE-POLICY/1";

// The journal and the authorization carry what a run was allowed to do, which
// a version that does not know an operation must refuse rather than misread.
// Their header says the version; a journal of version 1 is read as it was.

/**
 * @brief Replaces a file as a whole, and returns once it would survive a power cut.
 *
 * @param path  The file.
 * @param text  Its content.
 * @return true on success.
 */

static bool write_file(const std::string &path, const std::string &text)
{
    const std::string fresh = path + ".new";
    int fd = open(fresh.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0)
        return false;
    size_t done = 0;
    while (done < text.size()) {
        ssize_t n = write(fd, text.data() + done, text.size() - done);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            break;
        done += static_cast<size_t>(n);
    }
    bool ok = done == text.size() && fsync(fd) == 0;
    ok = close(fd) == 0 && ok;
    if (!ok || rename(fresh.c_str(), path.c_str()) != 0)
        return false;
    int dir = open(fs::path(path).parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir < 0)
        return false;
    ok = fsync(dir) == 0;
    close(dir);
    return ok;
}

/**
 * @brief Reads a file, believed only when it is a private regular file of this user.
 *
 * @param path  The file.
 * @param text  Receives its content.
 * @return true on success.
 */

static bool read_file(const std::string &path, std::string &text)
{
    int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0)
        return false;
    struct stat st{};
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == getuid() &&
        !(st.st_mode & 077) && st.st_nlink == 1 && st.st_size <= 65536;
    text.clear();
    char buffer[4096];
    while (ok) {
        ssize_t n = read(fd, buffer, sizeof(buffer));
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 || text.size() > 65536)
            ok = false;
        if (n <= 0)
            break;
        text.append(buffer, static_cast<size_t>(n));
    }
    close(fd);
    return ok;
}

/**
 * @brief Writes a plan as the lines both files share.
 *
 * @param p         The plan.
 * @param previous  The commit that is deployed.
 * @return The lines.
 */

static std::string plan_fields(const Plan &p, const std::string &previous)
{
    std::string lines = "parent=" + p.parent + "\ncandidate=" + p.candidate + "\nbranch=" +
        p.branch + "\nimage=" + p.image + "\ncontainer=" + p.container + "\ncommit=" +
        p.request.commit + "\ninclude_data=" + (p.request.include_data ? "1" : "0") + "\nrename=" +
        (p.rename ? "1" : "0") + "\noperation=" +
        (p.request.operation.empty() ? std::string("redeploy") : p.request.operation) +
        "\nprevious=" + previous + "\n";

    // What the operator allowed is recorded so a run cut short rebuilds the
    // same base, and so the journal says what it was allowed to do.

    if (!p.base.entity.empty())
        lines += "base_entity=" + p.base.entity + "\nbase_corpora=" + p.base.corpora +
            "\nbase_private=" + p.base.private_dir + "\nbase_checkout=" + p.base.checkout +
            "\nbase_image=" + p.base.image + "\n";

    // Once it is stopped, nothing else tells how the bridge was started.

    if (p.host.on())
        lines += "host_mode=" + p.host.mode + "\nhost_thinking=" + p.host.thinking +
            "\nhost_session=" + p.host.session + "\nhost_root=" + p.host.root +
            "\nhost_run=" + p.host.run + "\nhost_watch=" + (p.host.watch ? "1" : "0") + "\n";

    // Left out when there are none, so that a plan of one container is written
    // as before.

    if (!p.others.empty()) {
        lines += "others=";
        for (size_t i = 0; i < p.others.size(); ++i)
            lines += (i ? " " : "") + p.others[i];
        lines += "\n";
    }
    return lines;
}

/**
 * @brief Reads the "name=value" lines of a file.
 *
 * @param text    The whole file.
 * @param header  The first line it must have.
 * @param fields  Receives the values by name.
 * @return true when every line is well formed and no name comes twice.
 */

static bool parse_fields(const std::string &text, const std::string &header,
                         std::map<std::string, std::string> &fields)
{
    std::istringstream lines(text);
    std::string line;
    if (!std::getline(lines, line) || line != header)
        return false;
    while (std::getline(lines, line)) {
        auto equal = line.find('=');
        if (equal == std::string::npos ||
            !fields.emplace(line.substr(0, equal), line.substr(equal + 1)).second)
            return false;
    }
    return true;
}

/**
 * @brief Tells whether a set of fields is exactly the one a journal may hold.
 *
 * A journal of version 1 names no operation and no policy. This version names
 * the operation, and carries the five fields of the policy when the operator
 * allowed one, the six of the bridge of the host when one runs, and the other
 * containers when there are some. Any other combination is refused rather than
 * read as something it is not.
 *
 * @param f         The fields.
 * @param version1  Whether this is a journal of version 1.
 * @return true when the set is one this reads.
 */

static bool journal_fields_known(const std::map<std::string, std::string> &f, bool version1)
{
    static const std::vector<std::string> plan = {"parent", "candidate", "branch", "image",
        "container", "commit", "include_data", "rename", "previous"};
    static const std::vector<std::string> base = {"base_entity", "base_corpora", "base_private",
        "base_checkout", "base_image"};
    static const std::vector<std::string> host = {"host_mode", "host_thinking", "host_session",
        "host_root", "host_run", "host_watch"};
    static const std::vector<std::string> state = {"state", "step"};
    std::vector<std::string> expected = plan;
    if (!version1) {
        expected.push_back("operation");
        if (f.count("base_entity"))
            expected.insert(expected.end(), base.begin(), base.end());
        if (f.count("host_mode"))
            expected.insert(expected.end(), host.begin(), host.end());
        if (f.count("others"))
            expected.push_back("others");
    }
    expected.insert(expected.end(), state.begin(), state.end());
    for (const std::string &name : expected)
        if (!f.count(name))
            return false;
    return f.size() == expected.size();
}

/**
 * @brief Writes the journal in the working directory of its plan.
 *
 * @param j  The journal.
 * @return true on success.
 */

bool save_journal(const Journal &j)
{
    return write_file(j.plan.work + "/journal", std::string(journal_header) + "\n" +
        plan_fields(j.plan, j.previous) + "state=" + j.state + "\nstep=" + j.step + "\n");
}

/**
 * @brief Reads the journal of a working directory.
 *
 * @param work  The directory.
 * @param j     Receives the journal.
 * @return true when there is a valid one.
 */

bool load_journal(const std::string &work, Journal &j)
{
    std::string text;
    std::map<std::string, std::string> f;
    if (!read_file(work + "/journal", text))
        return false;

    // A journal of version 1 is read as the redeploy it is, so that a run cut
    // short before the operation was named can still be resumed or rolled back.
    // A journal of a version this does not know is refused rather than misread.

    const bool version_one = text.starts_with("SPEARKA-JOURNAL/1\n");
    if (!parse_fields(text, version_one ? "SPEARKA-JOURNAL/1" : journal_header, f) ||
        !journal_fields_known(f, version_one))
        return false;
    j.plan.parent = f["parent"];
    j.plan.candidate = f["candidate"];
    j.plan.branch = f["branch"];
    j.plan.deployed = f["previous"];
    j.plan.image = f["image"];
    j.plan.container = f["container"];
    j.plan.request.commit = f["commit"];
    j.plan.request.include_data = f["include_data"] == "1";
    j.plan.rename = f["rename"] == "1";
    j.plan.request.operation = f.count("operation") ? f["operation"] : std::string("redeploy");
    if (f.count("base_entity")) {
        j.plan.base.entity = f["base_entity"];
        j.plan.base.corpora = f["base_corpora"];
        j.plan.base.private_dir = f["base_private"];
        j.plan.base.checkout = f["base_checkout"];
        j.plan.base.image = f["base_image"];
    }
    j.plan.host = {};
    if (f.count("host_mode")) {
        j.plan.host = {f["host_mode"], f["host_thinking"], f["host_session"], f["host_root"],
                       f["host_run"], f["host_watch"] == "1"};
        if (!host_bridge_ok(j.plan.host) || (f["host_watch"] != "0" && f["host_watch"] != "1"))
            return false;
    }
    j.plan.others.clear();
    if (f.count("others")) {
        std::istringstream ids(f["others"]);
        for (std::string id; ids >> id;)
            j.plan.others.push_back(id);
        if (j.plan.others.empty())
            return false;
    }
    j.plan.work = work;
    j.previous = f["previous"];
    j.state = f["state"];
    j.step = f["step"];
    return validate_plan(j.plan) && valid_commit(j.previous) && !j.state.empty() &&
        !j.step.empty();
}

/**
 * @brief Remembers the commit that was deployed.
 *
 * @param p  The plan that was applied.
 * @return true on success.
 */

bool save_deployed(const Plan &p)
{
    return write_file((fs::path(p.work).parent_path() / "deployed").string(),
        std::string(deployed_header) + "\nparent=" + p.parent + "\ncommit=" +
        p.request.commit + "\n");
}

/**
 * @brief Gives the commit that is deployed.
 *
 * @param p  A plan for the same directory.
 * @return The commit; "" when none was recorded.
 */

std::string load_deployed(const Plan &p)
{
    std::string text;
    std::map<std::string, std::string> f;
    if (!read_file((fs::path(p.work).parent_path() / "deployed").string(), text) ||
        !parse_fields(text, deployed_header, f) || f["parent"] != p.parent ||
        !valid_commit(f["commit"]))
        return "";
    return f["commit"];
}

/**
 * @brief Allows, or no longer allows, every commit of a branch to be deployed.
 *
 * @param p   Its parent and branch, with a working directory.
 * @param on  Whether it is allowed.
 * @return true on success.
 */

bool save_automatic(const Plan &p, bool on)
{
    const std::string path = (fs::path(p.work).parent_path() / "automatic").string();
    if (on)
        return write_file(path, std::string(automatic_header) + "\nparent=" + p.parent +
            "\nbranch=" + p.branch + "\n");
    std::error_code ec;
    fs::remove(path, ec);
    return !ec;
}

/**
 * @brief Tells whether every commit of a branch may be deployed.
 *
 * @param p  Its parent and branch, with a working directory.
 * @return true when the operator allowed it.
 */

bool load_automatic(const Plan &p)
{
    std::string text;
    std::map<std::string, std::string> f;
    return read_file((fs::path(p.work).parent_path() / "automatic").string(), text) &&
        parse_fields(text, automatic_header, f) && f.size() == 2 &&
        f["parent"] == p.parent && f["branch"] == p.branch;
}

/**
 * @brief Allows one plan to be applied once without a question.
 *
 * @param p         The plan.
 * @param previous  The commit that is deployed.
 * @param expires   When it ends, in seconds since the epoch.
 * @return true on success.
 */

bool save_authorization(const Plan &p, const std::string &previous, long long expires)
{
    return write_file(p.work + "/authorization", std::string(authorization_header) + "\n" +
        plan_fields(p, previous) + "expires=" + std::to_string(expires) + "\n");
}

/**
 * @brief Uses up the authorization of a plan.
 *
 * @param p         The plan.
 * @param previous  The commit that is deployed.
 * @param now       The time, in seconds since the epoch.
 * @param why       Receives the reason of a refusal.
 * @return true when it covers this plan; it is then spent.
 */

bool take_authorization(const Plan &p, const std::string &previous, long long now,
                        std::string &why)
{
    const std::string path = p.work + "/authorization";
    std::string text;
    if (!read_file(path, text)) {
        why = "no usable authorization for this commit: run authorize first";
        return false;
    }
    const std::string expected = std::string(authorization_header) + "\n" +
        plan_fields(p, previous) + "expires=";
    if (!text.starts_with(expected)) {
        why = "the authorization is for another plan, or the version deployed has changed since";
        return false;
    }
    std::istringstream rest(text.substr(expected.size()));
    long long expires = 0;
    if (!(rest >> expires) || now >= expires) {
        why = "the authorization has expired";
        return false;
    }

    // Spent before anything is done with it: it never serves twice.

    if (rename(path.c_str(), (path + ".used").c_str()) != 0) {
        why = "the authorization cannot be marked as used";
        return false;
    }
    return true;
}

/**
 * @brief Writes a rebuild policy of the host.
 *
 * @param path    The file.
 * @param policy  What to write; an empty entity takes the policy away.
 * @return true on success.
 */

bool save_base_policy(const std::string &path, const BasePolicy &policy)
{
    if (policy.entity.empty()) {
        std::error_code ec;
        fs::remove(path, ec);
        return !ec;
    }
    return write_file(path, std::string(base_policy_header) + "\nentity=" + policy.entity +
        "\ncorpora=" + policy.corpora + "\nprivate_dir=" + policy.private_dir +
        "\ncheckout=" + policy.checkout + "\nimage=" + policy.image + "\n");
}

/**
 * @brief Reads a rebuild policy of the host, or none.
 *
 * The file is read by the same rules as every other file of the state
 * directory: a regular file of this user, that nobody else may read or write,
 * and that is not a link. A policy naming a path that is not one of the host's
 * own is not a policy this will run.
 *
 * @param path     The file.
 * @param policy   Receives it.
 * @param why      Receives the reason of a refusal.
 * @return true when the operator allowed a base rebuild on this host.
 */

bool load_base_policy(const std::string &path, BasePolicy &policy, std::string &why)
{
    std::string text;
    std::map<std::string, std::string> f;
    if (!read_file(path, text) || !parse_fields(text, base_policy_header, f) || f.size() != 5) {
        why = "no base policy: the operator has not allowed a rebuild on this host";
        return false;
    }
    policy.entity = f["entity"];
    policy.corpora = f["corpora"];
    policy.private_dir = f["private_dir"];
    policy.checkout = f["checkout"];
    policy.image = f["image"];
    if (policy.entity.empty() || policy.corpora.empty() || policy.checkout.empty()) {
        why = "the base policy is incomplete";
        return false;
    }
    if (!path_ok(policy.checkout) || (!policy.private_dir.empty() && !path_ok(policy.private_dir))) {
        why = "the base policy names a path that is not one of the host's own";
        return false;
    }
    if (!image_ok(policy.image) && !policy.image.empty()) {
        why = "the base policy names an image that is not one of this machine's";
        return false;
    }
    return true;
}

/**
 * @brief Moves a request aside, so that it is not read twice.
 *
 * The moved request is kept under a name of the state directory that nothing
 * else writes; a failed move leaves the request where it is, to be refused
 * again rather than lost.
 *
 * @param path  The request.
 * @return true when it is moved.
 */

static bool move_request(const std::string &path)
{
    const std::string aside = path + ".handled-" + std::to_string(time(nullptr));
    return rename(path.c_str(), aside.c_str()) == 0 || errno == ENOENT;
}

RequestOutcome take_request(const std::string &state, const std::string &head, std::string &why)
{
    RequestOutcome outcome;
    const std::string path = state + "/request";
    std::string text;

    // Nothing is there to read: the mailbox is empty, and that is not a refusal.

    if (!read_file(path, text)) {
        std::error_code ec;
        if (fs::exists(path) && !fs::is_symlink(path))
            why = "the request cannot be read";
        return outcome;
    }
    outcome.present = true;

    Request request;
    if (!parse_request(text, request)) {
        why = "the request is not one request of a closed operation";
        move_request(path);
        return outcome;
    }

    // It must name exactly the head given: a request for another commit is
    // refused rather than taken for this one's.

    if (request.commit != head) {
        why = "the request does not name the head of the branch";
        move_request(path);
        return outcome;
    }

    // A rebuild runs against what the operator allowed on this host, never
    // against what a request named: no policy, no rebuild.

    if (request.operation == "rebuild_base") {
        BasePolicy policy;
        if (!load_base_policy(state + "/base-policy", policy, why)) {
            move_request(path);
            return outcome;
        }
        outcome.base = policy;
    }

    outcome.taken = true;
    outcome.request = request;
    move_request(path);
    return outcome;
}

/**
 * @brief Takes a proposal only from the independently configured host inbox.
 *
 * @param state The protected host state directory.
 * @param head The exact commit.
 * @param why Receives the reason of refusal.
 * @return An explicit receipt or refusal; neither authorizes deployment.
 */

static ProposalOutcome take_external_proposal(const std::string &state,
					       const std::string &head, std::string &why)
{
	ProposalOutcome outcome;
	const std::string path = state + "/inbox-config";
	struct stat st{};
	if (lstat(path.c_str(), &st) != 0 && errno == ENOENT)
		return outcome;

	outcome.present = true;
	InboxConfig config;
	if (!load_inbox_config(path, config, why).empty())
		return outcome;

	// No ancestor or descendant of protected host state may be exposed.
	std::error_code ec;
	const std::string protected_path = fs::canonical(state, ec).string();
	if (ec || config.inbox == protected_path ||
	    config.inbox.starts_with(protected_path + "/") ||
	    protected_path.starts_with(config.inbox + "/")) {
		why = "the configured inbox overlaps protected state";
		return outcome;
	}

	Proposal proposal;
	const InboxStatus status = take_inbox_proposal(config, head, proposal, why);
	if (status == InboxStatus::empty) {
		outcome.present = false;
		return outcome;
	}
	if (status == InboxStatus::refused)
		return outcome;

	if (proposal.include_data) {
		why = "an inbox proposal cannot enable data access";
		return outcome;
	}
	if (proposal.operation == "rebuild_base" &&
	    !load_base_policy(state + "/base-policy", outcome.base, why))
		return outcome;

	// A protected, exclusive receipt prevents duplicate submissions for the
	// same commit and operation. The shared directory contains no authority.
	const std::string receipt = state + "/proposal-received-" + proposal.commit +
				    "-" + proposal.operation;
	const int fd = open(receipt.c_str(), O_WRONLY | O_CREAT | O_EXCL |
			    O_NOFOLLOW | O_CLOEXEC, 0600);
	if (fd < 0) {
		why = "the protected receipt already exists or cannot be recorded";
		return outcome;
	}
	bool saved = fsync(fd) == 0;
	if (close(fd) != 0)
		saved = false;
	const int dir = open(state.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	if (dir < 0)
		saved = false;
	else {
		if (fsync(dir) != 0)
			saved = false;
		close(dir);
	}
	if (!saved) {
		why = "the protected receipt could not be persisted";
		return outcome;
	}

	outcome.taken = true;
	outcome.proposal = proposal;
	return outcome;
}

ProposalOutcome take_proposal(const std::string &state, const std::string &head, std::string &why)
{
    ProposalOutcome outcome;
    why.clear();
    const std::string path = state + "/proposal";
    std::string text;

    // Nothing is there to read: the inbox is empty, and that is not a refusal.

    if (!read_file(path, text)) {
        if (fs::exists(path) && !fs::is_symlink(path)) {
            why = "the proposal cannot be read";
            return outcome;
        }
        return take_external_proposal(state, head, why);
    }
    outcome.present = true;

    Proposal proposal;
    if (!parse_proposal(text, proposal)) {
        why = "the proposal is not one proposal of a closed operation";
        move_request(path);
        return outcome;
    }

    // It must name exactly the head given: a proposal for another commit is
    // refused rather than taken for this one's.

    if (proposal.commit != head) {
        why = "the proposal does not name the head of the branch";
        move_request(path);
        return outcome;
    }

    // A rebuild runs against what the operator allowed on this host, never
    // against what a proposal named: no policy, no rebuild.

    if (proposal.operation == "rebuild_base") {
        BasePolicy policy;
        if (!load_base_policy(state + "/base-policy", policy, why)) {
            move_request(path);
            return outcome;
        }
        outcome.base = policy;
    }

    outcome.taken = true;
    outcome.proposal = proposal;
    move_request(path);
    return outcome;
}

}
