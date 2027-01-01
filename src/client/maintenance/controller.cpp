/* SPDX-License-Identifier: Apache-2.0 */
#include "controller.h"
#include <client/maintenance/turn_gate.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <map>
#include <set>
#include <sstream>

namespace sp_maintenance {

namespace fs = std::filesystem;

static const char *env = "/usr/bin/env";
static const char *git = "/usr/bin/git";
static const char *docker = "/usr/bin/docker";
static const char *cmake = "/usr/bin/cmake";
static const char *ctest = "/usr/bin/ctest";
static const char *python = "/usr/bin/python3";

/**
 * @brief Tells whether a path is absolute, normalized and free of blanks and "|".
 *
 * @param s  The path.
 * @return true when it may be used in a plan.
 */

bool path_ok(const std::string &s)
{
    if (s.empty() || s[0] != '/' || s == "/" || s.size() > 4096)
        return false;
    for (unsigned char c : s)
        if (c <= 32 || c == 127 || c == '|')
            return false;
    return fs::path(s).lexically_normal().string() == s && s.back() != '/';
}

/**
 * @brief Tells whether a name is that of an image, with its tag.
 *
 * @param image  The name.
 * @return true when it is well formed.
 */

bool image_ok(const std::string &image)
{
    const auto colon = image.rfind(':'), slash = image.rfind('/');
    return !image.empty() && image[0] != '-' && image[0] != ':' && colon != std::string::npos &&
        colon + 1 < image.size() && (slash == std::string::npos || slash < colon) &&
        image.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                                "0123456789._/:-") == std::string::npos;
}

/**
 * @brief Tells whether a base policy is whole, or none at all.
 *
 * A rebuild runs against what the operator allowed, never against what a
 * request or a checkout named: an empty entity means no rebuild was allowed
 * and the plan stays a redeploy, and any policy that is there must name every
 * directory and image the rebuild builds from. A half policy is refused, so
 * that no run can reach a docker tag with an empty name.
 *
 * @param base  The policy.
 * @return true when it is whole or none.
 */

static bool base_policy_ok(const BasePolicy &base)
{
    if (base.entity.empty())
        return true;
    return !base.corpora.empty() && !base.checkout.empty() && !base.image.empty() &&
        path_ok(base.checkout) &&
        (base.private_dir.empty() || path_ok(base.private_dir)) && image_ok(base.image);
}

/**
 * @brief Checks the other containers a plan stops.
 *
 * Without a bridge of the host, any of them could run the bridge: the plan
 * then has one container only. The count keeps the journal within what is read.
 *
 * @param p  The plan.
 * @return true when there are none, or distinct full identifiers.
 */

static bool others_ok(const Plan &p)
{
	std::set<std::string> seen{p.container};

	if (p.others.empty())
		return true;

	if (p.container.empty() || !p.host.on() || p.others.size() > 64)
		return false;

	for (const auto &id : p.others)
		if (id.size() != 64 || !valid_commit(id) || !seen.insert(id).second)
			return false;

	return true;
}

/**
 * @brief Checks the form of a plan, without looking at the machine.
 *
 * @param p  The plan.
 * @return true when every field is well formed.
 */

bool validate_plan(const Plan &p)
{
    const bool sibling = path_ok(p.candidate) &&
        fs::path(p.candidate).parent_path() == fs::path(p.parent) &&
        p.candidate != p.parent + "/spear" && p.candidate != p.parent + "/spearka";
    return path_ok(p.parent) && (p.candidate.empty() ? !p.rename : sibling) &&
        !p.branch.empty() && p.branch[0] != '-' &&
        p.branch.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                                   "0123456789._/-") == std::string::npos &&
        (p.image.empty() || image_ok(p.image)) && valid_commit(p.request.commit) &&
        (p.container.empty() || (p.container.size() == 64 && valid_commit(p.container))) &&
        base_policy_ok(p.base) && (!p.host.on() || host_bridge_ok(p.host)) && others_ok(p);
}

/**
 * @brief Checks that a directory is the root of a checkout without local changes.
 *
 * @param r     Runs git.
 * @param path  The checkout.
 * @param head  Receives its commit.
 * @return true when it is clean.
 */

static bool git_clean(Runner &r, const std::string &path, std::string &head)
{
    std::string status, top;
    return r.run({git, "-C", path, "rev-parse", "--show-toplevel"}, &top) &&
        top == path + "\n" &&
        r.run({git, "-C", path, "rev-parse", "HEAD"}, &head) &&
        !head.empty() && head.back() == '\n' &&
        (head.pop_back(), valid_commit(head)) &&
        r.run({git, "--no-optional-locks", "-C", path, "status", "--porcelain=v1",
               "--untracked-files=all"}, &status) && status.empty();
}

/**
 * @brief Reads the commit a checkout is on.
 *
 * @param r     Runs git.
 * @param path  The checkout.
 * @param head  Receives the commit.
 * @return true on success.
 */

static bool read_head(Runner &r, const std::string &path, std::string &head)
{
    if (!r.run({git, "-C", path, "rev-parse", "HEAD"}, &head) || head.empty())
        return false;
    if (head.back() == '\n')
        head.pop_back();
    return valid_commit(head);
}

/**
 * @brief Tells whether two paths are the same or one holds the other.
 *
 * @param a  A path.
 * @param b  Another.
 * @return true when they overlap.
 */

static bool overlap(const fs::path &a, const fs::path &b)
{
    auto i = a.begin();
    auto j = b.begin();
    while (i != a.end() && j != b.end()) {
        if (*i != *j)
            return false;
        ++i;
        ++j;
    }
    return true;
}


/**
 * @brief Tells whether a path exists, a dangling link included.
 *
 * @param path  The path.
 * @return true when there is something there.
 */

static bool present(const fs::path &path)
{
    std::error_code ec;
    return fs::exists(fs::symlink_status(path, ec));
}

/**
 * @brief Tells whether a path is a directory and not a link to one.
 *
 * @param path  The path.
 * @return true for a real directory.
 */

static bool real_directory(const fs::path &path)
{
    std::error_code ec;
    return fs::is_directory(fs::symlink_status(path, ec));
}

struct Container {
    std::string id;
    std::vector<std::string> labels;

    // The session of a bridge of the host it runs; "" for any other container.

    std::string session;
    std::vector<std::pair<fs::path, std::string>> mounts;
};

/**
 * @brief Reads the labels and mounts of a running container.
 *
 * @param r   Runs docker.
 * @param id  The full identifier.
 * @param c   Receives the container.
 * @return true when it runs and could be read.
 */

static bool inspect(Runner &r, const std::string &id, Container &c)
{
    std::string text;
    if (!r.run({docker, "inspect", "--type", "container", "--format",
        "{{.Id}}\n{{.State.Running}}\n{{index .Config.Labels \"spearka.editor\"}}\n{{index .Config.Labels \"spear.editor\"}}\n{{index .Config.Labels \"spearka.bridge-session\"}}\n{{range .Mounts}}{{printf \"%s|%s\\n\" .Source .Destination}}{{end}}",
        id}, &text))
        return false;
    std::istringstream lines(text);
    std::string running, label, former;
    if (!std::getline(lines, c.id) || c.id != id || !std::getline(lines, running) ||
        running != "true" || !std::getline(lines, label) || !std::getline(lines, former) ||
        !std::getline(lines, c.session))
        return false;
    if (c.session == "<no value>")
        c.session.clear();
    for (const auto &value : {label, former})
        if (!value.empty() && value != "<no value>")
            c.labels.push_back(value);
    for (std::string line; std::getline(lines, line);) {
        if (line.empty())
            continue;
        auto sep = line.find('|');
        if (sep == std::string::npos || line.find('|', sep + 1) != std::string::npos)
            return false;
        std::string src = line.substr(0, sep), dst = line.substr(sep + 1);
        if (src.empty() || src[0] != '/' || dst.empty() || dst[0] != '/')
            return false;

        // Former-name aliases are followed. Docker's own volumes cannot be
        // looked into by an ordinary user, and are taken as they are named.

        std::error_code ec;
        fs::path canonical = fs::weakly_canonical(src, ec);
        if (ec == std::errc::permission_denied)
            canonical = fs::path(src).lexically_normal();
        else if (ec)
            return false;
        c.mounts.emplace_back(canonical, dst);
    }
    return true;
}

/**
 * @brief Lists the running containers.
 *
 * @param r    Runs docker.
 * @param ids  Receives their full identifiers.
 * @return true on success.
 */

static bool running_ids(Runner &r, std::vector<std::string> &ids)
{
    std::string text;
    if (!r.run({docker, "ps", "--no-trunc", "-q"}, &text))
        return false;
    std::istringstream list(text);
    for (std::string id; std::getline(list, id);) {
        if (id.size() != 64 || !valid_commit(id))
            return false;
        ids.push_back(id);
    }
    return true;
}

/**
 * @brief Tells whether one of some containers runs.
 *
 * @param r        Runs docker.
 * @param wanted   Their full identifiers.
 * @param running  Receives the answer.
 * @return true when docker could be asked.
 */

static bool is_running(Runner &r, const std::vector<std::string> &wanted, bool &running)
{
    std::vector<std::string> ids;
    if (!running_ids(r, ids))
        return false;
    running = std::find_first_of(ids.begin(), ids.end(), wanted.begin(), wanted.end()) != ids.end();
    return true;
}

/**
 * @brief Reads a container that was listed, unless it ended since.
 *
 * It has ended only when a second list no longer has it: one that still runs
 * and cannot be read is a failure.
 *
 * @param r     Runs docker.
 * @param id    The full identifier.
 * @param c     Receives the container.
 * @param gone  Receives whether it ended.
 * @return true when it was read or has ended.
 */

static bool inspect_listed(Runner &r, const std::string &id, Container &c, bool &gone)
{
	bool running = true;

	gone = false;
	if (inspect(r, id, c))
		return true;

	gone = is_running(r, {id}, running) && !running;

	return gone;
}

/**
 * @brief Gives the containers a plan stops, in that order.
 *
 * The one to start again comes last: while any of them runs, that one was not
 * stopped by the controller.
 *
 * @param p  The plan.
 * @return Their full identifiers.
 */

static std::vector<std::string> planned_ids(const Plan &p)
{
	std::vector<std::string> ids = p.others;

	if (!p.container.empty())
		ids.push_back(p.container);

	return ids;
}

/**
 * @brief Gives where one of the renamed directories is now.
 *
 * @param p       The plan.
 * @param suffix  "", "-private", "-state" or "-images".
 * @return Its present path, under either name.
 */

static std::string data_path(const Plan &p, const std::string &suffix)
{
    const std::string now = p.parent + "/spearka" + suffix;
    return real_directory(now) ? now : p.parent + "/spear" + suffix;
}

/**
 * @brief Finds the bridge that runs on the host on the directories of a plan.
 *
 * @param p    The plan; receives the bridge.
 * @param r    The machine.
 * @param why  Receives the reason of a refusal.
 * @return true when there is none, or one that can be stopped and started again.
 */

bool find_host_bridge(Plan &p, const Runner &r, std::string &why)
{
	std::error_code ec, ec_source;
	const std::string state = fs::weakly_canonical(data_path(p, "-state"), ec).string();
	const std::string source = fs::weakly_canonical(data_path(p, ""), ec_source).string();

	if (ec || ec_source) {
		why = "the directories of " + p.parent + " cannot be read";
		return false;
	}

	return read_host_bridge(r.processes(), state, source, p.host, why);
}

/**
 * @brief Finds the containers that run SPEARKA on the directories of a plan.
 *
 * The containers of the sessions a bridge of the host drives are not among
 * them. The one to start again is the launcher's background container when
 * there is one. What each of them mounts is checked by preflight().
 *
 * @param p           The plan, with its bridge of the host; receives the container
 *                    to start again, "" when none runs, and the others.
 * @param r           Runs docker.
 * @param background  Set when all are the launcher's background containers, cleared
 *                    when closing them closes somebody's terminal.
 * @param why         Receives the reason of a failure.
 * @return true when there is one at most, or a bridge of the host beside them.
 */

bool find_container(Plan &p, Runner &r, bool &background, std::string &why)
{
    std::vector<std::string> ids;
    bool canonical = false;
    p.container.clear();
    p.others.clear();
    background = true;
    if (!running_ids(r, ids)) {
        why = "the running containers cannot be listed";
        return false;
    }
    for (const auto &id : ids) {
        Container c;
        bool gone = false;
        if (!inspect_listed(r, id, c, gone)) {
            why = "container " + id.substr(0, 12) + " cannot be inspected";
            return false;
        }
        if (gone || !c.session.empty())
            continue;
        for (const auto &[from, to] : c.mounts) {
            if (to != "/state" || from != data_path(p, "-state"))
                continue;
            if (!p.container.empty() && !p.host.on()) {
                why = "several containers run SPEARKA there: close all but one";
                return false;
            }
            const bool labelled =
                std::find(c.labels.begin(), c.labels.end(), p.parent) != c.labels.end();
            background = background && labelled;
            if (p.container.empty() || (labelled && !canonical)) {
                if (!p.container.empty())
                    p.others.push_back(p.container);
                p.container = id;
                canonical = labelled;
            } else {
                p.others.push_back(id);
            }
        }
    }
    return true;
}

/**
 * @brief Checks who uses the directories of the plan.
 *
 * @param p        The plan.
 * @param r        Runs docker.
 * @param why      Receives the reason of a refusal.
 * @param online   Whether the containers of the plan and the sessions of the
 *                 bridge of the host may still run.
 * @param planned  Receives the containers of the plan that run, with where each
 *                 has the checkout; may be null.
 * @return true when no other container uses them, and none reaches the controller.
 */

static bool check_containers(const Plan &p, Runner &r, std::string &why, bool online,
                             std::map<std::string, std::string> *planned = nullptr)
{
    const std::vector<std::string> accepted =
        online ? planned_ids(p) : std::vector<std::string>{};
    std::vector<std::string> ids;
    if (!running_ids(r, ids)) {
        why = "the running containers cannot be listed";
        return false;
    }
    for (const auto &id : ids) {
        Container c;
        std::string checkout;
        bool gone = false;
        if (!inspect_listed(r, id, c, gone)) {
            why = "container " + id.substr(0, 12) + " cannot be inspected";
            return false;
        }
        if (gone)
            continue;
        bool affected = false, source = false, state = false, ours = false;
        for (const auto &label : c.labels)
            ours = ours || label == p.parent;
        const std::vector<std::string> suffixes = p.request.include_data ?
            std::vector<std::string>{"", "-private", "-state", "-images"} :
            std::vector<std::string>{"", "-private"};
        for (const auto &[from, to] : c.mounts) {
            for (const auto &own : {p.work, p.program})
                if (!own.empty() && overlap(from, own)) {
                    why = "container " + id.substr(0, 12) + " can reach " + own +
                        ": keep the controller and its state out of every mount";
                    return false;
                }
            for (const auto &suffix : suffixes)
                for (const auto &name : {"spear", "spearka"})
                    if (overlap(from, fs::path(p.parent) / (name + suffix)))
                        affected = true;
            if (from == data_path(p, "") &&
                (to == "/opt/llm/spear" || to == "/opt/llm/spearka")) {
                source = true;
                checkout = to;
            }
            if (to == "/state" && (from == fs::path(p.parent) / "spear-state" ||
                                   from == fs::path(p.parent) / "spearka-state"))
                state = true;
        }
        if (std::find(accepted.begin(), accepted.end(), id) != accepted.end()) {

            // The launcher labels only the containers an editor shares. A
            // terminal session has no label: its two binds identify it.

            if (!source || !state || (!c.labels.empty() && !ours)) {
                why = "container " + id.substr(0, 12) + " is not a SPEARKA session of " + p.parent;
                return false;
            }
            if (planned)
                planned->emplace(id, checkout);
        } else if ((affected || ours) &&
                   !(online && p.host.on() && state && !c.session.empty())) {
            why = "another running container uses the directories: " + id.substr(0, 12);
            return false;
        }
    }
    return true;
}

/**
 * @brief Tells whether a directory still holds the former names.
 *
 * @param parent  The directory of the checkouts.
 * @return true when the checkout is under its former name, or there is none.
 */

bool needs_rename(const std::string &parent)
{
    return !real_directory(parent + "/spearka");
}

/**
 * @brief Verify that the operator's existing host grant can actually run a command.
 *
 * A listed socket is not proof of a live session. Bound the whole exchange,
 * including connection and authentication, so a busy host cannot hang maintenance.
 * Never start or activate a session host here: its lifetime is the operator's.
 */

static bool host_session_ready(const Plan &p, Runner &r, std::string &why)
{
	const HostBridge &host = p.host;

	if (host.session.empty())
		return true;

	const char *home = getenv("HOME");

	if (!home || !path_ok(home) || !r.run({"/usr/bin/timeout", "--kill-after=1s", "8s",
		    std::string(home) + "/.local/bin/spearka-session", "--socket", host.session,
		    "--timeout", "2", "--", "true"})) {
		why = "the host session does not answer: activate an independent session with "
		      "spearka-connect restart --persistent-host-session";
		return false;
	}

	return true;
}

/**
 * @brief Checks that the bridge is where the plan has it, and can be put back.
 *
 * @param p         The plan.
 * @param r         Runs git, and gives the processes.
 * @param previous  The commit that is deployed.
 * @param why       Receives the reason of a refusal.
 * @return true when it is.
 */

static bool check_bridge(const Plan &p, Runner &r, const std::string &previous, std::string &why)
{
	Plan now = p;
	bool held = false;

	if (!find_host_bridge(now, r, why))
		return false;

	if (now.host != p.host) {
		why = p.host.on() ? "the bridge of the host was stopped or started otherwise since" :
			"a bridge runs on the host, which the plan does not know";
		return false;
	}

	if (!p.host.on()) {
		if (!p.container.empty())
			return true;

		if (!bridge_held(data_path(p, "-state"), held) || held) {
			why = "a bridge serves " + data_path(p, "-state") +
				" and is found neither in a container nor on the host";
			return false;
		}

		return true;
	}

	// The launcher owns these sockets and removes them when its container ends.
	// An independent grant has to be activated explicitly, not by maintenance.
	if ((!p.container.empty() || !p.others.empty()) &&
	    p.host.session.find("/spearka-sessions/") != std::string::npos) {
		why = "the host session belongs to a container that maintenance would stop: "
		      "use spearka-connect restart --persistent-host-session";
		return false;
	}

	if (p.rename) {
		why = "a bridge runs on the host: stop it before the directories are renamed";
		return false;
	}

	if (!r.run({git, "-C", data_path(p, ""), "cat-file", "-e",
		    previous + ":docker/spearka-chat-container"})) {
		why = "the version deployed cannot run a bridge on the host, so that a rollback could "
		      "not start it: stop that bridge, deploy, then start it again";
		return false;
	}

	// A key given for one run only went with the shell that gave it.

	std::error_code ec;
	const std::string key = data_path(p, "-state") + "/connect/control-plane.key";

	if (!getenv("CONTROL_PLANE_API_KEY") && (fs::file_size(key, ec) == 0 || ec)) {
		why = "the tunnel of the host could not be started again: its key is not kept in " + key;
		return false;
	}

	return host_session_ready(p, r, why);
}

/**
 * @brief Checks that a plan may be applied, without changing anything.
 *
 * @param p         The plan.
 * @param r         Runs git and docker.
 * @param previous  Receives the commit that is deployed.
 * @param why       Receives the reason of a refusal.
 * @return true when it may.
 */

bool preflight(const Plan &p, Runner &r, std::string &previous, std::string &why)
{
    if (!validate_plan(p)) {
        why = "invalid plan";
        return false;
    }
    const std::string old = data_path(p, "");
    std::error_code ec;
    if (p.rename != needs_rename(p.parent)) {
        why = "the directories were renamed since";
        return false;
    }
    if (p.rename && present(p.parent + "/spearka")) {
        why = p.parent + "/spearka exists and is not a directory";
        return false;
    }
    if (!p.rename && p.request.include_data) {
        why = "--include-data goes with the renaming, which is done";
        return false;
    }
    if (fs::canonical(old, ec) != old || ec) {
        why = old + " is not a plain directory";
        return false;
    }
    if (!p.candidate.empty() && (fs::canonical(p.candidate, ec) != p.candidate || ec)) {
        why = p.candidate + " is not a plain directory";
        return false;
    }
    std::string head, branch;
    if (!git_clean(r, old, previous) ||
        !r.run({git, "-C", old, "symbolic-ref", "--short", "HEAD"}, &branch) ||
        branch != p.branch + "\n") {
        why = old + " is not a clean checkout of " + p.branch;
        return false;
    }
    if (p.candidate.empty()) {
        head = previous;
        previous = p.deployed;
        if (head != p.request.commit) {
            why = p.branch + " is not on the commit";
            return false;
        }
        if (!valid_commit(previous)) {
            why = "the commit that is deployed is not known: name it with --previous";
            return false;
        }
    } else if (!git_clean(r, p.candidate, head) || head != p.request.commit) {
        why = p.candidate + " is not a clean checkout of the commit";
        return false;
    }
    if (!r.run({git, "-C", old, "merge-base", "--is-ancestor", previous, head})) {
        why = "the commit does not descend from the one that is deployed";
        return false;
    }
    std::map<std::string, std::string> planned;
    if (!check_bridge(p, r, previous, why) || !check_containers(p, r, why, true, &planned))
        return false;

    // Another container that was closed since leaves nothing to stop.

    if (!p.container.empty() && !planned.count(p.container)) {
        why = "the container named is not running";
        return false;
    }
    return true;
}

struct Context {
    Journal &j;
    Runner &r;
    std::string why;

	// The lock that keeps new turns out; -1 while they are admitted.

	int gate = -1;

	// What failed did so because a turn runs.

	bool deferred = false;

	/**
	 * @brief Admits the turns again, however the run ended.
	 */

	~Context() { turn_gate_release(gate); }

    const Plan &p() const { return j.plan; }
    std::string source() const { return p().work + "/source"; }
    std::string prebuilt() const { return p().work + "/build"; }
    std::string checkout() const { return data_path(p(), ""); }
    std::string built() const
    {
        return checkout() + "/build-maintenance-" + p().request.commit.substr(0, 12);
    }
    std::string backup() const
    {
        return checkout() + "/build-maintenance-previous-" + j.previous.substr(0, 12);
    }
};

/**
 * @brief Renames what is at a path, which is then free.
 *
 * Nothing is ever deleted from a checkout.
 *
 * @param path  The path.
 * @return true on success.
 */

static bool set_aside(const std::string &path)
{
    if (!present(path))
        return true;
    const std::string base = path + ".aside-" + std::to_string(time(nullptr));
    std::string to = base;
    for (int i = 1; present(to); ++i)
        to = base + "-" + std::to_string(i);
    std::error_code ec;
    fs::rename(path, to, ec);
    return !ec;
}

/**
 * @brief Builds a source tree in a new directory and runs the tests of the migration.
 *
 * @param c       The run.
 * @param source  The source tree.
 * @param dir     The build directory; a former one is set aside.
 * @return true on success.
 */

static bool build(Context &c, const std::string &source, const std::string &dir)
{
    std::error_code ec;
    if (!set_aside(dir) || !fs::create_directory(dir, ec) || ec)
        return false;
    return c.r.run({cmake, "-S", source, "-B", dir,
                    "-DSPEARKA_WERROR=ON", "-DSPEARKA_BUILD_SNR=OFF", "-DSPEARKA_BUILD_TESTS=ON",
                    "-DSPEARKA_BIN_DIR=" + dir + "/bin"}) &&
        c.r.run({cmake, "--build", dir, "-j", "4"}) &&
        c.r.run({ctest, "--test-dir", dir, "--output-on-failure", "--no-tests=error", "-R",
                 "maintenance|checkout_migration|ssh|handover"});
}

/**
 * @brief Clones the commit out of the reach of the containers.
 *
 * They can write the candidate, so nothing is run from there: git checks
 * every object it copies, and the copy is what is built and run.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool copy_source(Context &c)
{
    std::error_code ec;
    std::string head;
    fs::remove_all(c.source(), ec);
    return !ec &&
        c.r.run({git, "clone", "--quiet", "--no-local", "--no-checkout",
                 c.checkout(), c.source()}) &&

        // A worktree may be on a commit no branch holds.

        c.r.run({git, "-C", c.source(), "fetch", "--quiet", "--no-tags",
                 c.p().candidate.empty() ? c.checkout() : c.p().candidate, "HEAD"}) &&
        c.r.run({git, "-C", c.source(), "checkout", "--quiet", "--detach",
                 c.p().request.commit}) &&
        git_clean(c.r, c.source(), head) && head == c.p().request.commit;
}

/**
 * @brief Runs the script that renames the directories.
 *
 * @param c        The run.
 * @param options  Its options besides the directories; none for a dry run.
 * @return true on success.
 */

static bool migration(Context &c, const std::vector<std::string> &options)
{
    std::vector<std::string> args{python, c.source() + "/scripts/rename-checkouts.py",
                                  "--parent", c.p().parent};
    if (c.p().request.include_data)
        args.push_back("--include-data");
    args.insert(args.end(), options.begin(), options.end());
    return c.r.run(args);
}

/**
 * @brief Step: dry-runs the renaming.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool migration_plan(Context &c)
{
    return !c.p().rename || migration(c, {});
}

/**
 * @brief Step: builds and tests the copy, while everything still runs.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool prebuild(Context &c)
{
	std::error_code ec;

	// The controller's own copy, not a checkout: a deferred run left one.

	fs::remove_all(c.prebuilt(), ec);

    return !ec && build(c, c.source(), c.prebuilt());
}

/**
 * @brief Step: checks the plan again, the build having taken time.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool revalidate(Context &c)
{
    std::string head;
    if (!preflight(c.p(), c.r, head, c.why))
        return false;
    if (head != c.j.previous)
        c.why = "the version deployed has changed";
    return head == c.j.previous;
}

/**
 * @brief Runs one half of the handover of the sessions, from the copy built.
 *
 * @param p        The plan.
 * @param r        Runs the command.
 * @param command  The half and its own options.
 * @param active   Receives whether it refused because a session works; null for
 *                 the half that does not.
 * @return true on success.
 */

static bool sessions(const Plan &p, Runner &r, const std::vector<std::string> &command,
		     bool *active = nullptr)
{
	std::vector<std::string> args{p.work + "/build/bin/spearka-chat", "bridge"};
	std::string out;

	args.insert(args.end(), command.begin(), command.end());
	args.insert(args.end(), {"--state-dir", data_path(p, "-state"),
				 "--record", p.work + "/sessions.json",
				 "--store", p.work + "/checkpoints"});

	if (!active)
		return r.run(args);

	const bool ok = r.run(args, &out);

	*active = !ok && out.starts_with("active ");
	std::fputs(out.c_str(), stderr);

	return ok;
}

/**
 * @brief Keeps new turns out, once none runs.
 *
 * Both are one operation of the kernel: no turn begins between the two. The
 * lock is kept until the sessions are resumed or the run ends.
 *
 * @param c  The run; deferred is set when a turn runs.
 * @return true when no turn runs, and none will.
 */

static bool hold_turns(Context &c)
{
	const std::string state = data_path(c.p(), "-state");
	bool busy = false;

	// Without a state directory nothing runs that could use it.

	if (c.gate >= 0 || !present(state))
		return true;

	c.gate = turn_gate_take(state, true, busy);

	if (c.gate >= 0) {
		std::fputs("No turn runs; new ones wait for the end of the deployment.\n", stderr);
		return true;
	}

	c.deferred = busy;
	c.why = busy ? "a turn is running" : state + "/turns.lock cannot be used";

	return false;
}

/**
 * @brief Tells whether no turn runs, before the work of a deployment is begun.
 *
 * It only spares a build: execute() decides again, and keeps new turns out.
 *
 * @param p         The plan.
 * @param r         Runs the commands.
 * @param deferred  A run of this commit was deferred: the copy it built is
 *                  asked about the sessions, for a bridge that takes no lock.
 * @param why       Receives what runs, or why it cannot be told.
 * @return true when nothing runs.
 */

bool turns_idle(const Plan &p, Runner &r, bool deferred, std::string &why)
{
	const std::string state = data_path(p, "-state");
	bool busy = false, active = false;

	if (present(state)) {
		int gate = turn_gate_take(state, true, busy);

		if (gate < 0) {
			why = busy ? "a turn is running" : state + "/turns.lock cannot be used";
			return false;
		}

		turn_gate_release(gate);
	}

	if (!deferred || !present(p.work + "/build/bin/spearka-chat") ||
	    sessions(p, r, {"suspend", "--check"}, &active))
		return true;

	why = active ? "a session of the bridge is not idle" :
		"it cannot be told whether the sessions of the bridge are idle";

	return false;
}

/**
 * @brief Tells whether the containers of a plan take the lock of the turns.
 *
 * Those of a version before it work without a sign of it on the host. The
 * launcher of Claude Code is laid with the code of an image: it tells for both.
 *
 * @param p  The plan, with its containers and the commit deployed.
 * @param r  Runs git and docker.
 * @return true when the version deployed and every container do.
 */

bool turns_gated(const Plan &p, Runner &r)
{
	if (!r.run({git, "-C", data_path(p, ""), "cat-file", "-e",
		    p.deployed + ":src/include/client/maintenance/turn_gate.h"}))
		return false;

	for (const auto &id : planned_ids(p))
		if (!r.run({docker, "exec", id, "grep", "-q", "turns.lock", "/usr/local/bin/claude"}))
			return false;

	return true;
}

/**
 * @brief Step: records the sessions of the bridge, all idle.
 *
 * The lock tells of the turns of this version; the bridge is asked as well, as
 * one of an earlier version does not take it.
 *
 * @param c  The run; deferred is set when a session is not idle.
 * @return true on success.
 */

static bool suspend_sessions(Context &c)
{
	bool running = c.p().host.on();

	if (!running && c.p().container.empty())
		return true;

	if (!running && !is_running(c.r, {c.p().container}, running))
		return false;

	if (!running || sessions(c.p(), c.r, {"suspend"}, &c.deferred))
		return true;

	if (c.deferred)
		c.why = "a session of the bridge is not idle";

	return false;
}

/**
 * @brief Tells the terminal of a container that it is about to be stopped.
 *
 * Best effort: the message goes to the standard output of the container's first
 * process, and a failure to show it is ignored. The command is fixed, and has
 * the user and the rights of the container.
 *
 * @param c   The run.
 * @param id  The full identifier.
 */

static void notify_container(Context &c, const std::string &id)
{
	// A terminal whose output is suspended would block the write: the time
	// limit keeps it from holding the deployment.

	c.r.run({docker, "exec", id, "timeout", "-k", "1", "3", "sh", "-c",
		 "printf '\\r\\nSPEARKA: The Maintenance Controller is updating the Docker image. "
		 "This container will stop and restart automatically.\\r\\n' > /proc/1/fd/1"});
}

/**
 * @brief Step: stops the containers, with the bridge and the tunnel one may run.
 *
 * Beside a bridge of the host they run neither: the next step stops them there.
 * Each terminal is told just before, as far as that is possible. The checks are
 * made again before each stop, and only containers of the plan are stopped.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool stop_container(Context &c)
{
    for (const auto &id : planned_ids(c.p())) {
        std::map<std::string, std::string> planned;
        if (!check_containers(c.p(), c.r, c.why, true, &planned))
            return false;
        const auto found = planned.find(id);
        if (found == planned.end())
            continue;
        if (!c.p().host.on() &&
            !c.r.run({docker, "exec", id, found->second + "/docker/spearka-connect", "stop"}))
            return false;
        notify_container(c, id);

        // One that ended by itself meanwhile cannot be stopped, and need not be.

        bool running = true;
        if (!c.r.run({docker, "stop", "-t", "30", id}) &&
            (!is_running(c.r, {id}, running) || running)) {
            c.why = "container " + id.substr(0, 12) + " does not stop";
            return false;
        }
    }
    return true;
}

/**
 * @brief Runs spearka-connect on the host, on the bridge of the plan.
 *
 * It is the one of the copy, as the launcher is.
 *
 * @param c        The run.
 * @param command  Its arguments.
 * @return true on success.
 */

static bool host_connect(Context &c, const std::vector<std::string> &command)
{
	std::vector<std::string> args{env, "SPEARKA_SOURCE=" + c.checkout(),
				      "SPEARKA_STATE_DIR=" + data_path(c.p(), "-state"),
				      "SPEARKA_CONNECT_RUN=" + c.p().host.run,
				      "SPEARKA_LAUNCH_ROOT=" + c.p().host.root,
				      c.source() + "/docker/spearka-connect"};

	args.insert(args.end(), command.begin(), command.end());

	return c.r.run(args);
}

/**
 * @brief Stops the containers of sessions whose bridge is gone.
 *
 * A bridge that had to be killed leaves them. One that ends meanwhile is no
 * failure: what is left is looked for afterwards.
 *
 * @param c  The run.
 * @return true when the containers could be listed.
 */

static bool stop_session_containers(Context &c)
{
	std::vector<std::string> ids;

	if (!running_ids(c.r, ids))
		return false;

	for (const auto &id : ids) {
		Container found;

		if (!inspect(c.r, id, found) || found.session.empty())
			continue;

		for (const auto &[from, to] : found.mounts)
			if (to == "/state" && from == data_path(c.p(), "-state"))
				c.r.run({docker, "stop", "-t", "30", id});
	}

	return true;
}

/**
 * @brief Step: stops the bridge and the tunnel of the host, and their sessions.
 *
 * The session host is another program, the operator's: it is left alone.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool stop_host_bridge(Context &c)
{
	bool held = false;

	if (!c.p().host.on())
		return true;

	if (!host_connect(c, {"stop"}) || !stop_session_containers(c)) {
		c.why = "the bridge of the host or its sessions could not be stopped";
		return false;
	}

	if (!bridge_held(data_path(c.p(), "-state"), held) || held) {
		c.why = "a bridge still serves " + data_path(c.p(), "-state");
		return false;
	}

	return true;
}

/**
 * @brief Step: checks that no container and no bridge uses the directories any more.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool verify_offline(Context &c)
{
    bool held = false;
    if (!check_containers(c.p(), c.r, c.why, false))
        return false;
    if (!bridge_held(data_path(c.p(), "-state"), held) || held) {
        c.why = "a bridge still serves " + data_path(c.p(), "-state");
        return false;
    }
    return true;
}

/**
 * @brief Step: renames the directories, keeping links at the former names.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool rename_directories(Context &c)
{
    return !c.p().rename || migration(c, {"--apply", "--offline"});
}

/**
 * @brief Step: moves main to the commit.
 *
 * In place it is there already: the sessions may have worked until they were
 * suspended, and what they left must be the commit and nothing else.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool fast_forward(Context &c)
{
    const std::string at = c.checkout(), &commit = c.p().request.commit;
    std::string head;
    if (!git_clean(c.r, at, head))
        return false;
    if (head == commit)
        return true;
    return head == c.j.previous && c.r.run({git, "-C", at, "merge", "--ff-only", commit}) &&
        git_clean(c.r, at, head) && head == commit;
}

/**
 * @brief Step: builds and tests the renamed checkout.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool build_checkout(Context &c)
{
    // A backup from an earlier redeployment is not this one's.

    return set_aside(c.backup()) && build(c, c.checkout(), c.built());
}

/**
 * @brief Step: puts the binaries just built in place, keeping the former ones.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool publish(Context &c)
{
    const std::string bin = c.checkout() + "/bin", fresh = c.built() + "/bin";
    std::error_code ec;

    // Published before the run was cut short.

    if (!present(fresh))
        return real_directory(bin);
    if (!real_directory(fresh))
        return false;
    if (present(bin)) {
        if (!real_directory(bin) || present(c.backup()))
            return false;
        fs::rename(bin, c.backup(), ec);
        if (ec)
            return false;
    }
    fs::rename(fresh, bin, ec);
    return !ec;
}

/**
 * @brief Runs the launcher on the checkout, in the background container.
 *
 * It is the launcher of the copy, also to start the former version again: the
 * commit reviewed is the one known to drive that container.
 *
 * @param c        The run.
 * @param command  Its arguments.
 * @return true on success.
 */

static bool launcher(Context &c, const std::vector<std::string> &command)
{
    std::vector<std::string> args{env, "SPEARKA_SOURCE=" + c.checkout(),
                                  c.source() + "/scripts/docker/spearka"};
    args.insert(args.end(), command.begin(), command.end());
    return c.r.run(args);
}

/**
 * @brief Starts the bridge and the tunnel where the plan has them.
 *
 * On the host every setting is named, so that none is taken from a record that
 * changed meanwhile, and host_command is offered only when it was.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool start_bridge(Context &c)
{
	const HostBridge &host = c.p().host;

	if (!host.on())
		return launcher(c, {"--attach", "spearka-connect", "start"});

	const size_t blank = host.thinking.find(' ');
	std::vector<std::string> command{"start", "--" + host.mode,
					 "--thinking=" + host.thinking.substr(0, blank)};

	if (blank != std::string::npos)
		command.push_back("--thinking-budget=" + host.thinking.substr(blank + 1));

	if (!host.session.empty())
		command.push_back("--host-session=" + host.session);

	command.push_back(host.watch ? "--net-watch" : "--no-net-watch");

	return host_connect(c, command);
}

/**
 * @brief Tells whether a bridge that is not the plan's serves the state directory.
 *
 * @param c  The run; its reason is set when one does, or when it cannot be told.
 * @return true when another attempt to start would fail as well.
 */

static bool bridge_conflict(Context &c)
{
	Plan now = c.p();
	bool held = false;

	if (!find_host_bridge(now, c.r, c.why))
		return true;

	if (!c.p().host.on()) {
		if (now.host.on())
			c.why = "a bridge of the host serves " + data_path(c.p(), "-state");

		return now.host.on();
	}

	if (now.host.on() || (bridge_held(data_path(c.p(), "-state"), held) && !held))
		return false;

	c.why = "another bridge serves " + data_path(c.p(), "-state");

	return true;
}

/**
 * @brief Step: starts the container, the bridge and the tunnel.
 *
 * Beside a bridge of the host, a container is started only where one ran.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool start(Context &c)
{
    if (c.p().host.on() && !c.p().container.empty() && !launcher(c, {"--attach", "true"}))
        return false;

    // The tunnel may need a second attempt; starting twice starts nothing twice.

    return start_bridge(c) || (!bridge_conflict(c) && start_bridge(c));
}

/**
 * @brief Step: checks that the bridge and the tunnel answer.
 *
 * Where nothing ran before, nothing is left running: the start was the check.
 * A bridge of the host must have the settings it had.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool verify_status(Context &c)
{
    if (c.p().host.on()) {
        Plan now = c.p();
        if (!host_connect(c, {"status"}) || !find_host_bridge(now, c.r, c.why))
            return false;
        if (now.host != c.p().host) {
            c.why = "the bridge of the host does not have its former settings";
            return false;
        }
        return host_session_ready(now, c.r, c.why);
    }
    return launcher(c, {"--attach", "spearka-connect", "status"}) &&
        (!c.p().container.empty() || launcher(c, {"--stop"}));
}

/**
 * @brief Step: admits the turns again, and starts the recorded sessions.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool resume_sessions(Context &c)
{
	turn_gate_release(c.gate);

    if (!present(c.p().work + "/sessions.json"))
        return true;
    return sessions(c.p(), c.r, {"resume", "--commit", c.p().request.commit});
}

/**
 * @brief Gives the name an image has beside the one in use.
 *
 * The repository changes and not the tag, which says what the image is.
 *
 * @param image  The image in use.
 * @param kind   "next" or "previous".
 * @return The name.
 */

static std::string image_beside(const std::string &image, const std::string &kind)
{
    const auto colon = image.rfind(':');
    return image.substr(0, colon) + "-" + kind + image.substr(colon);
}

/**
 * @brief Gives the identifier of an image.
 *
 * @param r      Runs docker.
 * @param image  Its name.
 * @return The identifier; "" when there is no such image here.
 */

static std::string image_id(Runner &r, const std::string &image)
{
    std::string ids;
    if (!r.run({docker, "image", "ls", "--no-trunc", "--quiet", "--filter",
                "reference=" + image}, &ids))
        return "";
    return ids.substr(0, ids.find('\n'));
}

/**
 * @brief Tells whether an image is one the controller can bring to a commit.
 *
 * @param p  Its image.
 * @param r  Runs docker.
 * @return true when it is a tagged image of this machine.
 */

bool usable_image(const Plan &p, Runner &r)
{
    return image_ok(p.image) && !image_id(r, p.image).empty();
}

/**
 * @brief Step: lays the code of the copy on the content of the image.
 *
 * The result has a name of its own: the image in use does not change yet.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool build_image(Context &c)
{
    const std::string &image = c.p().image;
    if (image.empty())
        return true;
    const std::string next = image_beside(image, "next");
    const bool content = !image_id(c.r, image + "-content").empty();
    return c.r.run({docker, "tag", content ? image + "-content" : image, next + "-content"}) &&
        c.r.run({c.source() + "/scripts/docker/build-tiered.sh", "code", "--tag", next}) &&
        !image_id(c.r, next).empty();
}

/**
 * @brief Step: gives the image just built the name of the one in use.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool publish_image(Context &c)
{
    const std::string &image = c.p().image;
    if (image.empty())
        return true;
    const std::string next = image_beside(image, "next"), id = image_id(c.r, next);
    if (id.empty())
        return false;
    return id == image_id(c.r, image) ||
        (c.r.run({docker, "tag", image, image_beside(image, "previous")}) &&
         c.r.run({docker, "tag", next, image}));
}

/**
 * @brief Gives the former image its name back.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool restore_image(Context &c)
{
    const std::string &image = c.p().image;
    if (image.empty())
        return true;
    const std::string id = image_id(c.r, image_beside(image, "next"));
    return id.empty() || id != image_id(c.r, image) ||
        c.r.run({docker, "tag", image_beside(image, "previous"), image});
}

/**
 * @brief Removes the names the builds of the image and of the base needed.
 *
 * An image that was not published goes with its name.
 *
 * @param c  The run.
 */

static void clean_images(Context &c)
{
    std::vector<std::string> names;
    if (!c.p().image.empty())
        names.push_back(image_beside(c.p().image, "next"));
    if (c.p().request.operation == "rebuild_base" && !c.p().base.image.empty())
        names.push_back(c.p().base.image + "-next");
    for (size_t i = 0, count = names.size(); i < count; ++i)
        names.push_back(names[i] + "-content");
    for (const auto &name : names)
        if (!image_id(c.r, name).empty())
            c.r.run({docker, "image", "rm", "--no-prune", name});
}

/**
 * @brief Step: rebuilds the entity base the operator allowed, while everything runs.
 *
 * The base is built from the corpora, the entity and the private knowledge the
 * policy names, never from anything a request or a checkout chose. It is given
 * a name of its own; the image in use does not change until publish_base().
 *
 * @param c  The run.
 * @return true on success.
 */

static bool build_base(Context &c)
{
    const Plan &p = c.p();
    if (p.request.operation != "rebuild_base")
        return true;
    if (p.base.entity.empty()) {
        c.why = "a rebuild was asked for and the operator allowed none on this host";
        return false;
    }

    // The copy is source alone: its programs are those of the prebuild.

    std::vector<std::string> args{env, "SPEARKA_BIN_DIR=" + c.prebuilt() + "/bin",
                                  c.source() + "/scripts/docker/build-tiered.sh", "base",
                                  "--base-corpora", p.base.corpora, "--entity", p.base.entity,
                                  "--tag", p.base.image + "-next"};
    if (!p.base.private_dir.empty()) {
        args.push_back("--private");
        args.push_back(p.base.private_dir);
    }
    if (!c.r.run(args))
        return false;
    return !image_id(c.r, p.base.image + "-next").empty() &&
        !image_id(c.r, p.base.image + "-next-content").empty();
}

/**
 * @brief Gives one name of the base to the image just built for it.
 *
 * Run again after an interruption, it does not take the new image for the
 * former one.
 *
 * @param c       The run.
 * @param suffix  "" for the base, "-content" for the content under its code.
 * @return true on success.
 */

static bool publish_base_name(Context &c, const std::string &suffix)
{
    const std::string &base = c.p().base.image;
    const std::string id = image_id(c.r, base + "-next" + suffix);
    if (id.empty())
        return false;
    if (id == image_id(c.r, base + suffix))
        return true;

    // A base that was pulled has no content image: it is its own.

    const bool named = !image_id(c.r, base + suffix).empty();
    return c.r.run({docker, "tag", named ? base + suffix : base, base + "-previous" + suffix}) &&
        c.r.run({docker, "tag", base + "-next" + suffix, base + suffix});
}

/**
 * @brief Gives one name of the base back to the former image.
 *
 * @param c       The run.
 * @param suffix  As for publish_base_name().
 * @return true on success, or when the name was not given yet.
 */

static bool restore_base_name(Context &c, const std::string &suffix)
{
    const std::string &base = c.p().base.image;
    const std::string id = image_id(c.r, base + "-next" + suffix);
    return id.empty() || id != image_id(c.r, base + suffix) ||
        c.r.run({docker, "tag", base + "-previous" + suffix, base + suffix});
}

/**
 * @brief Step: gives the base just built the name of the one in use.
 *
 * Its content image goes with it: the next deployment lays the code on that
 * one, and would otherwise bring the former content back.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool publish_base(Context &c)
{
    const Plan &p = c.p();
    if (p.request.operation != "rebuild_base")
        return true;
    return publish_base_name(c, "-content") && publish_base_name(c, "");
}

/**
 * @brief Gives the former base its name back.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool restore_base(Context &c)
{
    const Plan &p = c.p();
    if (p.request.operation != "rebuild_base")
        return true;
    return restore_base_name(c, "") && restore_base_name(c, "-content");
}

struct Step {
    const char *name;
    bool (*run)(Context &);
};

static const Step steps[] = {
    {"copy source", copy_source},
    {"migration plan", migration_plan},
    {"prebuild and tests", prebuild},
    {"build base", build_base},
    {"build image", build_image},
    {"revalidate", revalidate},
    {"suspend sessions", suspend_sessions},
    {"stop container", stop_container},
    {"stop host bridge", stop_host_bridge},
    {"verify offline", verify_offline},
    {"rename directories", rename_directories},
    {"fast-forward main", fast_forward},
    {"build checkout", build_checkout},
    {"publish binaries", publish},
    {"publish base", publish_base},
    {"publish image", publish_image},
    {"start", start},
    {"verify status", verify_status},
    {"resume sessions", resume_sessions},
};

/**
 * @brief Gives the place of a step.
 *
 * @param name  Its name.
 * @return Its index; the number of steps when there is none of that name.
 */

static size_t step_of(const std::string &name)
{
    size_t i = 0;
    while (i < std::size(steps) && name != steps[i].name)
        ++i;
    return i;
}

/**
 * @brief Puts the former binaries back.
 *
 * The new ones return where they were built: that they are not there is what
 * tells they are still published.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool restore_binaries(Context &c)
{
    const std::string bin = c.checkout() + "/bin", fresh = c.built() + "/bin";
    std::error_code ec;
    if (step_of(c.j.step) < step_of("publish binaries"))
        return true;
    const bool published = present(c.built()) && !present(fresh);
    if (published && present(bin)) {
        fs::rename(bin, fresh, ec);
        if (ec)
            return false;
    }
    if (present(c.backup()))
        fs::rename(c.backup(), bin, ec);
    return !ec;
}

/**
 * @brief Puts the checkout back on the former commit.
 *
 * In place the branch is left alone, with the work it holds: the checkout is
 * detached from it.
 *
 * @param c  The run.
 * @return true on success.
 */

static bool restore_main(Context &c)
{
    const std::string at = c.checkout();
    std::string head;
    if (!read_head(c.r, at, head))
        return false;
    if (head == c.j.previous)
        return true;

    // Either refuses rather than lose a local change.

    if (c.p().candidate.empty())
        return c.r.run({git, "-C", at, "switch", "--quiet", "--detach", c.j.previous});
    return head == c.p().request.commit &&
        c.r.run({git, "-C", at, "reset", "--keep", c.j.previous});
}

/**
 * @brief Undoes what is there to undo, and starts the former version.
 *
 * It may itself be cut short and run again.
 *
 * @param c  The run; its reason is set on failure.
 * @return true on success.
 */

static bool roll_back(Context &c)
{
    const bool host = c.p().host.on();
    if (step_of(c.j.step) >= step_of("start")) {

        // Cut short and run again, it may find turns in the new version.

        if (!hold_turns(c))
            return false;
        if ((!host || !c.p().container.empty()) && !launcher(c, {"--stop"})) {
            c.why = "the new container does not stop";
            return false;
        }
        if (!stop_host_bridge(c))
            return false;
    }
    bool running = false;
    if (!c.p().container.empty() && !is_running(c.r, planned_ids(c.p()), running))
        return false;

    // Once its stop was begun, a bridge of the host may have lost its tunnel:
    // it is started again, which leaves alone what still runs.

    if (host) {
        bool held = false;
        if (!bridge_held(data_path(c.p(), "-state"), held)) {
            c.why = "it cannot be told whether the bridge of the host runs";
            return false;
        }
        running = held && (running || c.p().container.empty()) &&
            step_of(c.j.step) < step_of("stop host bridge");
    }

    // While a former container runs, nothing was changed under it yet.

    if (!running) {
        if (!restore_binaries(c)) {
            c.why = "the former binaries are not back";
            return false;
        }
        if (step_of(c.j.step) >= step_of("publish image") && !restore_image(c)) {
            c.why = "the former image does not have its name back";
            return false;
        }
        if (step_of(c.j.step) >= step_of("publish base") && !restore_base(c)) {
            c.why = "the former base does not have its name back";
            return false;
        }
        if (!restore_main(c)) {
            c.why = "the checkout is not back on its former commit";
            return false;
        }
        std::error_code ec;
        if (c.p().rename && fs::is_symlink(c.p().parent + "/spear", ec) &&
            !migration(c, {"--rollback", "--offline"})) {
            c.why = "the directories do not have their former names back";
            return false;
        }
    }
    if (c.p().container.empty() && !host)
        return true;
    if (!running && !start(c)) {
        c.why = "the former version is back in place, but does not start" +
            (c.why.empty() ? "" : ": " + c.why);
        return false;
    }
    turn_gate_release(c.gate);
    if (present(c.p().work + "/sessions.json") &&
        !sessions(c.p(), c.r, {"resume", "--rolled-back", "--commit", c.p().request.commit}))
        std::fputs("The former version runs; its sessions were not resumed.\n", stderr);
    return true;
}

/**
 * @brief Runs the plan of a journal from the step it names.
 *
 * No turn is interrupted: one that runs when something is to be stopped defers
 * the run, and none can begin from then until the sessions are resumed. A
 * failure once the sessions are being suspended is rolled back before this
 * returns.
 *
 * @param j    The journal, kept up to date on disk.
 * @param r    Runs the commands.
 * @param why  Receives what went wrong, if anything.
 * @return true when the new version runs, even with sessions left behind.
 */

bool execute(Journal &j, Runner &r, std::string &why)
{
    Context c{j, r, ""};
    const size_t disruptive = step_of("suspend sessions"), offline = step_of("rename directories");
    std::string cause;

    j.deferred = false;

    // A rebuild runs against a policy the operator left whole. A half policy
    // is refused before any step runs, so that no command can reach a docker
    // tag with an empty name.
    if (j.plan.request.operation == "rebuild_base" && !base_policy_ok(j.plan.base)) {
        j.state = REFUSED;
        save_journal(j);
        why = "the rebuild plan names a base policy that is not whole";
        return false;
    }

    if (j.state != ROLLING_BACK) {
        size_t i = step_of(j.step);
        if (i == std::size(steps)) {
            why = "the journal names an unknown step";
            return false;
        }

        // Before anything was touched there is nothing to continue, and a
        // deferred run did not keep its images.

        if (i < disruptive || j.state == DEFERRED)
            i = 0;
        for (; i < std::size(steps); ++i) {
            j.state = RUNNING;
            j.step = steps[i].name;
            if (!save_journal(j)) {
                cause = "the journal cannot be written";
                break;
            }
            std::fprintf(stderr, "== %s\n", steps[i].name);
            c.why.clear();

            // From here to there something that runs is stopped.

            if ((i < disruptive || i >= offline || hold_turns(c)) && steps[i].run(c))
                continue;
            cause = std::string(steps[i].name) + (c.why.empty() ? " failed" : ": " + c.why);
            break;
        }
        if (c.deferred) {
            j.deferred = true;
            why = cause + "; no turn was interrupted";

            // Past the first of these steps the run stays open, on its step.

            if (i == disruptive) {
                clean_images(c);
                j.state = DEFERRED;
                if (!save_journal(j))
                    why += "; the journal cannot be written";
            }
            return false;
        }
        if (cause.empty() || j.step == "resume sessions") {
            clean_images(c);
            if (!save_deployed(j.plan))
                std::fputs("The commit deployed is not recorded: name it with --previous next time.\n",
                           stderr);
        }
        if (cause.empty()) {
            j.state = COMPLETE;
            return save_journal(j);
        }

        // The new version runs: sessions left behind do not undo it.

        if (j.step == "resume sessions") {
            j.state = COMPLETE;
            save_journal(j);
            why = "redeployed, but " + cause;
            return true;
        }
        if (i < disruptive) {
            clean_images(c);
            j.state = REFUSED;
            save_journal(j);
            why = cause + "; nothing was stopped or renamed";
            return false;
        }
        j.state = ROLLING_BACK;
        save_journal(j);
        std::fprintf(stderr, "== rollback, because %s\n", cause.c_str());
    }
    c.why.clear();
    if (!roll_back(c)) {
        j.deferred = c.deferred;
        if (c.deferred) {
            why = cause + (cause.empty() ? "" : "; ") + "the rollback waits: " + c.why;
            return false;
        }
        why = cause + (cause.empty() ? "" : "; ") + "ROLLBACK INCOMPLETE: " +
            (c.why.empty() ? "a command failed" : c.why) + ". Repair it, then run resume";
        return false;
    }
    clean_images(c);
    j.state = ROLLED_BACK;
    save_journal(j);
    why = cause + (cause.empty() ? "" : "; ") + "the former version is back";
    if (j.plan.candidate.empty())
        why += "; when the checkout is detached, \"git switch " + j.plan.branch +
            "\" returns to the work";
    return false;
}

}
