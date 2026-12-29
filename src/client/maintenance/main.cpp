/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
#include "controller.h"
#include <client/maintenance/inbox.h>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace sp_maintenance;

// The exit status of a command that a running turn defers.

static constexpr int deferred_status = 4;

class HostRunner final : public Runner {
public:
    /**
     * @brief Runs a command and waits for it.
     *
     * @param args    The program, by its path, and its arguments.
     * @param output  Receives its standard output; null to show it.
     * @return true when it ended with status 0.
     */

    bool run(const std::vector<std::string> &args, std::string *output = nullptr) override
    {
        if (args.empty())
            return false;
        int fds[2] = {-1, -1};
        if (output && pipe2(fds, O_CLOEXEC) != 0)
            return false;
        std::vector<char *> argv;
        for (const auto &arg : args)
            argv.push_back(const_cast<char *>(arg.c_str()));
        argv.push_back(nullptr);
        if (!output) {
            std::fprintf(stderr, "  %s", args[0].c_str());
            for (size_t i = 1; i < args.size(); ++i)
                std::fprintf(stderr, " %s", args[i].c_str());
            std::fputc('\n', stderr);
        }
        pid_t pid = fork();
        if (pid == 0) {
            if (output && dup2(fds[1], STDOUT_FILENO) < 0)
                _exit(126);
            if (output) {
                close(fds[0]);
                close(fds[1]);
            }
            execv(argv[0], argv.data());
            _exit(127);
        }
        if (output)
            close(fds[1]);
        if (pid < 0) {
            if (output)
                close(fds[0]);
            return false;
        }
        bool ok = true;
        if (output) {
            output->clear();
            char buffer[4096];
            for (;;) {
                ssize_t n = read(fds[0], buffer, sizeof(buffer));
                if (n < 0 && errno == EINTR)
                    continue;
                if (n < 0) {
                    ok = false;
                    break;
                }
                if (n == 0)
                    break;
                if (output->size() + static_cast<size_t>(n) > 1024 * 1024)
                    ok = false;
                if (ok)
                    output->append(buffer, static_cast<size_t>(n));
            }
            close(fds[0]);
        }
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(pid, &status, 0);
        } while (waited < 0 && errno == EINTR);
        return ok && waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
};

/**
 * @brief Reads the request of a file.
 *
 * @param path     The file.
 * @param request  Receives it.
 * @return true when it holds one.
 */

static bool read_request(const std::string &path, Request &request)
{
    int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0)
        return false;
    struct stat st{};
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size <= 256;
    std::string data;
    char buf[257];
    while (ok) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n == 0)
            break;
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 || data.size() + static_cast<size_t>(n) > 256) {
            ok = false;
            break;
        }
        data.append(buf, static_cast<size_t>(n));
    }
    close(fd);
    return ok && parse_request(data, request);
}

/**
 * @brief Prints how the program is used.
 *
 * @return 2, the exit status of a usage error.
 */

static int usage()
{
    std::fputs("spearka-maintenance request [--rebuild-base] FULL_COMMIT [--include-data]\n"
        "spearka-maintenance propose [--rebuild-base] FULL_COMMIT [--include-data]\n"
        "    prints a proposal for the unprivileged inbox the operator drops it into\n"
        "spearka-maintenance deploy --parent ABS [--branch NAME]\n"
        "    shows the commits that are not deployed, asks once, deploys them\n"
        "spearka-maintenance auto on|off|status|run --parent ABS [--branch NAME]\n"
        "    whether each commit is deployed without a question (off by default)\n"
        "spearka-maintenance base-policy show|off\n"
        "    what the operator allowed a rebuild to run against, and taking that away\n"
        "spearka-maintenance base-policy on --entity NAME --corpora a,b [--private DIR]\n"
        "    [--checkout DIR] [--image NAME:TAG]\n"
        "    what a rebuild_base request may do on this host; the operator types it\n"
        "spearka-maintenance plan|authorize|apply --parent ABS --commit FULL_COMMIT\n"
        "    [--branch NAME] [--previous FULL_COMMIT] | --candidate ABS\n"
        "    [--image NAME:TAG]         an image of this machine to bring to the commit too\n"
        "    [--include-data] [--container FULL_CONTAINER_ID] [--request FILE]\n"
        "    [--rebuild-base]           rebuild the entity base first, as the policy allows\n"
        "    authorize: [--hours N]     how long apply --preauthorized may use it (default 24)\n"
        "    apply:     [--preauthorized]  no question asked, no terminal needed\n"
        "spearka-maintenance resume|status --commit FULL_COMMIT\n"
        "The commit is the head of the branch (default develop) in the checkout, or that\n"
        "of a candidate worktree, to which main is then moved. --previous names the\n"
        "commit that is deployed, when no run of this program recorded it.\n"
        "Without --container, all affected containers must already be stopped.\n"
        "A turn that runs is never interrupted: the deployment is deferred, with status 4.\n"
        "The journal, the authorizations and the copy that is built are kept under\n"
        "~/.local/state/spearka-maintenance, which no container may mount.\n", stderr);
    return 2;
}

/**
 * @brief Tells whether this is an ordinary user outside a container.
 *
 * @return true when it is.
 */

static bool host_context()
{
    return getuid() != 0 && getuid() == geteuid() && getgid() == getegid() &&
        access("/.dockerenv", F_OK) != 0 && access("/run/.containerenv", F_OK) != 0;
}

/**
 * @brief Makes a directory only this user can enter, unless it exists.
 *
 * @param path  The directory.
 * @return true when it is there and private.
 */

static bool private_directory(const std::string &path)
{
    struct stat st{};
    return (mkdir(path.c_str(), 0700) == 0 || errno == EEXIST) &&
        lstat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == getuid() &&
        !(st.st_mode & 077);
}

/**
 * @brief Gives the directory of the journals and authorizations.
 *
 * @return The real path of ~/.local/state/spearka-maintenance; "" when it is not
 *         private to this user.
 */

static std::string state_directory()
{
    const char *home = getenv("HOME");
    if (!home || home[0] != '/')
        return "";
    std::error_code ec;
    std::filesystem::create_directories(std::string(home) + "/.local/state", ec);
    const std::filesystem::path base = std::filesystem::canonical(std::string(home) + "/.local/state", ec);
    const std::string path = (base / "spearka-maintenance").string();
    return !ec && private_directory(path) ? path : "";
}

/**
 * @brief Sets what every command runs with.
 *
 * A checkout's own git configuration may name programs to run, and an agent
 * can write it: those git would start for these commands are turned off.
 *
 * @return true on success.
 */

static bool set_environment()
{
    const char *const settings[][2] = {
        {"DOCKER_HOST", "unix:///var/run/docker.sock"},
        {"PATH", "/usr/bin:/bin:/usr/local/bin"},
        {"GIT_CONFIG_COUNT", "2"},
        {"GIT_CONFIG_KEY_0", "core.fsmonitor"}, {"GIT_CONFIG_VALUE_0", "false"},
        {"GIT_CONFIG_KEY_1", "core.hooksPath"}, {"GIT_CONFIG_VALUE_1", "/dev/null"},
    };
    for (const auto &s : settings)
        if (setenv(s[0], s[1], 1) != 0)
            return false;
    return true;
}

/**
 * @brief Makes sure one maintenance runs at a time.
 *
 * @param state  The state directory.
 * @return The lock, held until the program ends; -1 when it is taken.
 */

static int take_lock(const std::string &state)
{
    int lock = open((state + "/lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) != 0) {
        close(lock);
        lock = -1;
    }
    if (lock < 0)
        std::fputs("Another maintenance runs, or its lock cannot be taken.\n", stderr);
    return lock;
}

/**
 * @brief Asks the operator to type the action and the commit.
 *
 * @param word    The action.
 * @param commit  The commit.
 * @return true when both were typed, on a terminal.
 */

static bool confirm(const std::string &word, const std::string &commit)
{
    if (!isatty(STDIN_FILENO) || !isatty(STDERR_FILENO)) {
        std::fprintf(stderr, "%s needs a terminal.\n", word.c_str());
        return false;
    }
    std::fprintf(stderr, "Review the commit and the backups first. Type %s %s\n> ",
        word.c_str(), commit.c_str());
    std::string answer;
    if (std::getline(std::cin, answer) && answer == word + " " + commit)
        return true;
    std::fputs("Cancelled: nothing was changed.\n", stderr);
    return false;
}

/**
 * @brief Runs a journal to its end and reports.
 *
 * @param j  The journal.
 * @return 0; 1 on failure; 3 when only sessions were left behind;
 *         deferred_status when a turn runs.
 */

static int finish(Journal &j)
{
    // The terminal may be the one of the container this stops.

    signal(SIGHUP, SIG_IGN);
    signal(SIGPIPE, SIG_IGN);

    HostRunner runner;
    std::string why;
    bool ok = execute(j, runner, why);
    std::fprintf(stderr, "%s%s%s\n  previous=%s\n  requested=%s\n", j.state.c_str(),
        why.empty() ? "" : ": ", why.c_str(), j.previous.c_str(), j.plan.request.commit.c_str());
    if (j.deferred)
        return deferred_status;
    return ok ? (why.empty() ? 0 : 3) : 1;
}

/**
 * @brief Says that a deployment is not begun because something works.
 *
 * @param why        What works, or cannot be told to be idle.
 * @param automatic  The timer runs this, and will again.
 * @return The exit status: for the timer, this is no failure.
 */

static int defer(const std::string &why, bool automatic)
{
	std::fprintf(stderr, "Deferred: %s. Nothing was stopped or marked as deployed; %s.\n", why.c_str(),
		automatic ? "the timer tries again" : "run this again later");

	return automatic ? 0 : deferred_status;
}

/**
 * @brief Finds a run of the directory that was cut short.
 *
 * @param state    The state directory.
 * @param plan     The plan, for its parent and program.
 * @param journal  Receives its journal.
 * @return true when there is one.
 */

static bool find_open_run(const std::string &state, const Plan &plan, Journal &journal)
{
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator(state, ec)) {
        if (!load_journal(entry.path().string(), journal) || journal.plan.parent != plan.parent)
            continue;
        journal.plan.program = plan.program;
        if (journal.state == RUNNING || journal.state == ROLLING_BACK)
            return true;
    }
    return false;
}

/**
 * @brief Shows the commits a deployment brings.
 *
 * Their messages are an agent's: control characters are left out.
 *
 * @param plan    The plan.
 * @param runner  Runs git.
 */

static void show_commits(const Plan &plan, Runner &runner)
{
    const std::string at = plan.parent + "/spearka", range = plan.deployed + ".." + plan.request.commit;
    std::string text;
    if (runner.run({"/usr/bin/git", "-C", at, "log", "--no-color", "--format=  %h %an: %s", range},
                   &text))
        for (char c : text)
            if (c == '\n' || static_cast<unsigned char>(c) >= 32)
                std::fputc(c == 127 ? '?' : c, stderr);
    if (runner.run({"/usr/bin/git", "-C", at, "diff", "--name-only", range, "--",
                    "src/client/maintenance"}, &text) && !text.empty())
        std::fputs("The controller itself changes too: install it again afterwards, from the commit.\n",
                   stderr);
}

/**
 * @brief Says what becomes of the bridge that runs on the host, if one does.
 *
 * @param plan  The plan.
 */

static void show_host_bridge(const Plan &plan)
{
	const HostBridge &host = plan.host;

	if (!host.on())
		return;

	std::fprintf(stderr, "The bridge of the host is stopped, then started as it is: %s mode, "
		"thinking %s, host_command %s%s.\n", host.mode.c_str(), host.thinking.c_str(),
		host.session.empty() ? "off" : "through ", host.session.c_str());

	if (!plan.container.empty() && host.session.find("/spearka-sessions/") != std::string::npos)
		std::fputs("Its session host is the one of a container and ends with it: host_command "
			"runs nothing until the bridge is given another.\n", stderr);
}

/**
 * @brief Gives the image the launcher is configured to run in the directory.
 *
 * The configuration is shell: it is read as the launcher reads it.
 *
 * @param runner  Runs the shell.
 * @return Its name; "" when none is configured.
 */

static std::string configured_image(Runner &runner)
{
    std::string image;
    runner.run({"/bin/bash", "-c",
        "conf=\"${SPEARKA_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/spearka}/local.conf\"; "
        "[ ! -r \"$conf\" ] || . \"$conf\" >/dev/null 2>&1; printf %s \"${SPEARKA_IMAGE:-}\""},
        &image);
    return image;
}

/**
 * @brief Deploys the head of the branch, when it is not deployed yet.
 *
 * on its own it closes an open terminal unasked, waits for the commit to be two
 * minutes old, and does not try again a commit that failed. The unprivileged
 * inbox and the mailbox are read only once the plan is known to run: a
 * proposal or request the chat or the operator left is never a permission, so
 * a refused one stops the run and deploys nothing, and a rebuild is run
 * against the policy of the host, read again here.
 *
 * A turn that runs defers it, before a build is begun or a request is taken,
 * and again before anything stops. A request taken by a run that was deferred
 * is in its journal, and is the one run next.
 *
 * @param plan       Its parent, branch and program.
 * @param state      The state directory.
 * @param automatic  Nobody is there to answer.
 * @return The exit status.
 */

static int deploy(Plan plan, const std::string &state, bool automatic, bool mailbox = false)
{
    HostRunner runner;
    Journal journal;
    std::string why, previous, text;
    bool background = false;
    const int refused = automatic ? 0 : 1;
    if (chdir(plan.parent.c_str()) != 0)
        return 2;
    if (find_open_run(state, plan, journal)) {
        std::fputs("A run was cut short: it is finished first.\n", stderr);
        const int status = finish(journal);
        return automatic && journal.deferred ? 0 : status;
    }
    plan.work = state + "/head";
    plan.deployed = load_deployed(plan);
    if (!runner.run({"/usr/bin/git", "-C", plan.parent + "/spearka", "rev-parse", "--verify",
                     "refs/heads/" + plan.branch + "^{commit}"}, &text) || text.empty()) {
        std::fprintf(stderr, "There is no branch %s in %s/spearka.\n", plan.branch.c_str(),
            plan.parent.c_str());
        return 1;
    }
    text.pop_back();
    plan.request.commit = text;
    plan.work = state + "/" + text;
    if (text == plan.deployed) {
        std::fprintf(stderr, "%s is deployed already (%.12s).\n", plan.branch.c_str(), text.c_str());
        return 0;
    }
	const bool journaled = load_journal(plan.work, journal);
	const bool deferred = journaled && journal.state == DEFERRED;

	if (automatic) {
		if (journaled && !deferred && journal.state != COMPLETE) {
			std::fprintf(stderr, "%.12s failed before (%s): it is not tried again.\n", text.c_str(),
				journal.state.c_str());
			return 0;
		}
		std::string date;
		if (!runner.run({"/usr/bin/git", "-C", plan.parent + "/spearka", "log", "-1", "--format=%ct",
						 text}, &date) || time(nullptr) - std::atoll(date.c_str()) < 120)
			return 0;
	}

	if (!find_host_bridge(plan, runner, why) || !find_container(plan, runner, background, why)) {
		std::fprintf(stderr, "Not deployed: %s.\n", why.c_str());
		return refused;
	}

	if (!turns_idle(plan, runner, deferred, why))
		return defer(why, automatic);

	// The operator can look at a terminal of an earlier version; the timer
	// cannot, and does not close what may be working.

	const bool gated = plan.container.empty() || turns_gated(plan, runner);

	if (automatic && !gated)
		return defer("a container of an earlier version does not tell whether it works: once it is "
			     "idle, run spearka-deploy by hand, or close it", true);

	if (deferred) {
		plan.request = journal.plan.request;

		if (plan.request.operation == "rebuild_base" &&
		    !load_base_policy(state + "/base-policy", plan.base, why)) {
			std::fprintf(stderr, "The rebuild that was deferred is refused: %s.\n", why.c_str());
			journal.state = REFUSED;
			save_journal(journal);
			return refused;
		}
	}

	if (mailbox) {
		// The unprivileged inbox is read before the mailbox: a proposal the
		// chat left is never a permission, so a refused one stops the run and
		// deploys nothing. A taken one only names what is asked for; a rebuild
		// still runs against the policy of the host, read again here.

		const ProposalOutcome proposal = take_proposal(state, text, why);
		if (proposal.present && !proposal.taken) {
			std::fprintf(stderr, "A proposal was refused: %s. Nothing was deployed.\n",
				why.c_str());
			return refused;
		}
		if (proposal.taken) {
			plan.request.commit = proposal.proposal.commit;
			plan.request.include_data = proposal.proposal.include_data;
			plan.request.operation = proposal.proposal.operation;
			plan.base = proposal.base;
		}

		const RequestOutcome outcome = take_request(state, text, why);
		if (outcome.present && !outcome.taken) {
			std::fprintf(stderr, "A request was refused: %s. Nothing was deployed.\n", why.c_str());
			return refused;
		}
		if (outcome.taken) {
			plan.request = outcome.request;
			plan.base = outcome.base;
			if (!plan.base.entity.empty())
				std::fprintf(stderr, "A rebuild was asked for, against the base policy of the host.\n");
		}
	}
    plan.image = configured_image(runner);
    if (!usable_image(plan, runner)) {
        std::fprintf(stderr, "The image is left as it is: %s is not one of this machine.\n",
            plan.image.empty() ? "none is configured, or it" : plan.image.c_str());
        plan.image.clear();
    }
    if (!preflight(plan, runner, previous, why)) {
        std::fprintf(stderr, "Not deployed: %s.\n", why.c_str());
        return refused;
    }
    std::fprintf(stderr, "Deploy %s in %s, over %.12s:\n", plan.branch.c_str(),
        plan.parent.c_str(), previous.c_str());
    show_commits(plan, runner);
    if (!plan.image.empty())
        std::fprintf(stderr, "The image %s is brought to it too.\n", plan.image.c_str());
    show_host_bridge(plan);
    if (!plan.others.empty())
        std::fprintf(stderr, "%zu SPEARKA containers are stopped, and one is started in the background.\n",
            plan.others.size() + 1);
    if (!gated)
        std::fputs("SPEARKA runs in a container of an earlier version, which does not tell whether it "
            "works:\nlook at its terminals first, what runs there would be cut.\n", stderr);
    if (!automatic) {
        std::string answer;
        if (!isatty(STDIN_FILENO)) {
            std::fputs("deploy needs a terminal.\n", stderr);
            return 1;
        }
        std::fprintf(stderr, "%sTheir code is run on this machine. Deploy? [yes/no] ",
            background ? "" : "The terminal SPEARKA is open in will be closed.\n");
        if (!std::getline(std::cin, answer) || (answer != "yes" && answer != "oui")) {
            std::fputs("Cancelled: nothing was changed.\n", stderr);
            return 1;
        }
    }
    std::error_code ec;
    if (!private_directory(plan.work) ||
        (std::filesystem::remove(plan.work + "/sessions.json", ec), ec))
        return 2;
    journal = {plan, previous, RUNNING, "copy source"};
    const int status = finish(journal);
    if (automatic)
        runner.run({"/usr/bin/notify-send", "SPEARKA", text.substr(0, 12) + ": " + journal.state});
    return automatic && journal.deferred ? 0 : status;
}

/**
 * @brief Writes a unit of the user's systemd.
 *
 * @param name  Its file name.
 * @param text  Its content.
 * @return true on success.
 */

static bool write_unit(const std::string &name, const std::string &text)
{
    const std::string dir = std::string(getenv("HOME")) + "/.config/systemd/user";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::ofstream out(dir + "/" + name);
    out << text;
    out.close();
    return !ec && out.good();
}

/**
 * @brief Turns the deployment of every commit on or off.
 *
 * @param plan  Its parent, branch and program, with a working directory.
 * @param on    Whether to turn it on.
 * @return The exit status.
 */

static int set_automatic(const Plan &plan, bool on)
{
    static const char *const systemctl = "/usr/bin/systemctl";
    HostRunner runner;
    if (!on) {
        bool ok = save_automatic(plan, false);
        ok = runner.run({systemctl, "--user", "disable", "--now", "spearka-deploy.timer"}) && ok;
        std::fputs(ok ? "Automatic deployment is off.\n" :
            "Automatic deployment is off; its timer could not be stopped.\n", stderr);
        return ok ? 0 : 1;
    }
    if (load_deployed(plan).empty()) {
        std::fputs("Deploy once by hand first.\n", stderr);
        return 1;
    }

    // A systemd unit gives these characters a meaning of its own.

    if ((plan.program + plan.parent).find_first_of("%$\\\"'") != std::string::npos)
        return 2;
    std::fprintf(stderr, "Every commit on %s will be built and run on this machine, with your rights,\n"
        "without anybody reviewing it. The agents in the container commit there.\n",
        plan.branch.c_str());
    if (!isatty(STDIN_FILENO) || !isatty(STDERR_FILENO)) {
        std::fputs("auto on needs a terminal.\n", stderr);
        return 1;
    }
    std::fprintf(stderr, "Type AUTOMATIC %s\n> ", plan.branch.c_str());
    std::string answer;
    if (!std::getline(std::cin, answer) || answer != "AUTOMATIC " + plan.branch) {
        std::fputs("Cancelled: nothing was changed.\n", stderr);
        return 1;
    }

    // What the run starts outlives it: the container, the tunnel, its watcher.

    if (!write_unit("spearka-deploy.service",
            "[Unit]\nDescription=Deploy the working branch of SPEARKA\n\n"
            "[Service]\nType=oneshot\nKillMode=process\nExecStart=" + plan.program +
            " auto run --parent " + plan.parent + " --branch " + plan.branch + "\n") ||
        !write_unit("spearka-deploy.timer",
            "[Unit]\nDescription=Look for a commit of SPEARKA to deploy\n\n"
            "[Timer]\nOnActiveSec=1min\nOnUnitInactiveSec=1min\n\n"
            "[Install]\nWantedBy=timers.target\n") ||
        !save_automatic(plan, true) || !runner.run({systemctl, "--user", "daemon-reload"}) ||
        !runner.run({systemctl, "--user", "enable", "--now", "spearka-deploy.timer"})) {
        save_automatic(plan, false);
        std::fputs("Automatic deployment could not be turned on.\n", stderr);
        return 1;
    }
    std::fputs("Automatic deployment is on. Its log: journalctl --user -u spearka-deploy\n", stderr);
    return 0;
}

/**
 * @brief Shows, changes or takes away what the operator allowed a rebuild to do.
 *
 * The policy is the operator's alone: it is written and read in the state
 * directory no container reaches, and turning it off ends the permission at
 * once. Nothing here is taken from a request.
 *
 * @param state  The state directory.
 * @param argc   Argument count.
 * @param argv   Argument vector.
 * @return The exit status.
 */

static int base_policy(const std::string &state, int argc, char **argv)
{
    const std::string path = state + "/base-policy";
    BasePolicy policy;
    std::string why;
    const std::string what = argc >= 3 ? argv[2] : "";
    if (what == "show") {
        if (!load_base_policy(path, policy, why)) {
            std::printf("base-policy: none\n  %s\n", why.c_str());
            return 1;
        }
        std::printf("entity:  %s\ncorpora: %s\nprivate: %s\ncheckout: %s\nimage: %s\n",
            policy.entity.c_str(), policy.corpora.c_str(),
            policy.private_dir.empty() ? "(none)" : policy.private_dir.c_str(),
            policy.checkout.c_str(), policy.image.empty() ? "(none)" : policy.image.c_str());
        return 0;
    }
    if (what == "off") {
        if (!save_base_policy(path, {})) {
            std::fputs("The policy cannot be taken away.\n", stderr);
            return 1;
        }
        std::fputs("A rebuild is no longer allowed on this host.\n", stderr);
        return 0;
    }
    if (what != "on")
        return usage();

    BasePolicy next;
    for (int i = 3; i < argc; ++i) {
        std::string opt(argv[i]);
        std::string *field = nullptr;
        if (opt == "--entity") field = &next.entity;
        if (opt == "--corpora") field = &next.corpora;
        if (opt == "--private") field = &next.private_dir;
        if (opt == "--checkout") field = &next.checkout;
        if (opt == "--image") field = &next.image;
        if (!field || !field->empty() || i + 1 >= argc || !argv[i + 1][0])
            return usage();
        *field = argv[++i];
    }
    if (next.entity.empty() || next.corpora.empty()) {
        std::fputs("base-policy on needs --entity and --corpora.\n", stderr);
        return 2;
    }
    if (next.checkout.empty()) {
        std::fputs("base-policy on needs --checkout: the operator names the directory the\n"
                   "base is built from, and no request or checkout chooses it.\n",
            stderr);
        return 2;
    }
    if (next.entity.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                      "0123456789._-") != std::string::npos) {
        std::fputs("The entity is a name of letters, digits, dots, underscores or hyphens.\n",
            stderr);
        return 2;
    }
    if (next.corpora.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                       "0123456789._,-") != std::string::npos) {
        std::fputs("The corpora are names of letters, digits, dots, underscores, hyphens and commas.\n",
            stderr);
        return 2;
    }
    if (!path_ok(next.checkout) || (!next.private_dir.empty() && !path_ok(next.private_dir))) {
        std::fputs("The directories are absolute, normalized and free of blanks.\n", stderr);
        return 2;
    }
    if (!next.image.empty() && !image_ok(next.image)) {
        std::fputs("The image is a name with a tag, such as spearka:1-base.\n", stderr);
        return 2;
    }
    if (!isatty(STDIN_FILENO) || !isatty(STDERR_FILENO)) {
        std::fputs("base-policy on needs a terminal.\n", stderr);
        return 1;
    }
    std::fprintf(stderr, "A rebuild_base request will then rebuild the base of entity %s from\n"
        "the corpora %s, on this host, with your rights, without another question.\n"
        "Type BASE-POLICY %s\n> ", next.entity.c_str(), next.corpora.c_str(), next.entity.c_str());
    std::string answer;
    if (!std::getline(std::cin, answer) || answer != "BASE-POLICY " + next.entity) {
        std::fputs("Cancelled: nothing was changed.\n", stderr);
        return 1;
    }
    if (!save_base_policy(path, next)) {
        std::fputs("The policy cannot be written.\n", stderr);
        return 1;
    }
    std::fputs("A rebuild_base request is now allowed on this host, until base-policy off.\n",
        stderr);
    return 0;
}

/**
 * @brief Runs the controller.
 *
 * @param argc  Argument count.
 * @param argv  Argument vector.
 * @return The exit status.
 */

int main(int argc, char **argv)
{
    const std::string action = argc >= 2 ? argv[1] : "";
    if (action == "request")
        return request_command(argc, argv);
    if (action == "propose")
        return proposal_command(argc, argv);
    if (action == "inbox")
        return inbox_command(argc, argv);
    const bool known = action == "resume" || action == "status";
    const bool head = action == "deploy" || action == "auto";
    const std::string what = action == "auto" && argc >= 3 ? argv[2] : "";
    if (action == "auto" && what != "on" && what != "off" && what != "status" && what != "run")
        return usage();

    // The policy is the operator's alone and is read and written in the state
    // directory no container reaches, so it is handled before anything a
    // request or a checkout could influence.

    if (action == "base-policy") {
        if (!host_context()) {
            std::fputs("Refusing maintenance outside an unprivileged host session.\n", stderr);
            return 2;
        }
        const std::string state = state_directory();
        if (state.empty() || !set_environment()) {
            std::fputs("~/.local/state/spearka-maintenance is not a private directory.\n", stderr);
            return 2;
        }
        return base_policy(state, argc, argv);
    }
    if (!known && !head && action != "plan" && action != "authorize" && action != "apply")
        return usage();
    Plan plan;
    std::string request_file, hours, branch, deployed;
    bool preauthorized = false, rebuild = false;
    for (int i = action == "auto" ? 3 : 2; i < argc; ++i) {
        std::string opt(argv[i]);
        if (opt == "--include-data" && !known && !head && !plan.request.include_data) {
            plan.request.include_data = true;
            continue;
        }
        if (opt == "--rebuild-base" && !known && !head && !rebuild) {
            rebuild = true;
            continue;
        }
        if (opt == "--preauthorized" && action == "apply" && !preauthorized) {
            preauthorized = true;
            continue;
        }
        std::string *field = nullptr;
        if (opt == "--commit" && !head) field = &plan.request.commit;
        if (opt == "--parent" && !known) field = &plan.parent;
        if (opt == "--branch" && !known) field = &branch;
        if (!known && !head) {
            if (opt == "--candidate") field = &plan.candidate;
            if (opt == "--container") field = &plan.container;
            if (opt == "--image") field = &plan.image;
            if (opt == "--previous") field = &deployed;
            if (opt == "--request") field = &request_file;
        }
        if (opt == "--hours" && action == "authorize") field = &hours;
        if (!field || !field->empty() || i + 1 >= argc || !argv[i + 1][0])
            return usage();
        *field = argv[++i];
    }
    if (rebuild)
        plan.request.operation = "rebuild_base";
    if (!plan.candidate.empty() && !(branch.empty() && deployed.empty()))
        return usage();
    if (plan.candidate.empty())
        plan.branch = branch.empty() ? "develop" : branch;

    // The commit is looked up later: any other makes the rest checkable now.

    if (head)
        plan.request.commit = std::string(40, '0');
    if (!valid_commit(plan.request.commit) || (!known && !validate_plan(plan)) ||
        (!deployed.empty() && !valid_commit(deployed)))
        return usage();
    if (hours.empty())
        hours = "24";
    if (hours.size() > 3 || hours.find_first_not_of("0123456789") != std::string::npos ||
        std::stoi(hours) < 1 || std::stoi(hours) > 168) {
        std::fputs("--hours is 1 to 168.\n", stderr);
        return 2;
    }
    if (!request_file.empty()) {
        Request request;
        if (!read_request(request_file, request) || request.commit != plan.request.commit ||
            request.include_data != plan.request.include_data ||
            request.operation != plan.request.operation) {
            std::fputs("Request does not match the independently supplied operator parameters.\n", stderr);
            return 2;
        }
    }
    if (!host_context()) {
        std::fputs("Refusing maintenance outside an unprivileged host session.\n", stderr);
        return 2;
    }

    // Only the local rootful Docker daemon: no remote context or socket bridge.

    if (getenv("DOCKER_CONTEXT") || (getenv("DOCKER_HOST") &&
        std::strcmp(getenv("DOCKER_HOST"), "unix:///var/run/docker.sock"))) {
        std::fputs("Refusing a non-default Docker endpoint.\n", stderr);
        return 2;
    }
    const std::string state = state_directory();
    std::error_code ec;
    plan.program = std::filesystem::canonical("/proc/self/exe", ec).string();
    if (state.empty() || ec || !set_environment()) {
        std::fputs("~/.local/state/spearka-maintenance is not a private directory.\n", stderr);
        return 2;
    }
    if (action == "base-policy")
        return base_policy(state, argc, argv);
    plan.work = state + "/" + plan.request.commit;
    if (action == "auto" && what == "status") {
        const std::string deployed_now = load_deployed(plan);
        std::printf("automatic: %s\ndeployed: %s\n", load_automatic(plan) ? "on" : "off",
            deployed_now.empty() ? "unknown" : deployed_now.c_str());
        return 0;
    }
    if (action == "auto" && what != "run")
        return set_automatic(plan, what == "on");
    if (head) {
        const bool automatic = action == "auto";
        if (automatic && !load_automatic(plan)) {
            std::fputs("Automatic deployment is off.\n", stderr);
            return 1;
        }
        if (needs_rename(plan.parent)) {
            std::fprintf(stderr, "There is no %s/spearka.\n", plan.parent.c_str());
            return 1;
        }
        if (take_lock(state) < 0)
            return automatic ? 0 : 2;
        return deploy(plan, state, automatic, true);
    }

    Journal journal;
    const bool journaled = load_journal(plan.work, journal);
    journal.plan.program = plan.program;
    const bool open_run = journaled && (journal.state == RUNNING || journal.state == ROLLING_BACK);
    if (action == "status") {
        if (!journaled) {
            std::fputs("No journal for this commit.\n", stderr);
            return 1;
        }
        std::printf("state: %s\nstep: %s\nprevious: %s\nrequested: %s\n", journal.state.c_str(),
            journal.step.c_str(), journal.previous.c_str(), journal.plan.request.commit.c_str());
        return 0;
    }

    // Closed on exit, whichever way this ends.

    if (action != "plan" && take_lock(state) < 0)
        return 2;
    if (action == "resume") {
        if (!open_run) {
            std::fputs("Nothing to resume for this commit.\n", stderr);
            return 1;
        }
        return chdir(journal.plan.parent.c_str()) == 0 ? finish(journal) : 2;
    }
    if (open_run) {
        std::fputs("A run of this commit was cut short: use resume.\n", stderr);
        return 1;
    }
    HostRunner runner;
    std::string previous, why;
    if (!plan.image.empty() && !usable_image(plan, runner)) {
        std::fprintf(stderr, "There is no image %s here.\n", plan.image.c_str());
        return 1;
    }
    plan.rename = needs_rename(plan.parent);
    plan.deployed = load_deployed(plan);
    if (plan.deployed.empty())
        plan.deployed = deployed;
    if (!deployed.empty() && deployed != plan.deployed) {
        std::fprintf(stderr, "--previous is not the commit recorded as deployed, %s.\n",
            plan.deployed.c_str());
        return 1;
    }
    if (plan.rename && plan.candidate.empty()) {
        std::fputs("The directories still have their former names: the renaming needs --candidate.\n",
                   stderr);
        return 1;
    }
    if (chdir(plan.parent.c_str()) != 0 || !find_host_bridge(plan, runner, why) ||
        !preflight(plan, runner, previous, why)) {
        std::fprintf(stderr, "Preflight refused: %s.\n", why.c_str());
        return 1;
    }

    // A rebuild runs against what the operator allowed on this host, never
    // against what a request or a checkout named. No policy, no rebuild.

    if (plan.request.operation == "rebuild_base" &&
        !load_base_policy(state + "/base-policy", plan.base, why)) {
        std::fprintf(stderr, "A rebuild was asked for: %s.\n", why.c_str());
        return 1;
    }
    if (!plan.base.image.empty()) {
        Plan probe = plan;
        probe.image = plan.base.image;
        if (!usable_image(probe, runner)) {
            std::fprintf(stderr, "There is no base image %s here.\n", plan.base.image.c_str());
            return 1;
        }
    }
    std::fprintf(stderr, "Plan: %s %s\n"
        "  from:      %s\n  previous:  %s\n  approved:  %s\n"
        "  data directories: %s\n  container: %s\n  image: %s\n"
        "  copy; build/test; suspend sessions; stop; %s%sbuild/test;\n"
        "  publish; start/status; resume sessions. A failure after the stop is rolled back.\n",
        plan.rename ? "rename and redeploy" : "redeploy", plan.parent.c_str(),
        plan.candidate.empty() ? ("branch " + plan.branch).c_str() : plan.candidate.c_str(), previous.c_str(),
        plan.request.commit.c_str(), plan.request.include_data ? "renamed too" : "left as they are",
        plan.container.empty() ? "already offline" : plan.container.c_str(),
        plan.image.empty() ? "left as it is" : plan.image.c_str(),
        plan.rename ? "rename; " : "", plan.candidate.empty() ? "" : "fast-forward; ");
    show_host_bridge(plan);
    if (action == "plan")
        return 0;
    if (!private_directory(plan.work)) {
        std::fprintf(stderr, "%s is not a private directory.\n", plan.work.c_str());
        return 2;
    }
    if (action == "authorize") {
        if (!confirm("AUTHORIZE", plan.request.commit))
            return 1;
        if (!save_authorization(plan, previous, time(nullptr) + 3600LL * std::stoi(hours))) {
            std::fputs("The authorization cannot be written.\n", stderr);
            return 1;
        }
        std::fprintf(stderr, "Authorized once, for %s h: run apply --preauthorized with the same options.\n",
            hours.c_str());
        return 0;
    }

    // Before the authorization is spent, or the operator asked.

    if (!turns_idle(plan, runner, journaled && journal.state == DEFERRED, why))
        return defer(why, false);
    Plan running = plan;
    running.deployed = previous;
    if (!plan.container.empty() && !turns_gated(running, runner))
        std::fputs("The container is of an earlier version, which does not tell whether it works: "
            "what runs in its terminals would be cut.\n", stderr);
    if (preauthorized) {
        if (!take_authorization(plan, previous, time(nullptr), why)) {
            std::fprintf(stderr, "Refused: %s.\n", why.c_str());
            return 1;
        }
    } else if (!confirm("APPLY", plan.request.commit)) {
        return 1;
    }

    // What an earlier run of this commit left must not be taken for this one's.

    std::filesystem::remove(plan.work + "/sessions.json", ec);
    if (ec)
        return 1;
    journal = {plan, previous, RUNNING, "copy source"};
    return finish(journal);
}
