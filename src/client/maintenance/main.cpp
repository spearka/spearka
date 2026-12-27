/* SPDX-License-Identifier: Apache-2.0 */
#include "controller.h"
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace sp_maintenance;

class HostRunner final : public Runner {
public:
    /**
     * @brief Runs a command and waits for it.
     *
     * @param args    The program, by its path, and its arguments.
     * @param output  Receives its standard output; null to show it.
     * @return true when it ended with status 0.
     */

    bool run(const std::vector<std::string> &args, std::string *output) override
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
    std::fputs("spearka-maintenance request FULL_COMMIT [--include-data]\n"
        "spearka-maintenance plan|authorize|apply --parent ABS --commit FULL_COMMIT\n"
        "    [--branch NAME] [--previous FULL_COMMIT] | --candidate ABS\n"
        "    [--include-data] [--container FULL_CONTAINER_ID] [--request FILE]\n"
        "    authorize: [--hours N]     how long apply --preauthorized may use it (default 24)\n"
        "    apply:     [--preauthorized]  no question asked, no terminal needed\n"
        "spearka-maintenance resume|status --commit FULL_COMMIT\n"
        "The commit is the head of the branch (default develop) in the checkout, or that\n"
        "of a candidate worktree, to which main is then moved. --previous names the\n"
        "commit that is deployed, when no run of this program recorded it.\n"
        "Without --container, all affected containers must already be stopped.\n"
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
 * @return 0; 1 on failure; 3 when only sessions were left behind.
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
    return ok ? (why.empty() ? 0 : 3) : 1;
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
    const bool known = action == "resume" || action == "status";
    if (!known && action != "plan" && action != "authorize" && action != "apply")
        return usage();
    Plan plan;
    std::string request_file, hours, branch, deployed;
    bool preauthorized = false;
    for (int i = 2; i < argc; ++i) {
        std::string opt(argv[i]);
        if (opt == "--include-data" && !known && !plan.request.include_data) {
            plan.request.include_data = true;
            continue;
        }
        if (opt == "--preauthorized" && action == "apply" && !preauthorized) {
            preauthorized = true;
            continue;
        }
        std::string *field = nullptr;
        if (opt == "--commit") field = &plan.request.commit;
        if (!known) {
            if (opt == "--parent") field = &plan.parent;
            if (opt == "--candidate") field = &plan.candidate;
            if (opt == "--container") field = &plan.container;
            if (opt == "--branch") field = &branch;
            if (opt == "--previous") field = &deployed;
            if (opt == "--request") field = &request_file;
        }
        if (opt == "--hours" && action == "authorize") field = &hours;
        if (!field || !field->empty() || i + 1 >= argc || !argv[i + 1][0])
            return usage();
        *field = argv[++i];
    }
    if (!plan.candidate.empty() && !(branch.empty() && deployed.empty()))
        return usage();
    if (plan.candidate.empty())
        plan.branch = branch.empty() ? "develop" : branch;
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
            request.include_data != plan.request.include_data) {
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
    plan.work = state + "/" + plan.request.commit;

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
    if (chdir(plan.parent.c_str()) != 0 || !preflight(plan, runner, previous, why)) {
        std::fprintf(stderr, "Preflight refused: %s.\n", why.c_str());
        return 1;
    }
    std::fprintf(stderr, "Plan: %s %s\n"
        "  from:      %s\n  previous:  %s\n  approved:  %s\n"
        "  data directories: %s\n  container: %s\n"
        "  copy; build/test; suspend sessions; stop; %s%sbuild/test;\n"
        "  publish; start/status; resume sessions. A failure after the stop is rolled back.\n",
        plan.rename ? "rename and redeploy" : "redeploy", plan.parent.c_str(),
        plan.candidate.empty() ? ("branch " + plan.branch).c_str() : plan.candidate.c_str(), previous.c_str(),
        plan.request.commit.c_str(), plan.request.include_data ? "renamed too" : "left as they are",
        plan.container.empty() ? "already offline" : plan.container.c_str(),
        plan.rename ? "rename; " : "", plan.candidate.empty() ? "" : "fast-forward; ");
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
