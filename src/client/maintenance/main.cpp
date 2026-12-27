/* SPDX-License-Identifier: Apache-2.0 */
#include "controller.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace sp_maintenance;

class HostRunner final : public Runner {
public:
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

static int usage()
{
    std::fputs("spearka-maintenance request FULL_COMMIT [--include-data]\n"
        "spearka-maintenance plan|apply --parent ABS --candidate ABS --commit FULL_COMMIT\n"
        "    [--include-data] [--container FULL_CONTAINER_ID] [--request FILE]\n"
        "Without --container, all affected containers must already be stopped.\n"
        "apply requires a host terminal, an explicit confirmation and local Docker.\n", stderr);
    return 2;
}

static bool host_context()
{
    return getuid() != 0 && getuid() == geteuid() && getgid() == getegid() &&
        access("/.dockerenv", F_OK) != 0 && access("/run/.containerenv", F_OK) != 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && std::strcmp(argv[1], "request") == 0)
        return request_command(argc, argv);
    if (argc < 2 || (std::strcmp(argv[1], "plan") && std::strcmp(argv[1], "apply")))
        return usage();
    const bool apply = std::strcmp(argv[1], "apply") == 0;
    Plan plan;
    std::string request_file;
    for (int i = 2; i < argc; ++i) {
        std::string opt(argv[i]);
        if (opt == "--include-data" && !plan.request.include_data) {
            plan.request.include_data = true;
            continue;
        }
        std::string *field = nullptr;
        if (opt == "--parent") field = &plan.parent;
        if (opt == "--candidate") field = &plan.candidate;
        if (opt == "--commit") field = &plan.request.commit;
        if (opt == "--container") field = &plan.container;
        if (opt == "--request") field = &request_file;
        if (!field || !field->empty() || i + 1 >= argc || !argv[i + 1][0])
            return usage();
        *field = argv[++i];
    }
    if (!validate_plan(plan))
        return usage();
    if (!request_file.empty()) {
        Request request;
        if (!read_request(request_file, request) || request.commit != plan.request.commit ||
            request.include_data != plan.request.include_data) {
            std::fputs("Request does not match the independently supplied operator parameters.\n", stderr);
            return 2;
        }
    }
    if (!host_context() || (apply && (!isatty(STDIN_FILENO) || !isatty(STDERR_FILENO)))) {
        std::fputs("Refusing maintenance outside an unprivileged host session (apply also requires a terminal).\n", stderr);
        return 2;
    }
    // The PoC is explicitly for the local rootful Docker daemon. No remote
    // context, plugin, socket bridge or privilege escalation is introduced.
    if (getenv("DOCKER_CONTEXT") || (getenv("DOCKER_HOST") &&
        std::strcmp(getenv("DOCKER_HOST"), "unix:///var/run/docker.sock"))) {
        std::fputs("Refusing a non-default Docker endpoint.\n", stderr);
        return 2;
    }
    if (setenv("DOCKER_HOST", "unix:///var/run/docker.sock", 1) ||
        setenv("PATH", "/usr/bin:/bin:/usr/local/bin", 1) ||
        setenv("SPEARKA_SOURCE", (plan.parent + "/spearka").c_str(), 1) ||
        chdir(plan.parent.c_str()) != 0)
        return 2;
    HostRunner runner;
    int lock = -1;
    if (apply) {
        const std::string path = plan.parent + "/.spearka-maintenance.lock";
        lock = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        struct stat st{};
        if (lock < 0 || fstat(lock, &st) != 0 || !S_ISREG(st.st_mode) ||
            st.st_uid != getuid() || (st.st_mode & 077) || st.st_nlink != 1 ||
            flock(lock, LOCK_EX | LOCK_NB) != 0) {
            std::fputs("Cannot obtain the maintenance lock.\n", stderr);
            if (lock >= 0) close(lock);
            return 2;
        }
    }
    std::string previous;
    if (!preflight(plan, runner, previous)) {
        std::fputs("Preflight refused: check paths, clean main/candidate, ancestry and local Docker mounts.\n", stderr);
        if (lock >= 0) close(lock);
        return 1;
    }
    std::fprintf(stderr, "Plan: %s/spear -> %s/spearka\n"
        "  candidate: %s\n  previous:  %s\n  approved:  %s\n"
        "  data directories: %s\n  container: %s\n"
        "  prebuild/test; stop; rename; fast-forward; build/test; publish; start/status\n",
        plan.parent.c_str(), plan.parent.c_str(), plan.candidate.c_str(), previous.c_str(),
        plan.request.commit.c_str(), plan.request.include_data ? "included" : "not renamed",
        plan.container.empty() ? "already offline" : plan.container.c_str());
    if (!apply)
        return 0;
    // The terminal confirmation is an operator workflow, not a trust boundary.
    // This binary must be kept and invoked outside the agent/container.
    std::fprintf(stderr, "Review the pinned source and backups, quit other chat/jobs, "
        "and confirm this is the intended project. Type APPLY %s\n> ",
        plan.request.commit.c_str());
    std::string confirmation;
    if (!std::getline(std::cin, confirmation) || confirmation != "APPLY " + plan.request.commit) {
        std::fputs("Cancelled without stopping the container.\n", stderr);
        close(lock);
        return 1;
    }
    std::string stage;
    bool ok = execute(plan, runner, previous, stage);
    std::fprintf(stderr, "%s: %s; previous=%s; requested=%s\n",
        ok ? "COMPLETE (local status)" : "STOPPED AT STAGE", stage.c_str(),
        previous.c_str(), plan.request.commit.c_str());
    if (!ok)
        std::fputs("No automatic Git reset or deletion. Inspect the stage before recovery.\n", stderr);
    close(lock);
    return ok ? 0 : 1;
}
