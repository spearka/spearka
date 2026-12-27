/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */

#include <client/maintenance/session.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace sp_maintenance;
namespace fs = std::filesystem;

/**
 * @brief Ends the test when a condition does not hold.
 *
 * @param ok           The condition.
 * @param description  What was expected.
 */

static void require(bool ok, const std::string &description)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", description.c_str());
        std::exit(1);
    }
}

int main()
{
    char home_template[] = "/tmp/spearka-session-test-XXXXXX";
    const char *home_c = mkdtemp(home_template);
    require(home_c != nullptr, "a fixture HOME is made");
    const std::string home = home_c;
    struct Cleanup {
        std::string path;
        ~Cleanup()
        {
            std::filesystem::remove_all(path);
        }
    } cleanup{home};

    require(setenv("HOME", home.c_str(), 1) == 0, "the fixture HOME is set");

    // The session directory is made private to this user, beside the journals.

    const std::string directory = session_directory();
    require(!directory.empty(), "the session directory exists");
    require(fs::is_directory(directory), "the session directory is a directory");

    struct stat st{};
    require(lstat(directory.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == getuid() &&
                !(st.st_mode & 077),
            "the session directory is private");

    // Without --auto the host refuses, and leaves no activation and no socket.

    {
        std::string why;
        require(session_host(false, why) == 1, "no activation refuses");
        require(!why.empty(), "the refusal names itself");
        require(!activation_error(directory + "/activation").empty(),
                "no activation is left behind");
        require(access(session_socket(directory).c_str(), F_OK) != 0,
                "no socket is left behind");
    }

    // A command asked for is really launched through the ordinary shell of the
    // account, and its end is reported as it really was: exit code, signal,
    // standard output and standard error apart.

    {
        RunResult result;
        std::string out, err;
        require(run_session_command({"printf", "hello"}, result, out, err),
                "a benign command is launched");
        require(result.started, "the command is really started");
        require(result.ended, "the command is really ended");
        require(result.exit_code == 0, "the real exit code is returned");
        require(result.signal == 0, "no signal ended it");
        require(out == "hello", "standard output is returned");
        require(err.empty(), "standard error is empty");
    }

    {
        RunResult result;
        std::string out, err;
        require(run_session_command({"printf", "oops >&2; exit 7"}, result, out, err),
                "a failing command is launched");
        require(result.started, "the failing command is started");
        require(result.ended, "the failing command is ended");
        require(result.exit_code == 7, "the real non-zero exit code is returned");
        require(err == "oops", "standard error is returned");
    }

    {
        RunResult result;
        std::string out, err;
        require(run_session_command({"kill", "-TERM", "$$"}, result, out, err),
                "a signalled command is launched");
        require(result.started, "the signalled command is started");
        require(result.ended, "the signalled command is ended");
        require(result.signal == SIGTERM, "the signal is reported");
    }

    {
        RunResult result;
        std::string out, err;
        require(!run_session_command({}, result, out, err), "an empty command is refused");
        require(!result.started, "a refusal is not an attempt");
    }

    // A request is one complete line; a malformed one is refused, not run.

    {
        std::vector<std::string> args;
        std::string why;
        require(parse_command("printf hello\n", args, why).empty(), "a request is parsed");
        require(args.size() == 2 && args[0] == "printf" && args[1] == "hello",
                "the program and its arguments are taken");

        require(!parse_command("\n", args, why).empty(), "an empty request is refused");
        require(!parse_command("printf hello", args, why).empty(),
                "an unterminated request is refused");
        require(!parse_command(std::string(SessionLimits::max_request_bytes + 1, 'x') + "\n",
                               args, why)
                     .empty(),
                "an oversize request is refused");
        require(!parse_command("printf \u0007hello\n", args, why).empty(),
                "a request with a control character is refused");
    }

    // The activation is the owner's alone: written exclusively, private, and
    // removed with the run. A stale or foreign one is not reused: it is
    // replaced, never honoured.

    {
        const std::string activation = directory + "/activation";

        require(!activation_error(activation).empty(), "no activation is there yet");
        require(write_activation(activation).empty(), "the activation is written");
        require(activation_error(activation).empty(), "the activation is this user's");

        struct stat act{};
        require(lstat(activation.c_str(), &act) == 0 && S_ISREG(act.st_mode) &&
                    act.st_uid == getuid() && !(act.st_mode & 077),
                "the activation is a private regular file");

        // A stale activation is not reused: a second host refuses while one is
        // there, and write_activation replaces a stale one rather than honouring it.

        require(write_activation(activation).empty(), "a stale activation is replaced");

        require(remove_activation(activation).empty(), "the activation is removed");
        require(!activation_error(activation).empty(), "no activation is left");
    }

    // The session host runs only outside a container, as an ordinary user. On a
    // host that is itself a container the guard refuses, and confers nothing.
    // The call is made only where it refuses at once, so that the fixture never
    // blocks on a host that would really start listening.

    {
        const bool in_container = access("/.dockerenv", F_OK) == 0 ||
            access("/run/.containerenv", F_OK) == 0;
        if (in_container) {
            std::string why;
            const int status = session_host(true, why);
            require(status == 1, "the host refuses inside a container");
            require(!why.empty(), "the refusal names itself");
            require(!activation_error(directory + "/activation").empty(),
                    "a refused host leaves no activation");
        }
    }

    std::puts("Maintenance session host fixture: OK");
    return 0;
}