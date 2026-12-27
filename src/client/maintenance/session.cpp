/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */

#include <client/maintenance/session.h>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace sp_maintenance {

namespace {

// The command a client may ask for is run through the ordinary shell of the
// account. The path is resolved the way an interactive login resolves it, so
// that "printf" is the same command on both sides.

constexpr const char *shell_path = "/bin/sh";

constexpr const char *activation_name = "activation";
constexpr const char *journal_name = "journal";

/**
 * @brief Writes a reply to the client's socket in full.
 *
 * @param fd    The connected socket.
 * @param text  The bytes to send.
 */

void send_all(int fd, const std::string &text)
{
    size_t sent = 0;
    while (sent < text.size()) {
        const ssize_t n = write(fd, text.data() + sent, text.size() - sent);
        if (n <= 0)
            break;
        sent += static_cast<size_t>(n);
    }
}

} // namespace

std::string session_directory()
{
    const char *home = getenv("HOME");
    if (!home || home[0] != '/')
        return "";

    std::error_code ec;
    std::filesystem::path base = std::filesystem::path(home) / ".local/state";
    std::filesystem::create_directories(base, ec);
    if (ec)
        return "";
    base = std::filesystem::canonical(base, ec);
    if (ec)
        return "";

    const std::string path = (base / "spearka-maintenance").string();
    if (mkdir(path.c_str(), 0700) != 0 && errno != EEXIST)
        return "";

    struct stat st{};
    if (lstat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != getuid() ||
        (st.st_mode & 077))
        return "";

    const std::string session = path + "/session";
    if (mkdir(session.c_str(), 0700) != 0 && errno != EEXIST)
        return "";

    if (lstat(session.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != getuid() ||
        (st.st_mode & 077))
        return "";

    return session;
}

std::string session_socket(const std::string &directory)
{
    return directory + "/host.sock";
}

std::string activation_error(const std::string &path)
{
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0) {
        if (errno == ENOENT)
            return "the host is not activated (run it with --auto)";
        return "the activation file cannot be read";
    }
    if (!S_ISREG(st.st_mode))
        return "the activation file is not a regular file";
    if (st.st_uid != getuid())
        return "the activation file belongs to another user";
    if (st.st_nlink != 1 || (st.st_mode & 077))
        return "the activation file is not private";
    return "";
}

std::string write_activation(const std::string &path)
{
    // A valid activation is already there: the host refuses while one is, and
    // never rewrites it. Anything else — absent, stale or foreign — is replaced
    // by this run's own, so it is never honoured.

    if (activation_error(path).empty())
        return "";

    unlink(path.c_str());

    const int fd =
        open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0)
        return "the activation file cannot be created exclusively";

    const std::string text = "activated by the owner of this account\n";
    const ssize_t written = write(fd, text.data(), text.size());
    const bool ok = written == static_cast<ssize_t>(text.size()) && fsync(fd) == 0 &&
        close(fd) == 0;
    if (!ok)
        unlink(path.c_str());
    return ok ? "" : "the activation file cannot be written";
}

std::string remove_activation(const std::string &path)
{
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0 && errno == ENOENT)
        return "";
    if (unlink(path.c_str()) != 0 && errno != ENOENT)
        return "the activation file cannot be removed";
    return "";
}

std::string parse_command(const std::string &text, std::vector<std::string> &args, std::string &why)
{
    why.clear();
    args.clear();

    if (text.empty() || text.back() != '\n') {
        why = "the request is not one complete line";
        return why;
    }
    if (text.size() > SessionLimits::max_request_bytes) {
        why = "the request is too long";
        return why;
    }

    std::string line = text.substr(0, text.size() - 1);
    size_t start = 0;
    while (start <= line.size()) {
        const size_t end = line.find(' ', start);
        const std::string part = line.substr(start, end == std::string::npos ? end : end - start);
        if (!part.empty())
            args.push_back(part);
        if (end == std::string::npos)
            break;
        start = end + 1;
    }

    if (args.empty()) {
        why = "the request names no command";
        return why;
    }
    if (args.size() > 128) {
        why = "the request names too many arguments";
        return why;
    }
    for (const std::string &arg : args) {
        if (arg.empty() || arg.size() > 1024) {
            why = "the request holds an empty or too long argument";
            return why;
        }
        for (const unsigned char c : arg)
            if (c < 32 || c == 127) {
                why = "the request holds a control character";
                return why;
            }
    }
    return "";
}

bool run_session_command(const std::vector<std::string> &args, RunResult &result, std::string &out,
                         std::string &err)
{
    result = RunResult{};
    out.clear();
    err.clear();

    if (args.empty()) {
        result.why = "the request names no command";
        return false;
    }

    // The command runs through the ordinary shell of the account: "sh -c" with
    // the command as its text. No sudo, no elevation, no per-operation filter
    // is applied: the owner who activated the host decides what runs.

    std::string command;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i)
            command += ' ';
        command += args[i];
    }

    const std::vector<std::string> argv = {shell_path, "-c", command};

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (pipe2(out_pipe, O_CLOEXEC) != 0 || pipe2(err_pipe, O_CLOEXEC) != 0) {
        close(out_pipe[0]);
        close(out_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);
        result.why = "the output pipes cannot be created";
        return false;
    }

    std::vector<char *> cargv;
    for (const auto &arg : argv)
        cargv.push_back(const_cast<char *>(arg.c_str()));
    cargv.push_back(nullptr);

    pid_t pid = fork();
    if (pid < 0) {
        close(out_pipe[0]);
        close(out_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);
        result.why = "the command cannot be launched";
        return false;
    }

    if (pid == 0) {
        close(out_pipe[0]);
        close(err_pipe[0]);
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[1]);
        close(err_pipe[1]);
        execv(shell_path, cargv.data());
        _exit(127);
    }

    close(out_pipe[1]);
    close(err_pipe[1]);
    result.started = true;

    // The child's output is read to its end before the child is waited for, so
    // that a child that writes a great deal does not block on a full pipe.

    auto drain = [](int fd, std::string &sink) {
        char buffer[4096];
        bool overflow = false;
        for (;;) {
            const ssize_t n = read(fd, buffer, sizeof(buffer));
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                break;
            if (sink.size() + static_cast<size_t>(n) > SessionLimits::max_output_bytes) {
                overflow = true;
                break;
            }
            sink.append(buffer, static_cast<size_t>(n));
        }
        return overflow;
    };

    const bool out_overflow = drain(out_pipe[0], out);
    const bool err_overflow = drain(err_pipe[0], err);
    close(out_pipe[0]);
    close(err_pipe[0]);

    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);

    result.ended = waited == pid;
    if (!result.ended) {
        result.why = "the command could not be waited for";
        return true;
    }
    if (out_overflow || err_overflow)
        result.why = "the command wrote more than the limit";
    if (WIFSIGNALED(status)) {
        result.signal = WTERMSIG(status);
        result.exit_code = 128 + result.signal;
    } else {
        result.exit_code = WEXITSTATUS(status);
    }
    return true;
}

int session_host(bool auto_run, std::string &why)
{
    why.clear();

    if (!auto_run) {
        why = "the host runs only when its owner activates it with --auto";
        return 1;
    }

    // This is a host process, run by an ordinary user outside a container.

    if (getuid() == 0 || getuid() != geteuid() || getgid() != getegid() ||
        access("/.dockerenv", F_OK) == 0 || access("/run/.containerenv", F_OK) == 0) {
        why = "the session host is not run as root nor inside a container";
        return 1;
    }

    const std::string directory = session_directory();
    if (directory.empty()) {
        why = "the session directory is not private to this user";
        return 1;
    }

    const std::string activation = directory + "/" + activation_name;

    if (activation_error(activation).empty()) {
        why = "another session host is already activated";
        return 1;
    }

    const std::string created = write_activation(activation);
    if (!created.empty()) {
        why = created;
        return 1;
    }

    const std::string socket_path = session_socket(directory);

    // A socket of an earlier run that did not clean up is removed, so that the
    // fresh bind does not fail; a live socket is refused, because another host
    // is there.

    unlink(socket_path.c_str());

    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        remove_activation(activation);
        why = "the session socket cannot be created";
        return 1;
    }

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path.size() >= sizeof(addr.sun_path)) {
        close(fd);
        remove_activation(activation);
        why = "the session socket path is too long";
        return 1;
    }
    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);

    if (bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
        close(fd);
        remove_activation(activation);
        why = "the session socket cannot be bound";
        return 1;
    }

    // The socket is private to this user: no other account may connect, and no
    // container reaches this directory.

    if (chmod(socket_path.c_str(), 0600) != 0) {
        close(fd);
        unlink(socket_path.c_str());
        remove_activation(activation);
        why = "the session socket cannot be made private";
        return 1;
    }

    if (listen(fd, 8) != 0) {
        close(fd);
        unlink(socket_path.c_str());
        remove_activation(activation);
        why = "the session socket cannot listen";
        return 1;
    }

    std::fprintf(stderr, "spearka session host: listening on %s (pid %d)\n", socket_path.c_str(),
                 static_cast<int>(getpid()));

    for (;;) {
        const int client = accept(fd, nullptr, nullptr);
        if (client < 0) {
            if (errno == EINTR)
                continue;
            break;
        }

        std::string text;
        char buffer[SessionLimits::max_request_bytes + 1];
        bool overflow = false;
        for (;;) {
            const ssize_t n = read(client, buffer, sizeof(buffer));
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                break;
            if (text.size() + static_cast<size_t>(n) > SessionLimits::max_request_bytes) {
                overflow = true;
                break;
            }
            text.append(buffer, static_cast<size_t>(n));
            if (text.find('\n') != std::string::npos)
                break;
        }

        std::vector<std::string> args;
        std::string refused;
        if (!overflow && parse_command(text, args, refused).empty()) {
            RunResult result;
            std::string out, err;
            if (run_session_command(args, result, out, err)) {
                std::string reply = "attempt\nstarted\n";
                if (!out.empty())
                    reply += "stdout\n" + out + "\n";
                if (!err.empty())
                    reply += "stderr\n" + err + "\n";
                if (result.signal)
                    reply += "signal " + std::to_string(result.signal) + "\n";
                reply += "end " + std::to_string(result.exit_code) + "\n";
                send_all(client, reply);
            } else {
                send_all(client, "attempt\nnot-started " + result.why + "\n");
            }
        } else {
            const std::string reason =
                overflow ? "the request is too long" : refused;
            send_all(client, "attempt\nrefused " + reason + "\n");
        }
        shutdown(client, SHUT_WR);
        close(client);
    }

    close(fd);
    unlink(socket_path.c_str());
    remove_activation(activation);
    return 0;
}

} // namespace sp_maintenance