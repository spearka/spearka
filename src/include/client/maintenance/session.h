/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace sp_maintenance {

// The dedicated local session host: a host-native process in the foreground,
// on a private Unix socket, reached by the operator's own shell. It is not a
// daemon, it does not listen on any network, and it mounts no Docker socket,
// no credential and no protected state. It exists only while the owner runs
// it with --auto, and only that owner's UID may reach it.

struct SessionLimits {
    // The most a command line may be, in bytes, before it is refused.

    static constexpr size_t max_request_bytes = 4096;
    static constexpr size_t max_output_bytes = 1024 * 1024;
};

/**
 * @brief Gives the directory of the session host's files.
 *
 * The files live in ~/.local/state/spearka-maintenance/session, beside the
 * journals and the authorizations, which no container may mount.
 *
 * @return The canonical absolute path; "" when the state is not private.
 */

std::string session_directory();

/**
 * @brief Gives the private socket path of the host, under its directory.
 *
 * @param directory  The session directory.
 * @return The canonical socket path.
 */

std::string session_socket(const std::string &directory);

/**
 * @brief Tells whether the activation is there and is this user's alone.
 *
 * The activation is a file of the session directory that only the owner's
 * --auto writes at startup. Its presence is the owner's activation: nothing a
 * client sends confers it, and another user's activation is not this user's.
 *
 * @param path  The activation file.
 * @return "" when the activation is there and is this user's; else the reason.
 */

std::string activation_error(const std::string &path);

/**
 * @brief Creates the activation file, exclusively, for this run only.
 *
 * The file is removed when the host ends, so a host that is not running has no
 * activation, whatever an earlier run left behind.
 *
 * @param path  The activation file.
 * @return "" on success; else the reason.
 */

std::string write_activation(const std::string &path);

/**
 * @brief Removes the activation file of a run that has ended.
 *
 * @param path  The activation file.
 * @return "" on success; else the reason.
 */

std::string remove_activation(const std::string &path);

/**
 * @brief Parses one command request from the socket.
 *
 * The request is one newline-terminated line of at most max_request_bytes. It
 * names a program and its arguments, separated by spaces, with no shell: the
 * request is never parsed by a shell and no quoting is honoured.
 *
 * @param text   The bytes read.
 * @param args   Receives the program, then the arguments.
 * @param why    Receives the reason of a refusal.
 * @return "" on success; else the reason.
 */

std::string parse_command(const std::string &text, std::vector<std::string> &args, std::string &why);

/**
 * @brief The outcome of a command the host ran, reported apart from the attempt.
 *
 * "started" says a program was really launched, not merely asked for. "ended"
 * reports how it ended: its real exit code, or the signal that ended it. The
 * two are never conflated: an attempt that was refused, or that could not be
 * launched, is neither started nor ended.
 */

struct RunResult {
    bool started = false;
    bool ended = false;
    int exit_code = 0;
    int signal = 0;
    std::string why;
};

/**
 * @brief Runs a command through the ordinary shell of the account and reports.
 *
 * The command runs with the owner's own rights, without sudo or any elevation,
 * and with no per-operation filter: the owner who activated the host decides
 * what runs. Standard output and standard error are captured and returned, and
 * the end -- exit code or signal -- is reported as it really was.
 *
 * @param args    The program, by its path, and its arguments.
 * @param result  Receives the outcome.
 * @param out     Receives standard output.
 * @param err     Receives standard error.
 * @return true when the command was really launched; false when the attempt
 *         was refused or the program could not be launched, with result.why.
 */

bool run_session_command(const std::vector<std::string> &args, RunResult &result, std::string &out,
                         std::string &err);

/**
 * @brief Runs the session host, on its private socket, in the foreground.
 *
 * @param auto_run  The owner's explicit opt-in (--auto).
 * @param why       Receives the reason of a refusal.
 * @return 0 when the host ended; 1 on a refusal; 2 on a usage error.
 */

int session_host(bool auto_run, std::string &why);

} // namespace sp_maintenance