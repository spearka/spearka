/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */
#pragma once

#include <client/maintenance/session_protocol.h>

#include <string>
#include <sys/types.h>

namespace sp_maintenance {

// The dedicated local session host: a host-native process in the foreground,
// on a private Unix socket, reached by its native client. It is not a daemon,
// it does not listen on any network, and it mounts no Docker socket, no
// credential and no protected state. It exists only while the owner runs it
// with --auto, and only that owner's UID may reach it.

/**
 * @brief Tells whether this process may be the host of a session.
 *
 * The host is a host process of an ordinary user: it does not run as root,
 * with borrowed rights, or inside a container.
 *
 * @return "" when it may; else the reason.
 */

std::string process_error();

/**
 * @brief Tells whether this process may be the client of a session.
 *
 * Like the host it has an ordinary user's own rights, but it may run in a
 * container: it reaches a host only where the operator mounted its directory.
 *
 * @return "" when it may; else the reason.
 */

std::string client_process_error();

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
 * The file is removed when the host ends. One left by a host that was killed
 * is removed by the next host, which holds the lock of the directory.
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
 * @brief Checks the socket of a host: its directory, itself, its activation.
 *
 * The directory must be named by its canonical path; it, the socket and the
 * activation beside it must all be this user's and closed to anyone else.
 *
 * @param socket_path  The socket.
 * @return "" when all of it holds; else the reason.
 */

std::string endpoint_error(const std::string &socket_path);

/**
 * @brief Runs a command through the ordinary shell of the account.
 *
 * The command runs with the owner's own rights, without sudo or any elevation,
 * and with no per-operation filter: the owner who activated the host decides
 * what runs. Its standard input is empty. It is killed, with the processes of
 * its group, at its time limit, when the host stops or when the client goes.
 * Output beyond the limit is dropped and said to be; the command goes on.
 *
 * @param request  The command and its time limit.
 * @param client   The socket of the client that waits; -1 for none.
 * @return What really happened.
 */

SessionReply run_session_command(const SessionRequest &request, int client = -1);

/**
 * @brief Serves one connection: authenticates, reads, runs, replies.
 *
 * @param fd           The connected socket; the caller closes it.
 * @param socket_path  The socket of the host, checked again for each request.
 * @param owner        The only user accepted.
 */

void serve_session_client(int fd, const std::string &socket_path, uid_t owner);

/**
 * @brief Runs the session host, on its private socket, in the foreground.
 *
 * A host given a directory serves one container, which has that directory
 * mounted: it ends with the process that started it, the launcher.
 *
 * @param auto_run   The owner's explicit opt-in (--auto).
 * @param why        Receives the reason of a refusal.
 * @param directory  The private directory of a container's host, by its
 *                   canonical path; "" for the one of the account.
 * @return 0 when the host was stopped; 1 on a refusal or a failure.
 */

int session_host(bool auto_run, std::string &why, const std::string &directory = "");

/**
 * @brief Connects to a host, once its socket and its process are checked.
 *
 * Nothing is sent before the kernel has said that the host is the owner's.
 *
 * @param socket_path  The socket of the host.
 * @param owner        The only user accepted.
 * @param connection   Receives the connected socket.
 * @return "" on success; else the reason.
 */

std::string connect_session(const std::string &socket_path, uid_t owner, Descriptor &connection);

/**
 * @brief Sends one request on a connection and reads the reply.
 *
 * @param fd       The connected socket.
 * @param request  The request.
 * @param reply    Receives the reply.
 * @return "" when a valid reply came; else the reason, which says whether the
 *         command may have run.
 */

std::string exchange_session(int fd, const SessionRequest &request, SessionReply &reply);

/**
 * @brief Asks the host at a socket to run one command: the client's whole work.
 *
 * There is no other route: a host that is absent, not activated or not the
 * owner's is an error, and the command is not run in another way.
 *
 * @param socket_path  The socket of the host.
 * @param request      The request.
 * @param reply        Receives the reply.
 * @return "" when a valid reply came; else the reason.
 */

std::string session_client(const std::string &socket_path, const SessionRequest &request, SessionReply &reply);

} // namespace sp_maintenance
