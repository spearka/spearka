/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * The bridge's client of the dedicated session host (spearka-session).
 *
 * It adds one tool, host_command, to a bridge its operator gave a socket to
 * with --host-session. Two activations are needed, both the operator's: that
 * flag, and a host running with --auto, which is checked for every command.
 * Without the flag the tool is not listed and its name is unknown.
 *
 * The bridge must itself be a host process: the native client refuses to run
 * in a container, and nothing here goes around it.
 */

#ifndef BRIDGE_BRIDGE_HOST_SESSION_H
#define BRIDGE_BRIDGE_HOST_SESSION_H

#include <common/sp.h>

/**
 * @brief The name of the tool.
 */

#define HOST_SESSION_TOOL "host_command"

/**
 * @brief Seconds a command may run: by default, and at most.
 *
 * The answer has to come while the MCP client still waits for it, as for
 * CHATGPT_BRIDGE_MAX_WAIT; longer work is started detached.
 */

#define HOST_SESSION_DEFAULT_TIMEOUT 60
#define HOST_SESSION_MAX_TIMEOUT 110

/**
 * @brief The session host a bridge may ask to run commands.
 */

class HostSession {
public:
	const char *socket_path;

	/**
	 * @brief Binds a bridge to the socket of a session host.
	 *
	 * The host does not have to run yet: its socket and its activation are
	 * checked for each command.
	 *
	 * @param socket_path  The canonical path of the socket, as the host prints it.
	 * @param listen_host  The address the bridge listens on.
	 * @return The session; NULL with a pending error.
	 * @exception ValueError when the path is not absolute, when the bridge
	 *            would listen beyond the loopback, or when it runs as root or
	 *            in a container.
	 */

	static HostSession *create(const char *socket_path, const char *listen_host);

	/**
	 * @brief Gives the definition of the tool, as tools/list answers it.
	 *
	 * @return {name, description, inputSchema, title, annotations}.
	 */

	static sp_val *definition();

	/**
	 * @brief Runs one command on the host.
	 *
	 * How the command ended, a failure included, is an answer. An error means
	 * that no valid report came; its message says whether the command may have
	 * run.
	 *
	 * @param arguments  command, timeout_seconds, max_chars.
	 * @return {stage, exit_code, signal, stopped, reason, stdout,
	 *         stdout_truncated, stderr, stderr_truncated}; NULL with a pending
	 *         error.
	 * @exception chatgpt_bridge_ToolError for arguments that do not hold, a
	 *            host that is absent, not activated or not this user's, and a
	 *            reply that is not valid.
	 */

	sp_val *command(const sp_val *arguments) const;
};

#endif
