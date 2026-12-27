/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * The bridge's client of the dedicated session host: the host_command tool,
 * over the native client of the maintenance component.
 */

#include <client/bridge/bridge_host_session.h>

#include <client/bridge/chatgpt_bridge.h>
#include <client/maintenance/session.h>

/**
 * @brief Reads an integer argument, and refuses one out of its bounds.
 *
 * A bound that is silently applied would report a time limit the caller did
 * not ask for.
 *
 * @param arguments  The tool's arguments.
 * @param key        The argument.
 * @param dflt       Its value when absent.
 * @param min        The least it may be.
 * @param max        The most it may be.
 * @param out        Set to the integer.
 * @return 0; -1 with a pending chatgpt_bridge_ToolError.
 */

static int bounded(const sp_val *arguments, const char *key, int64_t dflt, int64_t min,
		   int64_t max, int64_t *out)
{
	const sp_val *given = spv_get(arguments, key);

	*out = spv_has(arguments, key) ? spv_as_int(given, min - 1) : dflt;

	if ((spv_has(arguments, key) && !spv_is_int(given)) || *out < min || *out > max)
		return SP_RAISE_INT(&chatgpt_bridge_ToolError,
				    "%s must be an integer from %lld to %lld", key,
				    (long long)min, (long long)max);

	return 0;
}

/**
 * @brief Adds one output of a command to the answer.
 *
 * @param answer     The answer.
 * @param name       The key of the output.
 * @param bytes      What was received of it.
 * @param truncated  Whether the host dropped some of it.
 * @param limit      The most characters to give.
 */

static void add_output(sp_val *answer, const char *name, const std::string &bytes, bool truncated,
		       int64_t limit)
{
	const char *text = sp_utf8_replace(bytes.data(), bytes.size());
	const bool cut = (int64_t)sp_cplen(text) > limit;

	spv_set_str(answer, name, cut ? sp_cpslice(text, 0, limit) : text);
	spv_set_bool(answer, sp_cat(name, "_truncated", NULL), truncated || cut);
}

/**
 * @brief Binds a bridge to the socket of a session host.
 *
 * @param socket_path  The canonical path of the socket, as the host prints it.
 * @param listen_host  The address the bridge listens on.
 * @return The session; NULL with a pending error.
 * @exception ValueError when the path is not absolute, when the bridge would
 *            listen beyond the loopback, or when it runs as root or in a
 *            container.
 */

HostSession *HostSession::create(const char *socket_path, const char *listen_host)
{
	const std::string error = sp_maintenance::process_error();
	HostSession *self;

	if (!error.empty())
		return static_cast<HostSession*>(sp_raise(&ValueError, "--host-session: %s",
							  error.c_str()));

	if (!sp_startswith(socket_path ? socket_path : "", "/"))
		return static_cast<HostSession*>(sp_raise(&ValueError,
				"--host-session needs the absolute path the session host prints"));

	/*
	 * The tool is a shell of this account: its bridge is never put directly
	 * on a network, whatever token it asks for.
	 */

	if (!sp_streq(listen_host, "127.0.0.1") && !sp_streq(listen_host, "::1") &&
	    !sp_streq(listen_host, "localhost"))
		return static_cast<HostSession*>(sp_raise(&ValueError,
				"--host-session needs a bridge that listens on the loopback"));

	self = SP_NEW(HostSession);
	self->socket_path = sp_strdup(socket_path);

	return self;
}

/**
 * @brief Gives the definition of the tool, as tools/list answers it.
 *
 * @return {name, description, inputSchema, title, annotations}.
 */

sp_val *HostSession::definition()
{
	sp_val *properties = spv_dict_of(
		"command", spv_dict_of("type", spv_str("string"), "description",
				       spv_str("Text given to /bin/sh -c unchanged, at most 4096 "
					       "bytes."),
				       NULL),
		"timeout_seconds", spv_dict_of("type", spv_str("integer"), "minimum", spv_int(1),
					       "maximum", spv_int(HOST_SESSION_MAX_TIMEOUT), NULL),
		"max_chars", spv_dict_of("type", spv_str("integer"), "minimum", spv_int(1000),
					 "maximum", spv_int(CHATGPT_BRIDGE_MAX_CHARS), NULL),
		NULL);

	return spv_dict_of(
		"name", spv_str(HOST_SESSION_TOOL),
		"description",
		spv_str("Run one shell command on the operator's machine, outside any container, "
			"through the session host the operator activated (spearka-session --auto). "
			"It has the rights of the operator's account and no sandbox. It runs in "
			"the directory the host was started in, with an empty standard input, and "
			"is killed at timeout_seconds (60 by default). 'stage' says how far it "
			"went: refused, attempted, started or ended; exit_code and signal are "
			"given only for 'ended'. An error says whether the command may have run: "
			"do not repeat one that may have."),
		"inputSchema", spv_dict_of("type", spv_str("object"), "properties", properties,
					   "required", spv_list_of(1, spv_str("command")),
					   "additionalProperties", spv_bool(false), NULL),
		"title", spv_str("Run a command on the host"),
		"annotations", spv_dict_of("readOnlyHint", spv_bool(false),
					   "destructiveHint", spv_bool(true),
					   "idempotentHint", spv_bool(false),
					   "openWorldHint", spv_bool(true), NULL),
		NULL);
}

/**
 * @brief Runs one command on the host.
 *
 * @param arguments  command, timeout_seconds, max_chars.
 * @return {stage, exit_code, signal, stopped, reason, stdout,
 *         stdout_truncated, stderr, stderr_truncated}; NULL with a pending
 *         error.
 * @exception chatgpt_bridge_ToolError for arguments that do not hold, a host
 *            that is absent, not activated or not this user's, and a reply
 *            that is not valid.
 */

sp_val *HostSession::command(const sp_val *arguments) const
{
	const char *text = spv_get_str(arguments, "command");
	sp_maintenance::SessionReply reply;
	std::string error;
	int64_t seconds, limit;
	bool ended;
	sp_val *answer, *reason;

	if (sp_empty(text))
		return static_cast<sp_val*>(sp_raise(&chatgpt_bridge_ToolError,
				"command must be a text that is not empty"));

	if (bounded(arguments, "timeout_seconds", HOST_SESSION_DEFAULT_TIMEOUT, 1,
		    HOST_SESSION_MAX_TIMEOUT, &seconds) < 0 ||
	    bounded(arguments, "max_chars", CHATGPT_BRIDGE_DEFAULT_CHARS, 1000,
		    CHATGPT_BRIDGE_MAX_CHARS, &limit) < 0)
		return NULL;

	error = sp_maintenance::session_client(this->socket_path,
					       { (uint32_t)seconds * 1000, text }, reply);

	if (!error.empty())
		return static_cast<sp_val*>(sp_raise(&chatgpt_bridge_ToolError,
				"no reply from the session host: %s", error.c_str()));

	reason = reply.why.empty() ? NULL : spv_str(sp_strdup(reply.why.c_str()));
	ended = reply.stage == sp_maintenance::SessionStage::ended;
	answer = spv_dict_of("stage", spv_str(sp_maintenance::stage_name(reply.stage)),
			     "exit_code", ended && !reply.signal ? spv_int(reply.exit_code) : NULL,
			     "signal", ended && reply.signal ? spv_int(reply.signal) : NULL,
			     "stopped", spv_bool(reply.stopped),
			     "reason", reason, NULL);
	add_output(answer, "stdout", reply.out, reply.out_truncated, limit);
	add_output(answer, "stderr", reply.err, reply.err_truncated, limit);

	return answer;
}
