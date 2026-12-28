/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (C) 2026 heig-vd, Author: daniel.rossier@heig-vd.ch */
/*
 * Operator delegation of one task to Claude Code: /claude <task>.
 *
 * The task goes to the managed launcher of the image as one argument, never
 * through a shell. The command policy of the session decides whether the
 * launcher may run: it authorizes it in auto mode only. The command runner of
 * the harness runs it.
 *
 * Once started, Claude Code applies its own controls to its tools. They are
 * not the harness's guards, and nothing here claims they are equivalent.
 *
 * What the subprocess prints is its own statement. No state of a delegation,
 * a zero exit status included, says that a task contract holds.
 */

#ifndef CLI_CLAUDE_DISPATCH_H
#define CLI_CLAUDE_DISPATCH_H

#include <common/sp.h>

#include <client/harness/execution/workspace.h>
#include <client/harness/safeguards/command_policy.h>
#include <client/harness/tool_primitives.h>

/** The managed launcher, docker/claude-launcher, where the image installs it. */

#define CLAUDE_DISPATCH_LAUNCHER COMMAND_POLICY_CLAUDE_LAUNCHER

/**
 * Timeout of a delegation that has none, the default: it runs until it ends or
 * until Ctrl-C. Zero, so that zeroed options mean it too.
 */

#define CLAUDE_DISPATCH_NO_TIMEOUT 0

/**
 * @brief How a delegation ended.
 */

enum claude_dispatch_state {
	CLAUDE_DISPATCH_REFUSED,      /**< The policy refused it: nothing ran. */
	CLAUDE_DISPATCH_NOT_APPROVED, /**< The operator declined it: nothing ran. */
	CLAUDE_DISPATCH_SPAWN_FAILED, /**< The launcher could not be started. */
	CLAUDE_DISPATCH_TIMED_OUT,    /**< The deadline asked for passed: the process group was stopped. */
	CLAUDE_DISPATCH_INTERRUPTED,  /**< Ctrl-C: the process group was stopped. */
	CLAUDE_DISPATCH_SIGNALLED,    /**< A signal ended the subprocess. */
	CLAUDE_DISPATCH_FAILED,       /**< The subprocess exited with a non-zero status. */
	CLAUDE_DISPATCH_EXITED,       /**< The subprocess exited with status 0. */
};

/**
 * @brief What a delegation runs under.
 */

struct claude_dispatch_opts {
	/**
	 * NULL for CLAUDE_DISPATCH_LAUNCHER, which is all the session uses. A test
	 * names here the fake that stands for it.
	 */

	const char *program;
	const CommandPolicy *policy;       /**< Policy that judges the launcher. */
	enum execution_mode mode;          /**< Mode the operator chose for the session. */
	command_policy_approve_fn approve; /**< NULL: nothing can be approved. */
	void *approve_ctx;
	const Workspace *workspace;        /**< Where it runs; NULL for the current directory. */
	int64_t timeout;                   /**< Seconds, or CLAUDE_DISPATCH_NO_TIMEOUT. */
};

/**
 * @brief Outcome of a delegation.
 */

struct claude_dispatch_result {
	enum claude_dispatch_state state;
	const char *reason; /**< Why it did not run to its end; "" otherwise. */
	const char *out;    /**< Standard output of the subprocess; "" when there is none. */
	const char *err;    /**< Standard error of the subprocess; "" when there is none. */
	int64_t code;       /**< Exit status, or the signal number once signalled. */
};

/**
 * @brief Name of a state, as the operator reads it.
 *
 * @param state  The state.
 * @return A static string.
 */

const char *claude_dispatch_state_str(enum claude_dispatch_state state);

/**
 * @brief Builds the command of a delegation.
 *
 * Auto mode gives the options CommandPolicy::claude_delegation_options()
 * fixes: file tools only, edits approved in the working directory. Safe mode
 * asks Claude Code for its plan mode, ask mode for its default one. No mode
 * skips its permissions.
 *
 * @param program  Launcher.
 * @param mode     Mode of the session.
 * @param task     The task, passed as one argument whatever it holds.
 * @return The argument vector, the task last.
 */

Strv *claude_dispatch_argv(const char *program, enum execution_mode mode, const char *task);

/**
 * @brief Judges, then runs one delegation to its end.
 *
 * @param task  The task.
 * @param opts  What it runs under.
 * @return The outcome, a refusal included; NULL with a pending error.
 */

struct claude_dispatch_result *claude_dispatch_run(const char *task,
						   const struct claude_dispatch_opts *opts);

/**
 * @brief Renders an outcome for the operator.
 *
 * @param result  The outcome.
 * @return The state, the output marked as the subprocess's own, the limit of
 *         its controls once it ran, and the reminder that no contract was
 *         evaluated.
 */

char *claude_dispatch_text(const struct claude_dispatch_result *result);

/**
 * @brief Parses what follows "/claude".
 *
 * @param argument  [--timeout <seconds>] <task>.
 * @param task      Receives the task, unchanged.
 * @param timeout   Receives the seconds asked for (1 through 86400), or
 *                  CLAUDE_DISPATCH_NO_TIMEOUT when the option is absent.
 * @return True for a nonempty task with a valid timeout.
 */

bool claude_dispatch_options(const char *argument, const char **task, int64_t *timeout);

/**
 * @brief Runs /claude in the session: its policy, its mode, its workspace, its audit.
 *
 * Without --timeout the delegation has no deadline.
 *
 * @param argument  What follows "/claude": [--timeout <seconds>] <task>.
 * @return The text to print; NULL with a pending error.
 */

char *claude_dispatch_session_command(const char *argument);

#endif
