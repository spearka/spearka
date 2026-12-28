/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (C) 2026 heig-vd, Author: daniel.rossier@heig-vd.ch */
/*
 * Operator delegation of one task to Claude Code: /claude <task>.
 */

#include <client/cli/claude_dispatch.h>

#include <client/cli/operator_input.h>
#include <client/cli/session_workspace.h>
#include <client/cli/terminal_ui.h>
#include <client/harness/execution/tool_runtime.h>
#include <client/runtime/cancellation.h>
#include <common/sp_fs.h>
#include <common/sp_proc.h>
#include <common/sp_shlex.h>
#include <common/sp_thread.h>

/* An answer is longer than the output of a build step: characters kept per stream. */

#define OUTPUT_CHARS 100000

/* Said of every delegation that ran, whatever it answered. */

#define CONTROLS_LIMIT                                                               \
	"Limit: the tools of the subprocess were under Claude Code's own controls, " \
	"which are not equivalent to SPEARKA's guards."

/**
 * @brief One run of the launcher, shared with the thread that waits for it.
 */

struct delegation {
	ToolRuntimeCommandRunner *runner;
	const Workspace *workspace;
	const Strv *argv;
	CancellationSource *cancellation;
	ToolResult *result;
	struct sp_err_state *error; /**< Why there is no result. */
};

/**
 * @brief Name of a state, as the operator reads it.
 *
 * @param state  The state.
 * @return A static string.
 */

const char *claude_dispatch_state_str(enum claude_dispatch_state state)
{
	switch (state) {
	case CLAUDE_DISPATCH_REFUSED:
		return "refused";
	case CLAUDE_DISPATCH_NOT_APPROVED:
		return "not approved";
	case CLAUDE_DISPATCH_SPAWN_FAILED:
		return "not started";
	case CLAUDE_DISPATCH_TIMED_OUT:
		return "timed out";
	case CLAUDE_DISPATCH_INTERRUPTED:
		return "interrupted";
	case CLAUDE_DISPATCH_SIGNALLED:
		return "signalled";
	case CLAUDE_DISPATCH_FAILED:
		return "failed";
	case CLAUDE_DISPATCH_EXITED:
		return "exited";
	}

	return "unknown";
}

/**
 * @brief The options given to the launcher in a mode of the session.
 *
 * @param mode  Mode of the session.
 * @return The options, "--" last.
 */

static Strv *launcher_options(enum execution_mode mode)
{
	switch (mode) {
	case EXECUTION_MODE_AUTO:
		return CommandPolicy::claude_delegation_options();
	case EXECUTION_MODE_ASK:
		return Strv::of("--permission-mode", "default", "-p", "--", NULL);
	case EXECUTION_MODE_SAFE:
		break;
	}

	return Strv::of("--permission-mode", "plan", "-p", "--", NULL);
}

/**
 * @brief Builds the command of a delegation.
 *
 * @param program  Launcher.
 * @param mode     Mode of the session.
 * @param task     The task, passed as one argument whatever it holds.
 * @return The argument vector, the task last.
 */

Strv *claude_dispatch_argv(const char *program, enum execution_mode mode, const char *task)
{
	Strv *argv = Strv::of(program, NULL);

	/* The options end with "--": a task that starts with a dash is still the task. */

	argv->extend(launcher_options(mode));
	argv->push(task);

	return argv;
}

/**
 * @brief Asks the policy whether the launcher may run.
 *
 * Auto mode has the policy's own authorization for this exact command. In the
 * other modes the launcher is judged by its name and its fixed options. Its
 * path would be judged as a program of the workspace, and the punctuation of a
 * task as shell syntax: neither may change the verdict on `claude`.
 *
 * @param argv  Command of the delegation, the task last.
 * @param opts  What it runs under.
 * @return The policy's answer; NULL with a pending error.
 */

static AuthorizationResult *authorize(const Strv *argv, const struct claude_dispatch_opts *opts)
{
	CommandAssessment *assessment, *shown;
	Strv *judged;

	if (opts->mode == EXECUTION_MODE_AUTO) {
		judged = argv->copy();

		/* The fake a test names is judged as the launcher it stands for. */

		if (opts->program)
			judged->items[0] = CLAUDE_DISPATCH_LAUNCHER;

		return opts->policy->authorize_claude_delegation(judged, opts->mode);
	}

	judged = Strv::slice(argv, 0, -1);
	judged->items[0] = sp_path_name(argv->items[0]);
	assessment = opts->policy->classify(sp_shlex_join(judged));

	if (!assessment)
		return NULL;

	/* The operator approves the whole command, the task included. */

	shown = SP_NEW(CommandAssessment);
	*shown = *assessment;
	shown->command = sp_shlex_join(argv);

	return opts->policy->authorize(shown, opts->mode, opts->approve, opts->approve_ctx);
}

/**
 * @brief Body of the thread that runs the launcher.
 *
 * @param ctx  The delegation.
 */

static void run_launcher(void *ctx)
{
	struct delegation *run = static_cast<struct delegation*>(ctx);

	run->result = run->runner->run(run->workspace, run->argv, run->cancellation->token);

	if (!run->result)
		run->error = sp_err_fetch();
}

/**
 * @brief Runs the launcher, and stops its process group on Ctrl-C.
 *
 * The runner leaves its child running when Ctrl-C interrupts its wait. It
 * waits in a thread of its own here, which Ctrl-C does not reach, and is
 * cancelled from this one.
 *
 * @param argv  Command, already authorized.
 * @param opts  What it runs under.
 * @return The runner's result; NULL with a pending error.
 */

static ToolResult *execute(const Strv *argv, const struct claude_dispatch_opts *opts)
{
	struct tool_runtime_command_runner_opts runner_opts = {
		.timeout_seconds = opts->timeout,
		.max_output_chars = OUTPUT_CHARS,
		.no_timeout = opts->timeout == CLAUDE_DISPATCH_NO_TIMEOUT,
	};
	struct delegation *run = SP_NEW(struct delegation);
	Thread *thread;

	run->runner = ToolRuntimeCommandRunner::create(&runner_opts);
	run->workspace = opts->workspace;
	run->argv = argv;
	run->cancellation = CancellationSource::create();
	thread = Thread::spawn(run_launcher, run, "claude-dispatch", false);

	if (!thread)
		return NULL;

	while (!Thread::join_timeout(thread, SP_NO_TIMEOUT)) {
		sp_err_clear();
		run->cancellation->cancel("interrupted by the operator", CANCELLATION_SCOPE_TASK);
	}

	if (!run->result)
		sp_err_restore(run->error);

	return run->result;
}

/**
 * @brief Reads the state of a finished run.
 *
 * @param ran   The runner's result.
 * @param code  Receives the exit status or the signal number.
 * @return The state.
 */

static enum claude_dispatch_state state_of(const ToolResult *ran, int64_t *code)
{
	int64_t status;

	if (sp_streq(ran->status, "timeout"))
		return CLAUDE_DISPATCH_TIMED_OUT;

	if (sp_streq(ran->status, "cancelled"))
		return CLAUDE_DISPATCH_INTERRUPTED;

	if (!ran->exit_code)
		return CLAUDE_DISPATCH_SPAWN_FAILED;

	status = spv_as_int(ran->exit_code, 0);
	*code = status < 0 ? -status : status;

	if (status < 0)
		return CLAUDE_DISPATCH_SIGNALLED;

	return status ? CLAUDE_DISPATCH_FAILED : CLAUDE_DISPATCH_EXITED;
}

/**
 * @brief Judges, then runs one delegation to its end.
 *
 * @param task  The task.
 * @param opts  What it runs under.
 * @return The outcome, a refusal included; NULL with a pending error.
 */

struct claude_dispatch_result *claude_dispatch_run(const char *task,
						   const struct claude_dispatch_opts *opts)
{
	struct claude_dispatch_result *result = SP_NEW(struct claude_dispatch_result);
	Strv *argv = claude_dispatch_argv(sp_or(opts->program, CLAUDE_DISPATCH_LAUNCHER),
					  opts->mode, task);
	AuthorizationResult *authorization = authorize(argv, opts);
	ToolResult *ran;

	if (!authorization)
		return NULL;

	result->reason = "";
	result->out = "";
	result->err = "";

	if (!authorization->allowed()) {
		result->state = sp_streq(authorization->result->status, "cancelled") ?
					CLAUDE_DISPATCH_NOT_APPROVED : CLAUDE_DISPATCH_REFUSED;
		result->reason = authorization->result->summary;

		return result;
	}

	ran = execute(argv, opts);

	if (!ran)
		return NULL;

	result->state = state_of(ran, &result->code);
	result->out = ran->stdout;
	result->err = ran->stderr;

	if (!ran->exit_code)
		result->reason = ran->summary;

	return result;
}

/**
 * @brief The line that says how a delegation ended.
 *
 * @param result  The outcome.
 * @return The line.
 */

static char *headline(const struct claude_dispatch_result *result)
{
	const char *state = claude_dispatch_state_str(result->state);

	switch (result->state) {
	case CLAUDE_DISPATCH_REFUSED:
	case CLAUDE_DISPATCH_NOT_APPROVED:
	case CLAUDE_DISPATCH_SPAWN_FAILED:
		return sp_fmt("/claude: %s, nothing was executed: %s", state, result->reason);
	case CLAUDE_DISPATCH_TIMED_OUT:
	case CLAUDE_DISPATCH_INTERRUPTED:
		return sp_fmt("/claude: %s, the subprocess was stopped: %s", state, result->reason);
	case CLAUDE_DISPATCH_SIGNALLED:
		return sp_fmt("/claude: %s by %s", state,
			      sp_or(sp_signal_name((int)result->code),
				    sp_fmt("signal %lld", (long long)result->code)));
	case CLAUDE_DISPATCH_FAILED:
	case CLAUDE_DISPATCH_EXITED:
		return sp_fmt("/claude: %s with status %lld", state, (long long)result->code);
	}

	return sp_strdup(state);
}

/**
 * @brief Renders an outcome for the operator.
 *
 * @param result  The outcome.
 * @return The state, the output marked as the subprocess's own, the limit of
 *         its controls once it ran, and the reminder that no contract was
 *         evaluated.
 */

char *claude_dispatch_text(const struct claude_dispatch_result *result)
{
	char *text = headline(result);

	if (!sp_empty(result->out))
		text = sp_cat(text, "\n[subprocess stdout, not evidence]\n", result->out, NULL);

	if (!sp_empty(result->err))
		text = sp_cat(text, "\n[subprocess stderr, not evidence]\n", result->err, NULL);

	if (result->state != CLAUDE_DISPATCH_REFUSED &&
	    result->state != CLAUDE_DISPATCH_NOT_APPROVED &&
	    result->state != CLAUDE_DISPATCH_SPAWN_FAILED)
		text = sp_cat(text, "\n" CONTROLS_LIMIT, NULL);

	return sp_cat(text, "\nContract: not evaluated.", NULL);
}

/**
 * @brief Approval callback of the session, for the policy.
 *
 * @param ctx     Unused.
 * @param prompt  The question.
 * @return The operator's answer.
 */

static bool approve(void *ctx, const char *prompt)
{
	return session_workspace_confirm(prompt);
}

/**
 * @brief Records an attempt in the session's audit trail, metadata only.
 *
 * @param result  The outcome.
 */

static void record(const struct claude_dispatch_result *result)
{
	const char *line = headline(result);

	switch (result->state) {
	case CLAUDE_DISPATCH_REFUSED:
	case CLAUDE_DISPATCH_NOT_APPROVED:
		session_workspace_audit_denied_mutation("claude_dispatch", line, NULL);
		break;
	case CLAUDE_DISPATCH_EXITED:
		session_workspace_audit_mutation_result("claude_dispatch", sp_cat("OK: ", line, NULL),
							NULL, CLAUDE_DISPATCH_LAUNCHER);
		break;
	case CLAUDE_DISPATCH_SPAWN_FAILED:
	case CLAUDE_DISPATCH_TIMED_OUT:
	case CLAUDE_DISPATCH_INTERRUPTED:
	case CLAUDE_DISPATCH_SIGNALLED:
	case CLAUDE_DISPATCH_FAILED:
		session_workspace_audit_mutation_result("claude_dispatch", line, NULL,
							CLAUDE_DISPATCH_LAUNCHER);
		break;
	}
}

/**
 * @brief Parses what follows "/claude".
 *
 * @param argument  [--timeout <seconds>] <task>.
 * @param task      Receives the task, unchanged.
 * @param timeout   Receives the seconds asked for (1 through 86400), or
 *                  CLAUDE_DISPATCH_NO_TIMEOUT when the option is absent.
 * @return True for a nonempty task with a valid timeout.
 */

bool claude_dispatch_options(const char *argument, const char **task, int64_t *timeout)
{
	return operator_input_run_options(argument, task, timeout, CLAUDE_DISPATCH_NO_TIMEOUT);
}

/**
 * @brief Runs /claude in the session: its policy, its mode, its workspace, its audit.
 *
 * Without --timeout the delegation has no deadline.
 *
 * @param argument  What follows "/claude": [--timeout <seconds>] <task>.
 * @return The text to print; NULL with a pending error.
 */

char *claude_dispatch_session_command(const char *argument)
{
	struct claude_dispatch_opts opts = { 0 };
	struct claude_dispatch_result *result;
	const char *task;

	if (!claude_dispatch_options(argument, &task, &opts.timeout))
		return sp_strdup("Usage: /claude [--timeout <1..86400 seconds>] <task>\n"
				 "Without --timeout there is no time limit; Ctrl-C stops it.");

	opts.policy = session_workspace_command_policy();
	opts.mode = session_workspace_execution_mode();
	opts.approve = approve;
	opts.workspace = session_workspace_workspace();
	terminal_ui_tool_use("Claude", task, NULL);
	result = claude_dispatch_run(task, &opts);

	if (!result)
		return NULL;

	record(result);

	return claude_dispatch_text(result);
}
