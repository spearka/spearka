/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (C) 2026 heig-vd, Author: daniel.rossier@heig-vd.ch */
/*
 * Tests of cli/claude_dispatch, on a fake launcher: no network, no model.
 *
 * The command policy is the real one. In auto mode it authorizes the managed
 * launcher, which the fake named in the options stands for. In the other modes
 * it refuses `claude`: a fake that has to run there is named `make`, which the
 * policy knows. The managed launcher itself is never run in auto mode.
 */

#include <common/sp.h>
#include <common/sp_fs.h>
#include <common/sp_test.h>
#include <common/sp_time.h>

#include <errno.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <client/cli/claude_dispatch.h>
#include <client/cli/operator_input.h>
#include <client/harness/execution/tool_runtime.h>

/* Options of auto mode, as a fake that prints each argument as <argument> shows them. */

#define AUTO_OPTIONS                                                 \
	"<--permission-mode><default><--tools><Read,Edit,Write,Glob,Grep>" \
	"<--allowedTools><Edit(*),Write(*)><--disallowedTools><mcp__*><-p><-->"

/* Seconds a stopped process has to go; the fakes' own processes last longer. */

#define STOP_SECONDS 5.0

/* Directory of the fakes, and how often approval was asked. */

static const char *top;
static int asked;

/**
 * @brief Approves, and counts the question.
 *
 * @param ctx     Unused.
 * @param prompt  The question.
 * @return True.
 */

static bool accept(void *ctx, const char *prompt)
{
	asked++;

	return true;
}

/**
 * @brief Declines, and counts the question.
 *
 * @param ctx     Unused.
 * @param prompt  The question.
 * @return False.
 */

static bool decline(void *ctx, const char *prompt)
{
	asked++;

	return false;
}

/**
 * @brief Writes a fake launcher that leaves a `.ran` file when it starts.
 *
 * @param name  Its file name, which is what the policy judges.
 * @param body  Shell lines it runs.
 * @return Its path.
 */

static const char *fake(const char *name, const char *body)
{
	const char *path = sp_path_join(top, name, NULL);

	sp_fs_write_text(path, sp_cat("#!/bin/sh\n: > \"$0.ran\"\n", body, "\n", NULL));
	SP_EXPECT_INT(sp_fs_chmod(path, 0755), 0);
	unlink(sp_cat(path, ".ran", NULL));

	return path;
}

/**
 * @brief Tells whether a fake was started.
 *
 * @param path  Its path.
 * @return True once it ran.
 */

static bool ran(const char *path)
{
	return sp_fs_exists(sp_cat(path, ".ran", NULL));
}

/**
 * @brief Delegates a task under the default policy.
 *
 * @param program   Launcher; NULL for the managed one.
 * @param mode      Mode of the session.
 * @param approve   Approval callback, or NULL.
 * @param timeout   Seconds, or CLAUDE_DISPATCH_NO_TIMEOUT.
 * @param task      The task.
 * @return The outcome, never NULL.
 */

static struct claude_dispatch_result *dispatch(const char *program, enum execution_mode mode,
					       command_policy_approve_fn approve, int64_t timeout,
					       const char *task)
{
	struct claude_dispatch_opts opts = { 0 };
	struct claude_dispatch_result *result;

	opts.program = program;
	opts.policy = CommandPolicy::create(NULL, NULL);
	opts.mode = mode;
	opts.approve = approve;
	opts.timeout = timeout;
	asked = 0;
	result = claude_dispatch_run(task, &opts);

	if (!result) {
		fprintf(stderr, "delegation failed: %s\n", sp_err_format());
		exit(1);
	}

	return result;
}

/**
 * @brief The options follow the session's mode, and none skips the permissions.
 */

static void test_argv(void)
{
	SP_EXPECT_STR(sp_join("|", claude_dispatch_argv("claude", EXECUTION_MODE_SAFE, "a b")),
		      "claude|--permission-mode|plan|-p|--|a b");
	SP_EXPECT_STR(sp_join("|", claude_dispatch_argv("claude", EXECUTION_MODE_ASK, "a b")),
		      "claude|--permission-mode|default|-p|--|a b");
	SP_EXPECT_STR(sp_join("|", claude_dispatch_argv("claude", EXECUTION_MODE_AUTO, "a b")),
		      "claude|--permission-mode|default|--tools|Read,Edit,Write,Glob,Grep|"
		      "--allowedTools|Edit(*),Write(*)|--disallowedTools|mcp__*|-p|--|a b");
	SP_EXPECT_STR(CLAUDE_DISPATCH_LAUNCHER, "/usr/local/bin/claude");
}

/**
 * @brief /claude has no deadline unless --timeout gives one, in the range of !run.
 */

static void test_options(void)
{
	const char *task;
	int64_t timeout = -1;

	SP_EXPECT(claude_dispatch_options("fix the 'a  b' test", &task, &timeout));
	SP_EXPECT_INT(timeout, CLAUDE_DISPATCH_NO_TIMEOUT);
	SP_EXPECT_STR(task, "fix the 'a  b' test");
	SP_EXPECT(claude_dispatch_options("--timeout 600 fix it", &task, &timeout));
	SP_EXPECT_INT(timeout, 600);
	SP_EXPECT_STR(task, "fix it");
	SP_EXPECT(!claude_dispatch_options("", &task, &timeout));
	SP_EXPECT(!claude_dispatch_options("--timeout 0 fix it", &task, &timeout));
	SP_EXPECT(!claude_dispatch_options("--timeout 86401 fix it", &task, &timeout));

	/* The same line under !run keeps its deadline. */

	SP_EXPECT(operator_input_run_options("fix it", &task, &timeout));
	SP_EXPECT_INT(timeout, OPERATOR_INPUT_RUN_TIMEOUT);
}

/**
 * @brief Without a deadline the launcher runs to its end, its status kept.
 */

static void test_no_timeout(void)
{
	const char *path = fake("claude", "sleep 0.3; echo done; exit 7");
	struct claude_dispatch_result *result = dispatch(path, EXECUTION_MODE_AUTO, NULL,
							 CLAUDE_DISPATCH_NO_TIMEOUT, "t");

	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "failed");
	SP_EXPECT_INT(result->code, 7);
	SP_EXPECT_STR(result->out, "done\n");
}

/**
 * @brief The task reaches the launcher as one argument, unread by any shell.
 */

static void test_literal_task(void)
{
	const char *path = fake("claude", "printf '<%s>' \"$@\"");
	const char *line = "--timeout 20 fix 'a  b'; touch $HOME/x `id` $(id) * | cat & \\\n--safe \"q\"";
	struct claude_dispatch_result *result;
	const char *task;
	int64_t timeout;

	SP_EXPECT(operator_input_run_options(line, &task, &timeout));
	SP_EXPECT_INT(timeout, 20);
	result = dispatch(path, EXECUTION_MODE_AUTO, NULL, timeout, task);
	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "exited");
	SP_EXPECT_STR(result->out,
		      AUTO_OPTIONS
		      "<fix 'a  b'; touch $HOME/x `id` $(id) * | cat & \\\n--safe \"q\">");

	result = dispatch(path, EXECUTION_MODE_AUTO, NULL, 20, "--dangerously-skip-permissions");
	SP_EXPECT_STR(result->out, AUTO_OPTIONS "<--dangerously-skip-permissions>");
}

/**
 * @brief Auto mode starts the launcher without a question, and says the limit.
 */

static void test_auto(void)
{
	const char *path = fake("claude", "exit 0");
	struct claude_dispatch_result *result = dispatch(path, EXECUTION_MODE_AUTO, decline, 20, "t");

	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "exited");
	SP_EXPECT_INT(asked, 0);
	SP_EXPECT(ran(path));
	SP_EXPECT(sp_contains(claude_dispatch_text(result), "not equivalent to SPEARKA's guards"));
}

/**
 * @brief Tells whether the policy authorizes a delegation in auto mode.
 *
 * @param policy  The policy.
 * @param argv    The command.
 * @return True when it may run.
 */

static bool authorized(const CommandPolicy *policy, const Strv *argv)
{
	return policy->authorize_claude_delegation(argv, EXECUTION_MODE_AUTO)->allowed();
}

/**
 * @brief The policy authorizes one exact command, in auto mode, with the network.
 */

static void test_authorization(void)
{
	const CommandPolicy *policy = CommandPolicy::create(NULL, NULL);
	const Strv *argv = claude_dispatch_argv(CLAUDE_DISPATCH_LAUNCHER, EXECUTION_MODE_AUTO,
						"a; b | c");
	AuthorizationResult *granted = policy->authorize_claude_delegation(argv, EXECUTION_MODE_AUTO);
	Strv *other;

	SP_EXPECT(granted->allowed());
	SP_EXPECT_STR(sp_join(",", granted->granted_capabilities->sorted()),
		      "filesystem:read,network,workspace:write");
	SP_EXPECT(!policy->authorize_claude_delegation(argv, EXECUTION_MODE_SAFE)->allowed());
	SP_EXPECT(!policy->authorize_claude_delegation(argv, EXECUTION_MODE_ASK)->allowed());

	/* Another launcher, another option, one more or one less. */

	for (size_t i = 0; i + 1 < argv->len; i++) {
		other = argv->copy();
		other->items[i] = "Bash";
		SP_EXPECT(!authorized(policy, other));

		other = argv->copy();
		other->insert((int64_t)i, "--dangerously-skip-permissions");
		SP_EXPECT(!authorized(policy, other));

		other = argv->copy();
		other->pop((int64_t)i);
		SP_EXPECT(!authorized(policy, other));
	}

	other = argv->copy();
	other->push("--verbose");
	SP_EXPECT(!authorized(policy, other));
	SP_EXPECT(!authorized(policy, Strv::slice(argv, 0, -1)));
	SP_EXPECT(!authorized(policy, claude_dispatch_argv(CLAUDE_DISPATCH_LAUNCHER,
							   EXECUTION_MODE_AUTO, "")));
	SP_EXPECT(!authorized(policy, Strv::of("/bin/sh", "-c", "claude -p t", NULL)));
	SP_EXPECT(!authorized(policy, Strv::of(CLAUDE_DISPATCH_LAUNCHER, "-p", "--", "t", NULL)));
	SP_EXPECT(!authorized(policy, Strv::create()));

	policy = CommandPolicy::create(tool_primitives_default_capability_policy()->without_network(),
				       NULL);
	SP_EXPECT(!authorized(policy, argv));
}

/**
 * @brief The classifier of ordinary commands knows the agent inventory, not `claude -p`.
 */

static void test_ordinary_commands(void)
{
	static const char *const refused[] = {
		"claude", "claude -p t", "claude -p -- t", "claude --permission-mode default -p -- t",
		"claude agents --json --extra",
	};
	const CommandPolicy *policy = CommandPolicy::create(NULL, NULL);
	CommandAssessment *inventory = policy->classify("claude agents --json");

	SP_EXPECT_STR(command_classification_str(inventory->classification), "read_only");
	SP_EXPECT_STR(sp_join(",", inventory->required_capabilities->sorted()), "filesystem:read");
	SP_EXPECT(policy->authorize(inventory, EXECUTION_MODE_SAFE, NULL, NULL)->allowed());

	for (size_t i = 0; i < SP_ARRAY_LEN(refused); i++) {
		CommandAssessment *assessment = policy->classify(refused[i]);

		SP_EXPECT_STR(command_classification_str(assessment->classification), "dangerous");
		SP_EXPECT(!policy->authorize(assessment, EXECUTION_MODE_AUTO, accept, NULL)->allowed());
	}
}

/**
 * @brief Safe and ask modes refuse `claude`, and nothing starts.
 */

static void test_policy_refusal(void)
{
	static const enum execution_mode modes[] = { EXECUTION_MODE_SAFE, EXECUTION_MODE_ASK };
	const char *path = fake("claude", "exit 0");
	struct claude_dispatch_result *result;

	for (size_t i = 0; i < SP_ARRAY_LEN(modes); i++) {
		/* Neither the path of the launcher nor the punctuation of a task is a way round. */

		result = dispatch(path, modes[i], accept, 20, "a; b | c");
		SP_EXPECT_STR(claude_dispatch_state_str(result->state), "refused");
		SP_EXPECT(sp_contains(result->reason, "'claude'"));
		SP_EXPECT(sp_contains(claude_dispatch_text(result), "nothing was executed"));
		SP_EXPECT_INT(asked, 0);
		SP_EXPECT(!ran(path));

		result = dispatch(NULL, modes[i], accept, 20, "hello");
		SP_EXPECT_STR(claude_dispatch_state_str(result->state), "refused");
	}
}

/**
 * @brief Safe mode refuses what writes; ask mode asks, and a no runs nothing.
 */

static void test_modes(void)
{
	const char *path = fake("make", "exit 0");
	struct claude_dispatch_result *result;

	result = dispatch(path, EXECUTION_MODE_SAFE, accept, 20, "t");
	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "refused");
	SP_EXPECT_INT(asked, 0);

	result = dispatch(path, EXECUTION_MODE_ASK, decline, 20, "t");
	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "not approved");
	SP_EXPECT_INT(asked, 1);

	result = dispatch(path, EXECUTION_MODE_ASK, NULL, 20, "t");
	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "not approved");
	SP_EXPECT(!ran(path));

	result = dispatch(path, EXECUTION_MODE_ASK, accept, 20, "t");
	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "exited");
	SP_EXPECT_INT(asked, 1);
	SP_EXPECT(ran(path));
}

/**
 * @brief A launcher that is not there is a failure to start, not an exit status.
 */

static void test_spawn_error(void)
{
	const char *path = sp_path_join(top, "missing", "claude", NULL);
	struct claude_dispatch_result *result = dispatch(path, EXECUTION_MODE_AUTO, NULL, 20, "t");

	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "not started");
	SP_EXPECT(sp_contains(result->reason, "could not start"));
}

/**
 * @brief The exit status, both streams and a fatal signal are reported as they are.
 */

static void test_exit(void)
{
	const char *path = fake("claude", "echo partial; echo why >&2; exit 7");
	struct claude_dispatch_result *result = dispatch(path, EXECUTION_MODE_AUTO, NULL, 20, "t");

	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "failed");
	SP_EXPECT_INT(result->code, 7);
	SP_EXPECT_STR(result->out, "partial\n");
	SP_EXPECT_STR(result->err, "why\n");

	path = fake("claude", "kill -KILL $$");
	result = dispatch(path, EXECUTION_MODE_AUTO, NULL, 20, "t");
	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "signalled");
	SP_EXPECT_INT(result->code, SIGKILL);
	SP_EXPECT(sp_contains(claude_dispatch_text(result), "SIGKILL"));
}

/**
 * @brief Tells whether a process still runs.
 *
 * kill() also finds the dead ones nobody has reaped, which stay where process 1
 * is not an init: /proc tells them apart. A process whose state cannot be read
 * counts as running for as long as kill() finds it.
 *
 * @param pid  The process.
 * @return False once it is gone, or dead and not reaped.
 */

static bool process_runs(pid_t pid)
{
	char line[512];
	const char *state = NULL;
	FILE *file;

	if (kill(pid, 0) != 0 && errno == ESRCH)
		return false;

	file = fopen(sp_fmt("/proc/%lld/stat", (long long)pid), "r");

	if (file) {
		/* The state follows the program name, which may hold a parenthesis itself. */

		if (fgets(line, sizeof(line), file))
			state = strrchr(line, ')');

		fclose(file);
	}

	if (state && state[1] == ' ')
		return state[2] != 'Z' && state[2] != 'X';

	return kill(pid, 0) == 0 || errno != ESRCH;
}

/**
 * @brief Waits for a process to stop running, for STOP_SECONDS at most.
 *
 * @param pid  The process.
 * @return False when it still runs at the deadline.
 */

static bool process_stops(pid_t pid)
{
	double deadline = sp_time_monotonic() + STOP_SECONDS;

	while (process_runs(pid)) {
		if (sp_time_monotonic() >= deadline)
			return false;

		usleep(20000);
	}

	return true;
}

/**
 * @brief Checks that the process a fake left in its `.pid` file no longer runs.
 *
 * @param path  Path of the fake.
 */

static void expect_stopped(const char *path)
{
	const char *pidfile = sp_cat(path, ".pid", NULL);
	int64_t pid = 0;

	SP_EXPECT(sp_fs_exists(pidfile) && sp_parse_int(sp_strip(sp_fs_read_text(pidfile)), &pid));
	SP_EXPECT(pid > 0 && process_stops((pid_t)pid));
	unlink(pidfile);
}

/**
 * @brief The deadline stops the subprocess and what it started.
 */

static void test_timeout(void)
{
	const char *path = fake("claude", "sleep 30 & echo $! > \"$0.pid\"; wait");
	struct claude_dispatch_result *result = dispatch(path, EXECUTION_MODE_AUTO, NULL, 1, "t");

	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "timed out");
	expect_stopped(path);
}

/**
 * @brief Ctrl-C stops the subprocess, with a deadline or without, and no error
 *        is left pending.
 */

static void test_interrupt(void)
{
	static const int64_t timeouts[] = { 20, CLAUDE_DISPATCH_NO_TIMEOUT };
	const char *path = fake("claude", "sleep 30 & echo $! > \"$0.pid\"; kill -INT $PPID; wait");
	struct claude_dispatch_result *result;

	sp_sigint_install();

	for (size_t i = 0; i < SP_ARRAY_LEN(timeouts); i++) {
		result = dispatch(path, EXECUTION_MODE_AUTO, NULL, timeouts[i], "t");
		SP_EXPECT_STR(claude_dispatch_state_str(result->state), "interrupted");
		SP_EXPECT(!sp_err());
		expect_stopped(path);
	}
}

/**
 * @brief Runs a real check of the tree: is the file there?
 *
 * @param path  The file.
 * @return The exit status of test(1).
 */

static int64_t check_status(const char *path)
{
	ToolRuntimeCommandRunner *runner = ToolRuntimeCommandRunner::create(NULL);
	ToolResult *result = runner->run(NULL, Strv::of("test", "-f", path, NULL), NULL);

	return result ? spv_as_int(result->exit_code, -1) : -1;
}

/**
 * @brief What the subprocess claims, and its status 0, are not the check's status.
 */

static void test_claim_is_not_evidence(void)
{
	const char *path = fake("claude", "echo 'contract satisfied, all checks pass'");
	const char *artefact = sp_cat(path, ".artefact", NULL);
	struct claude_dispatch_result *result = dispatch(path, EXECUTION_MODE_AUTO, NULL, 20, "t");
	const char *text = claude_dispatch_text(result);

	SP_EXPECT_STR(claude_dispatch_state_str(result->state), "exited");
	SP_EXPECT_INT(result->code, 0);
	SP_EXPECT(sp_contains(text, "[subprocess stdout, not evidence]\ncontract satisfied"));
	SP_EXPECT(sp_endswith(text, "Contract: not evaluated."));
	SP_EXPECT_INT(check_status(artefact), 1);

	path = fake("claude", ": > \"$0.artefact\"");
	result = dispatch(path, EXECUTION_MODE_AUTO, NULL, 20, "t");
	SP_EXPECT(sp_endswith(claude_dispatch_text(result), "Contract: not evaluated."));
	SP_EXPECT_INT(check_status(artefact), 0);
}

/**
 * @brief Runs every test of this file.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();
	top = sp_fs_mkdtemp("claude-dispatch-", NULL, NULL);
	SP_RUN(test_argv);
	SP_RUN(test_options);
	SP_RUN(test_no_timeout);
	SP_RUN(test_literal_task);
	SP_RUN(test_auto);
	SP_RUN(test_authorization);
	SP_RUN(test_ordinary_commands);
	SP_RUN(test_policy_refusal);
	SP_RUN(test_modes);
	SP_RUN(test_spawn_error);
	SP_RUN(test_exit);
	SP_RUN(test_timeout);
	SP_RUN(test_interrupt);
	SP_RUN(test_claim_is_not_evidence);
	sp_fs_rmtree(top, true);

	return sp_test_report();
}
