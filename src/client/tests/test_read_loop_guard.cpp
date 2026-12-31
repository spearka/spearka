/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Tests of the read loop guard: identical read_file windows are advised and
 * then blocked, a new window or a changed file resets, a failed or refused
 * read never counts. Tests of the validation guard: the same diagnostic is
 * warned about and then halts, whatever changed in between. */

#include <client/agent/hermes/tool_guardrails.h>

#include <client/agent/host.h>
#include <client/agent/loop.h>
#include <client/agent/tools.h>
#include <client/models/model_inference.h>
#include <common/sp_test.h>

/**
 * @brief A truncated read result, as tools_read_file returns it.
 *
 * @param offset  The offset the window started at.
 * @param limit   The limit of the window.
 * @param total   The total lines of the file.
 * @return The JSON result text.
 */

static const char *truncated_result(int64_t offset, int64_t limit, int64_t total)
{
	static char buffer[512];

	snprintf(buffer, sizeof(buffer),
		 "{\"content\": \"line\", \"total_lines\": %lld, \"file_size\": 100000, "
		 "\"truncated\": true, \"next_offset\": %lld, \"hint\": \"Use offset=%lld\"}",
		 (long long)total, (long long)(offset + limit), (long long)(offset + limit));

	return buffer;
}

/**
 * @brief A whole-file read result, not truncated.
 *
 * @param total  The total lines of the file.
 * @return The JSON result text.
 */

static const char *whole_result(int64_t total)
{
	static char buffer[256];

	snprintf(buffer, sizeof(buffer),
		 "{\"content\": \"line\", \"total_lines\": %lld, \"file_size\": 1000, "
		 "\"truncated\": false}",
		 (long long)total);

	return buffer;
}

/**
 * @brief The args of a read_file call with the given window.
 *
 * @param path    The path.
 * @param offset  The offset, or 0 to leave it out.
 * @param limit   The limit, or 0 to leave it out.
 * @return The parsed args.
 */

static sp_val *args_of(const char *path, int64_t offset, int64_t limit)
{
	sp_val *args = spv_dict_of("path", spv_str(path), NULL);

	if (offset)
		spv_set(args, "offset", spv_int(offset));
	if (limit)
		spv_set(args, "limit", spv_int(limit));

	return args;
}

/**
 * @brief 25 identical truncated reads of the same file: advise then block.
 */

static void test_identical_reads_block(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	sp_val *args = args_of("/tmp/read_loop_test.cpp", 0, 0);
	IdenticalCallObservation *obs;
	int blocked = 0, advised = 0, i;

	for (i = 0; i < 25; i++) {
		obs = ctl->observe_read("read_file", args, truncated_result(1, 500, 918),
					"/tmp/read_loop_test.cpp", true, 5);

		if (obs->blocked)
			blocked++;
		else if (obs->observation)
			advised++;

		/* The structured observation carries the pagination. */

		if (obs->observation) {
			SP_EXPECT_STR(spv_get_str(obs->observation, "status"),
				      obs->blocked ? "blocked" : "advisory");
			SP_EXPECT_STR(spv_get_str(obs->observation, "reason"),
				      "identical_read_window");
			SP_EXPECT_INT(spv_get_int(obs->observation, "next_offset", 0), 501);
			SP_EXPECT(spv_get_int(obs->observation, "total_lines", 0) >= 900);
		}
	}

	/*
	 * The first read starts the window (no observation); the next
	 * block_after - 2 identical reads advise; the rest are blocked.
	 */

	SP_EXPECT_INT(advised, 3);
	SP_EXPECT_INT(blocked, 21);
}

/**
 * @brief A new offset is a new window: it is allowed and resets the count.
 */

static void test_new_window_allowed(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	sp_val *a1 = args_of("/tmp/read_loop_test.cpp", 0, 0);
	sp_val *a2 = args_of("/tmp/read_loop_test.cpp", 501, 0);
	IdenticalCallObservation *obs;
	int i;

	for (i = 0; i < 10; i++)
		ctl->observe_read("read_file", a1, truncated_result(1, 500, 918),
				  "/tmp/read_loop_test.cpp", true, 5);

	/* The new window is allowed: the count restarts. */

	obs = ctl->observe_read("read_file", a2, truncated_result(501, 500, 918),
				"/tmp/read_loop_test.cpp", true, 5);
	SP_EXPECT(!obs->blocked);
	SP_EXPECT(!obs->observation);

	/* And the old window, read again, starts its count anew. */

	obs = ctl->observe_read("read_file", a1, truncated_result(1, 500, 918),
				"/tmp/read_loop_test.cpp", true, 5);
	SP_EXPECT(!obs->blocked);
}

/**
 * @brief A changed file (different identity) resets the window count.
 */

static void test_changed_file_resets(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	sp_val *args = args_of("/tmp/read_loop_test.cpp", 0, 0);
	IdenticalCallObservation *obs;
	int i;

	for (i = 0; i < 6; i++)
		ctl->observe_read("read_file", args, truncated_result(1, 500, 918),
				  "/tmp/read_loop_test.cpp", true, 5);

	/* The same window but a different resolved path: a different file. */

	obs = ctl->observe_read("read_file", args, truncated_result(1, 500, 918),
				"/tmp/read_loop_other.cpp", true, 5);
	SP_EXPECT(!obs->blocked);
	SP_EXPECT(!obs->observation);
}

/**
 * @brief A failed or refused read never counts and resets the count.
 */

static void test_failure_never_counts(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	sp_val *args = args_of("/tmp/read_loop_test.cpp", 0, 0);
	IdenticalCallObservation *obs;
	int i;

	for (i = 0; i < 6; i++)
		ctl->observe_read("read_file", args, truncated_result(1, 500, 918),
				  "/tmp/read_loop_test.cpp", true, 5);

	/* A failed read (ok=false) resets and is not a block. */

	obs = ctl->observe_read("read_file", args, "{\"error\": \"boom\"}",
				"/tmp/read_loop_test.cpp", false, 5);
	SP_EXPECT(!obs->blocked);
	SP_EXPECT(!obs->observation);

	/* The next identical successful read starts the count anew. */

	obs = ctl->observe_read("read_file", args, truncated_result(1, 500, 918),
				"/tmp/read_loop_test.cpp", true, 5);
	SP_EXPECT(!obs->blocked);
}

/**
 * @brief A non-read_file tool is never tracked; a different limit is a
 *        different window.
 */

static void test_other_tools_and_params(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	sp_val *args = args_of("/tmp/read_loop_test.cpp", 0, 0);
	sp_val *narrow = args_of("/tmp/read_loop_test.cpp", 0, 100);
	IdenticalCallObservation *obs;
	int i;

	/* Another tool: not tracked at all. */

	for (i = 0; i < 10; i++) {
		obs = ctl->observe_read("search_files", args, "result", "/tmp/read_loop_test.cpp",
					true, 5);
		SP_EXPECT(!obs->blocked);
		SP_EXPECT(!obs->observation);
	}

	/* A different limit is a different window: allowed. */

	obs = ctl->observe_read("read_file", narrow, whole_result(918), "/tmp/read_loop_test.cpp",
				true, 5);
	SP_EXPECT(!obs->blocked);
}

/**
 * @brief The default block threshold comes from the environment, at least 2.
 */

static void test_threshold(void)
{
	SP_EXPECT(tool_guardrails_read_block_after() >= 2);
}

/**
 * @brief The record of a terminal command that ran and exited.
 *
 * @param command  Shell command.
 * @param workdir  Requested directory.
 * @param code     Real exit code.
 * @param output   What it printed.
 * @return The record.
 */

static ToolRecord *ran(const char *command, const char *workdir, int64_t code,
		       const char *output)
{
	sp_val *args = spv_dict_of("command", spv_str(command), "workdir", spv_str(workdir), NULL);
	ToolRecord *record = ToolRecord::create(
		"c", "terminal", args,
		tools_terminal_result(command, output, spv_int(code), NULL, NULL), code == 0);

	record->command = command;
	record->exit_code = spv_int(code);
	record->metadata = spv_dict_of("causal_executed", spv_bool(true), NULL);

	return record;
}

/**
 * @brief The action the guard decided for an observation.
 *
 * @param obs  The observation.
 * @return "warn", "halt", or "none".
 */

static const char *action_of(const ValidationObservation *obs)
{
	return obs->decision ? obs->decision->action : "none";
}

/**
 * @brief Repeats warn, then halt at the limit, across landed mutations and
 *        volatile metadata, with the real exit code kept.
 */

static void test_validation_repeats_halt(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	int64_t limit = tool_guardrails_validation_halt_after(), i;
	ValidationObservation *obs;

	for (i = 1; i <= limit; i++) {
		obs = ctl->observe_validation(ran(
			"ctest -R guard", "/w", 8,
			sp_fmt("2026-12-27T10:00:%02lldZ start\npid %lld\n"
			       "/tmp/validate-maintenance-20261227-1000%02lld-%lld/log\n"
			       "guard failed   %lld.02 sec",
			       (long long)i, (long long)(4000 + i), (long long)i,
			       (long long)(4000 + i), (long long)(i * 7))));
		SP_EXPECT(obs->executed);
		SP_EXPECT_STR(obs->status, "executed");
		SP_EXPECT_INT(obs->exit_code, 8);
		SP_EXPECT_INT(obs->count, i);
		SP_EXPECT_STR(action_of(obs), i == limit ? "halt" : i > 1 ? "warn" : "none");

		/* A landed mutation, which resets the exact failure count. */

		ctl->after_call("write_file", spv_dict_of("path", spv_str("/w/a"), NULL),
				"{\"bytes_written\": 1}", spv_bool(false));
	}
}

/**
 * @brief Another phase, error, exit code or scope is not a repetition.
 */

static void test_validation_phase_and_scope(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);

	SP_EXPECT_INT(ctl->observe_validation(ran("make", "/w", 2, "compile: a.c:3"))->count, 1);
	SP_EXPECT_INT(ctl->observe_validation(ran("make", "/w", 2, "compile: a.c:3"))->count, 2);

	/* Another scope has its own window and leaves the first one alone. */

	SP_EXPECT_INT(ctl->observe_validation(ran("make", "/v", 2, "compile: a.c:3"))->count, 1);
	SP_EXPECT_INT(ctl->observe_validation(ran("make x", "/w", 2, "compile: a.c:3"))->count, 1);
	SP_EXPECT_INT(ctl->observe_validation(ran("make", "/w", 2, "compile: a.c:3"))->count, 3);

	/* The next phase, another file and another exit code are progress. */

	SP_EXPECT_INT(ctl->observe_validation(ran("make", "/w", 2, "link: a.o"))->count, 1);
	SP_EXPECT_INT(ctl->observe_validation(ran("make", "/w", 2, "link: b.o"))->count, 1);
	SP_EXPECT_INT(ctl->observe_validation(ran("make", "/w", 1, "link: b.o"))->count, 1);
}

/**
 * @brief A refusal and an unfinished run are not failures of the check: they
 *        neither count nor clear the window.
 */

static void test_validation_not_executed(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	ToolRecord *denied = ran("ctest", "/w", -1, "");
	ToolRecord *failed = ran("ctest", "/w", -1, "");
	ToolRecord *late = ran("ctest", "/w", 124, "");
	ValidationObservation *obs;
	int i;

	denied->refused = true;
	denied->metadata = spv_dict_of("causal_executed", spv_bool(false), NULL);
	failed->metadata = spv_dict_of("causal_executed", spv_bool(false), NULL);
	late->timed_out = true;

	ctl->observe_validation(ran("ctest", "/w", 8, "boom"));
	for (i = 0; i < 10; i++) {
		obs = ctl->observe_validation(denied);
		SP_EXPECT_STR(obs->status, "refused");
		SP_EXPECT(!obs->executed);
		SP_EXPECT_INT(obs->exit_code, -1);
		SP_EXPECT_STR(action_of(obs), "none");
		SP_EXPECT_STR(ctl->observe_validation(failed)->status, "not_executed");
		SP_EXPECT_STR(ctl->observe_validation(late)->status, "not_executed");
	}
	SP_EXPECT_INT(ctl->observe_validation(ran("ctest", "/w", 8, "boom"))->count, 2);
}

/**
 * @brief A real success clears the window; a masked exit 0 does not.
 */

static void test_validation_success(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	const char *masked = "ctest; echo done";
	ValidationObservation *obs;

	ctl->observe_validation(ran("ctest", "/w", 8, "boom"));
	ctl->observe_validation(ran("ctest", "/w", 8, "boom"));
	obs = ctl->observe_validation(ran("ctest", "/w", 0, "ok"));
	SP_EXPECT(obs->success);
	SP_EXPECT_INT(obs->exit_code, 0);
	SP_EXPECT_INT(ctl->observe_validation(ran("ctest", "/w", 8, "boom"))->count, 1);

	ctl->observe_validation(ran(masked, "/w", 8, "boom"));
	obs = ctl->observe_validation(ran(masked, "/w", 0, "boom"));
	SP_EXPECT(!obs->success);
	SP_EXPECT_STR(obs->status, "inconclusive");
	SP_EXPECT_INT(ctl->observe_validation(ran(masked, "/w", 8, "boom"))->count, 2);
}

/**
 * @brief Runs in command position are validations; diagnosis is not.
 */

static void test_validation_commands(void)
{
	SP_EXPECT(tool_guardrails_is_validation_command("cd build && ctest -R x"));
	SP_EXPECT(tool_guardrails_is_validation_command("CI=1 timeout 60 python3 -m pytest t"));
	SP_EXPECT(tool_guardrails_is_validation_command("bash scripts/validate-maintenance.sh"));
	SP_EXPECT(tool_guardrails_is_validation_command("cmake --build build -j4"));
	SP_EXPECT(!tool_guardrails_is_validation_command("grep -n boom ctest.log"));
	SP_EXPECT(!tool_guardrails_is_validation_command("cat scripts/validate_x.sh"));
	SP_EXPECT(!tool_guardrails_is_validation_command("makeinfo x"));
	SP_EXPECT(!tool_guardrails_is_validation_command(NULL));
}

/**
 * @brief The failure count a command reaches after one failure of another.
 *
 * @param first   Command that fails first.
 * @param second  Command that fails next, with the same diagnostic.
 * @return 2 when both have the same scope, 1 otherwise.
 */

static int64_t count_after(const char *first, const char *second)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);

	ctl->observe_validation(ran(first, "/w", 2, "boom"));

	return ctl->observe_validation(ran(second, "/w", 2, "boom"))->count;
}

/**
 * @brief A time limit, a job count and a directory stamp do not make another
 *        check.
 */

static void test_validation_equivalent_commands(void)
{
	SP_EXPECT_INT(count_after("ctest -R x", "timeout 60 ctest -j8 -R x"), 2);
	SP_EXPECT_INT(count_after("ctest -R x", "ctest -R \"x\" --parallel 4 --timeout 30"), 2);
	SP_EXPECT_INT(count_after("ctest -R x", "CTEST_PARALLEL_LEVEL=4 ctest -R x"), 2);
	SP_EXPECT_INT(count_after("make -j 4 all", "make all -j$(nproc)"), 2);
	SP_EXPECT_INT(count_after("make -j all", "make all"), 2);
	SP_EXPECT_INT(count_after("cmake --build b -j4", "cmake --build b --parallel"), 2);
	SP_EXPECT_INT(count_after("cd /b && ctest -j2", "cd /b && timeout 5m ctest"), 2);
	SP_EXPECT_INT(count_after("cmake --build /t/build-asan-20261227-100001",
				  "cmake --build /t/build-asan-20261228-110002-77"),
		      2);
}

/**
 * @brief Another target, filter, configuration, phase or an ambiguous command
 *        is another check.
 */

static void test_validation_distinct_commands(void)
{
	SP_EXPECT_INT(count_after("ctest -R x", "ctest -R y"), 1);
	SP_EXPECT_INT(count_after("ctest -R x", "ctest -E x"), 1);
	SP_EXPECT_INT(count_after("ctest -R 'x y'", "ctest -R x y"), 1);
	SP_EXPECT_INT(count_after("ctest -C Debug", "ctest -C Release"), 1);
	SP_EXPECT_INT(count_after("make", "ctest"), 1);
	SP_EXPECT_INT(count_after("make", "make && ctest"), 1);
	SP_EXPECT_INT(count_after("make -j check", "make"), 1);
	SP_EXPECT_INT(count_after("make -n", "make"), 1);
	SP_EXPECT_INT(count_after("CFLAGS=-O0 make", "CFLAGS=-O2 make"), 1);
	SP_EXPECT_INT(count_after("cd /a && make", "cd /b && make"), 1);
	SP_EXPECT_INT(count_after("cmake --build build-asan-20261227-100001",
				  "cmake --build build-tsan-20261227-100001"),
		      1);
	SP_EXPECT_INT(count_after("cmake --build build-1", "cmake --build build-2"), 1);

	/* Ambiguous commands only equal themselves. */

	SP_EXPECT_INT(count_after("make -j4; ctest", "make -j8; ctest"), 1);
	SP_EXPECT_INT(count_after("make -j4 | tail", "make -j4"), 1);
	SP_EXPECT_INT(count_after("make $T", "make '$T'"), 1);
	SP_EXPECT_INT(count_after("make -j4 | tail", "make -j4 | tail"), 2);
}

/**
 * @brief The terminal's directory evidence decides the scope, not its exact
 *        command key, which changes with the timeout.
 */

static void test_validation_effective_directory(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	ToolRecord *record = ran("ctest", "", 8, "boom");

	spv_set_str(record->metadata, "causal_command_key", "timeout 60");
	spv_set_str(record->metadata, "causal_dir_key", "dir a");
	SP_EXPECT_INT(ctl->observe_validation(record)->count, 1);
	spv_set_str(record->metadata, "causal_command_key", "timeout 90");
	SP_EXPECT_INT(ctl->observe_validation(record)->count, 2);
	spv_set_str(record->metadata, "causal_dir_key", "dir b");
	SP_EXPECT_INT(ctl->observe_validation(record)->count, 1);
}

/**
 * @brief Two failures that alternate are no progress: each keeps counting,
 *        warns and halts, whatever the volatile parts say.
 */

static void test_validation_alternating_failures(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	int64_t limit = tool_guardrails_validation_halt_after(), i;
	const char *expected, *command;
	ValidationObservation *obs;

	for (i = 1; i <= limit; i++) {
		expected = i == limit ? "halt" : i > 1 ? "warn" : "none";
		command = sp_fmt("timeout %lld ctest -j%lld", (long long)(60 * i), (long long)i);

		obs = ctl->observe_validation(ran(
			command, "/w", 8,
			sp_fmt("pid %lld: /w/build-20261227-1000%02lld/a: error A",
			       (long long)(100 + i), (long long)i)));
		SP_EXPECT_INT(obs->count, i);
		SP_EXPECT_STR(action_of(obs), expected);

		obs = ctl->observe_validation(ran(command, "/w", 8, "error B"));
		SP_EXPECT_INT(obs->count, i);
		SP_EXPECT_STR(action_of(obs), expected);
	}
}

/**
 * @brief New errors never warn nor halt, and what is remembered is bounded.
 */

static void test_validation_novel_errors(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);
	ValidationObservation *obs;
	sp_val *history;
	int i;

	for (i = 0; i < 50; i++) {
		obs = ctl->observe_validation(ran("make", "/w", 2, sp_fmt("a.c:%d: error", i)));
		SP_EXPECT_INT(obs->count, 1);
		SP_EXPECT_STR(action_of(obs), "none");
	}
	SP_EXPECT_INT(spv_len(ctl->validation_checks), 1);
	history = spv_get(ctl->validation_checks, spv_keys(ctl->validation_checks)->items[0]);
	SP_EXPECT_INT(spv_len(history), TOOL_GUARDRAILS_VALIDATION_MAX_DIAGNOSTICS);

	for (i = 0; i < 50; i++)
		ctl->observe_validation(ran(sp_fmt("make t%d", i), "/w", 2, "boom"));
	SP_EXPECT_INT(spv_len(ctl->validation_checks), TOOL_GUARDRAILS_VALIDATION_MAX_SCOPES);
}

/**
 * @brief A success clears every diagnostic of its scope, through a command
 *        variant too, and nothing of another scope.
 */

static void test_validation_success_scope(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);

	ctl->observe_validation(ran("ctest -R x", "/w", 8, "A"));
	ctl->observe_validation(ran("ctest -R x", "/w", 8, "B"));
	ctl->observe_validation(ran("ctest -R y", "/w", 8, "A"));

	SP_EXPECT(ctl->observe_validation(ran("make", "/w", 0, "ok"))->success);
	SP_EXPECT_INT(ctl->observe_validation(ran("ctest -R x", "/w", 8, "A"))->count, 2);

	SP_EXPECT(ctl->observe_validation(ran("timeout 9 ctest -j2 -R x", "/w", 0, "ok"))->success);
	SP_EXPECT_INT(ctl->observe_validation(ran("ctest -R x", "/w", 8, "A"))->count, 1);
	SP_EXPECT_INT(ctl->observe_validation(ran("ctest -R x", "/w", 8, "B"))->count, 1);
	SP_EXPECT_INT(ctl->observe_validation(ran("ctest -R y", "/w", 8, "A"))->count, 2);
}

/**
 * @brief A check its shell timeout killed did not conclude: another limit is
 *        a new experiment, the same one is not.
 */

static void test_validation_shell_timeout(void)
{
	ToolCallGuardrailController *ctl = ToolCallGuardrailController::create(NULL);

	SP_EXPECT_INT(count_after("timeout 60 make", "timeout 90 make"), 2);
	SP_EXPECT_INT(ctl->observe_validation(ran("timeout 60 make", "/w", 124, ""))->count, 1);
	SP_EXPECT_INT(ctl->observe_validation(ran("timeout 90 make", "/w", 124, ""))->count, 1);
	SP_EXPECT_INT(ctl->observe_validation(ran("timeout 90 make", "/w", 124, ""))->count, 2);
}

/** @brief A host whose every command fails the same way, but for its PID. */

class FailingHost : public Host {
public:
	int runs; /**< Commands run. */

protected:
	const char *authorize_hook(const char *name, sp_val *arguments) override
	{
		return NULL;
	}

	const char *resolve_read_hook(const char *path, const char **refusal) override
	{
		return path;
	}

	const char *resolve_write_hook(const char *path, const char **refusal) override
	{
		return path;
	}

	const char *resolve_workdir_hook(const char *path, const char **refusal) override
	{
		return path;
	}

	const char *write_file_hook(const char *path, const char *content,
				    const char *action) override
	{
		return NULL;
	}

	const char *delete_file_hook(const char *path, const char *reason) override
	{
		return NULL;
	}

	CommandOutcome *run_command_hook(const char *command, const char *script, int64_t timeout,
					 int64_t output_chars) override
	{
		this->runs++;

		return CommandOutcome::create(
			"ok",
			sp_fmt(TOOLS_MARK "\nexit 8\nsize 15\ncwd /tmp\n" TOOLS_MARK
			       "\npid %d: boom\n",
			       1000 + this->runs),
			NULL, NULL);
	}
};

/**
 * @brief A model that only ever asks for the same validation.
 *
 * @param ctx         Unused.
 * @param messages    Wire messages.
 * @param tools       Tool definitions.
 * @param max_tokens  Output limit.
 * @return The turn.
 */

static RawTurn *stubborn(void *ctx, sp_val *messages, sp_val *tools, int64_t max_tokens)
{
	return RawTurn::create("",
			       sp_json_loads("[{\"id\": \"a\", \"name\": \"terminal\", "
					     "\"arguments\": \"{\\\"command\\\": "
					     "\\\"ctest\\\"}\"}]"),
			       "tool_calls", NULL, NULL, NULL, NULL);
}

/**
 * @brief The loop halts at the limit and the last result keeps the real run.
 */

static void test_validation_loop_halts(void)
{
	struct loop_run_opts *opts = SP_NEW(struct loop_run_opts);
	FailingHost *host = new FailingHost();
	int64_t limit = tool_guardrails_validation_halt_after();
	const char *last;
	CoreResult *result;

	host->runs = 0;
	host->workspace_root = "/tmp";
	opts->model = stubborn;
	opts->host = host;
	opts->system = "S";
	opts->request = "go";
	opts->tool_definitions = sp_json_loads(
		"[{\"type\": \"function\", \"function\": {\"name\": \"terminal\", "
		"\"parameters\": {\"properties\": {\"command\": {}}}}}]");
	opts->max_iterations = 50;
	opts->max_tool_calls = 50;

	result = loop_run(opts);
	SP_EXPECT(result != NULL);
	if (!result)
		return;

	SP_EXPECT_STR(result->stop, "halted");
	SP_EXPECT_INT(host->runs, limit);
	SP_EXPECT_INT(result->records->len, limit);

	last = spv_get_str(spv_at(result->messages, spv_len(result->messages) - 1), "content");
	SP_EXPECT(sp_contains(last, sp_fmt("pid %d: boom", 1000 + host->runs)));
	SP_EXPECT(sp_contains(last, "\"exit_code\": 8"));
	SP_EXPECT(sp_contains(last, "repeated_validation_failure_halt"));
}

/**
 * @brief Runs every test of this file.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();
	SP_RUN(test_identical_reads_block);
	SP_RUN(test_new_window_allowed);
	SP_RUN(test_changed_file_resets);
	SP_RUN(test_failure_never_counts);
	SP_RUN(test_other_tools_and_params);
	SP_RUN(test_threshold);
	SP_RUN(test_validation_repeats_halt);
	SP_RUN(test_validation_phase_and_scope);
	SP_RUN(test_validation_not_executed);
	SP_RUN(test_validation_success);
	SP_RUN(test_validation_commands);
	SP_RUN(test_validation_equivalent_commands);
	SP_RUN(test_validation_distinct_commands);
	SP_RUN(test_validation_effective_directory);
	SP_RUN(test_validation_alternating_failures);
	SP_RUN(test_validation_novel_errors);
	SP_RUN(test_validation_success_scope);
	SP_RUN(test_validation_shell_timeout);
	SP_RUN(test_validation_loop_halts);

	return sp_test_report();
}
