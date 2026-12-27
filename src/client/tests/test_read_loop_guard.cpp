/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Tests of the read loop guard: identical read_file windows are advised and
 * then blocked, a new window or a changed file resets, a failed or refused
 * read never counts. */

#include <client/agent/hermes/tool_guardrails.h>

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

	return sp_test_report();
}