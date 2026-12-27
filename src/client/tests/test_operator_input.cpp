/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Tests of cli/operator_input: what Tab completes.
 */

#include <common/sp.h>
#include <common/sp_test.h>

#include <client/cli/operator_input.h>

/**
 * @brief Only commands are completed.
 */

static void test_completion(void)
{
	SP_EXPECT_STR(sp_join(",", operator_input_completion_candidates("/s", "/s")),
		      "/search,/session,/skills,/standard");
	SP_EXPECT_INT(operator_input_completion_candidates("hello", "hello")->len, 0);
	SP_EXPECT_INT(operator_input_completion_candidates("/model x", "x")->len, 0);
	SP_EXPECT_STR(sp_join(",", operator_input_completion_candidates("/f", "/f")),
		      "/finetune,/fix,/forget");
}

/**
 * @brief Operator deadlines are explicit, and command quoting is preserved.
 */

static void test_run_options(void)
{
	const char *command;
	int64_t timeout;

	SP_EXPECT(operator_input_run_options("git status", &command, &timeout));
	SP_EXPECT_INT(timeout, 600);
	SP_EXPECT_STR(command, "git status");
	SP_EXPECT(operator_input_run_options("--timeout 1800 claude agents --json",
					     &command, &timeout));
	SP_EXPECT_INT(timeout, 1800);
	SP_EXPECT_STR(command, "claude agents --json");
	SP_EXPECT(operator_input_run_options("--timeout 1 printf 'a b'", &command, &timeout));
	SP_EXPECT_INT(timeout, 1);
	SP_EXPECT_STR(command, "printf 'a b'");
	SP_EXPECT(!operator_input_run_options("", &command, &timeout));
	SP_EXPECT(!operator_input_run_options("--timeout 30", &command, &timeout));
	SP_EXPECT(!operator_input_run_options("--timeout 0 git status", &command, &timeout));
	SP_EXPECT(!operator_input_run_options("--timeout -1 git status", &command, &timeout));
	SP_EXPECT(!operator_input_run_options("--timeout 86401 git status", &command, &timeout));
	SP_EXPECT(!operator_input_run_options("--timeout abc git status", &command, &timeout));
}

/**
 * @brief Runs every test of this file.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();
	SP_RUN(test_completion);
	SP_RUN(test_run_options);

	return sp_test_report();
}
