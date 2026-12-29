/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Tests of cli/backend_select: SNR is the default whatever was used last, and
 * an inference server is always asked for.
 */

#include <common/sp_test.h>

#include <stdlib.h>

#include <common/sp_fs.h>

#include <client/cli/backend_select.h>

static FILE *sink;

/**
 * @brief Answers the menu.
 *
 * @param ctx     The answer.
 * @param prompt  Unused.
 * @return The answer.
 */

static char *answer(void *ctx, const char *prompt)
{
	(void)prompt;

	return sp_strdup(static_cast<const char *>(ctx));
}

/**
 * @brief Expects a choice.
 *
 * @param argv     The arguments.
 * @param typed    The answer at the menu; NULL without a terminal.
 * @param backend  The backend expected.
 */

static void expect_choice(const Strv *argv, const char *typed, const char *backend)
{
	struct backend_select_choose_opts opts = { 0 };
	struct backend_select_choose_result *chosen;

	opts.isatty = spv_bool(typed != NULL);
	opts.reader = answer;
	opts.reader_ctx = const_cast<char *>(typed);
	opts.out = sink;
	chosen = backend_select_choose(argv, &opts);
	SP_EXPECT_STR(chosen ? chosen->backend : sp_err_msg(), backend);
	SP_EXPECT(chosen && chosen->remember == (typed != NULL));
	sp_err_clear();
}

/**
 * @brief Expects a command line to be refused.
 *
 * @param argv     The arguments.
 * @param message  Expected part of the message.
 */

static void expect_refusal(const Strv *argv, const char *message)
{
	SP_EXPECT(backend_select_choose(argv, NULL) == NULL);
	SP_EXPECT(sp_err_is(&ValueError));
	SP_EXPECT(sp_contains(sp_err_msg(), message));
	sp_err_clear();
}

/**
 * @brief The server used last never comes back by itself.
 */

static void test_default(void)
{
	expect_choice(Strv::create(), NULL, "snr");
	SP_EXPECT_STR(backend_select_save_choice("local", ""), "local");
	expect_choice(Strv::create(), NULL, "snr");
	expect_choice(Strv::create(), "", "snr");
	expect_choice(Strv::create(), "1", "snr");
	expect_choice(Strv::create(), "2", "local");
	expect_choice(Strv::create(), "reds", "reds");
}

/**
 * @brief A flag selects a server, and a contradiction is refused.
 */

static void test_flags(void)
{
	expect_choice(Strv::of("--local", NULL), NULL, "local");
	expect_choice(Strv::of("--remote", NULL), NULL, "remote");
	expect_choice(Strv::of("--reds", NULL), NULL, "reds");
	expect_choice(Strv::of("--provider", "anthropic", NULL), NULL, "anthropic");
	expect_choice(Strv::of("--provider=snr", NULL), NULL, "snr");

	SP_EXPECT_STR(backend_select_save_choice("reds", ""), "reds");
	expect_choice(Strv::of("--provider=openai-compatible", NULL), NULL, "reds");
	SP_EXPECT_STR(backend_select_save_choice("snr", ""), "snr");
	expect_choice(Strv::of("--provider=openai-compatible", NULL), NULL, "local");
	expect_choice(Strv::of("--provider=openai-compatible", "--remote", NULL), NULL, "remote");

	expect_refusal(Strv::of("--provider=snr", "--local", NULL), "no inference server");
	expect_refusal(Strv::of("--provider=wrong", NULL), "--provider must be");
}

/**
 * @brief Runs every test, in a state directory of their own.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	char path[] = "/tmp/spearka-test-select-XXXXXX";

	sp_init();

	if (!mkdtemp(path))
		return 1;

	sp_env_set("SPEARKA_STATE_DIR", path);
	sp_env_set("SPEARKA_CONFIG_DIR", path);
	sink = fopen("/dev/null", "w");

	if (!sink)
		return 1;

	/* Neither the state nor the choice of this machine's user is touched. */

	if (!sp_startswith(backend_select_state_file(), path)) {
		fprintf(stderr, "the state directory of the test is not used\n");

		return 1;
	}

	SP_RUN(test_default);
	SP_RUN(test_flags);
	fclose(sink);
	sp_fs_rmtree(path, true);

	return sp_test_report();
}
