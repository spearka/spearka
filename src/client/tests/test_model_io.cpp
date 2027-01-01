/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Tests of cli/model_io: the provider flags, the history sanitiser and the
 * context window's source. Expected values are the
 * reference output for the same inputs.
 */

#include <common/sp_test.h>

#include <stdlib.h>

#include <client/cli/model_io.h>
#include <client/models/model_inference.h>

/**
 * @brief SNR is the only inference mechanism; anything else is refused.
 */

static void test_provider_from_argv(void)
{
	const char *provider = NULL, *model = NULL;

	/* No provider flag: the default is "snr", and it is the selection. */

	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::create(), &provider, &model), 0);
	SP_EXPECT_STR(provider, "snr");
	SP_EXPECT(model == NULL);

	/* The legacy SNR spelling is accepted during launcher migration only. */

	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--provider", "snr", NULL),
							&provider, &model),
		      0);
	SP_EXPECT_STR(provider, "snr");
	SP_EXPECT(model == NULL);

	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--provider=snr", NULL),
							&provider, &model),
		      0);
	SP_EXPECT_STR(provider, "snr");
	SP_EXPECT(model == NULL);

	/* Any other provider is refused, with the exact message. */

	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--provider=bad", NULL),
							&provider, &model),
		      -1);
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	SP_EXPECT_STR(sp_err_msg(), "SPEARKA uses native SNR inference; other providers are not supported");
	sp_err_clear();

	SP_EXPECT_INT(model_io_model_provider_from_argv(
			      Strv::of("--provider", "anthropic", NULL), &provider, &model),
		      -1);
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	sp_err_clear();

	/* Server and model flags name a provider that no longer exists. */

	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--model=x", NULL), &provider,
							&model),
		      -1);
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	SP_EXPECT_STR(sp_err_msg(),
		      "SPEARKA uses native SNR inference; server and model selection are obsolete");
	sp_err_clear();

	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--reds", NULL), &provider, &model),
		      -1);
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	sp_err_clear();

	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--local", NULL), &provider, &model),
		      -1);
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	sp_err_clear();
}

/**
 * @brief The environment names the provider when no flag does; only "snr" is valid.
 */

static void test_provider_from_environment(void)
{
	const char *provider = NULL, *model = NULL;

	if (setenv("SPEARKA_CHAT_PROVIDER", "snr", 1) != 0)
		return;
	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::create(), &provider, &model), 0);
	SP_EXPECT_STR(provider, "snr");
	SP_EXPECT(model == NULL);

	/* The POSIX environment: setenv() and unsetenv(), not sp_env_set(). */

	if (setenv("SPEARKA_CHAT_PROVIDER", "bad", 1) != 0)
		return;
	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::create(), &provider, &model), -1);
	sp_err_clear();

	/* The variable goes away again, so the next test starts from the same state. */

	if (unsetenv("SPEARKA_CHAT_PROVIDER") != 0)
		return;
}

/**
 * @brief Consecutive same-role messages merge; empty ones go.
 */

static void test_sanitize_history(void)
{
	sp_val *history = spv_list_of(
		6, spv_dict_of("role", spv_str("user"), "content", spv_str(" a "), NULL),
		spv_dict_of("role", spv_str("user"), "content", spv_str("b"), NULL),
		spv_dict_of("role", spv_str("assistant"), "content", spv_str("  "), NULL),
		spv_dict_of("role", spv_str("assistant"), "content", NULL, NULL),
		spv_dict_of("role", spv_str("assistant"), "content", spv_str("c"), NULL),
		spv_dict_of("role", spv_str("user"), "content", spv_str("d"), NULL));

	SP_EXPECT_STR(sp_json_dumps(model_io_sanitize_history(history)),
		      "[{\"role\": \"user\", \"content\": \"a\\n\\nb\"}, "
		      "{\"role\": \"assistant\", \"content\": \"c\"}, "
		      "{\"role\": \"user\", \"content\": \"d\"}]");
}

/**
 * @brief The window is the worker's own, from SPEARKA_SNR_CONTEXT; no server is asked.
 */

static void test_resolve_context_window(void)
{
	const char *source = NULL;

	if (setenv("SPEARKA_SNR_CONTEXT", "4096", 1) != 0)
		return;
	SP_EXPECT_INT(model_io_resolve_context_window(&source), 4096);
	SP_EXPECT_STR(source, "SPEARKA_SNR_CONTEXT");

	/* SPEARKA_CTX cannot widen it. */

	if (setenv("SPEARKA_CTX", "1234", 1) != 0)
		return;
	SP_EXPECT_INT(model_io_resolve_context_window(&source), 4096);
	SP_EXPECT_STR(source, "SPEARKA_SNR_CONTEXT");

	/* No valid worker window is a configuration error. */

	if (unsetenv("SPEARKA_SNR_CONTEXT") != 0 || unsetenv("SPEARKA_CTX") != 0)
		return;
	SP_EXPECT_INT(model_io_resolve_context_window(&source), 0);
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	sp_err_clear();
}

/**
 * @brief Runs every test.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();

	/* POSIX environment: the variables go away before the run, so that the
	 * tests see the machine's environment and not a leftover of a previous one. */

	if (unsetenv("SPEARKA_CHAT_PROVIDER") != 0 || unsetenv("SPEARKA_CHAT_MODEL") != 0
	    || unsetenv("SPEARKA_SNR_CONTEXT") != 0 || unsetenv("SPEARKA_CTX") != 0)
		return 1;
	SP_RUN(test_provider_from_argv);
	SP_RUN(test_provider_from_environment);
	SP_RUN(test_sanitize_history);
	SP_RUN(test_resolve_context_window);

	return sp_test_report();
}
