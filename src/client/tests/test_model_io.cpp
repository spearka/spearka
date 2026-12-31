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
 * @brief The last flag of each kind wins; anything else is refused.
 */

static void test_provider_from_argv(void)
{
	const char *provider = NULL, *model = NULL;

	SP_EXPECT_INT(model_io_model_provider_from_argv(
			      Strv::of("--provider", "anthropic", "--model=x", "--model", "y", NULL),
			      &provider, &model),
		      1);
	SP_EXPECT_STR(provider, "anthropic");
	SP_EXPECT_STR(model, "y");
	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::create(), &provider, &model), 0);
	SP_EXPECT_STR(provider, "snr");
	SP_EXPECT(model == NULL);
	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--reds", NULL), &provider, &model), 1);
	SP_EXPECT_STR(provider, "openai-compatible");
	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--provider=bad", NULL),
							&provider, &model),
		      -1);
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	SP_EXPECT_STR(sp_err_msg(), "--provider must be openai-compatible, anthropic or snr");
	sp_err_clear();
	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--provider", "snr", NULL),
							&provider, &model),
		      1);
	SP_EXPECT_STR(provider, "snr");
}

/**
 * @brief The environment names the provider when no flag does.
 */

static void test_provider_from_environment(void)
{
	const char *provider = NULL, *model = NULL;

	if (setenv("SPEARKA_CHAT_PROVIDER", "openai-compatible", 1) != 0
	    || setenv("SPEARKA_CHAT_MODEL", "m", 1) != 0)
		return;
	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::create(), &provider, &model), 1);
	SP_EXPECT_STR(provider, "openai-compatible");
	SP_EXPECT_STR(model, "m");
	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--provider=snr", NULL), &provider,
							&model),
		      1);
	SP_EXPECT_STR(provider, "snr");
	SP_EXPECT(model == NULL);

	/* The POSIX environment: setenv() and unsetenv(), not sp_env_set(). */

	if (setenv("SPEARKA_CHAT_PROVIDER", "bad", 1) != 0)
		return;
	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::create(), &provider, &model), -1);
	sp_err_clear();

	/* The two variables go away again, so the next test starts from the same state. */

	if (unsetenv("SPEARKA_CHAT_PROVIDER") != 0 || unsetenv("SPEARKA_CHAT_MODEL") != 0)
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
 * @brief Stands in for a server that states no window.
 *
 * @param ctx       Unused.
 * @param api_base  Unused.
 * @param where     Receives the reasons.
 * @return 0.
 */

static int64_t silent_server(void *ctx, const char *api_base, const char **where)
{
	*where = "/props: URLError; /v1/models: no window stated";

	return 0;
}

/**
 * @brief Stands in for a server that states its window on /props.
 *
 * @param ctx       Unused.
 * @param api_base  Unused.
 * @param where     Receives the endpoint.
 * @return 65536.
 */

static int64_t props_server(void *ctx, const char *api_base, const char **where)
{
	*where = "/props";

	return 65536;
}

/**
 * @brief The window's source is reported as it is.
 */

static void test_resolve_context_window(void)
{
	sp_val *empty = spv_dict();
	const char *source = NULL;

	SP_EXPECT_INT(model_io_resolve_context_window(
			      spv_dict_of("SPEARKA_CTX", spv_str(" 1234 "), NULL), "http://x/v1",
			      NULL, silent_server, NULL, &source),
		      1234);
	SP_EXPECT_STR(source, "SPEARKA_CTX");
	SP_EXPECT_INT(model_io_resolve_context_window(empty, "http://x/v1", "anthropic",
						      silent_server, NULL, &source),
		      32768);
	SP_EXPECT_STR(source, "default: provider not asked");
	SP_EXPECT_INT(model_io_resolve_context_window(empty, "http://x/v1", NULL, silent_server,
						      NULL, &source),
		      32768);
	SP_EXPECT_STR(source, "default: server did not report a window — "
			      "/props: URLError; /v1/models: no window stated");
	SP_EXPECT_INT(model_io_resolve_context_window(empty, "http://x/v1", NULL, props_server,
						      NULL, &source),
		      65536);
	SP_EXPECT_STR(source, "server /props");
}

/**
 * @brief A server that cannot be reached states no window, and says why.
 */

static void test_served_context_window(void)
{
	const char *where = NULL;

	SP_EXPECT_INT(model_io_served_context_window("http://127.0.0.1:9/v1", 1, &where), 0);
	SP_EXPECT_STR(where, "/props: URLError; /v1/models: URLError");
	SP_EXPECT(!sp_err());
}

/**
 * @brief Runs every test.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();

	/* POSIX environment: the two variables go away before the run, so that the
	 * tests see the machine's environment and not a leftover of a previous one. */

	if (unsetenv("SPEARKA_CHAT_PROVIDER") != 0 || unsetenv("SPEARKA_CHAT_MODEL") != 0)
		return 1;
	SP_RUN(test_provider_from_argv);
	SP_RUN(test_provider_from_environment);
	SP_RUN(test_sanitize_history);
	SP_RUN(test_resolve_context_window);
	SP_RUN(test_served_context_window);

	return sp_test_report();
}
