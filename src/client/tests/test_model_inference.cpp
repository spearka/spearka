/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Tests of native inference conversation types and shared client utilities. */

#include <client/models/model_inference.h>
#include <client/models/openai_client.h>
#include <client/models/thinking.h>
#include <common/sp_fs.h>
#include <common/sp_test.h>

/**
 * @brief Written tool calls are recognised, plain text is not.
 */

static void test_textual_tool_call(void)
{
	SP_EXPECT(ModelInference::textual_tool_call("<tool_call>{}"));
	SP_EXPECT(ModelInference::textual_tool_call("<function=standard.search>"));
	SP_EXPECT(ModelInference::textual_tool_call("{ \"name\" : \"a.b\", \"arguments\":{}}"));
	SP_EXPECT(ModelInference::textual_tool_call("<function=\xC3\xA9>"));
	SP_EXPECT(!ModelInference::textual_tool_call("{\"name\":\"x\"}"));
	SP_EXPECT(!ModelInference::textual_tool_call(NULL));
}

/**
 * @brief A user message holding a tool call is refused.
 */

static void test_message_roles(void)
{
	SP_EXPECT(!ConversationMessage::of("user", NULL,
					   ToolUseBlock::create("c1", "t", spv_dict()), NULL));
	SP_EXPECT_STR(sp_err_msg(), "user messages cannot contain tool calls");
	sp_err_clear();
	SP_EXPECT(ConversationMessage::of("assistant", NULL, TextBlock::create("hi"), NULL) != NULL);
}

/**
 * @brief The bounded profile's request fields, description and budget check.
 */

static void test_thinking(void)
{
	ThinkingPolicy *p = ThinkingPolicy::create("bounded", spv_int(100));

	SP_EXPECT_STR(p->describe(), "bounded, 100 reasoning tokens per model call");
	SP_EXPECT(spv_truthy(p->reached(spv_int(99))));
	SP_EXPECT(!spv_truthy(p->reached(spv_int(98))));
	SP_EXPECT_STR(sp_json_dumps(p->request_fields()),
		      "{\"thinking_budget_tokens\": 100}");
	SP_EXPECT(!ThinkingPolicy::create("bounded", NULL));
	SP_EXPECT(sp_err_is(&ThinkingConfigurationError));
	sp_err_clear();
}

/**
 * @brief Status errors read like the original client's, with the right type.
 */

static void test_status_error(void)
{
	OpenaiClient::raise_status_error(
		503, NULL, "{\"error\":{\"message\":\"Loading model\","
			   "\"type\":\"unavailable_error\",\"code\":503}}");
	SP_EXPECT(sp_err_is(&InternalServerError));
	SP_EXPECT_STR(sp_err_msg(), "Error code: 503 - {'error': {'message': 'Loading model', "
				    "'type': 'unavailable_error', 'code': 503}}");
	SP_EXPECT_INT(OpenaiClient::err_status_code(), 503);
	SP_EXPECT_STR(spv_get_str(sp_err_payload(), "type"), "unavailable_error");
	sp_err_clear();
	OpenaiClient::raise_status_error(500, NULL, "  boom \n");
	SP_EXPECT_STR(sp_err_msg(), "boom");
	sp_err_clear();
	SP_EXPECT(OpenaiClient::should_retry(409, NULL));
	SP_EXPECT(!OpenaiClient::should_retry(500, spv_dict_of("X-Should-Retry",
							       spv_str("false"), NULL)));
	SP_EXPECT(OpenaiClient::retry_delay(0, NULL, 0.0) == 0.5);
	SP_EXPECT(OpenaiClient::retry_delay(5, NULL, 0.0) == 8.0);
	SP_EXPECT(OpenaiClient::retry_delay(0, spv_dict_of("retry-after-ms", spv_str("1500"),
							   NULL), 0.5) == 1.5);
}

/**
 * @brief Runs every test of this file.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();
	SP_RUN(test_textual_tool_call);
	SP_RUN(test_message_roles);
	SP_RUN(test_thinking);
	SP_RUN(test_status_error);

	return sp_test_report();
}
