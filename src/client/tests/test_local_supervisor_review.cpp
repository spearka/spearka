/* SPDX-License-Identifier: GPL-2.0 */
/* Copyright (C) 2026 heig-vd */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Tests of the supervisor's model reviewers and repair architects. */

#include <common/sp_hash.h>
#include <common/sp_test.h>
#include <client/supervisor/local_supervisor_review.h>
#include <client/models/model_inference.h>

/**
 * @brief Builds the evidence and the item the prompt tests share.
 *
 * @param item  Receives the plan entry.
 * @return The evidence dict.
 */

static sp_val *sample(sp_val **item)
{
	*item = sp_json_loads("{\"message\": \"Fix the bug\", \"accepts\": {\"kind\": "
			      "\"contains\", \"text\": \"ok\"}, \"max_attempts\": 3, "
			      "\"max_tool_calls\": 7}");

	return spv_dict_of(
		"console", spv_str("ran tests\nall ok \xc3\xa9"), "complete", spv_bool(true),
		"truncated", spv_bool(false),
		"tool_calls", spv_list_of(2,
			spv_dict_of("index", spv_int(0), "tool", spv_str("bash"),
				    "status", spv_str("ok"), "result", spv_str(sp_repeat("x", 7000)),
				    NULL),
			spv_dict_of("index", spv_int(1), "tool", spv_str("read_file"),
				    "status", spv_str("error"), "result", NULL, NULL)),
		"assistant_text", spv_str("Done. sk-abcdefghijkl123 token=hunter2"),
		"turn_reason", spv_str("stalled"), NULL);
}

/**
 * @brief The prompts are identical, character for character, to the reference ones.
 */

static void test_prompts(void)
{
	sp_val *item, *evidence = sample(&item), *big;
	char *prompt;

	prompt = local_supervisor_review_build_prompt(item, evidence);
	SP_EXPECT_INT(sp_cplen(prompt), 7839);
	SP_EXPECT_STR(sp_sha256_hex(prompt),
		      "f7fd81d7e119f914872ea72f1c286ae6c48779229811e35c8a859a0d899c721a");

	prompt = local_supervisor_review_build_repair_prompt(item, evidence, 2);
	SP_EXPECT_INT(sp_cplen(prompt), 8539);
	SP_EXPECT_STR(sp_sha256_hex(prompt),
		      "ee44a35800212fd02631cc0160a414ed9f93e567b9cd89f5c0dd3256499a4e70");

	big = spv_copy(evidence);
	spv_set_str(big, "console", sp_repeat("y", 30000));
	prompt = local_supervisor_review_build_prompt(spv_dict_of("message", spv_str("m"), NULL),
						      big);
	SP_EXPECT_INT(sp_cplen(prompt), 19852);
	SP_EXPECT_STR(sp_sha256_hex(prompt),
		      "ac8ba0ad790ffd73b4f39875f4e8d4cff5797d50b1aa96850b067a353b047467");

	SP_EXPECT_STR(local_supervisor_review_redact_secrets(
			      "key sk-abcdefghij1 and Bearer abc.def== and AKIAABCDEFGHIJKLMNOP x "
			      "API_KEY=zzz ghp_abcdefghijklmnop1234"),
		      "key [redacted] and [redacted] and [redacted] x [redacted] [redacted]");
}

/**
 * @brief Parses an answer and writes the verdict, or the error, as one line.
 *
 * @param text  The answer.
 * @return The verdict as sorted JSON, or "Type message".
 */

static char *verdict_line(const char *text)
{
	sp_val *verdict = local_supervisor_review_parse_verdict(text, Strv::of("bash", NULL));
	char *line;

	if (!verdict) {
		line = sp_fmt("%s %s", sp_err_type()->name, sp_err_msg());
		sp_err_clear();

		return line;
	}

	return sp_json_dumps_ex(verdict, SP_JSON_SORT_KEYS, -1);
}

/**
 * @brief Parses an architect's answer and writes the decision, or the error.
 *
 * @param text  The answer.
 * @return The decision as sorted JSON, or "Type message".
 */

static char *repair_line(const char *text)
{
	sp_val *decision = local_supervisor_review_parse_repair(text);
	char *line;

	if (!decision) {
		line = sp_fmt("%s %s", sp_err_type()->name, sp_err_msg());
		sp_err_clear();

		return line;
	}

	return sp_json_dumps_ex(decision, SP_JSON_SORT_KEYS, -1);
}

/**
 * @brief Verdicts and decisions are validated as the reference validates them.
 */

static void test_parsers(void)
{
	SP_EXPECT_STR(verdict_line("{\"verdict\":\"pass\",\"rationale\":\"r\",\"citations\":[\"bash\"]}"),
		      "{\"citations\": [\"bash\"], \"rationale\": \"r\", \"reviewer\": \"model\", "
		      "\"verdict\": \"pass\"}");
	SP_EXPECT_STR(verdict_line("Sure: ```json\n{\"verdict\":\"pass\",\"citations\":[\"nope\"]}\n``` bye"),
		      "{\"rationale\": \"\", \"reason\": \"cited tools were not recorded this turn\", "
		      "\"reviewer\": \"model\", \"verdict\": \"ambiguous\"}");
	SP_EXPECT_STR(verdict_line("prefix {\"verdict\":\"fail\",\"citations\":[1, true, 2.5, \" \", \"bash\"]} suffix"),
		      "{\"citations\": [\"1\", \"True\", \"2.5\", \"bash\"], \"rationale\": \"\", "
		      "\"reviewer\": \"model\", \"verdict\": \"fail\"}");
	SP_EXPECT_STR(verdict_line("{\"verdict\":\"maybe\"}"),
		      "{\"rationale\": \"\", \"reason\": \"verdict 'maybe' is not one of ('pass', "
		      "'fail', 'ambiguous')\", \"reviewer\": \"model\", \"verdict\": \"ambiguous\"}");
	SP_EXPECT_STR(verdict_line("{\"verdict\":\"pass\"}"),
		      "{\"rationale\": \"\", \"reason\": \"a pass must cite the evidence it is based "
		      "on\", \"reviewer\": \"model\", \"verdict\": \"ambiguous\"}");
	SP_EXPECT_STR(verdict_line("no json"),
		      "ReviewUnavailable the model's answer carries no JSON object");
	SP_EXPECT_STR(verdict_line("x {bad} y"),
		      "ReviewUnavailable the model's answer is not JSON: Expecting property name "
		      "enclosed in double quotes: line 1 column 2 (char 1)");
	SP_EXPECT_STR(verdict_line("[1]"), "ReviewUnavailable the model's answer is not a JSON object");

	/* Citations that are not a list are no citations, never a crash. */

	SP_EXPECT_STR(verdict_line("{\"verdict\":\"fail\",\"citations\":5}"),
		      "{\"citations\": [], \"rationale\": \"\", \"reviewer\": \"model\", "
		      "\"verdict\": \"fail\"}");

	SP_EXPECT_STR(repair_line("{\"action\":\"stop\",\"reason\":\"no\"}"),
		      "{\"action\": \"stop\", \"reason\": \"no\"}");
	SP_EXPECT_STR(repair_line("{\"action\":\"retry\",\"instruction\":\"use password=abc\"}"),
		      "{\"action\": \"retry\", \"instruction\": \"use password=abc\", \"reason\": \"\"}");
	SP_EXPECT_STR(repair_line("{\"action\":\"retry\",\"instruction\":\"  \"}"),
		      "ReviewUnavailable a retry decision carries no instruction");
	SP_EXPECT_STR(repair_line("{\"action\":\"go\"}"),
		      "ReviewUnavailable action 'go' is not one of ('retry', 'stop')");
}

/** @brief A deterministic inference fixture, with no remote calls. */
class FixtureInference final : public ModelInference {
public:
	int requests = 0;
	const char *answer = R"({"verdict":"pass","citations":["bash"],"rationale":"ok"})";
	const char *failure = NULL;
	const char *finish = "stop";
	RawTurn *complete_messages(const sp_val *messages, const sp_val *tools,
		int64_t max_tokens, model_inference_token_fn, void *,
		model_inference_stop_fn, void *) override
	{
		requests++;
		SP_EXPECT_INT(spv_len(messages), 1);
		SP_EXPECT_STR(spv_get_str(spv_at(messages, 0), "role"), "user");
		SP_EXPECT(!tools);
		SP_EXPECT_INT(max_tokens, 1024);
		return RawTurn::create(answer, NULL, finish, NULL, NULL, failure, NULL);
	}
};

static void test_model_reviewer(void)
{
	FixtureInference inference;
	local_supervisor_review_evaluate_fn evaluate;
	local_supervisor_review_repair_fn repair;
	SP_EXPECT_INT(local_supervisor_review_native_judges(NULL, &evaluate, &repair), -1);
	SP_EXPECT(sp_err_is(&ReviewConfigError));
	sp_err_clear();
	SP_EXPECT_INT(local_supervisor_review_native_judges(&inference, &evaluate, &repair), 0);
	sp_val *item, *evidence = sample(&item);
	spv_set_bool(evidence, "complete", true);
	sp_val *verdict = evaluate(&inference, spv_dict(), item, evidence);
	SP_EXPECT_STR(spv_get_str(verdict, "verdict"), "pass");
	SP_EXPECT_INT(inference.requests, 1);
	inference.answer = R"({"action":"retry","instruction":"Fix the test","reason":"failure"})";
	SP_EXPECT_STR(repair(&inference, spv_dict(), item, evidence, 2), "Fix the test");
	SP_EXPECT_INT(inference.requests, 2);
	spv_set_bool(evidence, "complete", false);
	verdict = evaluate(&inference, spv_dict(), item, evidence);
	SP_EXPECT_STR(spv_get_str(verdict, "reason"), "the evidence is incomplete");
	SP_EXPECT(!repair(&inference, spv_dict(), item, evidence, 2));
	SP_EXPECT_INT(inference.requests, 2);
	spv_set_bool(evidence, "complete", true);
	inference.finish = "length";
	SP_EXPECT(!evaluate(&inference, spv_dict(), item, evidence));
	SP_EXPECT(sp_err_is(&ReviewUnavailable));
	sp_err_clear();
	inference.finish = "stop";
	inference.failure = "transport failure";
	SP_EXPECT(!repair(&inference, spv_dict(), item, evidence, 2));
	SP_EXPECT(sp_err_is(&ReviewUnavailable));
	sp_err_clear();
}

/**
 * @brief Runs every test of this file.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();
	SP_RUN(test_prompts);
	SP_RUN(test_parsers);
	SP_RUN(test_model_reviewer);

	return sp_test_report();
}
