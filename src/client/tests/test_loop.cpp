/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Tests of the conversation loop with a scripted model and a fake host. */

#include <client/agent/loop.h>
#include <client/agent/host.h>
#include <client/agent/tools.h>
#include <client/models/model_inference.h>
#include <common/sp_test.h>
#include <client/cli/model_io.h>
#include <client/completion/agent_finalization.h>

#include <string.h>

/** @brief What the fake host saw. */

struct fake {
	int records;              /**< Calls of after_tool. */
	ToolRecord *last; /**< Last record. */
};

/**
 * @brief A host over a fake: every door answers from the fake's script.
 */

class FakeHost : public Host {
public:
	struct fake *f; /**< The fake behind the host. */

protected:
	const char *authorize_hook(const char *name, sp_val *arguments) override;
	const char *resolve_read_hook(const char *path, const char **refusal) override;
	const char *resolve_write_hook(const char *path, const char **refusal) override;
	const char *resolve_workdir_hook(const char *path, const char **refusal) override;
	const char *write_file_hook(const char *path, const char *content,
				    const char *action) override;
	const char *delete_file_hook(const char *path, const char *reason) override;
	CommandOutcome *run_command_hook(const char *command, const char *script,
					 int64_t timeout, int64_t output_chars) override;
	void after_tool_hook(ToolRecord *record) override;
};

/**
 * @brief Refuses write_file as a read-only turn would.
 *
 * @param name       Tool name.
 * @param arguments  Arguments.
 * @return The refusal, or NULL.
 */

const char *FakeHost::authorize_hook(const char *name, sp_val *arguments)
{
	return sp_streq(name, "write_file") ? "read-only turn" : NULL;
}

/**
 * @brief Resolves every path under /tmp.
 *
 * @param path     Path given.
 * @param refusal  Receives NULL.
 * @return The path under /tmp.
 */

const char *FakeHost::resolve_read_hook(const char *path, const char **refusal)
{
	return sp_cat("/tmp/", path, NULL);
}

/**
 * @brief Refuses /etc, resolves the rest under /tmp.
 *
 * @param path     Path given.
 * @param refusal  Receives "outside" for /etc.
 * @return The path, or NULL when refused.
 */

const char *FakeHost::resolve_write_hook(const char *path, const char **refusal)
{
	if (sp_startswith(path, "/etc")) {
		*refusal = "outside";

		return NULL;
	}

	return sp_cat("/tmp/", path, NULL);
}

/**
 * @brief Accepts every directory.
 *
 * @param path     Directory.
 * @param refusal  Receives NULL.
 * @return path.
 */

const char *FakeHost::resolve_workdir_hook(const char *path, const char **refusal)
{
	return path;
}

/**
 * @brief Pretends to write.
 *
 * @param path     File.
 * @param content  Content.
 * @param action   Tool.
 * @return NULL.
 */

const char *FakeHost::write_file_hook(const char *path, const char *content, const char *action)
{
	return NULL;
}

/**
 * @brief Pretends to delete.
 *
 * @param path    File.
 * @param reason  Why.
 * @return NULL.
 */

const char *FakeHost::delete_file_hook(const char *path, const char *reason)
{
	return NULL;
}

/**
 * @brief A command that printed "hi" and finished in /tmp.
 *
 * @param command       Command.
 * @param script        Script.
 * @param timeout       Seconds.
 * @param output_chars  Cap.
 * @return The outcome.
 */

CommandOutcome *FakeHost::run_command_hook(const char *command,
					   const char *script,
					   int64_t timeout,
					   int64_t output_chars)
{
	return CommandOutcome::create("ok", TOOLS_MARK "\nexit 0\nsize 3\ncwd /tmp\n" TOOLS_MARK
				   "\nhi\n", NULL, NULL);
}

/**
 * @brief Counts the records.
 *
 * @param record  Record of the call.
 */

void FakeHost::after_tool_hook(ToolRecord *record)
{
	struct fake *f = this->f;

	f->records++;
	f->last = record;
}

/**
 * @brief A host whose workspace is /tmp, without web access.
 *
 * @param f  The fake behind it.
 * @return The host.
 */

static Host *fake_host(struct fake *f)
{
	FakeHost *h = new FakeHost();

	h->f = f;
	h->workspace_root = "/tmp";

	return h;
}

/** @brief A scripted model: the turns it answers, in order. */

struct script {
	RawTurn **turns; /**< Turns to answer. */
	int next;                /**< Index of the next one. */
	int64_t prompts[8];      /**< prompt_tokens of each turn answered, -1 when unset. */
	sp_val *sent[8];         /**< Messages of each request. */
};

/**
 * @brief Answers the next scripted turn.
 *
 * @param ctx         The script.
 * @param messages    Wire messages.
 * @param tools       Tool definitions.
 * @param max_tokens  Output limit.
 * @return The turn.
 */

static RawTurn *scripted(void *ctx, sp_val *messages, sp_val *tools, int64_t max_tokens)
{
	struct script *s = static_cast<struct script*>(ctx);

	s->sent[s->next] = messages;

	return s->turns[s->next++];
}

/**
 * @brief A model that reports how large its prompt was.
 *
 * @param ctx         The script.
 * @param messages    Wire messages.
 * @param tools       Tool definitions.
 * @param max_tokens  Output limit.
 * @return The turn, with a usage dict carrying prompt_tokens.
 */

static RawTurn *scripted_with_usage(void *ctx, sp_val *messages, sp_val *tools, int64_t max_tokens)
{
	struct script *s = static_cast<struct script*>(ctx);
	RawTurn *turn = scripted(ctx, messages, tools, max_tokens);
	int64_t prompt = s->prompts[s->next - 1];

	if (prompt < 0)
		return turn;

	return RawTurn::create(turn->text, turn->calls, turn->finish_reason, turn->reasoning,
			       spv_dict_of("prompt_tokens", spv_int(prompt), NULL), turn->error,
			       turn->metrics);
}

/**
 * @brief The options of a run against the fake host.
 *
 * @param s  The script.
 * @param f  The fake behind the host.
 * @return The options.
 */

static struct loop_run_opts *opts_for(struct script *s, struct fake *f)
{
	struct loop_run_opts *o = SP_NEW(struct loop_run_opts);

	memset(o, 0, sizeof(*o));
	o->model = scripted;
	o->model_ctx = s;
	o->host = fake_host(f);
	o->system = "S";
	o->request = "go";
	o->tool_definitions = sp_json_loads("[{\"type\": \"function\", \"function\": {\"name\": "
					    "\"terminal\", \"parameters\": {\"properties\": "
					    "{\"command\": {}}}}}]");
	o->max_iterations = 9;
	o->max_tool_calls = 5;

	return o;
}

/** @brief A copied fallback cannot act as evidence, trigger commands or loop forever. */
static void test_unverified_tool_report(void)
{
	const char *note = agent_finalization_no_conclusion_note(
		Strv::of("terminal fake-command", "read_file fake-path", "terminal fake-result", NULL));
	sp_val *history = spv_list_of(
		2, spv_dict_of("role", spv_str("user"), "content", spv_str(note), NULL),
		spv_dict_of("role", spv_str("assistant"), "content", spv_str(note), NULL));
	sp_val *clean = model_io_sanitize_history(history);

	SP_EXPECT_STR(spv_get_str(spv_at(clean, 0), "content"), note);
	SP_EXPECT_STR(spv_get_str(spv_at(clean, 1), "content"), AGENT_NOTE_OMITTED);
	SP_EXPECT_STR(spv_get_str(spv_at(history, 1), "content"), note);
	SP_EXPECT(!agent_finalization_is_no_conclusion_note(sp_cat("Quote: ", note, NULL)));
	SP_EXPECT(!agent_finalization_is_no_conclusion_note(sp_cat(note, " is a quote.", NULL)));

	RawTurn *copy = RawTurn::create(note, NULL, "stop", NULL, NULL, NULL, NULL);
	RawTurn *turns[] = {
		copy, RawTurn::create("An answer.", NULL, "stop", NULL, NULL, NULL, NULL), NULL,
	};
	struct script s = { turns, 0, { 0 }, { 0 } };
	struct fake f = { 0 };
	struct loop_run_opts *o = opts_for(&s, &f);
	CoreResult *r = loop_run(o);

	SP_EXPECT(r && sp_streq(r->final, "An answer."));
	SP_EXPECT_INT(s.next, 2);
	SP_EXPECT(!strstr(sp_json_dumps(s.sent[1]), "fake-command"));
	SP_EXPECT_INT(f.records, 0);

	s.next = 0;
	turns[1] = copy;
	r = loop_run(o);
	SP_EXPECT(r && sp_streq(r->stop, "halted") && sp_streq(r->final, AGENT_NOTE_REJECTED));
	SP_EXPECT_INT(s.next, 2);
	SP_EXPECT_INT(f.records, 0);

	s.next = 0;
	o->max_iterations = 1;
	r = loop_run(o);
	SP_EXPECT(r && sp_streq(r->stop, "halted"));
	SP_EXPECT_INT(s.next, 1);
}

/** @brief A repeated batch with a fresh call id must not start the same search. */
static void test_howto_synthesis(void)
{
	RawTurn *turns[] = {
		RawTurn::create("", sp_json_loads(R"([{"id":"a","name":"search_files","arguments":"{}"}])"),
				"tool_calls", NULL, NULL, NULL, NULL),
		RawTurn::create("", sp_json_loads(R"([{"id":"b","name":"search_files","arguments":"{ }"}])"),
				"tool_calls", NULL, NULL, NULL, NULL),
		RawTurn::create("First part ", NULL, "length", NULL, NULL, NULL, NULL),
		RawTurn::create("and last part.", NULL, "stop", NULL, NULL, NULL, NULL),
		NULL,
	};
	struct script s = { turns, 0, { 0 }, { 0 } };
	struct fake f = { 0 };
	struct loop_run_opts *o = opts_for(&s, &f);
	o->project_howto = true;
	CoreResult *r = loop_run(o);

	SP_EXPECT(r && sp_streq(r->stop, "completed"));
	SP_EXPECT(r && sp_streq(r->final, "First part and last part."));
	SP_EXPECT(r && r->records->len == 1);
	SP_EXPECT_INT(s.next, 4);

	s.next = 0;
	o->project_howto = false;
	r = loop_run(o);
	SP_EXPECT(r && r->records->len == 2);
}

/** @brief Preserve the prompt schema, reject a late call, fall back to no schema once. */
static RawTurn *observe_synthesis(void *ctx, sp_val *messages, sp_val *tools, int64_t max_tokens)
{
	struct script *s = static_cast<struct script*>(ctx);

	SP_EXPECT_INT(spv_len(tools), s->next < 3 ? 1 : 0);
	return scripted(ctx, messages, tools, max_tokens);
}

/** @brief The schema stays in the prompt without authorizing further commands. */
static void test_closed_dispatch(void)
{
	RawTurn *lookup = RawTurn::create(
		"", sp_json_loads(R"([{"id":"x","name":"search_files","arguments":"{}"}])"),
		"tool_calls", NULL, NULL, NULL, NULL);
	RawTurn *late = RawTurn::create(
		"", sp_json_loads(R"([{"id":"y","name":"terminal","arguments":"{\"command\":\"echo late\"}"}])"),
		"tool_calls", NULL, NULL, NULL, NULL);
	RawTurn *turns[] = { lookup, lookup, late,
			     RawTurn::create("Answer", NULL, "stop", NULL, NULL, NULL, NULL), NULL };
	struct script s = { turns, 0, { 0 }, { 0 } };
	struct fake f = { 0 };
	struct loop_run_opts *o = opts_for(&s, &f);

	o->project_howto = true;
	o->model = observe_synthesis;
	CoreResult *r = loop_run(o);

	SP_EXPECT(r && sp_streq(r->final, "Answer"));
	SP_EXPECT(r && r->records->len == 1);
	SP_EXPECT_INT(s.next, 4);
	SP_EXPECT(!strstr(sp_json_dumps(s.sent[3]), "echo late"));

	s.next = 0;
	turns[3] = late;
	r = loop_run(o);
	SP_EXPECT(r && sp_streq(r->stop, "halted"));
	SP_EXPECT(r && r->records->len == 1);
	SP_EXPECT_INT(s.next, 4);
}

/**
 * @brief Duplicate calls run once, an unknown tool is answered, the answer
 *        is think-stripped and the wire copy is stripped.
 */

static void test_completed(void)
{
	RawTurn *turns[] = {
		RawTurn::create("", sp_json_loads("[{\"id\": \"a\", \"name\": \"ghost\", "
					       "\"arguments\": \"{}\"}, {\"id\": \"b\", \"name\": "
					       "\"ghost\", \"arguments\": \"{ }\"}]"),
			     "tool_calls", NULL, NULL, NULL, NULL),
		RawTurn::create("<think>x</think> Done. ", NULL, "stop", NULL, NULL, NULL, NULL),
	};
	struct script s = { turns, 0, { -1, -1, -1, -1, -1, -1, -1, -1 }, { 0 } };
	struct fake f = { 0 };
	struct loop_run_opts *o = opts_for(&s, &f);
	CoreResult *r;

	o->history = sp_json_loads("[{\"role\": \"user\", \"content\": \" hi \"}]");
	r = loop_run(o);
	SP_EXPECT(r != NULL);
	if (!r)
		return;
	SP_EXPECT_STR(r->stop, "completed");
	SP_EXPECT_STR(r->final, "Done.");
	SP_EXPECT_INT(r->iterations, 2);
	SP_EXPECT_INT(r->records->len, 1);
	SP_EXPECT_INT(spv_len(r->messages), 6);
	SP_EXPECT_STR(spv_get_str(spv_at(r->messages, 4), "content"),
		      "{\"error\": \"Tool 'ghost' does not exist. Available tools: terminal\"}");
	SP_EXPECT_STR(spv_get_str(spv_at(s.sent[1], 1), "content"), "hi");
	SP_EXPECT_STR(spv_get_str(spv_at(r->messages, 1), "content"), " hi ");
}

/**
 * @brief Invalid arguments are retried silently twice, then answered.
 */

static void test_invalid_json(void)
{
	sp_val *calls = sp_json_loads("[{\"id\": \"a\", \"name\": \"terminal\", "
				      "\"arguments\": \"{bad\"}]");
	RawTurn *bad = RawTurn::create("x", calls, "tool_calls", NULL, NULL, NULL, NULL);
	RawTurn *turns[] = { bad, bad, bad,
			     RawTurn::create("ok", NULL, "stop", NULL, NULL, NULL, NULL) };
	struct script s = { turns, 0, { -1, -1, -1, -1, -1, -1, -1, -1 }, { 0 } };
	struct fake f = { 0 };
	CoreResult *r = loop_run(opts_for(&s, &f));

	SP_EXPECT(r != NULL);
	if (!r)
		return;
	SP_EXPECT_STR(r->final, "ok");
	SP_EXPECT_INT(r->iterations, 4);
	SP_EXPECT_INT(spv_len(r->messages), 5);
	SP_EXPECT_STR(spv_get_str(spv_at(r->messages, 3), "content"),
		      "Error: Invalid JSON arguments. Expecting property name enclosed in double "
		      "quotes: line 1 column 2 (char 1). For tools with no required parameters, "
		      "use an empty object: {}. Please retry with valid JSON.");
}

/** @brief The call one tool turn makes, the answer its result leads to. */

static RawTurn *call_then_answer[] = {
	RawTurn::create("", sp_json_loads("[{\"id\": \"a\", \"name\": \"terminal\", "
					  "\"arguments\": \"{\\\"command\\\": \\\"echo hi\\\"}\"}]"),
			"tool_calls", NULL, NULL, NULL, NULL),
	RawTurn::create("Done.", NULL, "stop", NULL, NULL, NULL, NULL),
};

/**
 * @brief With a settled threshold, a large prompt still runs its tool calls.
 *
 * The SNR-shaped case: the worker holds 8192 tokens, the reservation leaves
 * less than that for the prompt, and the derived threshold would be negative.
 * With the threshold the worker states, a prompt of 4700 tokens is under it,
 * the call runs, its result is appended and the answer completes.
 */

static void test_explicit_threshold_runs_tool(void)
{
	struct script s = { call_then_answer, 0, { 4700, 5200, -1, -1, -1, -1, -1, -1 }, { 0 } };
	struct fake f = { 0 };
	struct loop_run_opts *o = opts_for(&s, &f);
	CoreResult *r;

	o->context_window = 8192;
	o->max_tokens = 8192;
	o->compress_at = 7168; /* SNR_BACKEND_CONTEXT_SHARE: 8192 - 8192 / 8. */
	o->model = scripted_with_usage;
	r = loop_run(o);

	SP_EXPECT(r != NULL);
	if (!r)
		return;
	SP_EXPECT_STR(r->stop, "completed");
	SP_EXPECT_STR(r->final, "Done.");
	SP_EXPECT_INT(r->records->len, 1);
	SP_EXPECT_INT(r->iterations, 2);

	/* The result of the call is in the conversation, and the second request
	   carries it: the tool ran and its output was sent back. */

	SP_EXPECT_INT(spv_len(r->messages), 5);
	SP_EXPECT_STR(spv_get_str(spv_at(r->messages, 3), "role"), "tool");
	SP_EXPECT(sp_contains(spv_get_str(spv_at(r->messages, 3), "content"), "hi"));
}

/**
 * @brief A prompt over the settled threshold ends on the summary, as before.
 */

static void test_explicit_threshold_summarizes(void)
{
	RawTurn *turns[] = {
		RawTurn::create("thinking", NULL, "stop", NULL, NULL, NULL, NULL),
		RawTurn::create("summary", NULL, "stop", NULL, NULL, NULL, NULL),
	};
	struct script s = { turns, 0, { -1, -1, -1, -1, -1, -1, -1, -1 }, { 0 } };
	struct fake f = { 0 };
	struct loop_run_opts *o = opts_for(&s, &f);
	CoreResult *r;

	o->context_window = 8192;
	o->max_tokens = 8192;
	o->compress_at = 7168;
	o->model = scripted_with_usage;
	s.prompts[0] = 7500;
	r = loop_run(o);

	SP_EXPECT(r != NULL);
	if (!r)
		return;
	SP_EXPECT_STR(r->stop, "context");
	SP_EXPECT_STR(r->final, "summary");
	SP_EXPECT_INT(r->iterations, 1);
	SP_EXPECT_INT(spv_len(r->messages), 4);
}

/**
 * @brief Without a settled threshold, the historical rule stands.
 *
 * The generic providers and the replays keep (context_window - max_tokens) / 2:
 * a 32768 window with the 8192 reservation stops at 12288 prompt tokens, a
 * 65536 window with LOOP_MAX_TOKENS stays off.
 */

static void test_generic_rule_unchanged(void)
{
	RawTurn *turns[] = {
		RawTurn::create("thinking", NULL, "stop", NULL, NULL, NULL, NULL),
		RawTurn::create("summary", NULL, "stop", NULL, NULL, NULL, NULL),
	};
	struct script s = { turns, 0, { -1, -1, -1, -1, -1, -1, -1, -1 }, { 0 } };
	struct fake f = { 0 };
	struct loop_run_opts *o = opts_for(&s, &f);
	CoreResult *r;

	o->context_window = 32768;
	o->max_tokens = 8192;
	o->model = scripted_with_usage;
	s.prompts[0] = 12288;
	r = loop_run(o);

	SP_EXPECT(r != NULL);
	if (!r)
		return;
	SP_EXPECT_STR(r->stop, "context");

	/* One token under the same rule: the answer completes. */

	turns[0] = RawTurn::create("Done.", NULL, "stop", NULL, NULL, NULL, NULL);
	s.next = 0;
	s.prompts[0] = 12287;
	s.sent[0] = NULL;
	r = loop_run(opts_for(&s, &f));

	SP_EXPECT(r != NULL);
	if (!r)
		return;
	SP_EXPECT_STR(r->stop, "completed");
	SP_EXPECT_STR(r->final, "Done.");

	/* A window that leaves nothing for the prompt disables the guard. */

	turns[0] = RawTurn::create("Done.", NULL, "stop", NULL, NULL, NULL, NULL);
	s.next = 0;
	s.prompts[0] = 4700;
	o = opts_for(&s, &f);
	o->context_window = 8192;
	o->max_tokens = 8192;
	o->model = scripted_with_usage;
	r = loop_run(o);

	SP_EXPECT(r != NULL);
	if (!r)
		return;
	SP_EXPECT_STR(r->stop, "completed");
}

/**
 * @brief Runs every test of this file.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();
	SP_RUN(test_unverified_tool_report);
	SP_RUN(test_howto_synthesis);
	SP_RUN(test_closed_dispatch);
	SP_RUN(test_completed);
	SP_RUN(test_invalid_json);
	SP_RUN(test_explicit_threshold_runs_tool);
	SP_RUN(test_explicit_threshold_summarizes);
	SP_RUN(test_generic_rule_unchanged);

	return sp_test_report();
}
