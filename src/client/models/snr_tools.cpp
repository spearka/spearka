/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Tool calls over a text-only conversation, for the SNR backend.
 */

#include <client/models/snr_tools.h>

#include <string.h>

#define CALL_OPEN "<tool_call>"
#define CALL_CLOSE "</tool_call>"
#define FUNCTION_OPEN "<function="
#define FUNCTION_CLOSE "</function>"
#define PARAMETER_OPEN "<parameter="
#define PARAMETER_CLOSE "</parameter>"

/* Takes the place of what came before a history that starts with an answer. */

#define EARLIER "[The start of this conversation is not shown.]"

static const char tools_head[] =
	"# Tools\n\nYou have access to the following functions:\n\n<tools>";

static const char tools_tail[] =
	"\n</tools>\n\n"
	"If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
	"<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
	"</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
	"that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
	"<IMPORTANT>\nReminder:\n"
	"- Function calls MUST follow the specified format: an inner <function=...></function> block "
	"must be nested within <tool_call></tool_call> XML tags\n"
	"- Required parameters MUST be specified\n"
	"- You may provide optional reasoning for your function call in natural language BEFORE the "
	"function call, but NOT after\n"
	"- If there is no function call available, answer the question like normal with your current "
	"knowledge and do not tell the user about function calls\n</IMPORTANT>";

/**
 * @brief Finds the declaration of a tool.
 *
 * @param tools  List of OpenAI tool declarations.
 * @param name   Name of the tool.
 * @return Its "function" dict, or NULL.
 */

static const sp_val *declaration(const sp_val *tools, const char *name)
{
	const sp_val *tool;

	SPV_LIST_FOREACH(tools, tool) {
		const sp_val *function = spv_get(tool, "function");

		if (sp_streq(spv_get_str(function, "name"), name))
			return function;
	}

	return NULL;
}

/**
 * @brief Adds a text to the messages, in the last one when the role is the same.
 *
 * @param out   The messages.
 * @param role  "user" or "assistant".
 * @param text  The text; empty adds nothing.
 */

static void add_text(sp_val *out, const char *role, const char *text)
{
	sp_val *last = spv_len(out) ? spv_at(out, -1) : NULL;

	if (sp_empty(text))
		return;

	if (last && sp_streq(spv_get_str(last, "role"), role)) {
		spv_set_str(last, "content", sp_cat(spv_get_str(last, "content"), "\n\n", text, NULL));

		return;
	}

	if (!last && sp_streq(role, "assistant"))
		spv_append(out, spv_dict_of("role", spv_str("user"), "content", spv_str(EARLIER), NULL));

	spv_append(out, spv_dict_of("role", spv_str(role), "content", spv_str(text), NULL));
}

/**
 * @brief Writes the calls of an assistant message after its text.
 *
 * @param text   Receives the calls.
 * @param calls  The "tool_calls" of the message; NULL for none.
 * @return NULL, or why a call cannot be written.
 */

static const char *write_calls(Buf *text, const sp_val *calls)
{
	const sp_val *call;

	SPV_LIST_FOREACH(calls, call) {
		const sp_val *function = spv_get(call, "function");
		const char *name = spv_get_str(function, "name");
		const char *raw = spv_get_str(function, "arguments");
		const sp_val *value;
		sp_val *arguments;
		const char *key;

		arguments = sp_json_loads(sp_empty(raw) ? "{}" : raw);
		sp_err_clear();

		if (sp_empty(name) || !spv_is_dict(arguments))
			return "a tool call of the history has no name or no JSON object";

		text->addf("%s" CALL_OPEN "\n" FUNCTION_OPEN "%s>\n", text->len ? "\n\n" : "", name);

		SPV_DICT_FOREACH(arguments, key, value) {
			text->addf(PARAMETER_OPEN "%s>\n", key);
			text->add(spv_is_str(value) ? spv_as_str(value) :
						      sp_json_dumps_ex(value, SP_JSON_UNICODE, -1));
			text->add("\n" PARAMETER_CLOSE "\n");
		}

		text->add(FUNCTION_CLOSE "\n" CALL_CLOSE);
	}

	return NULL;
}

/**
 * @brief Writes the tools and the system messages as one system text.
 *
 * @param parts  The system texts, in order.
 * @param tools  List of OpenAI tool declarations; NULL or empty for none.
 * @return The text; "" when there is nothing to say.
 */

static const char *system_text(const Strv *parts, const sp_val *tools)
{
	const char *system = sp_join("\n\n", parts);
	Buf *text = Buf::create();
	const sp_val *tool;

	if (!spv_len(tools))
		return system;

	text->add(tools_head);

	SPV_LIST_FOREACH(tools, tool) {
		text->add("\n");
		text->add(sp_json_dumps_ex(tool, SP_JSON_UNICODE | SP_JSON_COMPACT, -1));
	}

	text->add(tools_tail);

	if (!sp_empty(system)) {
		text->add("\n\n");
		text->add(system);
	}

	return text->str();
}

/**
 * @brief Tells whether every field of a message is one this module writes.
 *
 * @param message  The message.
 * @return false when a field would be lost.
 */

static bool known_fields(const sp_val *message)
{
	const Strv *known = Strv::of("role", "content", "tool_calls", "tool_call_id", "name", NULL);
	const sp_val *value;
	const char *key;

	SPV_DICT_FOREACH(message, key, value) {
		if (!known->contains(key) && spv_truthy(value))
			return false;
	}

	return true;
}

const char *snr_tools_lower(const sp_val *messages, const sp_val *tools, sp_val **lowered)
{
	Strv *system = Strv::create();
	sp_val *out = spv_list();
	const sp_val *message;
	const char *text;

	SPV_LIST_FOREACH(messages, message) {
		const char *role = sp_or(spv_get_str(message, "role"), "");
		const sp_val *content = spv_get(message, "content");
		const sp_val *calls = spv_get(message, "tool_calls");

		if ((content && !spv_is_none(content) && !spv_is_str(content)) || !known_fields(message))
			return "an SNR conversation takes one text in each message";

		text = spv_str_or(content, "");

		if (sp_streq(role, "assistant")) {
			Buf *answer = Buf::create();
			const char *error;

			answer->add(text);
			error = write_calls(answer, calls);

			if (error)
				return error;

			add_text(out, role, answer->str());
		} else if (spv_truthy(calls)) {
			return "only an assistant message can hold tool calls";
		} else if (sp_streq(role, "system") && !spv_len(out)) {
			if (!sp_empty(text))
				system->push(text);
		} else if (sp_streq(role, "system") || sp_streq(role, "user")) {
			add_text(out, "user", text);
		} else if (sp_streq(role, "tool")) {
			add_text(out, "user", sp_cat("<tool_response>\n", text, "\n</tool_response>", NULL));
		} else {
			return "an SNR conversation takes system, user, assistant and tool messages";
		}
	}

	text = system_text(system, tools);

	if (!sp_empty(text)) {
		sp_val *first = spv_list_of(1, spv_dict_of("role", spv_str("system"), "content",
							   spv_str(text), NULL));

		spv_extend(first, out);
		out = first;
	}

	*lowered = out;

	return NULL;
}

/**
 * @brief Skips blanks, then an expected text.
 *
 * @param at        The position; moved after the text when it is there.
 * @param expected  The text.
 * @return false when something else comes.
 */

static bool skip(const char **at, const char *expected)
{
	const char *p = *at + strspn(*at, " \t\r\n");

	if (!sp_startswith(p, expected))
		return false;

	*at = p + strlen(expected);

	return true;
}

/**
 * @brief Reads the name that ends an opening tag.
 *
 * @param at  The position; moved after the '>'.
 * @return The name, or NULL.
 */

static const char *tag_name(const char **at)
{
	size_t len = strcspn(*at, "<>\n");
	const char *name;

	if (!len || (*at)[len] != '>')
		return NULL;

	name = sp_strndup(*at, len);
	*at += len + 1;

	return name;
}

/**
 * @brief Reads a parameter's text, up to the tag that really closes it.
 *
 * The text may itself hold a closing tag, for example when it is source code:
 * the one that counts is followed by another parameter or by the end of the
 * function.
 *
 * @param at  The position; moved after the closing tag.
 * @return The text without the line break on each side, or NULL.
 */

static const char *parameter_text(const char **at)
{
	const char *start = *at;
	const char *end = start;

	while ((end = strstr(end, PARAMETER_CLOSE))) {
		const char *after = end + strlen(PARAMETER_CLOSE);
		const char *next = after;

		if (skip(&next, PARAMETER_OPEN) || skip(&next, FUNCTION_CLOSE))
			break;

		end = after;
	}

	if (!end)
		return NULL;

	*at = end + strlen(PARAMETER_CLOSE);

	if (start < end && *start == '\n')
		start++;

	if (start < end && end[-1] == '\n')
		end--;

	return sp_strndup(start, (size_t)(end - start));
}

/**
 * @brief Gives a parameter the type its schema states.
 *
 * A text that is not of that type stays a text: the harness checks the
 * arguments and tells the model.
 *
 * @param function  The declaration of the tool.
 * @param name      Name of the parameter.
 * @param text      Its text.
 * @return The value.
 */

static sp_val *typed(const sp_val *function, const char *name, const char *text)
{
	const sp_val *properties = spv_get(spv_get(function, "parameters"), "properties");
	const char *type = spv_get_str(spv_get(properties, name), "type");
	sp_val *value;

	if (!type || sp_streq(type, "string"))
		return spv_str(text);

	value = sp_json_loads(text);

	if (sp_err()) {
		sp_err_clear();

		return spv_str(text);
	}

	return value;
}

/**
 * @brief Reads one call, after its opening tag.
 *
 * @param at     The position; moved after the closing tag.
 * @param tools  The tools offered.
 * @param calls  Receives the call.
 * @return NULL, or why it is refused.
 */

static const char *read_call(const char **at, const sp_val *tools, sp_val *calls)
{
	static const char malformed[] = "SNR wrote a malformed tool call";
	static int64_t count;
	sp_val *arguments = spv_dict();
	const sp_val *function;
	const char *name;

	if (!skip(at, FUNCTION_OPEN))
		return malformed;

	name = tag_name(at);

	if (!name)
		return malformed;

	function = declaration(tools, name);

	if (!function)
		return "SNR called a tool that was not offered";

	while (skip(at, PARAMETER_OPEN)) {
		const char *key = tag_name(at);
		const char *text = key ? parameter_text(at) : NULL;

		if (!text || spv_has(arguments, key))
			return malformed;

		spv_set(arguments, key, typed(function, key, text));
	}

	if (!skip(at, FUNCTION_CLOSE) || !skip(at, CALL_CLOSE))
		return malformed;

	/* The harness pairs results with calls over the whole session. */

	spv_append(calls, spv_dict_of("id", spv_str(sp_fmt("snr_call_%lld", (long long)++count)), "name",
				      spv_str(name), "arguments",
				      spv_str(sp_json_dumps_ex(arguments, SP_JSON_UNICODE, -1)), NULL));

	return NULL;
}

const char *snr_tools_parse(const char *text, const sp_val *tools, const char **answer,
			    sp_val **calls)
{
	const char *at = strstr(text, CALL_OPEN);
	sp_val *found = spv_list();
	const char *error;

	*answer = text;
	*calls = spv_list();

	if (!at)
		return NULL;

	*answer = sp_rstrip(sp_strndup(text, (size_t)(at - text)));

	while (skip(&at, CALL_OPEN)) {
		error = read_call(&at, tools, found);

		if (error)
			return error;
	}

	/* What follows a call is often an invented result: nothing is run then. */

	if (at[strspn(at, " \t\r\n")])
		return "SNR wrote text after a tool call";

	*calls = found;

	return NULL;
}
