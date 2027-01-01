/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Native chat messages and Qwen tool-call parsing for SNR.
 */

#include <client/models/snr_tools.h>

#include <string.h>

#define CALL_OPEN "<tool_call>"
#define CALL_CLOSE "</tool_call>"
#define FUNCTION_OPEN "<function="
#define FUNCTION_CLOSE "</function>"
#define PARAMETER_OPEN "<parameter="
#define PARAMETER_CLOSE "</parameter>"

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
 * @brief Preserves the native chat roles and converts historical arguments to
 *        objects, as required by the model's own Jinja template.
 *
 * No tool schema or result is embedded into user or system prose. All fields
 * remain local to the client, including identifiers used to order results.
 */
const char *snr_tools_prepare(const sp_val *messages, sp_val **prepared)
{
	sp_val *out = spv_list();
	const sp_val *message;

	if (!spv_is_list(messages))
		return "an SNR conversation takes a list of messages";

	SPV_LIST_FOREACH(messages, message) {
		const char *role = sp_or(spv_get_str(message, "role"), "");
		const sp_val *content = spv_get(message, "content");
		const sp_val *calls = spv_get(message, "tool_calls");
		const sp_val *call, *value;
		const char *key;
		sp_val *item;

		if (!spv_is_dict(message) ||
		    (content && !spv_is_none(content) && !spv_is_str(content)))
			return "an SNR conversation takes one text in each message";
		if (!sp_streq(role, "system") && !sp_streq(role, "developer") &&
		    !sp_streq(role, "user") && !sp_streq(role, "assistant") &&
		    !sp_streq(role, "tool"))
			return "an SNR conversation has an unknown role";

		SPV_DICT_FOREACH(message, key, value) {
			if (!sp_streq(key, "role") && !sp_streq(key, "content") &&
			    !sp_streq(key, "tool_calls") && !sp_streq(key, "tool_call_id") &&
			    !sp_streq(key, "name") && spv_truthy(value))
				return "an SNR conversation has an unsupported message field";
		}

		item = spv_copy(message);
		spv_set_str(item, "content", spv_str_or(content, ""));
		if (spv_truthy(calls)) {
			sp_val *native = spv_list();

			if (!sp_streq(role, "assistant") || !spv_is_list(calls))
				return "only an assistant message can hold tool calls";

			SPV_LIST_FOREACH(calls, call) {
				sp_val *copy = spv_copy(call);
				sp_val *function = spv_get(copy, "function");
				const sp_val *raw = spv_get(function, "arguments");
				sp_val *args = spv_is_dict(raw) ? spv_copy(raw) :
					spv_is_str(raw) ? sp_json_loads(spv_as_str(raw)) : NULL;

				sp_err_clear();
				if (sp_empty(spv_get_str(function, "name")) || !spv_is_dict(args))
					return "a tool call of the history has no name or no JSON object";
				spv_set(function, "arguments", args);
				spv_append(native, copy);
			}
			spv_set(item, "tool_calls", native);
		}
		spv_append(out, item);
	}

	*prepared = out;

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
