/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Chat template of the client package, run by the Jinja engine of the qwen4exp llama.cpp tree. */

#include <client/snr/conversation.h>

#include <chat.h>
#include <chat-auto-parser.h>

#include <exception>

namespace snr::conversation {

/** @brief One message, checked. */

struct Message {
	std::string role;
	std::string content;
};

/** @brief A control token and the text that stands for it in a template. */

struct Control {
	int32_t token;
	std::string text;
};

/** @brief Reads one message. @return false if it is not exactly a role and a text. */

static bool read_message(const common_json &item, Message *message)
{
	if (!item.is_object() || item.size() != 2 || !item.contains("role") ||
	    !item.contains("content") || !item.at("role").is_string() ||
	    !item.at("content").is_string())
		return false;

	message->role = item.at("role").get<std::string>();
	message->content = item.at("content").get<std::string>();

	return message->content.find('\0') == std::string::npos;
}

/**
 * @brief Reads the conversation and checks the order of its roles.
 * @return 0, or -1 with pending error.
 * @exception ValueError if it is invalid.
 */

static int read_messages(const std::string &json, std::vector<Message> *messages)
{
	const common_json root = common_json::parse_no_throw(json);
	const char *expected;
	size_t first, i;

	if (root.is_discarded() || !root.is_object() || root.size() != 2 ||
	    !root.contains("version") || !root.at("version").is_number_integer() ||
	    root.at("version").get<int>() != 1 || !root.contains("messages") ||
	    !root.at("messages").is_array())
		return SP_RAISE_INT(&ValueError, "the conversation is not a version 1 JSON object");

	const common_json &list = root.at("messages");

	for (i = 0; i < list.size(); i++)
		if (!read_message(list.at(i), &messages->emplace_back()))
			return SP_RAISE_INT(&ValueError, "message %zu is not a role and a text", i);

	first = !messages->empty() && messages->front().role == "system" ? 1 : 0;
	for (i = first; i < messages->size(); i++) {
		expected = (i - first) % 2 ? "assistant" : "user";
		if ((*messages)[i].role != expected)
			return SP_RAISE_INT(&ValueError, "message %zu must have the role %s", i, expected);
	}
	if ((messages->size() - first) % 2 == 0)
		return SP_RAISE_INT(&ValueError, "the conversation must end with a user message");

	return 0;
}

/**
 * @brief Reads the structured local chat envelope, without lowering tool roles.
 */
static int read_native(const common_json &root, common_json *messages, common_json *tools)
{
	if (root.size() != 3 || !root.contains("messages") || !root.at("messages").is_array() ||
	    !root.contains("tools") || !root.at("tools").is_array())
		return SP_RAISE_INT(&ValueError, "invalid version 2 SNR conversation");

	*messages = root.at("messages");
	*tools = root.at("tools");
	if (messages->empty())
		return SP_RAISE_INT(&ValueError, "empty SNR conversation");

	for (const auto &item : *messages) {
		if (!item.is_object() || !item.contains("role") || !item.at("role").is_string() ||
		    !item.contains("content") || !item.at("content").is_string() ||
		    item.at("content").get<std::string>().find('\0') != std::string::npos)
			return SP_RAISE_INT(&ValueError, "invalid native SNR message");
		const auto role = item.at("role").get<std::string>();

		if (role != "system" && role != "developer" && role != "user" &&
		    role != "assistant" && role != "tool")
			return SP_RAISE_INT(&ValueError, "invalid native SNR role");
		if (item.contains("tool_calls") && !item.at("tool_calls").empty()) {
			if (role != "assistant" || !item.at("tool_calls").is_array())
				return SP_RAISE_INT(&ValueError, "invalid native SNR tool calls");
			for (const auto &call : item.at("tool_calls")) {
				if (!call.is_object() || !call.contains("function") ||
				    !call.at("function").is_object())
					return SP_RAISE_INT(&ValueError, "invalid native SNR function");
				const auto &function = call.at("function");

				if (!function.contains("name") || !function.at("name").is_string() ||
				    !function.contains("arguments") || !function.at("arguments").is_object())
					return SP_RAISE_INT(&ValueError, "invalid native SNR function arguments");
			}
		}
	}

	const auto last = messages->back().at("role").get<std::string>();
	if (last != "user" && last != "tool")
		return SP_RAISE_INT(&ValueError, "the conversation must end with a user or tool message");

	return 0;
}

/** @brief Gives the text of a token, empty if the vocabulary has no such token. */

static std::string token_text(const llama_vocab *vocab, llama_token token)
{
	return token == LLAMA_TOKEN_NULL ? "" : llama_vocab_get_text(vocab, token);
}

/**
 * @brief Renders the messages, up to the start of the answer.
 * @return 0, or -1 with pending error.
 * @exception ValueError if the template cannot render them. The library throws on its own errors.
 */

static int render(const text::TextModel &model, const common_json &messages,
		  const common_json &tools, common_chat_prompt *prompt)
{
	const llama_vocab *vocab = model.vocab();
	autoparser::generation_params params;
	std::string source, fixed;

	if (model.string("tokenizer.chat_template", &source) < 0)
		return -1;

	const common_chat_template chat_template(source, token_text(vocab, llama_vocab_bos(vocab)),
						 token_text(vocab, llama_vocab_eos(vocab)));

	if (messages.front().at("role") == "system" && !chat_template.original_caps().supports_system_role)
		return SP_RAISE_INT(&ValueError, "the chat template of the model takes no system message");

	if (!tools.empty() && !chat_template.original_caps().supports_tools)
		return SP_RAISE_INT(&ValueError, "the chat template of the model takes no tools");

	params.messages = messages;
	params.tools = tools;
	params.add_generation_prompt = true;
	params.enable_thinking = false;
	*prompt = common_chat_template_direct_apply(chat_template, params);

	/* An open reasoning section would be shown as the answer, and fill the context. */

	for (const common_chat_prompt_part &part : prompt->parts)
		if (!part.is_input())
			fixed += part.text;

	const size_t opened = fixed.rfind("<think>");
	const size_t closed = fixed.rfind("</think>");

	if (opened != std::string::npos && (closed == std::string::npos || closed < opened))
		return SP_RAISE_INT(&ValueError, "the chat template of the model cannot turn thinking off");

	return 0;
}

/** @brief Lists the control tokens of the vocabulary. */

static std::vector<Control> control_tokens(const llama_vocab *vocab)
{
	const int32_t count = llama_vocab_n_tokens(vocab);
	std::vector<Control> controls;
	std::string text;
	int32_t token;

	for (token = 0; token < count; token++) {
		if (!(llama_vocab_get_attr(vocab, token) & LLAMA_TOKEN_ATTR_CONTROL))
			continue;
		text = llama_vocab_get_text(vocab, token);
		if (!text.empty())
			controls.push_back({token, text});
	}

	return controls;
}

/** @brief Finds the first control token from a place, the longest one there. @return NULL if none. */

static const Control *next_control(const std::vector<Control> &controls, const std::string &text,
				   size_t from, size_t *place)
{
	const Control *found = NULL;
	size_t at;

	for (const Control &control : controls) {
		at = text.find(control.text, from);
		if (at == std::string::npos)
			continue;
		if (!found || at < *place ||
		    (at == *place && control.text.size() > found->text.size())) {
			found = &control;
			*place = at;
		}
	}

	return found;
}

/** @brief Tokenizes the pending ordinary text, and empties it. @return 0, or -1 with pending error. */

static int flush(const text::TextModel &model, std::string *pending, std::vector<int32_t> *tokens)
{
	std::vector<int32_t> part;

	if (pending->empty())
		return 0;
	if (model.tokenize(*pending, false, false, &part) < 0)
		return -1;

	tokens->insert(tokens->end(), part.begin(), part.end());
	pending->clear();

	return 0;
}

/** @brief Tokenizes a rendered prompt. @return 0, or -1 with pending error. */

static int tokenize_prompt(const text::TextModel &model, const common_chat_prompt &prompt,
			   std::vector<int32_t> *tokens)
{
	const llama_vocab *vocab = model.vocab();
	const std::vector<Control> controls = control_tokens(vocab);
	const llama_token bos = llama_vocab_bos(vocab);
	std::string pending, fixed;
	const Control *control;
	size_t i, from, place = 0;

	for (i = 0; i < prompt.parts.size(); i++) {
		if (prompt.parts[i].is_input()) {
			pending += prompt.parts[i].text;
			continue;
		}

		/* The engine may split the text of the template inside the name of a token. */

		fixed += prompt.parts[i].text;
		if (i + 1 < prompt.parts.size() && !prompt.parts[i + 1].is_input())
			continue;

		from = 0;
		while ((control = next_control(controls, fixed, from, &place))) {
			pending.append(fixed, from, place - from);
			if (flush(model, &pending, tokens) < 0)
				return -1;
			tokens->push_back(control->token);
			from = place + control->text.size();
		}
		pending.append(fixed, from, std::string::npos);
		fixed.clear();
	}
	if (flush(model, &pending, tokens) < 0)
		return -1;

	if (llama_vocab_get_add_bos(vocab) && bos != LLAMA_TOKEN_NULL &&
	    (tokens->empty() || tokens->front() != bos))
		tokens->insert(tokens->begin(), bos);

	return 0;
}

int tokenize(const text::TextModel &model, const std::string &json, std::vector<int32_t> *tokens,
	     Boundaries *boundaries)
{
	std::vector<Message> messages;
	common_json native = common_json::array(), tools = common_json::array();
	common_chat_prompt prompt;

	tokens->clear();

	/* The message of an exception may quote the template or the conversation: it is dropped. */

	try {
		const common_json root = common_json::parse_no_throw(json);

		if (root.is_object() && root.contains("version") && root.at("version") == 2) {
			if (read_native(root, &native, &tools) < 0)
				return -1;
		} else {
			if (read_messages(json, &messages) < 0)
				return -1;
			for (const Message &message : messages)
				native.push_back({{"role", message.role}, {"content", message.content}});
		}
		if (render(model, native, tools, &prompt) < 0 ||
		    tokenize_prompt(model, prompt, tokens) < 0)
			return -1;
		if (boundaries)
			*boundaries = {};
		if (boundaries && !tools.empty() && native.front().at("role") == "system") {
			const auto system = native.front().at("content").get<std::string>();

			/* Re-render with a different tail to locate the exact token boundary
			 * even when the template prepends tools or merges adjacent bytes. */

			auto locate = [&](std::initializer_list<const char *> markers, size_t *length) {
				size_t cut = system.size();
				common_chat_prompt alternative;
				std::vector<int32_t> candidate;

				for (const char *marker : markers)
					cut = std::min(cut, system.find(marker));
				if (cut == system.size())
					return 0;
				native.front()["content"] = system.substr(0, cut) + "X";
				if (render(model, native, tools, &alternative) < 0 ||
				    tokenize_prompt(model, alternative, &candidate) < 0)
					return -1;
				while (*length < tokens->size() && *length < candidate.size() &&
				       (*tokens)[*length] == candidate[*length])
					++*length;
				return 0;
			};

			if (locate({"\n\n# Project Context\n"}, &boundaries->shared) < 0 ||
			    locate({"\n\nWorkspace (snapshot at session start",
				    "\n\n# Experimental reasoning\n",
				    "\n\n# Retrieved project evidence\n",
				    "\n\n# Current operator objective\n"}, &boundaries->stable) < 0)
				return -1;
		}
	} catch (const std::exception &) {
		return SP_RAISE_INT(&ValueError, "the chat template of the model cannot render this "
				    "conversation");
	}

	return 0;
}

}
