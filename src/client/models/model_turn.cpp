/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Canonical conversation and model turn types.
 *
 * Shared conversation, structured tool calls and measurements used by native SNR.
 */

#include <client/models/model_inference.h>

#include <math.h>

#include <common/sp_fs.h>
#include <common/sp_hash.h>
#include <common/sp_re.h>
#include <common/sp_time.h>

SP_EXC_DEFINE(ModelInferenceConfigurationError, RuntimeError);

static const char *const stop_reason_values[] = {
	"end_turn", /* STOP_REASON_END_TURN */
	"tool_use", /* STOP_REASON_TOOL_USE */
	"max_tokens", /* STOP_REASON_MAX_TOKENS */
	"refusal", /* STOP_REASON_REFUSAL */
	"error", /* STOP_REASON_ERROR */
	"other", /* STOP_REASON_OTHER */
};
static_assert(STOP_REASON_END_TURN == 0 && STOP_REASON_TOOL_USE == 1 &&
	      STOP_REASON_MAX_TOKENS == 2 && STOP_REASON_REFUSAL == 3 && STOP_REASON_ERROR == 4 &&
	      STOP_REASON_OTHER == 5,
	      "the table follows the order of its enum");

/**
 * @brief The text value of a stop reason, as stored in transcripts.
 *
 * @param reason  The stop reason.
 * @return The value, e.g. "end_turn".
 */

const char *stop_reason_str(enum stop_reason reason)
{
	if ((size_t)reason >= SP_ARRAY_LEN(stop_reason_values))
		return "other";

	return stop_reason_values[reason];
}

/**
 * @brief Reads a stop reason from its text value.
 *
 * @param value  The text value; NULL matches nothing.
 * @param out    Receives the stop reason on success.
 * @return false when value names no stop reason.
 */

bool stop_reason_parse(const char *value, enum stop_reason *out)
{
	size_t i;

	if (!value)
		return false;

	for (i = 0; i < SP_ARRAY_LEN(stop_reason_values); i++) {
		if (sp_streq(value, stop_reason_values[i])) {
			if (out)
				*out = (enum stop_reason)i;

			return true;
		}
	}

	return false;
}

/**
 * @brief Builds a tool call.
 *
 * @param id         Identifier of the call in the model's message.
 * @param name       Canonical tool name.
 * @param arguments  Dict of arguments; kept, not copied.
 * @return The tool call.
 */

ModelToolCall *ModelToolCall::create(const char *id, const char *name, sp_val *arguments)
{
	ModelToolCall *self = SP_NEW(ModelToolCall);

	self->id = id;
	self->name = name;
	self->arguments = arguments;

	return self;
}

/**
 * @brief Builds a model turn.
 *
 * @param text         The model's text; NULL is stored as "".
 * @param tool_calls   Vector of ModelToolCall *; NULL for none.
 * @param stop_reason  Why the turn ended.
 * @param usage        Dict of token counts, or NULL.
 * @param error        Error text, or NULL.
 * @return The turn.
 */

ModelTurn *ModelTurn::create(const char *text, Vec *tool_calls,
				     enum stop_reason stop_reason, sp_val *usage, const char *error)
{
	ModelTurn *self = SP_NEW(ModelTurn);

	self->text = text ? text : "";
	self->tool_calls = tool_calls ? tool_calls : Vec::create();
	self->stop_reason = stop_reason;
	self->usage = usage;
	self->error = error;

	return self;
}

/**
 * @brief Builds a tool definition.
 *
 * @param name          Canonical tool name.
 * @param description   What the tool does, for the model.
 * @param input_schema  JSON Schema dict; kept, not copied.
 * @return The definition.
 */

ToolDefinition *ToolDefinition::create(const char *name, const char *description,
					       sp_val *input_schema)
{
	ToolDefinition *self = SP_NEW(ToolDefinition);

	self->name = name;
	self->description = description;
	self->input_schema = input_schema;

	return self;
}

/**
 * @brief Builds a text block.
 *
 * @param text  The text; NULL is stored as "".
 * @return The block.
 */

TextBlock *TextBlock::create(const char *text)
{
	TextBlock *self = SP_NEW(TextBlock);

	self->kind = CONTENT_BLOCK_TEXT;
	self->text = text ? text : "";

	return self;
}

/**
 * @brief Builds a tool-use block.
 *
 * @param id         Identifier of the call.
 * @param name       Canonical tool name.
 * @param arguments  Dict of arguments; kept, not copied.
 * @return The block.
 */

ToolUseBlock *ToolUseBlock::create(const char *id, const char *name, sp_val *arguments)
{
	ToolUseBlock *self = SP_NEW(ToolUseBlock);

	self->kind = CONTENT_BLOCK_TOOL_USE;
	self->id = id;
	self->name = name;
	self->arguments = arguments;

	return self;
}

/**
 * @brief Builds a tool-result block.
 *
 * @param tool_call_id  Identifier of the call this answers.
 * @param content       The result as the model reads it.
 * @param is_error      Whether the tool failed.
 * @return The block.
 */

ToolResultBlock *ToolResultBlock::create(const char *tool_call_id, const char *content,
						  bool is_error)
{
	ToolResultBlock *self = SP_NEW(ToolResultBlock);

	self->kind = CONTENT_BLOCK_TOOL_RESULT;
	self->tool_call_id = tool_call_id;
	self->content = content;
	self->is_error = is_error;

	return self;
}

/**
 * @brief Whether a message's content holds a block of the given kind.
 *
 * @param content  Vector of ContentBlock *.
 * @param kind     The kind looked for.
 * @return true when one block has that kind.
 */

static bool has_block(const Vec *content, enum content_block_kind kind)
{
	size_t i;

	for (i = 0; i < content->len; i++) {
		if (SP_VEC_AT(ContentBlock, content, i)->kind == kind)
			return true;
	}

	return false;
}

/**
 * @brief Builds a message from a vector of blocks.
 *
 * @param role         "user" or "assistant".
 * @param content      Vector of content blocks; kept, not copied. NULL for none.
 * @param authored_by  "operator" or "harness"; NULL stands for "operator".
 * @return The message; NULL with a pending error.
 * @exception ValueError when an assistant message contains a tool result or
 *            a user message a tool call.
 */

ConversationMessage *ConversationMessage::create(const char *role, Vec *content,
							 const char *authored_by)
{
	ConversationMessage *self = SP_NEW(ConversationMessage);

	self->role = role;
	self->content = content ? content : Vec::create();
	self->authored_by = authored_by ? authored_by : "operator";

	if (sp_streq(role, "assistant") && has_block(self->content, CONTENT_BLOCK_TOOL_RESULT))
		return static_cast<ConversationMessage*>(sp_raise(&ValueError, "assistant messages cannot contain tool results"));

	if (sp_streq(role, "user") && has_block(self->content, CONTENT_BLOCK_TOOL_USE))
		return static_cast<ConversationMessage*>(sp_raise(&ValueError, "user messages cannot contain tool calls"));

	return self;
}

/**
 * @brief Builds a message from the blocks given as arguments.
 *
 * @param role         "user" or "assistant".
 * @param authored_by  "operator" or "harness"; NULL stands for "operator".
 * @param ...          The content blocks, in order, ended by NULL.
 * @return The message; NULL with a pending error.
 * @exception ValueError as ConversationMessage::create().
 */

ConversationMessage *ConversationMessage::of(const char *role, const char *authored_by, ...)
{
	Vec *content = Vec::create();
	void *block;
	va_list ap;

	va_start(ap, authored_by);

	while ((block = va_arg(ap, void *)))
		content->push(block);

	va_end(ap);

	return ConversationMessage::create(role, content, authored_by);
}

/**
 * @brief Completes one call on the caller's own OpenAI-format history.
 *
 * @param messages      List of message dicts ("role", "content", "tool_calls",
 *                      "tool_call_id").
 * @param tools         List of OpenAI tool declarations; NULL or empty for none.
 * @param max_tokens    Reply cap of this call.
 * @param on_token      Liveness tick; may be NULL.
 * @param on_token_ctx  Context of on_token.
 * @param stop          Polled at each chunk; may be NULL. Pass it only to a
 *                      backend whose "streams_cancellably" attribute is true.
 * @param stop_ctx      Context of stop.
 * @return The raw turn, with its error set when the call failed; NULL with
 *         a pending error.
 * @exception AttributeError when the backend has no complete_messages entry.
 */


/**
 * @brief The name of the model the backend serves.
 *
 * @return The name, or NULL when the provider could not be asked.
 */


/**
 * @brief Reads an attribute of the backend, such as "model" or "max_tokens".
 *
 * @param name  The attribute.
 * @return NULL: the backend exposes no attribute unless it says otherwise.
 */


/**
 * @brief Reads an attribute of the backend by name, absent ones as None.
 *
 * The two backends of this module answer "model" (str), "max_tokens" (int),
 * "thinking_label" (str) and "client" (a pointer value tagged "openai_client"
 * or "anthropic_client"); the OpenAI-compatible one also "temperature"
 * (float), "streams_cancellably" (true) and "thinking" (a pointer value
 * tagged "thinking_policy"). Other backends document their own.
 *
 * @param self  The backend; NULL reads as a backend without attributes.
 * @param name  The attribute name.
 * @return The value, or NULL when the backend has no such attribute.
 */

sp_val *ModelInference::get_attr(const ModelInference *self, const char *name)
{
	if (!self)
		return NULL;

	return const_cast<ModelInference *>(self)->attr(name);
}

/*
 * A tool call the model WROTE instead of making: Qwen's XML form, with or
 * without its <tool_call> wrapper, or a bare {"name": ..., "arguments": ...}.
 * It is text and stays text. Only a call the API returns as a structured
 * tool call can run; recovering these into calls executed searches on a turn
 * that had been offered no tools at all, round after round.
 */

static const char written_call_re[] =
	"<tool_call>|<function=[\\w.]+>|\\{\\s*\"name\"\\s*:\\s*\"[\\w.]+\"\\s*,\\s*\"arguments\"\\s*:";

/**
 * @brief Does this model text imitate a tool call?
 *
 * Recognises a call the model wrote instead of making: Qwen's XML form, with
 * or without its tool_call wrapper, or a bare {"name": ..., "arguments": ...}.
 * Such text stays text: only a call the API returns as structured can run.
 *
 * @param text  The model's text; NULL reads as "".
 * @return true when the text contains a written call.
 */

bool ModelInference::textual_tool_call(const char *text)
{
	static Re *re;

	if (!re)
		re = Re::compile(written_call_re, 0);

	return re->search(text ? text : "") != NULL;
}

/**
 * @brief Builds a raw turn.
 *
 * @param text           The answer's text; NULL is stored as "".
 * @param calls          List of call dicts; NULL is stored as an empty list.
 * @param finish_reason  The wire's finish reason, or NULL.
 * @param reasoning      Reasoning text; NULL is stored as "".
 * @param usage          Dict of token counts, or NULL.
 * @param error          Error text, or NULL.
 * @param metrics        Dict of measurements, or NULL.
 * @return The turn.
 */

RawTurn *RawTurn::create(const char *text, sp_val *calls, const char *finish_reason,
				 const char *reasoning, sp_val *usage, const char *error,
				 sp_val *metrics)
{
	RawTurn *self = SP_NEW(RawTurn);

	self->text = text ? text : "";
	self->calls = calls ? calls : spv_list();
	self->finish_reason = finish_reason;
	self->reasoning = reasoning ? reasoning : "";
	self->usage = usage;
	self->error = error;
	self->metrics = metrics;

	return self;
}

/**
 * @brief The names one call is measured by, in order.
 *
 * A value the server did not report stays None in the metrics and is named
 * in their "unavailable" list: nothing is estimated.
 *
 * @return A shared vector the caller must not modify: ttft_ms, prompt_tokens,
 *         cached_prompt_tokens, prefill_tokens, prefill_ms, generation_ms,
 *         prompt_tokens_per_s, generation_tokens_per_s, generated_tokens,
 *         reasoning_tokens, answer_tokens, tool_call_tokens.
 */

const Strv *ModelInference::call_metrics()
{
	static Strv *names;

	if (!names)
		names = Strv::of("ttft_ms", "prompt_tokens", "cached_prompt_tokens",
				   "prefill_tokens", "prefill_ms", "generation_ms",
				   "prompt_tokens_per_s", "generation_tokens_per_s",
				   "generated_tokens", "reasoning_tokens", "answer_tokens",
				   "tool_call_tokens", NULL);

	return names;
}
