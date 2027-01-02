/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Native SNR inference and canonical SPEARKA model turns.
 *
 * Native inference owns the local SNR session and translates the canonical
 * conversation. Tool execution, RAG and workspace control remain separate.
 */

#ifndef MODELS_MODEL_INFERENCE_H
#define MODELS_MODEL_INFERENCE_H

#include <common/sp.h>

class ContentBlock;
class ConversationMessage;
class ModelInference;
class Popen;
class ModelToolCall;
class ModelTurn;
class RawTurn;
class TextBlock;
class ThinkingPolicy;
class ToolDefinition;
class ToolResultBlock;
class ToolUseBlock;

/**
 * @brief Called each time the provider delivers a piece of output.
 *
 * Carries no data: it is a liveness tick for spinners and watchdogs. It may
 * leave an error pending, which aborts the call and propagates.
 *
 * @param ctx  The caller's context.
 */

typedef void (*model_inference_token_fn)(void *ctx);

/**
 * @brief Polled while a reply streams: should the call be abandoned?
 *
 * @param ctx  The caller's context.
 * @return true to close the stream and return what was received.
 */

typedef bool (*model_inference_stop_fn)(void *ctx);

/**
 * @brief Waits between two attempts of a call.
 *
 * @param ctx      The caller's context.
 * @param seconds  How long to wait.
 */

typedef void (*model_inference_sleep_fn)(void *ctx, double seconds);

/**
 * @brief A provider cannot be used before a local configuration prerequisite.
 *
 * Derives from RuntimeError.
 */

SP_EXC_DECLARE(ModelInferenceConfigurationError);

/**
 * @brief Why a model turn ended, in provider-neutral terms.
 */

enum stop_reason {
	STOP_REASON_END_TURN,   /**< "end_turn" */
	STOP_REASON_TOOL_USE,   /**< "tool_use" */
	STOP_REASON_MAX_TOKENS, /**< "max_tokens" */
	STOP_REASON_REFUSAL,    /**< "refusal" */
	STOP_REASON_ERROR,      /**< "error" */
	STOP_REASON_OTHER,      /**< "other" */
};

/**
 * @brief The text value of a stop reason, as stored in transcripts.
 *
 * @param reason  The stop reason.
 * @return The value, e.g. "end_turn".
 */

const char *stop_reason_str(enum stop_reason reason);

/**
 * @brief Reads a stop reason from its text value.
 *
 * @param value  The text value; NULL matches nothing.
 * @param out    Receives the stop reason on success.
 * @return false when value names no stop reason.
 */

bool stop_reason_parse(const char *value, enum stop_reason *out);

/**
 * @brief One tool call of a model turn, with its arguments decoded.
 */

class ModelToolCall {
public:
	const char *id;
	const char *name;
	sp_val *arguments; /**< Dict of the call's arguments. */

	/**
	 * @brief Builds a tool call.
	 *
	 * @param id         Identifier of the call in the model's message.
	 * @param name       Canonical tool name.
	 * @param arguments  Dict of arguments; kept, not copied.
	 * @return The tool call.
	 */

	static ModelToolCall *create(const char *id, const char *name, sp_val *arguments);
};

/**
 * @brief One completed model turn in canonical form.
 */

class ModelTurn {
public:
	const char *text;
	Vec *tool_calls; /**< Of ModelToolCall *; never NULL. */
	enum stop_reason stop_reason;
	sp_val *usage;     /**< Dict of token counts (int), or NULL. */
	const char *error; /**< What went wrong, or NULL. */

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

	static ModelTurn *create(const char *text, Vec *tool_calls,
					 enum stop_reason stop_reason, sp_val *usage,
					 const char *error);
};

/**
 * @brief A tool as offered to a model: its name, what it does, what it takes.
 */

class ToolDefinition {
public:
	const char *name;
	const char *description;
	sp_val *input_schema; /**< JSON Schema of the arguments (a dict). */

	/**
	 * @brief Builds a tool definition.
	 *
	 * @param name          Canonical tool name.
	 * @param description   What the tool does, for the model.
	 * @param input_schema  JSON Schema dict; kept, not copied.
	 * @return The definition.
	 */

	static ToolDefinition *create(const char *name, const char *description,
					      sp_val *input_schema);
};

/**
 * @brief Which of the three content blocks a block is.
 */

enum content_block_kind {
	CONTENT_BLOCK_TEXT,        /**< TextBlock */
	CONTENT_BLOCK_TOOL_USE,    /**< ToolUseBlock */
	CONTENT_BLOCK_TOOL_RESULT, /**< ToolResultBlock */
};

/**
 * @brief What the three content blocks share.
 *
 * A message's content is a vector of blocks of mixed kinds: read an item
 * as a ContentBlock, test its kind, then cast it to the matching class.
 */

class ContentBlock {
public:
	enum content_block_kind kind;
};

/**
 * @brief A piece of text said by the user or the model.
 */

class TextBlock : public ContentBlock {
public:
	const char *text;

	/**
	 * @brief Builds a text block.
	 *
	 * @param text  The text; NULL is stored as "".
	 * @return The block.
	 */

	static TextBlock *create(const char *text);
};

/**
 * @brief A tool call made by the model.
 */

class ToolUseBlock : public ContentBlock {
public:
	const char *id;
	const char *name;
	sp_val *arguments; /**< Dict of the call's arguments. */

	/**
	 * @brief Builds a tool-use block.
	 *
	 * @param id         Identifier of the call.
	 * @param name       Canonical tool name.
	 * @param arguments  Dict of arguments; kept, not copied.
	 * @return The block.
	 */

	static ToolUseBlock *create(const char *id, const char *name, sp_val *arguments);
};

/**
 * @brief The answer to a tool call, returned to the model.
 */

class ToolResultBlock : public ContentBlock {
public:
	const char *tool_call_id;
	const char *content;
	bool is_error;

	/**
	 * @brief Builds a tool-result block.
	 *
	 * @param tool_call_id  Identifier of the call this answers.
	 * @param content       The result as the model reads it.
	 * @param is_error      Whether the tool failed.
	 * @return The block.
	 */

	static ToolResultBlock *create(const char *tool_call_id, const char *content,
						bool is_error);
};

/**
 * @brief Provider-neutral message made from typed text and tool blocks.
 *
 * authored_by says who wrote it. The API has one user role and the harness
 * speaks in it: every nudge, demand and redirect is a user message, the only
 * way to say something to the model mid-turn. The provider never sees this
 * field; it exists so the harness can recognise its own voice and never
 * mistake a nudge for the operator's request.
 */

class ConversationMessage {
public:
	const char *role;        /**< "user" or "assistant". */
	Vec *content;  /**< Of ContentBlock *; never NULL. */
	const char *authored_by; /**< "operator" or "harness". */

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

	static ConversationMessage *create(const char *role, Vec *content,
						   const char *authored_by);

	/**
	 * @brief Builds a message from the blocks given as arguments.
	 *
	 * @param role         "user" or "assistant".
	 * @param authored_by  "operator" or "harness"; NULL stands for "operator".
	 * @param ...          The content blocks, in order, ended by NULL.
	 * @return The message; NULL with a pending error.
	 * @exception ValueError as ConversationMessage::create().
	 */

	static ConversationMessage *of(const char *role, const char *authored_by,
					       ...) __attribute__((sentinel));
};

/**
 * @brief One completion as the wire returned it, for a caller that keeps its
 *        own OpenAI-format history (the agent core).
 */

class RawTurn {
public:
	const char *text;
	sp_val *calls;             /**< List of {"id", "name", "arguments": JSON text}. */
	const char *finish_reason; /**< The wire's finish reason, or NULL. */
	const char *reasoning;     /**< The model's reasoning text; "" when none. */
	sp_val *usage;             /**< Dict of token counts (int), or NULL. */
	const char *error;         /**< What went wrong, or NULL. */
	sp_val *metrics;           /**< Dict of the call's measurements, or NULL. */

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

	static RawTurn *create(const char *text, sp_val *calls, const char *finish_reason,
				       const char *reasoning, sp_val *usage, const char *error,
				       sp_val *metrics);
};

/**
 * @brief Native SNR model inference.
 *
 * Recording, offline replay and metering wrap this interface for instrumentation,
 * not provider selection.
 */

#define SNR_BACKEND_PROVIDER "snr"
#define MODEL_BACKEND_CANCELLED_WHILE_STREAMING "cancelled while the model was answering"

/** @brief Largest context of a worker, in tokens, and largest prompt, in bytes. */

#define SNR_BACKEND_MAX_CONTEXT 4096
#define SNR_BACKEND_MAX_BATCH_CONTEXT 8192
#define SNR_BACKEND_MAX_PERSISTENT_CONTEXT 1048576
#define SNR_BACKEND_MAX_PROMPT 8388608

/** @brief Share of the worker's context the coding core reserves for one reply. */

#define SNR_BACKEND_CONTEXT_SHARE 8

/**
 * @brief Reads the context of the worker from SPEARKA_SNR_CONTEXT.
 *
 * @param context  Receives the context within the explicitly selected protocol limit.
 * @return 0, or -1 with a pending error.
 * @exception ModelInferenceConfigurationError when it is not set or is invalid.
 */

int snr_backend_context_from_env(int64_t *context);

/** Marks a nested, synchronous inference as independent of the chat history.
 * Recording wrappers forward on this same thread. No prompt metadata goes on SSH.
 */
struct AuxiliaryInference {
	inline static thread_local unsigned depth = 0;
	inline static thread_local int64_t reply_cap = 0;
	const int64_t outer_cap = reply_cap;

	/** A positive cap bounds the replies of complete() in this scope. */

	explicit AuxiliaryInference(int64_t cap = 0) { ++depth; reply_cap = cap; }
	~AuxiliaryInference() { --depth; reply_cap = outer_cap; }
	AuxiliaryInference(const AuxiliaryInference &) = delete;
	AuxiliaryInference &operator=(const AuxiliaryInference &) = delete;
};

class ModelInference : public Object {
public:
	Strv *command = nullptr; /**< Native inference transport configuration. */
	int64_t context = 0;
	int64_t max_new_tokens = 0;
	double timeout = 0;
	bool chat = false;
	Popen *session_process = nullptr; /**< Owns local client and remote SSH worker. */
	const char *session_directory = nullptr; /**< Private session files. */
	unsigned session_request = 0;
	int64_t session_progress = 0;
	bool session_chat = false;
	bool session_prewarm = false; /**< Startup candidate, until the first real report. */

	/** @brief Invalidates the persistent native inference state and reaps the transport. */
	virtual void close_session();

	/** @brief Starts native weights and a candidate system prefix without waiting for inference. */
	virtual bool prewarm(const char *system, const Vec *tools);

	/** @brief Creates the native SNR inference component from its configuration. */
	static ModelInference *create();


	/**
	 * Completes one call on OpenAI-format messages; NULL when the backend
	 * has no such entry.
	 */

	/**
	 * @brief Completes one turn of a canonical conversation.
	 *
	 * @param system        The system text.
	 * @param conversation  Vector of ConversationMessage *.
	 * @param tools         Vector of ToolDefinition *; may be NULL.
	 * @param use_tools     Whether the tools are offered on this turn.
	 * @param on_token      Liveness tick; may be NULL.
	 * @param on_token_ctx  Context of on_token.
	 * @return The turn, whose stop_reason is STOP_REASON_ERROR and whose error
	 *         is set when the provider failed in a way the backend reports;
	 *         NULL with a pending error otherwise.
	 * @exception Whatever the backend lets through, e.g. APIStatusError for an
	 *            HTTP status it does not handle.
	 */

	virtual ModelTurn *complete(const char *system, const Vec *conversation,
					const Vec *tools, bool use_tools,
					model_inference_token_fn on_token, void *on_token_ctx);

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

	virtual RawTurn *complete_messages(const sp_val *messages, const sp_val *tools,
					       int64_t max_tokens, model_inference_token_fn on_token,
					       void *on_token_ctx, model_inference_stop_fn stop,
					       void *stop_ctx);

	/**
	 * @brief The name of the model the backend serves.
	 *
	 * @return The name, or NULL when the provider could not be asked.
	 */

	virtual const char *discover_model_name();

	/**
	 * @brief Reads an attribute of the backend, such as "model" or "max_tokens".
	 *
	 * @param name  The attribute.
	 * @return Its value; NULL when the backend has no such attribute, the
	 *         default for a backend that exposes none.
	 */

	virtual sp_val *attr(const char *name);

	/**
	 * @brief Reads an attribute of the backend by name, absent ones as None.
	 *
	 * The native backend answers "model" (str), "max_tokens" (int) and
	 * "streams_cancellably" (true). Other backends document their own.
	 *
	 * @param self  The backend; NULL reads as a backend without attributes.
	 * @param name  The attribute name.
	 * @return The value, or NULL when the backend has no such attribute.
	 */

	static sp_val *get_attr(const ModelInference *self, const char *name);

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

	static bool textual_tool_call(const char *text);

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

	static const Strv *call_metrics();



	/**
	 * @brief Names the implementation.
	 *
	 * @return The name; NULL when the backend states none.
	 */

	virtual const char *kind() const;
};

#endif
