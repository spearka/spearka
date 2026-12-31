/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * SNR model backend: greedy generation split between this machine and a remote
 * block worker, reached over SSH by src/client/snr/snr_ssh.py.
 *
 * The transport and its client are separate programs, so this module adds no
 * dependency to the build. It never uses an inference server: a call that
 * fails is reported, not retried nor sent to another provider.
 */

#ifndef MODELS_SNR_BACKEND_H
#define MODELS_SNR_BACKEND_H

#include <common/sp.h>

#include <client/models/model_backend.h>

/** @brief Value of --provider that selects this backend. */

#define SNR_BACKEND_PROVIDER "snr"

/** @brief Largest context of a worker, in tokens, and largest prompt, in bytes. */

#define SNR_BACKEND_MAX_CONTEXT 4096
#define SNR_BACKEND_MAX_BATCH_CONTEXT 8192
#define SNR_BACKEND_MAX_PROMPT 65536

/** @brief Share of the worker's context the coding core reserves for one reply. */

#define SNR_BACKEND_CONTEXT_SHARE 8

/**
 * @brief Reads the context of the worker from SPEARKA_SNR_CONTEXT.
 *
 * @param context  Receives the context within the explicitly selected protocol limit.
 * @return 0, or -1 with a pending error.
 * @exception ModelBackendConfigurationError when it is not set or is invalid.
 */

int snr_backend_context_from_env(int64_t *context);

/**
 * @brief One raw prompt or one conversation in, one greedy completion out.
 *
 * As created, the backend supports a single user message of plain text, used
 * as it is. A system text, a history or tools give an error turn: no chat
 * template is applied, so they could not reach the model as intended.
 *
 * With chat set, as a session has it, it takes the system text, the history and
 * the tools that the harness composed, and adds nothing of its own to them. The
 * local client renders them with the chat template of its package. There is no
 * template to fall back on: a package without one gives an error turn.
 *
 * The client knows texts only, so snr_tools.h writes the tools and reads the
 * calls. A call is given to the harness only when tools were offered, it names
 * one of them, it is well formed and the model ended its answer itself. A
 * refused one gives an error turn, without any call.
 *
 * The final text arrives in one piece; local liveness ticks arrive during prefill and generation.
 * Harness sampling honours the configured temperature; explicit greedy does not.
 * The thinking profile does not apply.
 */

class SnrBackend : public ModelBackend {
public:
	Strv *command;          /**< The transport's arguments, without those of one call. */
	int64_t context;        /**< Tokens the worker can hold, prompt included. */
	int64_t max_new_tokens; /**< Largest number of tokens one call may generate. */
	double timeout;         /**< Seconds allowed for one call. */
	bool chat;              /**< Apply the model's chat template; false when created. */

	/**
	 * @brief Builds the backend from the SPEARKA_SNR_* variables.
	 *
	 * Checks the configuration and the local files. Starts nothing and opens
	 * no connection.
	 *
	 * @return The backend; NULL with a pending error.
	 * @exception ModelBackendConfigurationError naming the missing or invalid setting.
	 */

	static SnrBackend *create();

	/**
	 * @brief A label: the model is the one of the configured packages.
	 *
	 * @return "snr".
	 */

	const char *discover_model_name() override;

	/**
	 * @brief Generates the continuation of a conversation.
	 *
	 * @param system        Must be empty, unless chat is set.
	 * @param conversation  One user message with one text block. When chat is
	 *                      set, any history that ends with a user message, tool
	 *                      calls and results included.
	 * @param tools         Vector of ToolDefinition *; may be NULL.
	 * @param use_tools     Whether the tools are offered; needs chat.
	 * @param on_token      Called for each selected token during generation; may be NULL.
	 * @param on_token_ctx  Context of on_token.
	 * @return The turn; an error turn for an unsupported request or a failed
	 *         call. NULL with a pending error otherwise.
	 * @exception KeyboardInterrupt when interrupted; the processes are stopped first.
	 * @exception OSError when the private files cannot be written or read.
	 */

	ModelTurn *complete(const char *system, const Vec *conversation, const Vec *tools,
			    bool use_tools, model_backend_token_fn on_token,
			    void *on_token_ctx) override;

	/**
	 * @brief Generates the continuation of an OpenAI-format history.
	 *
	 * @param messages      One {"role": "user", "content": text}. When chat is
	 *                      set, the messages of snr_tools_lower(), the last one
	 *                      from the user or a tool.
	 * @param tools         List of the OpenAI tool declarations offered; needs
	 *                      chat. NULL or empty for none.
	 * @param max_tokens    Reply cap; the configured one applies when it is lower.
	 * @param on_token      Called for each selected token during generation; may be NULL.
	 * @param on_token_ctx  Context of on_token.
	 * @param stop          Polled during the call; may be NULL.
	 * @param stop_ctx      Context of stop.
	 * @return The raw turn, its error set for an unsupported request, a failed
	 *         call or a cancelled one; NULL with a pending error.
	 * @exception The ones of complete().
	 */

	RawTurn *complete_messages(const sp_val *messages, const sp_val *tools, int64_t max_tokens,
				   model_backend_token_fn on_token, void *on_token_ctx,
				   model_backend_stop_fn stop, void *stop_ctx) override;

	/**
	 * @brief Gives an attribute: "model", "max_tokens" or "streams_cancellably".
	 *
	 * @param name  Attribute name.
	 * @return The value, or NULL when there is no such attribute.
	 */

	sp_val *attr(const char *name) override;

	/**
	 * @brief Names the implementation.
	 *
	 * @return "snr_backend".
	 */

	const char *kind() const override;
};

#endif
