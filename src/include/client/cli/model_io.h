/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * The model backend, the context window and one chat completion request.
 */

#ifndef CLI_MODEL_IO_H
#define CLI_MODEL_IO_H

#include <common/sp.h>

class ModelInference;
class Spinner;

/**
 * @brief Reads the provider named on the command line.
 *
 * Understands `--provider X` and `--provider=X`; the last occurrence wins and
 * everything else is ignored. SPEARKA_CHAT_PROVIDER counts when no flag names
 * a provider. SNR is the only inference mechanism of SPEARKA: `snr` and no
 * provider at all are the selection; anything else is refused. A server flag
 * (--local, --remote, --pod, --reds), `--model` and SPEARKA_CHAT_MODEL name a
 * provider that no longer exists and are refused with them.
 *
 * @param argv      The arguments after the program name.
 * @param provider  Receives "snr".
 * @param model     Receives NULL.
 * @return 1 when the provider was named, 0 when it is the default, or -1 with
 *         a pending error.
 * @exception ModelInferenceConfigurationError when anything but "snr" is asked.
 */

int model_io_model_provider_from_argv(const Strv *argv, const char **provider,
				      const char **model);

/**
 * @brief Builds the model backend the command line and the environment ask for.
 *
 * A replayed session needs no backend at all: no login is offered, no server
 * is contacted, no key is read, and the recording's conditions configure the
 * runtime before the first call. Otherwise the native SNR inference component
 * is built and wrapped for recording when the environment asks for it. A
 * configuration that cannot be used is an error: nothing else is tried.
 *
 * @param argv      The arguments after the program name.
 * @param provider  Receives the provider name, as model_io_model_provider_from_argv().
 * @return The backend; NULL with a pending error.
 * @exception ModelInferenceConfigurationError on an incomplete SNR configuration
 *            or an obsolete server or model flag.
 * @exception ReplayConditionsError when a recording of the agent core states no conditions.
 */

ModelInference *model_io_create_model_inference(const Strv *argv,
						    const char **provider);

/**
 * @brief Makes a text history strictly alternate between user and assistant.
 *
 * Merges consecutive messages of the same role with a blank line between them
 * and drops the empty ones: the chat template malforms the prompt otherwise.
 *
 * @param history  A list of {"role", "content"} dicts.
 * @return A new list of new {"role", "content"} dicts.
 */

sp_val *model_io_sanitize_history(const sp_val *history);

/** @brief The context window assumed when nothing states one, in tokens. */

#define MODEL_IO_DEFAULT_CTX 32768

/**
 * @brief Gives the context window the session plans against, in tokens.
 *
 * Starts as SPEARKA_CTX when the environment sets it, else MODEL_IO_DEFAULT_CTX,
 * until model_io_set_ctx_limit() says otherwise.
 *
 * @return The window; 0 with a pending error on the first call when SPEARKA_CTX
 *         is not an integer.
 * @exception ValueError when SPEARKA_CTX is not an integer.
 */

int64_t model_io_ctx_limit(void);

/**
 * @brief Sets the context window the session plans against.
 *
 * @param tokens  The window, in tokens.
 */

void model_io_set_ctx_limit(int64_t tokens);

/**
 * @brief Says where the context window came from.
 *
 * Starts as "SPEARKA_CTX" or "default", so that a fallback is never mistaken
 * for what the server reported.
 *
 * @return The source.
 */

const char *model_io_ctx_source(void);

/**
 * @brief Sets where the context window came from.
 *
 * @param source  The source, as it is to be shown.
 */

void model_io_set_ctx_source(const char *source);

/**
 * @brief Settles the context window: the worker's, from its environment.
 *
 * SNR is the only inference mechanism: the worker allocates the context, so
 * SPEARKA_CTX cannot widen it and no server is ever asked.
 *
 * @param source  Receives "SPEARKA_SNR_CONTEXT".
 * @return The window in tokens; 0 with a pending error.
 * @exception ModelInferenceConfigurationError when SPEARKA_SNR_CONTEXT has no valid value.
 */

int64_t model_io_resolve_context_window(const char **source);

/**
 * @brief Turns a persisted text history into typed conversation messages.
 *
 * @param history  A list of {"role", "content"} dicts.
 * @return A vector of ConversationMessage *, each with one text block.
 */

Vec *model_io_canonical_history(const sp_val *history);

/**
 * @brief Gives the path of the editable tool-usage rules.
 *
 * @return `tool-guide.md` in the application directory.
 */

const char *model_io_tool_guide_file(void);

/** @brief The tool-usage rules used when the guide file is missing or empty. */

#define MODEL_IO_TOOL_GUIDE_FALLBACK \
	(char*)"\n\n## Tool usage rules\n" \
	"- Never invent command output; never claim a fix is applied unless a " \
	"tool result confirms it.\n" \
	"- Always answer in the language of the user's question."

/**
 * @brief Reads the tool-usage rules from the guide file.
 *
 * @return Two newlines followed by the file's stripped content, or
 *         MODEL_IO_TOOL_GUIDE_FALLBACK when the file is unreadable or empty;
 *         NULL with a pending error when the file is not valid UTF-8.
 * @exception UnicodeDecodeError when the file is not valid UTF-8.
 */

char *model_io_load_tool_guide(void);

/**
 * @brief Gives the session's tool-usage rules, loaded once on first use.
 *
 * @return The rules, as model_io_load_tool_guide() returned them.
 */

const char *model_io_tool_guide(void);

#endif
