/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Native chat messages and Qwen tool-call parsing for SNR. */

#ifndef MODELS_SNR_TOOLS_H
#define MODELS_SNR_TOOLS_H

#include <common/sp.h>

/**
 * @brief Preserves roles and normalizes tool arguments to JSON objects.
 * @param messages  Local OpenAI-format messages.
 * @param prepared  Receives messages for the native model template.
 * @return NULL, or why the history cannot be written.
 */

const char *snr_tools_prepare(const sp_val *messages, sp_val **prepared);

/**
 * @brief Reads the tool calls of a complete answer.
 *
 * Only for an answer to a request that offered tools, and that the model ended
 * itself: a call cut by a limit must not be read. An answer without
 * "<tool_call>" is text. Otherwise the whole end of the answer must be
 * well-formed calls of offered tools.
 *
 * @param text    The answer.
 * @param tools   The tools offered, in the native chat request.
 * @param answer  Receives the text before the first call.
 * @param calls   Receives a list of {"id", "name", "arguments": JSON text}.
 * @return NULL, or why the answer is refused; no call is given then.
 */

const char *snr_tools_parse(const char *text, const sp_val *tools, const char **answer,
			    sp_val **calls);

#endif
