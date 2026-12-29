/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Tool calls over a text-only conversation, for the SNR backend.
 *
 * The local SNR client renders messages that hold a role and a text, nothing
 * else. This module writes the tools, the calls and their results as text in
 * the XML form of Qwen, and reads the calls of an answer back. It decides
 * nothing: which tools are offered, and whether a call runs, is the harness's.
 */

#ifndef MODELS_SNR_TOOLS_H
#define MODELS_SNR_TOOLS_H

#include <common/sp.h>

/**
 * @brief Writes an OpenAI-format history as alternating texts.
 *
 * The leading system messages and the tools become one system text. A later
 * system message is user text. Neighbours of the same role are merged and
 * messages without content are left out. A history that starts with an answer
 * gets a user message that says so. No text is shortened.
 *
 * @param messages  List of message dicts ("role", "content", "tool_calls",
 *                  "tool_call_id", "name").
 * @param tools     List of OpenAI tool declarations; NULL or empty for none.
 * @param lowered   Receives a list of {"role", "content"} dicts: at most one
 *                  system message, then user and assistant in turn.
 * @return NULL, or why the history cannot be written.
 */

const char *snr_tools_lower(const sp_val *messages, const sp_val *tools, sp_val **lowered);

/**
 * @brief Reads the tool calls of a complete answer.
 *
 * Only for an answer to a request that offered tools, and that the model ended
 * itself: a call cut by a limit must not be read. An answer without
 * "<tool_call>" is text. Otherwise the whole end of the answer must be
 * well-formed calls of offered tools.
 *
 * @param text    The answer.
 * @param tools   The tools offered, as given to snr_tools_lower().
 * @param answer  Receives the text before the first call.
 * @param calls   Receives a list of {"id", "name", "arguments": JSON text}.
 * @return NULL, or why the answer is refused; no call is given then.
 */

const char *snr_tools_parse(const char *text, const sp_val *tools, const char **answer,
			    sp_val **calls);

#endif
