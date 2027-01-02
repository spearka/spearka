/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Tokens of a text conversation, through the chat template of the model. Nothing leaves the process. */

#ifndef SNR_CONVERSATION_H
#define SNR_CONVERSATION_H

#include <client/snr/text.h>

#include <string>
#include <vector>

namespace snr::conversation {

/** @brief Token lengths of the starts of a prompt that later turns can reuse. */

struct Boundaries {
	size_t shared = 0; /**< Common to every phase of work; 0 when there is none. */
	size_t stable = 0; /**< Common to the turns of one phase; 0 when there is none. */
};

/**
 * @brief Renders a conversation with the template of the client package, and tokenizes it.
 *
 * The conversation is the JSON object {"version": 1, "messages": [{"role": R, "content": C}...]}:
 * an optional system message, then user and assistant in turn, from a user to a user message.
 *
 * The template is the one of the metadata, run by the library of the tokenizer with its thinking
 * switch off. No other template replaces it. A control token comes from the text of the template
 * only: in a message, its name is ordinary text.
 *
 * The errors never quote a message.
 *
 * @return 0, or -1 with pending error.
 * @exception ValueError if the conversation is invalid, or if the package has no template that can
 *                       render it.
 */

int tokenize(const text::TextModel &model, const std::string &json, std::vector<int32_t> *tokens,
	     Boundaries *boundaries = nullptr);

}

#endif
