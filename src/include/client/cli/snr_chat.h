/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * The interactive chat of "--provider snr": text only. It is not the agentic
 * session of the other providers: there are no tools, no retrieval, no corpus
 * and no stored conversation, and nothing the model writes is executed.
 */

#ifndef CLI_SNR_CHAT_H
#define CLI_SNR_CHAT_H

#include <common/sp.h>

/**
 * @brief Tells whether a command line asks for this chat.
 *
 * @param argc  Number of arguments, program name included.
 * @param argv  The arguments.
 * @return true when the last --provider is "snr" and no help is asked for.
 */

bool snr_chat_selected(int argc, char **argv);

/**
 * @brief Runs the chat until the end of the input.
 *
 * Accepts --provider and --system-file FILE; any other argument is refused,
 * since ignoring it would be misleading. A turn that fails is reported and
 * leaves the history as it was. No other provider is ever used instead.
 *
 * @param argc  Number of arguments, program name included.
 * @param argv  The arguments.
 * @return 0 at the end of the input or on /exit, 1 when the chat could not
 *         start or go on, 2 on a wrong command line, 130 when ended by SIGTERM
 *         or SIGHUP.
 */

int snr_chat_main(int argc, char **argv);

#endif
