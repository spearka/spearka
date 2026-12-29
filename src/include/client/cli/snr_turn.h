/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * One model turn on the SNR backend, through the provider selection of the
 * chat. The prompt is raw: the chat of this provider, which applies the
 * template of the model, is in snr_chat.h.
 */

#ifndef CLI_SNR_TURN_H
#define CLI_SNR_TURN_H

#include <common/sp.h>

/**
 * @brief Entry point of "spearka-chat eval snr-turn".
 *
 * Options: --prompt-file FILE and --output-text FILE. The text goes to a new
 * file of mode 0600; only counts and the stop reason are printed.
 *
 * @param argc  Number of arguments, program name included.
 * @param argv  The arguments.
 * @return 0 when the text was written, 1 when the turn failed, 2 on a wrong
 *         command line, 130 when interrupted by Ctrl-C, SIGTERM or SIGHUP.
 */

int snr_turn_main(int argc, char **argv);

#endif
