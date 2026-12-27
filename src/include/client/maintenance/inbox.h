/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
#pragma once

#include <client/maintenance/propose.h>

#include <string>

namespace sp_maintenance {

// The unprivileged inbox: the one private directory the operator configures on
// the host, where a chat submits an inert proposal and the host reads it back.
// A proposal never names a path, a policy, a command or a credential, and it
// never confers an authorisation: what a proposal may run against is decided
// on the host, by the operator's policy and the existing authorisations, never
// by the proposal.

struct InboxConfig {
    // The private directory proposals are submitted to and read from. It is
    // chosen by the operator, once, in the host's own configuration; no
    // proposal and no chat can change it.

	std::string inbox;
};

/**
 * @brief Checks that a configured inbox path is one this program may use.
 *
 * @param path  The configured path.
 * @return "" when it is usable.
 */

std::string inbox_error(const std::string &path);

/**
 * @brief Reads the operator's inbox configuration: one line, an absolute path.
 *
 * The configuration lives in the state directory of the host, is read by the
 * same rules as the host's other files, and names the one private directory
 * proposals are submitted to. The operator turns this on, once; nothing a
 * proposal says changes where proposals are read from.
 *
 * @param path     The configuration file.
 * @param config   Receives it.
 * @param why      Receives the reason of a refusal.
 * @return "" on success, else the reason.
 */

std::string load_inbox_config(const std::string &path, InboxConfig &config, std::string &why);

/**
 * @brief Submits one proposal to the inbox, atomically and exclusively.
 *
 * The chat side writes a formatted proposal, and nothing else, into the one
 * private directory the operator configured. A second proposal for a pending
 * one is a refusal, not a replacement.
 *
 * @param inbox  The configured directory.
 * @param text   The formatted proposal, one newline-terminated file.
 * @return "" on success, else the reason.
 */

std::string submit_proposal(const std::string &inbox, const std::string &text);

/**
 * @brief Takes the one pending proposal of an inbox, on the host side.
 *
 * The host reads only the directory the operator configured. The proposal is
 * untrusted: a malformed one, a link, a hard link, a foreign file and a
 * proposal for another commit are all refused and discarded. Taking a
 * proposal never authorises a build and never runs anything: it hands the
 * proposal to the workflow that the operator's policy and authorisations
 * decide over.
 *
 * @param config  The configuration read from the host state.
 * @param head    The exact commit the branch is on.
 * @param proposal Receives a validated proposal, only on receipt.
 * @param why      Receives the reason of a refusal.
 * @return The explicit outcome of the read.
 */

enum class InboxStatus { empty, received, refused };

InboxStatus take_inbox_proposal(const InboxConfig &config, const std::string &head,
				Proposal &proposal, std::string &why);

/**
 * @brief Runs "maintenance inbox": submits a proposal to the configured inbox.
 *
 * @param argc  Argument count.
 * @param argv  Argument vector, the program or command name first.
 * @return 0 on success; 2 on a usage error; 1 when the submission is refused.
 */

int inbox_command(int argc, char **argv);

/**
 * @brief Runs "maintenance proposal": prints a proposal.
 *
 * @param argc  Argument count.
 * @param argv  Argument vector, the program or command name first.
 * @return 0; 2 on a usage error.
 */

int proposal_command(int argc, char **argv);

} // namespace sp_maintenance
