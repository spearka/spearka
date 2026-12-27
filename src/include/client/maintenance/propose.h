/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
#pragma once

#include <string>

namespace sp_maintenance {

// A proposal from the chat, on the unprivileged inbox. It names what it asks
// for and nothing else: no policy, no image, no corpus, no host code. What a
// proposal may run against is decided on the host, by the operator's policy,
// never by the proposal.

struct Proposal {
    std::string commit;
    bool include_data = false;

    // "redeploy" (default, what every version writes) or "rebuild_base": the
    // host rebuilds the entity base image before redeploying. A proposal
    // without this field is one the present controller reads, and reads as a
    // redeploy.

    std::string operation = "redeploy";
};

/**
 * @brief Reads a proposal, and nothing but a proposal.
 *
 * @param text      The text.
 * @param proposal  Receives it.
 * @return true when the text is exactly one proposal.
 */

bool parse_proposal(const std::string &text, Proposal &proposal);

/**
 * @brief Writes a proposal in the form the operator's inbox receives.
 *
 * @param proposal  The proposal.
 * @return The text; "" when the commit is not valid.
 */

std::string format_proposal(const Proposal &proposal);

/**
 * @brief Runs "maintenance propose": prints a proposal.
 *
 * @param argc  Argument count.
 * @param argv  Argument vector, the program or command name first.
 * @return 0; 2 on a usage error.
 */

int proposal_command(int argc, char **argv);

} // namespace sp_maintenance