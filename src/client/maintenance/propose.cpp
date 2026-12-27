/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */

#include <client/maintenance/inbox.h>

#include <client/maintenance/propose.h>

#include <client/maintenance/request.h>

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>

namespace sp_maintenance {

/**
 * @brief Gives the directory of the journals and authorizations.
 *
 * @return The real path of ~/.local/state/spearka-maintenance; "" when it is not
 *         private to this user.
 */

static std::string state_directory()
{
    const char *home = getenv("HOME");
    if (!home || home[0] != '/')
        return "";
    const std::string path = std::string(home) + "/.local/state/spearka-maintenance";
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != getuid() ||
        st.st_mode & 077)
        return "";
    return path;
}

/**
 * @brief Writes a proposal in the form the operator's inbox receives.
 *
 * The operation is written only when it is not the default, so a present
 * controller reads its own proposals and an extended one reads a former one.
 *
 * @param proposal  The proposal.
 * @return The text; "" when the commit is not valid.
 */

std::string format_proposal(const Proposal &proposal)
{
    if (!valid_commit(proposal.commit))
        return "";
    const std::string operation =
        proposal.operation.empty() ? std::string("redeploy") : proposal.operation;
    if (operation != "redeploy" && operation != "rebuild_base")
        return "";

    // A redeploy keeps the form every version has written, words and order
    // included, so the controller on the host reads it. Only a rebuild adds a
    // line, and the controller on the host refuses that one.

    if (operation == "redeploy") {
        return "SPEARKA-PROPOSAL/1\noperation=redeploy\ncommit=" + proposal.commit +
            "\ninclude_data=" + std::string(proposal.include_data ? "1\n" : "0\n");
    }
    return "SPEARKA-PROPOSAL/1\noperation=rebuild_base\ncommit=" + proposal.commit +
        "\ninclude_data=" + std::string(proposal.include_data ? "1\n" : "0\n");
}

/**
 * @brief Reads a proposal, and nothing but a proposal.
 *
 * @param text      The text.
 * @param proposal  Receives it.
 * @return true when the text is exactly one proposal.
 */

bool parse_proposal(const std::string &text, Proposal &proposal)
{
    const std::string prefix = "SPEARKA-PROPOSAL/1\n";
    if (text.size() > 256 || !text.starts_with(prefix))
        return false;
    std::string rest = text.substr(prefix.size());

    // The operation comes before the commit, and names one of the two known
    // operations; its absence is the redeploy every version writes.

    const std::string operation_prefix = "operation=";
    std::string operation = "redeploy";
    if (rest.starts_with(operation_prefix)) {
        const std::size_t line_end = rest.find('\n');
        if (line_end == std::string::npos)
            return false;
        operation = rest.substr(operation_prefix.size(), line_end - operation_prefix.size());
        if (operation != "redeploy" && operation != "rebuild_base")
            return false;
        rest = rest.substr(line_end + 1);
    }
    const std::string commit_prefix = "commit=";
    if (!rest.starts_with(commit_prefix))
        return false;
    const std::size_t line_end = rest.find('\n', commit_prefix.size());
    if (line_end == std::string::npos)
        return false;
    Proposal candidate;
    candidate.commit = rest.substr(commit_prefix.size(), line_end - commit_prefix.size());
    candidate.operation = operation;
    if (!valid_commit(candidate.commit))
        return false;
    const std::string tail = rest.substr(line_end + 1);
    if (tail != "include_data=0\n" && tail != "include_data=1\n")
        return false;
    candidate.include_data = tail == "include_data=1\n";
    proposal = candidate;
    return true;
}

/**
 * @brief Runs "maintenance propose": prints a proposal.
 *
 * @param argc  Argument count.
 * @param argv  Argument vector, the program or command name first.
 * @return 0; 2 on a usage error.
 */

int proposal_command(int argc, char **argv)
{
    Proposal proposal;
    int i = 1;
    if (i >= argc) {
        std::fprintf(stderr,
            "Usage: %s propose [--rebuild-base] FULL_COMMIT [--include-data]\n", argv[0]);
        return 2;
    }
    if (std::strcmp(argv[i], "propose") == 0)
        ++i;
    if (i < argc && std::strcmp(argv[i], "--rebuild-base") == 0) {
        proposal.operation = "rebuild_base";
        ++i;
    }
    if (i >= argc || !valid_commit(argv[i])) {
        std::fprintf(stderr,
            "Usage: %s propose [--rebuild-base] FULL_COMMIT [--include-data]\n", argv[0]);
        return 2;
    }
    proposal.commit = argv[i];
    ++i;
    if (i < argc) {
        if (i != argc - 1 || std::strcmp(argv[i], "--include-data")) {
            std::fprintf(stderr,
                "Usage: %s propose [--rebuild-base] FULL_COMMIT [--include-data]\n", argv[0]);
            return 2;
        }
        proposal.include_data = true;
    }
    const std::string text = format_proposal(proposal);
    if (text.empty()) {
        std::fprintf(stderr,
            "Usage: %s propose [--rebuild-base] FULL_COMMIT [--include-data]\n", argv[0]);
        return 2;
    }
    std::fputs(text.c_str(), stdout);
    return 0;
}

/**
 * @brief Runs "maintenance inbox": submits a proposal to the configured inbox.
 *
 * @param argc  Argument count.
 * @param argv  Argument vector, the program or command name first.
 * @return 0 on success; 2 on a usage error; 1 when the submission is refused.
 */

int inbox_command(int argc, char **argv)
{
    // The chat side reads the operator's inbox configuration from the state
    // directory no container reaches. It writes only into the one private
    // directory that configuration names, and never into the state directory.

    const std::string state = state_directory();
    if (state.empty()) {
        std::fputs("~/.local/state/spearka-maintenance is not a private directory.\n", stderr);
        return 1;
    }
    InboxConfig config;
    std::string why;
    const std::string error = load_inbox_config(state + "/inbox-config", config, why);
    if (!error.empty()) {
        std::fprintf(stderr, "No inbox is configured: %s.\n", why.c_str());
        return 1;
    }

    Proposal proposal;
    int i = 1;
    if (i >= argc) {
        std::fprintf(stderr,
            "Usage: %s inbox [--rebuild-base] FULL_COMMIT [--include-data]\n", argv[0]);
        return 2;
    }
    if (std::strcmp(argv[i], "inbox") == 0)
        ++i;
    if (i < argc && std::strcmp(argv[i], "--rebuild-base") == 0) {
        proposal.operation = "rebuild_base";
        ++i;
    }
    if (i >= argc || !valid_commit(argv[i])) {
        std::fprintf(stderr,
            "Usage: %s inbox [--rebuild-base] FULL_COMMIT [--include-data]\n", argv[0]);
        return 2;
    }
    proposal.commit = argv[i];
    ++i;
    if (i < argc) {
        if (i != argc - 1 || std::strcmp(argv[i], "--include-data")) {
            std::fprintf(stderr,
                "Usage: %s inbox [--rebuild-base] FULL_COMMIT [--include-data]\n", argv[0]);
            return 2;
        }
        proposal.include_data = true;
    }
    const std::string text = format_proposal(proposal);
    if (text.empty()) {
        std::fprintf(stderr,
            "Usage: %s inbox [--rebuild-base] FULL_COMMIT [--include-data]\n", argv[0]);
        return 2;
    }
    const std::string refused = submit_proposal(config.inbox, text);
    if (!refused.empty()) {
        std::fprintf(stderr, "The proposal was not submitted: %s.\n", refused.c_str());
        return 1;
    }
    std::fprintf(stderr, "A proposal for %.12s is in the inbox; it authorises nothing.\n",
        proposal.commit.c_str());
    return 0;
}

} // namespace sp_maintenance