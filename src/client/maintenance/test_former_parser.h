/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */

/*
 * The parser of the controller as installed on the host, kept verbatim so a
 * test can ask what a former controller makes of what this one writes.
 */

#include <cstddef>
#include <string>

namespace sp_maintenance {

/**
 * @brief The parse_request this file replaces, unchanged.
 *
 * @param text     The text.
 * @param commit   Receives its commit.
 * @param include  Receives its include_data flag.
 * @return true when the former controller would have taken the text as one
 *         of its own requests.
 */

bool former_parse(const std::string &text, std::string &commit, bool &include)
{
    const std::string prefix = "SPEARKA-MAINTENANCE/1\noperation=redeploy\ncommit=";
    if (text.size() > 256 || !text.starts_with(prefix))
        return false;
    auto end = text.find('\n', prefix.size());
    if (end == std::string::npos)
        return false;
    commit = text.substr(prefix.size(), end - prefix.size());
    const std::string tail = text.substr(end + 1);
    if (tail != "include_data=0\n" && tail != "include_data=1\n")
        return false;
    include = tail == "include_data=1\n";
    return true;
}

}