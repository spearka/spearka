/* SPDX-License-Identifier: Apache-2.0 */
#include <client/maintenance/request.h>
#include <cstdio>
#include <cstring>

namespace sp_maintenance {

/**
 * @brief Tells whether a text is a full git object id in lower case.
 *
 * @param value  The text.
 * @return true when it is.
 */

bool valid_commit(const std::string &value)
{
    if (value.size() != 40 && value.size() != 64)
        return false;
    for (char c : value)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            return false;
    return true;
}

/**
 * @brief Writes a request in the form the operator receives.
 *
 * @param request  The request.
 * @return The text; "" when the commit is not valid.
 */

std::string format_request(const Request &request)
{
    if (!valid_commit(request.commit))
        return "";
    return "SPEARKA-MAINTENANCE/1\noperation=rename-redeploy\ncommit=" +
        request.commit + "\ninclude_data=" + (request.include_data ? "1\n" : "0\n");
}

/**
 * @brief Reads a request, and nothing but a request.
 *
 * @param text     The text.
 * @param request  Receives it.
 * @return true when the text is exactly one request.
 */

bool parse_request(const std::string &text, Request &request)
{
    const std::string prefix = "SPEARKA-MAINTENANCE/1\noperation=rename-redeploy\ncommit=";
    if (text.size() > 256 || !text.starts_with(prefix))
        return false;
    auto end = text.find('\n', prefix.size());
    if (end == std::string::npos)
        return false;
    Request candidate;
    candidate.commit = text.substr(prefix.size(), end - prefix.size());
    if (!valid_commit(candidate.commit))
        return false;
    const std::string tail = text.substr(end + 1);
    if (tail != "include_data=0\n" && tail != "include_data=1\n")
        return false;
    candidate.include_data = tail == "include_data=1\n";
    request = candidate;
    return true;
}

/**
 * @brief Runs "maintenance request": prints a request.
 *
 * @param argc  Argument count.
 * @param argv  Argument vector, the program or command name first.
 * @return 0; 2 on a usage error.
 */

int request_command(int argc, char **argv)
{
    if (argc < 3 || argc > 4 || std::strcmp(argv[1], "request") ||
        !valid_commit(argv[2]) || (argc == 4 && std::strcmp(argv[3], "--include-data"))) {
        std::fprintf(stderr, "Usage: %s request FULL_COMMIT [--include-data]\n", argv[0]);
        return 2;
    }
    Request request{argv[2], argc == 4};
    std::fputs(format_request(request).c_str(), stdout);
    return 0;
}

}
