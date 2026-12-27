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
 * The operation is written only when it is not the default, so a present
 * controller reads its own requests and an extended one reads a former one.
 *
 * @param request  The request.
 * @return The text; "" when the commit is not valid.
 */

std::string format_request(const Request &request)
{
    if (!valid_commit(request.commit))
        return "";
    const std::string operation =
        request.operation.empty() ? std::string("redeploy") : request.operation;
    if (operation != "redeploy" && operation != "rebuild_base")
        return "";

    // A redeploy keeps the form every version has written, words and order
    // included, so the controller on the host reads it. Only a rebuild adds a
    // line, and the controller on the host refuses that one.

    if (operation == "redeploy")
        return "SPEARKA-MAINTENANCE/1\noperation=redeploy\ncommit=" + request.commit +
            "\ninclude_data=" + std::string(request.include_data ? "1\n" : "0\n");
    return "SPEARKA-MAINTENANCE/1\noperation=rebuild_base\ncommit=" + request.commit +
        "\ninclude_data=" + std::string(request.include_data ? "1\n" : "0\n");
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
    const std::string prefix = "SPEARKA-MAINTENANCE/1\n";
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
    Request candidate;
    candidate.commit = rest.substr(commit_prefix.size(), line_end - commit_prefix.size());
    candidate.operation = operation;
    if (!valid_commit(candidate.commit))
        return false;
    const std::string tail = rest.substr(line_end + 1);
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
    Request request;
    int i = 1;
    if (i >= argc) {
        std::fprintf(stderr, "Usage: %s request [--rebuild-base] FULL_COMMIT [--include-data]\n",
            argv[0]);
        return 2;
    }
    if (std::strcmp(argv[i], "request") == 0)
        ++i;
    if (i < argc && std::strcmp(argv[i], "--rebuild-base") == 0) {
        request.operation = "rebuild_base";
        ++i;
    }
    if (i >= argc || !valid_commit(argv[i])) {
        std::fprintf(stderr, "Usage: %s request [--rebuild-base] FULL_COMMIT [--include-data]\n",
            argv[0]);
        return 2;
    }
    request.commit = argv[i];
    ++i;
    if (i == argc) {
        std::fputs(format_request(request).c_str(), stdout);
        return 0;
    }
    if (i != argc - 1 || std::strcmp(argv[i], "--include-data")) {
        std::fprintf(stderr, "Usage: %s request [--rebuild-base] FULL_COMMIT [--include-data]\n",
            argv[0]);
        return 2;
    }
    request.include_data = true;
    std::fputs(format_request(request).c_str(), stdout);
    return 0;
}

}
