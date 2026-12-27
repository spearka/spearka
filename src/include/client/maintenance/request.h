/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <string>

namespace sp_maintenance {

struct Request {
    std::string commit;
    bool include_data = false;

    // "redeploy" (default, what every version writes) or "rebuild_base": the
    // host rebuilds the entity base image before redeploying. A request without
    // this field is one the present controller reads, and reads as a redeploy.

    std::string operation = "redeploy";
};

/**
 * @brief Tells whether a text is a full git object id in lower case.
 *
 * @param value  The text.
 * @return true when it is.
 */

bool valid_commit(const std::string &value);

/**
 * @brief Reads a request, and nothing but a request.
 *
 * @param text     The text.
 * @param request  Receives it.
 * @return true when the text is exactly one request.
 */

bool parse_request(const std::string &text, Request &request);

/**
 * @brief Writes a request in the form the operator receives.
 *
 * @param request  The request.
 * @return The text; "" when the commit is not valid.
 */

std::string format_request(const Request &request);

/**
 * @brief Runs "maintenance request": prints a request.
 *
 * @param argc  Argument count.
 * @param argv  Argument vector, the program or command name first.
 * @return 0; 2 on a usage error.
 */

int request_command(int argc, char **argv);

}
