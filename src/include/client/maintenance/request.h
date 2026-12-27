/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <string>

namespace sp_maintenance {

struct Request {
    std::string commit;
    bool include_data = false;
};

bool valid_commit(const std::string &value);
bool parse_request(const std::string &text, Request &request);
std::string format_request(const Request &request);
int request_command(int argc, char **argv);

}
