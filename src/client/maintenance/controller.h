/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <client/maintenance/request.h>
#include <string>
#include <vector>

namespace sp_maintenance {

struct Plan {
    std::string parent;
    std::string candidate;
    std::string container;
    Request request;
};

class Runner {
public:
    virtual ~Runner() = default;
    virtual bool run(const std::vector<std::string> &args,
                     std::string *output = nullptr) = 0;
};

bool validate_plan(const Plan &plan);
bool preflight(const Plan &plan, Runner &runner, std::string &previous);
bool execute(const Plan &plan, Runner &runner, const std::string &previous,
             std::string &stage);

}
