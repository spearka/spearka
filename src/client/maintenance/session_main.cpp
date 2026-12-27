/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */

#include <client/maintenance/session.h>

#include <cstdio>
#include <string>

using namespace sp_maintenance;

/**
 * @brief Runs the session host.
 *
 * The host is a host-native process in the foreground. It runs only when its
 * owner activates it with --auto; without that option it refuses and starts
 * nothing.
 *
 * @param argc  Argument count.
 * @param argv  Argument vector, the program name first.
 * @return 0 when the host ended; 1 on a refusal; 2 on a usage error.
 */

int main(int argc, char **argv)
{
    std::string why;
    if (argc >= 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        std::fputs("spearka-session --auto\n"
                   "    runs the dedicated session host in the foreground, on its\n"
                   "    private Unix socket, only when its owner activates it\n",
                   stderr);
        return 0;
    }

    int status = 2;
    if (argc == 2 && std::string(argv[1]) == "--auto")
        status = session_host(true, why);
    else if (argc == 1)
        status = session_host(false, why);
    else
        std::fputs("spearka-session: unknown option\n", stderr);

    if (!why.empty())
        std::fprintf(stderr, "spearka-session: %s\n", why.c_str());
    return status;
}