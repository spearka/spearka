/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * The lock that keeps a deployment and the turns apart.
 *
 * Every turn holds <state>/turns.lock shared for as long as it runs, whoever
 * runs it: a chat, the bridge that sent it, Claude Code. The Maintenance
 * Controller holds it exclusively from before it stops anything until the
 * sessions may work again. The kernel decides between the two in one operation,
 * across containers, and frees the lock of a process that dies.
 *
 * The path and the two modes are a contract between versions: the controller
 * installed on the host and the harness deployed are seldom the same commit.
 */
#pragma once

#include <string>

namespace sp_maintenance {

/**
 * @brief Takes the lock, without waiting.
 *
 * @param state      SPEARKA's state directory.
 * @param exclusive  True to keep every turn out, false to run one.
 * @param busy       Receives whether the other side holds it.
 * @return The descriptor that holds the lock; -1 when it is busy or cannot be
 *         used.
 */

int turn_gate_take(const std::string &state, bool exclusive, bool &busy);

/**
 * @brief Gives the lock back.
 *
 * @param gate  The descriptor, set to -1; -1 does nothing.
 */

void turn_gate_release(int &gate);

}
