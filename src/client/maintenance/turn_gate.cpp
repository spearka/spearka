/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* The lock that keeps a deployment and the turns apart. */
#include <client/maintenance/turn_gate.h>
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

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

int turn_gate_take(const std::string &state, bool exclusive, bool &busy)
{
	const std::string path = state + "/turns.lock";
	struct stat st{};
	int status;

	busy = false;

	// A container can write the state directory: what it put there is neither
	// followed nor waited for.

	int gate = open(path.c_str(), O_RDONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0644);

	if (gate < 0)
		return -1;

	if (fstat(gate, &st) != 0 || !S_ISREG(st.st_mode)) {
		close(gate);
		return -1;
	}

	do {
		status = flock(gate, (exclusive ? LOCK_EX : LOCK_SH) | LOCK_NB);
	} while (status != 0 && errno == EINTR);

	if (status == 0)
		return gate;

	busy = errno == EWOULDBLOCK;
	close(gate);

	return -1;
}

/**
 * @brief Gives the lock back.
 *
 * It is unlocked and not only closed: a child being started may still have a
 * copy of the descriptor.
 *
 * @param gate  The descriptor, set to -1; -1 does nothing.
 */

void turn_gate_release(int &gate)
{
	if (gate < 0)
		return;

	flock(gate, LOCK_UN);
	close(gate);
	gate = -1;
}

}
