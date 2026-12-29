/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Carry the bridge's sessions over a redeployment of the harness.
 *
 * The maintenance controller runs both halves on the host. suspend refuses while
 * a session works and never interrupts one; it takes a checkpoint of the
 * conversations and records the sessions. resume starts the sessions again on
 * the new bridge. It still sends back the requests a record names as cut, which
 * only the versions that interrupted the turns wrote.
 */

#ifndef BRIDGE_SESSION_HANDOVER_H
#define BRIDGE_SESSION_HANDOVER_H

#include <common/sp.h>

class Client;

/** The sessions cannot be handed over. */

SP_EXC_DECLARE(HandoverError);

/** A session works, or cannot be told to be idle: try again later. */

SP_EXC_DECLARE(HandoverActive);

/** Exit status of "bridge suspend" for HandoverActive. */

#define HANDOVER_EXIT_ACTIVE 3

/**
 * @brief What both halves work on.
 */

struct session_handover {
	Client *client;		/**< The bridge's tools; NULL when it has no token. */
	const char *state_dir;	/**< SPEARKA's state directory. */
	const char *record;	/**< File the sessions are recorded in. */
	const char *store;	/**< Directory of the checkpoint. */
	double patience;	/**< Seconds a session has to become idle. */
};

/**
 * @brief Records the idle sessions and their conversations.
 *
 * No turn is ever interrupted. Without a bridge there is no session to record,
 * and only the conversations are kept. Run again on the same record, it adds
 * nothing.
 *
 * @param h      What to work on.
 * @param check  Only tell whether every session is idle: nothing is written.
 * @return Number of sessions recorded, 0 for a check; -1 with a pending error.
 * @exception HandoverActive when a session is not idle; nothing was written.
 * @exception HandoverError when the bridge or the record cannot be used.
 * @exception WatchError, CheckpointError, OSError from the bridge, the
 *            checkpoint and the files.
 */

int session_handover_suspend(const struct session_handover *h, bool check);

/**
 * @brief Starts the recorded sessions again and sends back the cut requests.
 *
 * Each session is started once and each request sent once, however often this
 * is run. An operator command ("!..." or "/...") is never sent back.
 *
 * @param h            What to work on.
 * @param commit       The commit that was deployed, told to the session.
 * @param rolled_back  The deployment failed and the former version is back.
 * @return Number of sessions left behind, each named on stderr; -1 with a
 *         pending error.
 * @exception HandoverError when the record cannot be used.
 * @exception CheckpointError, OSError from the checkpoint and the files.
 */

int session_handover_resume(const struct session_handover *h, const char *commit,
			    bool rolled_back);

/**
 * @brief Runs "spearka-chat bridge suspend".
 *
 * @param argc  Number of arguments, the program name included.
 * @param argv  --record FILE --store DIR [--check] [--state-dir DIR] [--url URL].
 * @return 0; 1 on failure; 2 on a usage error; HANDOVER_EXIT_ACTIVE when a
 *         session is not idle, with a line "active ..." on standard output.
 */

int session_handover_suspend_main(int argc, char **argv);

/**
 * @brief Runs "spearka-chat bridge resume".
 *
 * @param argc  Number of arguments, the program name included.
 * @param argv  As for suspend, with --commit ID and [--rolled-back].
 * @return 0; 1 when a session was left behind or on failure; 2 on a usage
 *         error.
 */

int session_handover_resume_main(int argc, char **argv);

#endif
