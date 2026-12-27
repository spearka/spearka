/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Carry the bridge's sessions over a redeployment of the harness.
 *
 * The maintenance controller runs both halves on the host. suspend ends the
 * running turns, so that what they did is in the stored conversation, takes a
 * checkpoint of the conversations and records the sessions. resume starts the
 * sessions again on the new bridge and sends back the requests that were cut.
 */

#ifndef BRIDGE_SESSION_HANDOVER_H
#define BRIDGE_SESSION_HANDOVER_H

#include <common/sp.h>

class Client;

/** The sessions cannot be handed over. */

SP_EXC_DECLARE(HandoverError);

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
 * @brief Ends the running turns and records the sessions and their conversations.
 *
 * Without a bridge that answers there is no session to record, and only the
 * conversations are kept. Run again on the same record, it adds nothing: the
 * first record is the one that knows what was running.
 *
 * @param h  What to work on.
 * @return Number of sessions recorded; -1 with a pending error.
 * @exception HandoverError when a session does not become idle.
 * @exception WatchError, CheckpointError, OSError from the bridge, the
 *            checkpoint and the files.
 */

int session_handover_suspend(const struct session_handover *h);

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
 * @param argv  --record FILE --store DIR [--state-dir DIR] [--url URL].
 * @return 0; 1 on failure; 2 on a usage error.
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
