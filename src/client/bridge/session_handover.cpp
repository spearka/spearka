/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Carry the bridge's sessions over a redeployment of the harness. */

#include <client/bridge/session_handover.h>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <client/bridge/bridge_watch.h>
#include <client/harness/checkpoint.h>
#include <common/sp_args.h>
#include <common/sp_fs.h>
#include <common/sp_time.h>

/* What the checkpoint is filed under, and the action a repair is recorded as. */

#define HANDOVER_TASK "maintenance"
#define HANDOVER_SESSION "handover"

SP_EXC_DEFINE(HandoverError, Exception);

/**
 * @brief Writes the record, whole.
 *
 * @param h       What to work on.
 * @param record  The record.
 * @return 0, or -1 with a pending error.
 */

static int save_record(const struct session_handover *h, const sp_val *record)
{
	char *text = sp_json_dumps_ex(record, SP_JSON_UNICODE, 2);

	return text ? sp_fs_write_text_atomic(h->record, text, NULL) : -1;
}

/**
 * @brief Reads the record.
 *
 * @param h  What to work on.
 * @return The record; NULL without an error when there is none.
 */

static sp_val *load_record(const struct session_handover *h)
{
	sp_val *record;
	char *text;

	if (!sp_fs_is_file(h->record))
		return NULL;

	text = sp_fs_read_text(h->record);

	if (!text)
		return NULL;

	record = sp_json_loads(text);

	if (!record || !spv_is_list(spv_get(record, "sessions"))) {
		sp_err_clear();

		return static_cast<sp_val*>(sp_raise(&HandoverError, "%s is not a record of sessions",
						     h->record));
	}

	return record;
}

/**
 * @brief Gives the last request sent to a session.
 *
 * An answer sent in the middle of a turn is not one.
 *
 * @param h        What to work on.
 * @param session  The bridge session id.
 * @return Its text; "" when none is recorded.
 */

static const char *last_request(const struct session_handover *h, const char *session)
{
	const char *path = sp_path_join(h->state_dir, "bridge", "sessions", session,
					"inputs.jsonl", NULL);
	const char *found = "";
	char *text = sp_fs_is_file(path) ? sp_fs_read_text(path) : NULL;
	Strv *lines;

	sp_err_clear();

	if (!text)
		return found;

	lines = sp_split(text, "\n");

	for (size_t i = 0; i < lines->len; i++) {
		sp_val *input = sp_empty(lines->items[i]) ? NULL : sp_json_loads(lines->items[i]);

		sp_err_clear();

		if (input && !spv_truthy(spv_get(input, "mid_turn")) && spv_get_str(input, "text"))
			found = spv_get_str(input, "text");
	}

	return found;
}

/**
 * @brief Waits for a session to have no turn running.
 *
 * @param h        What to work on.
 * @param session  The bridge session id.
 * @return 1 when it is idle, 0 when it is not in time or has exited; -1 with
 *         a pending error.
 */

static int wait_idle(const struct session_handover *h, const char *session)
{
	double deadline = sp_time_monotonic() + h->patience;

	for (;;) {
		sp_val *got = h->client->get_call("wait", spv_dict_of("session", spv_str(session),
								      "wait_seconds", spv_int(5),
								      NULL));
		const char *state;

		if (!got)
			return -1;

		state = sp_or(spv_get_str(got, "state"), "");

		if (sp_streq(state, "idle"))
			return 1;

		if (!sp_streq(state, "running") || sp_time_monotonic() >= deadline)
			return 0;

		if (sp_time_sleep(0.2) < 0)
			return -1;
	}
}

/**
 * @brief Tells whether a bridge serves the state directory.
 *
 * It holds a lock there for as long as it lives, whether it answers or not.
 *
 * @param h  What to work on.
 * @return true when one does.
 */

static bool bridge_exists(const struct session_handover *h)
{
	int fd = open(sp_path_join(h->state_dir, "connect", "bridge.lock", NULL),
		      O_RDONLY | O_CLOEXEC);
	bool held = fd >= 0 && flock(fd, LOCK_SH | LOCK_NB) != 0;

	if (fd >= 0)
		close(fd);

	return held;
}

/**
 * @brief Lists the bridge's live sessions, as the record keeps them.
 *
 * @param h  What to work on.
 * @return The list, empty when there is no bridge; NULL with a pending error,
 *         also when there is one and it does not answer.
 */

static sp_val *live_sessions(const struct session_handover *h)
{
	sp_val *found = spv_list(), *listed, *item;

	if (!h->client && bridge_exists(h))
		return static_cast<sp_val*>(sp_raise(&HandoverError, "a bridge runs and has no token"));

	if (!h->client)
		return found;

	listed = h->client->get_call("list_sessions", spv_dict());

	if (!listed) {
		/* One that is only slow has sessions, and they must not be lost. */

		if (!sp_err_is(&BridgeUnreachable) || bridge_exists(h))
			return NULL;

		fprintf(stderr, "bridge suspend: %s; no session is recorded\n", sp_err_msg());
		sp_err_clear();

		return found;
	}

	SPV_LIST_FOREACH(spv_get(listed, "bridge_sessions"), item) {
		const char *state = sp_or(spv_get_str(item, "state"), "");
		const char *session = spv_get_str(item, "session");
		sp_val *kept;

		if (!session || sp_startswith(state, "exited"))
			continue;

		kept = spv_dict_of("session", spv_str(session), "cwd", spv_get(item, "cwd"),
				   "command", spv_get(item, "command"),
				   "running", spv_bool(sp_streq(state, "running") &&
						       spv_get_int(item, "messages_sent", 0) > 0),
				   "request", spv_str(last_request(h, session)), NULL);

		if (spv_truthy(spv_get(item, "group")))
			spv_set(kept, "group", spv_get(item, "group"));

		spv_append(found, kept);
	}

	return found;
}

/**
 * @brief Captures every stored conversation in one checkpoint.
 *
 * @param h  What to work on.
 * @return The checkpoint's identifier; NULL with a pending error.
 */

static const char *checkpoint_conversations(const struct session_handover *h)
{
	CheckpointManager *manager = CheckpointManager::create(h->store, h->state_dir, NULL);
	Checkpoint *checkpoint;
	Strv *files;

	if (!manager)
		return NULL;

	checkpoint = manager->begin_checkpoint(HANDOVER_TASK, HANDOVER_SESSION);
	files = checkpoint ? sp_fs_glob(manager->workspace, "history-*.json") : NULL;

	if (!files)
		return NULL;

	for (size_t i = 0; i < files->len; i++)
		if (!manager->capture(checkpoint, files->items[i]))
			return NULL;

	return checkpoint->checkpoint_id;
}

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

int session_handover_suspend(const struct session_handover *h)
{
	sp_val *record = load_record(h), *sessions, *item;
	const char *checkpoint;

	if (sp_err())
		return -1;

	/*
	 * What was running is written down before anything is interrupted: a
	 * second run would find those sessions idle.
	 */

	if (!record) {
		sessions = live_sessions(h);

		if (!sessions)
			return -1;

		record = spv_dict_of("sessions", sessions, NULL);

		if (save_record(h, record) < 0)
			return -1;
	}

	sessions = spv_get(record, "sessions");

	if (spv_get_str(record, "checkpoint"))
		return (int)spv_len(sessions);

	SPV_LIST_FOREACH(sessions, item) {
		const char *session = spv_get_str(item, "session");
		int idle;

		if (!spv_truthy(spv_get(item, "running")))
			continue;

		if (!h->client)
			return sp_raise(&HandoverError, "session %s runs and the bridge has no token",
					session), -1;

		if (!h->client->get_call("interrupt", spv_dict_of("session", spv_str(session), NULL)))
			return -1;

		idle = wait_idle(h, session);

		if (idle < 0)
			return -1;

		if (!idle)
			return sp_raise(&HandoverError, "session %s did not stop its turn", session), -1;
	}

	checkpoint = checkpoint_conversations(h);

	if (!checkpoint)
		return -1;

	spv_set_str(record, "checkpoint", checkpoint);

	return save_record(h, record) < 0 ? -1 : (int)spv_len(sessions);
}

/**
 * @brief Tells whether bytes hold a conversation.
 *
 * @param bytes  The bytes.
 * @return true for a JSON list.
 */

static bool is_conversation(const struct sp_bytes *bytes)
{
	bool good = spv_is_list(sp_json_loads(sp_strndup((const char *)bytes->data, bytes->len)));

	sp_err_clear();

	return good;
}

/**
 * @brief Puts back the conversations that were lost or damaged since.
 *
 * One that merely differs was continued by someone, and is left as it is.
 *
 * @param h   What to work on.
 * @param id  The checkpoint's identifier.
 * @return 0, or -1 with a pending error.
 */

static int restore_conversations(const struct session_handover *h, const char *id)
{
	CheckpointManager *manager = CheckpointManager::create(h->store, h->state_dir, NULL);
	Checkpoint *checkpoint = manager ? manager->load(id, HANDOVER_TASK, HANDOVER_SESSION) : NULL;
	RollbackResult *result;
	const char *key;
	void *value;
	int damaged = 0;

	if (!checkpoint)
		return -1;

	if (checkpoint->status != CHECKPOINT_STATUS_ACTIVE)
		return 0;

	SP_MAP_FOREACH(checkpoint->paths, key, value) {
		struct sp_bytes *now = manager->current_bytes(checkpoint, key), *then;

		if (sp_err())
			return -1;

		then = manager->original_bytes(checkpoint, key);

		if (!then)
			return -1;

		if (now && (is_conversation(now) || !is_conversation(then)))
			continue;

		if (manager->record_mutation(checkpoint, key, HANDOVER_TASK, MUTATION_TYPE_NONE) < 0)
			return -1;

		fprintf(stderr, "bridge resume: %s is restored\n", key);
		damaged++;
	}

	if (!damaged)
		return manager->finalize(checkpoint);

	result = manager->rollback(checkpoint, true);

	if (!result)
		return -1;

	if (result->status != ROLLBACK_STATUS_SUCCESS)
		return sp_raise(&HandoverError, "the conversations could not be restored: %s",
				rollback_status_str(result->status)), -1;

	return 0;
}

/**
 * @brief Compares two command lines after the program.
 *
 * The program is the bridge's launcher, whose path a migration changes.
 *
 * @param former  The command recorded.
 * @param now     The command of the new session.
 * @return The arguments former has after those of now; NULL when former does
 *         not begin with them.
 */

static sp_val *further_arguments(const sp_val *former, const sp_val *now)
{
	if (spv_len(former) < spv_len(now) ||
	    !spv_eq(spv_slice(former, 1, (int64_t)spv_len(now)), spv_slice(now, 1, SP_END)))
		return NULL;

	return spv_slice(former, (int64_t)spv_len(now), SP_END);
}

/**
 * @brief Starts a session as a recorded one was.
 *
 * @param h     What to work on.
 * @param kept  The recorded session.
 * @return The new session's id; NULL with a pending error.
 */

static const char *start_again(const struct session_handover *h, const sp_val *kept)
{
	sp_val *arguments = spv_dict_of("cwd", spv_get(kept, "cwd"), "wait_seconds", spv_int(5), NULL);
	sp_val *started, *further;
	const char *session;

	if (spv_get(kept, "group"))
		spv_set(arguments, "group", spv_get(kept, "group"));

	/*
	 * A command line holds the bridge's flags, then the session's own: what
	 * a plain start gives tells them apart.
	 */

	for (int attempt = 0; attempt < 2; attempt++) {
		started = h->client->get_call("start_session", arguments);
		session = started ? spv_get_str(started, "session") : NULL;

		if (!session)
			return sp_err() ? NULL :
				static_cast<const char*>(sp_raise(&HandoverError,
								  "the bridge named no session"));

		if (sp_startswith(sp_or(spv_get_str(started, "state"), ""), "exited"))
			return static_cast<const char*>(sp_raise(&HandoverError,
					"it ends as soon as it starts: is its conversation open elsewhere?"));

		further = further_arguments(spv_get(kept, "command"), spv_get(started, "command"));

		if (further && !spv_len(further))
			return session;

		if (!h->client->get_call("stop_session",
					 spv_dict_of("session", spv_str(session), NULL)))
			return NULL;

		if (!further)
			break;

		spv_set(arguments, "args", further);
	}

	return static_cast<const char*>(sp_raise(&HandoverError,
			"the bridge now starts sessions with other flags"));
}

/**
 * @brief Writes what a session is told when its request is sent back.
 *
 * @param former       The session it replaces.
 * @param request      The request.
 * @param commit       The commit deployed.
 * @param rolled_back  The deployment was undone.
 * @return The message.
 */

static char *resume_message(const char *former, const char *request, const char *commit,
			    bool rolled_back)
{
	const char *what = rolled_back ?
		sp_fmt("The deployment of the SPEARKA harness at commit %s failed and the former "
		       "version is back. The checkout may be detached on the former commit: the "
		       "work is on its branch.", commit) :
		sp_fmt("The SPEARKA harness was redeployed at commit %s.", commit);

	return sp_fmt("%s Session %s was interrupted for it while it worked on the request below; "
		      "this session replaces it, with the same conversation. Look at the present "
		      "state of the files and repositories first, then continue from where the work "
		      "stopped, without doing again what is done.\n\nThe request was:\n%s",
		      what, former, request);
}

/**
 * @brief Resumes one recorded session.
 *
 * Each stage is recorded before the next: a request may be lost to a crash
 * between two of them, never sent twice.
 *
 * @param h            What to work on.
 * @param record       The whole record.
 * @param kept         The session in it.
 * @param commit       The commit deployed.
 * @param rolled_back  The deployment was undone.
 * @return 0, or -1 with a pending error.
 */

static int resume_one(const struct session_handover *h, sp_val *record, sp_val *kept,
		      const char *commit, bool rolled_back)
{
	const char *former = spv_get_str(kept, "session");
	const char *request = sp_or(spv_get_str(kept, "request"), "");
	const char *session = spv_get_str(kept, "resumed_as");
	int idle;

	if (!session) {
		session = start_again(h, kept);

		if (!session)
			return -1;

		spv_set_str(kept, "resumed_as", session);

		if (save_record(h, record) < 0)
			return -1;

		printf("session %s continues as %s\n", former, session);
	}

	if (!spv_truthy(spv_get(kept, "running")) || spv_truthy(spv_get(kept, "sent")))
		return 0;

	if (sp_empty(request) || request[0] == '!' || request[0] == '/') {
		printf("session %s: its last command is not run again\n", session);

		return 0;
	}

	idle = wait_idle(h, session);

	if (idle < 0)
		return -1;

	if (!idle)
		return sp_raise(&HandoverError, "session %s does not reach its prompt", session), -1;

	spv_set_bool(kept, "sent", true);

	if (save_record(h, record) < 0)
		return -1;

	return h->client->get_call("send", spv_dict_of(
			"session", spv_str(session), "message",
			spv_str(resume_message(former, request, commit, rolled_back)),
			"wait_seconds", spv_int(1), NULL)) ? 0 : -1;
}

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
			    bool rolled_back)
{
	sp_val *record = load_record(h), *live, *item, *other;
	const char *checkpoint;
	int left = 0;

	if (!record)
		return sp_err() ? -1 : (sp_raise(&HandoverError, "no record at %s", h->record), -1);

	checkpoint = spv_get_str(record, "checkpoint");

	if (checkpoint && restore_conversations(h, checkpoint) < 0)
		return -1;

	if (!spv_len(spv_get(record, "sessions")))
		return 0;

	if (!h->client)
		return sp_raise(&HandoverError, "the bridge has no token"), -1;

	/*
	 * Undone before its container was stopped, a session is still there, and
	 * the bridge knows it.
	 */

	live = live_sessions(h);

	if (!live)
		return -1;

	SPV_LIST_FOREACH(spv_get(record, "sessions"), item) {
		const char *session = spv_get_str(item, "session");

		SPV_LIST_FOREACH(live, other) {
			if (!spv_get_str(item, "resumed_as") &&
			    sp_streq(spv_get_str(other, "session"), session))
				spv_set_str(item, "resumed_as", session);
		}

		if (resume_one(h, record, item, commit, rolled_back) == 0)
			continue;

		fprintf(stderr, "bridge resume: session %s is left behind: %s\n", session,
			sp_err_msg());
		sp_err_clear();
		left++;
	}

	return left;
}

/**
 * @brief Reads the command line of either half.
 *
 * @param parser  The parser, with the half's own options.
 * @param argc    Argument count.
 * @param argv    Argument vector.
 * @param h       Receives what to work on.
 * @return The arguments; NULL when the program is to end with
 *         Args::exit_code().
 */

static sp_val *read_arguments(Args *parser, int argc, char **argv, struct session_handover *h)
{
	const char *token;
	sp_val *args;

	parser->add("--record", SP_TEMP(struct sp_args_opt, { .required = true,
		.help = "file the sessions are recorded in" }));
	parser->add("--store", SP_TEMP(struct sp_args_opt, { .required = true,
		.help = "directory of the checkpoint of the conversations" }));
	parser->add("--state-dir", SP_TEMP(struct sp_args_opt, {
		.dflt = spv_str(sp_env_get("SPEARKA_STATE_DIR", "/state")) }));
	parser->add("--url", SP_TEMP(struct sp_args_opt, {
		.dflt = spv_str(sp_env_get("SPEARKA_BRIDGE_URL", bridge_watch_default_url())) }));
	args = parser->parse_argv(argc, argv);

	if (!args)
		return NULL;

	h->state_dir = Args::get_str(args, "state_dir");
	h->record = Args::get_str(args, "record");
	h->store = Args::get_str(args, "store");
	h->patience = 60;
	token = bridge_watch_load_token(h->state_dir);
	sp_err_clear();
	h->client = token ? Client::create(Args::get_str(args, "url"), token) : NULL;

	/* Listing the sessions also reads the audit, which grows for ever. */

	if (h->client)
		h->client->read_timeout = 180;

	return args;
}

/**
 * @brief Reports the pending error of a half.
 *
 * @param name  The half.
 * @return 1.
 */

static int failed(const char *name)
{
	fprintf(stderr, "bridge %s: %s\n", name, sp_err_msg());
	sp_err_clear();

	return 1;
}

/**
 * @brief Runs "spearka-chat bridge suspend".
 *
 * @param argc  Number of arguments, the program name included.
 * @param argv  --record FILE --store DIR [--state-dir DIR] [--url URL].
 * @return 0; 1 on failure; 2 on a usage error.
 */

int session_handover_suspend_main(int argc, char **argv)
{
	struct sp_args_parser_opt popts = {
		.prog = "spearka-chat bridge suspend",
		.description = "Interrupt the bridge's sessions and record them, before a redeployment.",
	};
	Args *parser = Args::create(&popts);
	struct session_handover h;
	int count;

	if (!read_arguments(parser, argc, argv, &h))
		return Args::exit_code();

	count = session_handover_suspend(&h);

	if (count < 0)
		return failed("suspend");

	printf("%d session(s) recorded\n", count);

	return 0;
}

/**
 * @brief Runs "spearka-chat bridge resume".
 *
 * @param argc  Number of arguments, the program name included.
 * @param argv  As for suspend, with --commit ID and [--rolled-back].
 * @return 0; 1 when a session was left behind or on failure; 2 on a usage
 *         error.
 */

int session_handover_resume_main(int argc, char **argv)
{
	struct sp_args_parser_opt popts = {
		.prog = "spearka-chat bridge resume",
		.description = "Start the recorded sessions again, after a redeployment.",
	};
	Args *parser = Args::create(&popts);
	struct session_handover h;
	sp_val *args;
	int left;

	parser->add("--commit", SP_TEMP(struct sp_args_opt, { .required = true,
		.help = "the commit that was deployed" }));
	parser->add("--rolled-back", SP_TEMP(struct sp_args_opt, {
		.action = SP_ARGS_STORE_TRUE, .help = "the deployment failed and was undone" }));
	args = read_arguments(parser, argc, argv, &h);

	if (!args)
		return Args::exit_code();

	left = session_handover_resume(&h, Args::get_str(args, "commit"),
				       spv_truthy(Args::get(args, "rolled_back")));

	if (left < 0)
		return failed("resume");

	return left ? 1 : 0;
}
