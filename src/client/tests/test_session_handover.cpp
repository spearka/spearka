/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Tests of the sessions carried over a redeployment, against a fake bridge. */

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <client/bridge/bridge_watch.h>
#include <client/bridge/session_handover.h>
#include <common/sp_fs.h>
#include <common/sp_test.h>

/**
 * @brief A bridge: the sessions it knows, and what it was asked.
 */

struct fake_bridge {
	sp_val *sessions;
	const char *flag;	/**< The permission flag it gives its sessions. */
	const char *sent;	/**< The last message; NULL before one. */
	int interrupts, starts, stops, sends;
	bool stuck;		/**< Its turns never end. */
	bool silent;		/**< It does not answer. */
};

/**
 * @brief Finds a session of the bridge.
 *
 * @param bridge  The bridge.
 * @param name    The session id.
 * @return The session; NULL with a pending error when there is none.
 */

static sp_val *session_named(struct fake_bridge *bridge, const char *name)
{
	sp_val *item;

	SPV_LIST_FOREACH(bridge->sessions, item) {
		if (sp_streq(spv_get_str(item, "session"), name))
			return item;
	}

	return static_cast<sp_val*>(sp_raise(&WatchError, "no session %s", name));
}

/**
 * @brief Answers a tool as the bridge would.
 *
 * @param ctx        The struct fake_bridge.
 * @param name       The tool.
 * @param arguments  Its arguments.
 * @return The tool's answer; NULL with a pending error.
 */

static sp_val *fake_call(void *ctx, const char *name, const sp_val *arguments)
{
	struct fake_bridge *bridge = static_cast<struct fake_bridge*>(ctx);
	sp_val *mine;

	if (bridge->silent)
		return static_cast<sp_val*>(sp_raise(&BridgeUnreachable, "timed out"));

	if (sp_streq(name, "list_sessions"))
		return spv_dict_of("bridge_sessions", bridge->sessions, NULL);

	if (sp_streq(name, "start_session")) {
		sp_val *command = spv_list_of(2, spv_str("/new/launcher"), spv_str(bridge->flag));
		sp_val *arg;

		SPV_LIST_FOREACH(spv_get(arguments, "args"), arg)
			spv_append(command, arg);

		mine = spv_dict_of("session", spv_str(sp_fmt("new%d", ++bridge->starts)),
				   "state", spv_str("idle"), "cwd", spv_get(arguments, "cwd"),
				   "command", command, "messages_sent", spv_int(0), NULL);
		spv_append(bridge->sessions, mine);

		return mine;
	}

	mine = session_named(bridge, spv_get_str(arguments, "session"));

	if (!mine)
		return NULL;

	if (sp_streq(name, "interrupt")) {
		bridge->interrupts++;

		if (!bridge->stuck)
			spv_set_str(mine, "state", "idle");
	} else if (sp_streq(name, "stop_session")) {
		bridge->stops++;
		spv_set_str(mine, "state", "exited (0)");
	} else if (sp_streq(name, "send")) {
		bridge->sends++;
		bridge->sent = spv_get_str(arguments, "message");
	}

	return mine;
}

/**
 * @brief A state directory with one conversation and one session at work.
 *
 * @param h        Receives what to work on.
 * @param bridge   Receives the bridge.
 * @param request  The session's request.
 */

static void prepare(struct session_handover *h, struct fake_bridge *bridge, const char *request)
{
	const char *top = sp_fs_mkdtemp("handover-test-", NULL, NULL);
	const char *inputs;

	h->state_dir = sp_path_join(top, "state", NULL);
	h->record = sp_path_join(top, "sessions.json", NULL);
	h->store = sp_path_join(top, "store", NULL);
	h->patience = 0;
	inputs = sp_path_join(h->state_dir, "bridge", "sessions", "old", NULL);
	SP_EXPECT_INT(sp_fs_mkdir(inputs, 0700, true, true), 0);
	SP_EXPECT_INT(sp_fs_write_text(sp_path_join(inputs, "inputs.jsonl", NULL), sp_cat(
		sp_json_dumps(spv_dict_of("text", spv_str(request), "mid_turn", spv_bool(false),
					  NULL)), "\n",
		"{\"text\": \"yes\", \"mid_turn\": true}\n", NULL)), 0);
	SP_EXPECT_INT(sp_fs_write_text(sp_path_join(h->state_dir, "history-a.json", NULL),
				       "[{\"role\": \"user\"}]"), 0);
	*bridge = {};
	bridge->flag = "--auto";
	bridge->sessions = sp_json_loads(
		"[{\"session\": \"old\", \"state\": \"running\", \"cwd\": \"/w\", \"messages_sent\": 2,"
		" \"command\": [\"/old/launcher\", \"--auto\", \"--single-root\"]},"
		" {\"session\": \"gone\", \"state\": \"exited (0)\", \"messages_sent\": 1}]");
	h->client = Client::create("http://127.0.0.1:1/mcp", "t");
	h->client->call = fake_call;
	h->client->call_ctx = bridge;
}

/**
 * @brief The turn is ended, then continued once, with the session's own flags.
 */

static void test_round_trip(void)
{
	struct session_handover h;
	struct fake_bridge bridge;

	prepare(&h, &bridge, "port the driver");
	SP_EXPECT_INT(session_handover_suspend(&h), 1);
	SP_EXPECT_INT(bridge.interrupts, 1);

	/* A second run neither interrupts again nor forgets what was running. */

	SP_EXPECT_INT(session_handover_suspend(&h), 1);
	SP_EXPECT_INT(bridge.interrupts, 1);

	/* The new bridge knows none of the former sessions. */

	bridge.sessions = spv_list();
	SP_EXPECT_INT(session_handover_resume(&h, "c0ffee", false), 0);
	SP_EXPECT_INT(bridge.starts, 2);
	SP_EXPECT_INT(bridge.stops, 1);
	SP_EXPECT_INT(bridge.sends, 1);
	SP_EXPECT(sp_contains(bridge.sent, "port the driver"));
	SP_EXPECT(sp_contains(bridge.sent, "c0ffee"));
	SP_EXPECT_INT(session_handover_resume(&h, "c0ffee", false), 0);
	SP_EXPECT_INT(bridge.starts, 2);
	SP_EXPECT_INT(bridge.sends, 1);
}

/**
 * @brief An operator command is not run a second time.
 */

static void test_command_not_repeated(void)
{
	struct session_handover h;
	struct fake_bridge bridge;

	prepare(&h, &bridge, "!run make install");
	SP_EXPECT_INT(session_handover_suspend(&h), 1);
	bridge.sessions = spv_list();
	SP_EXPECT_INT(session_handover_resume(&h, "c0ffee", false), 0);
	SP_EXPECT_INT(bridge.sends, 0);
}

/**
 * @brief A session is not continued with more rights than it had.
 */

static void test_other_mode(void)
{
	struct session_handover h;
	struct fake_bridge bridge;

	prepare(&h, &bridge, "port the driver");
	spv_set(spv_at(bridge.sessions, 0), "command",
		sp_json_loads("[\"/old/launcher\", \"--ask\"]"));
	SP_EXPECT_INT(session_handover_suspend(&h), 1);
	bridge.sessions = spv_list();
	SP_EXPECT_INT(session_handover_resume(&h, "c0ffee", false), 1);
	SP_EXPECT_INT(bridge.sends, 0);
	SP_EXPECT_INT(bridge.stops, 1);
}

/**
 * @brief Undone before the container stopped, the same session goes on.
 */

static void test_same_bridge(void)
{
	struct session_handover h;
	struct fake_bridge bridge;

	prepare(&h, &bridge, "port the driver");
	SP_EXPECT_INT(session_handover_suspend(&h), 1);
	SP_EXPECT_INT(session_handover_resume(&h, "c0ffee", true), 0);
	SP_EXPECT_INT(bridge.starts, 0);
	SP_EXPECT_INT(bridge.sends, 1);
	SP_EXPECT(sp_contains(bridge.sent, "failed"));
}

/**
 * @brief A turn that does not end is an error, and nothing is checkpointed.
 */

static void test_stuck(void)
{
	struct session_handover h;
	struct fake_bridge bridge;

	prepare(&h, &bridge, "port the driver");
	bridge.stuck = true;
	SP_EXPECT_INT(session_handover_suspend(&h), -1);
	SP_EXPECT(sp_err_is(&HandoverError));
	sp_err_clear();
	SP_EXPECT(!sp_fs_is_dir(h.store));
}

/**
 * @brief A bridge that does not answer is an error; none at all is not.
 */

static void test_silent(void)
{
	struct session_handover h;
	struct fake_bridge bridge;
	const char *lock;
	int fd;

	prepare(&h, &bridge, "port the driver");
	bridge.silent = true;
	lock = sp_path_join(h.state_dir, "connect", NULL);
	SP_EXPECT_INT(sp_fs_mkdir(lock, 0700, true, true), 0);
	fd = open(sp_path_join(lock, "bridge.lock", NULL), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
	SP_EXPECT_INT(flock(fd, LOCK_EX), 0);
	SP_EXPECT_INT(session_handover_suspend(&h), -1);
	SP_EXPECT(sp_err_is(&BridgeUnreachable));
	sp_err_clear();
	SP_EXPECT(!sp_fs_is_file(h.record));
	close(fd);
	SP_EXPECT_INT(session_handover_suspend(&h), 0);
}

/**
 * @brief A lost or damaged conversation comes back; a continued one stays.
 */

static void test_conversations(void)
{
	static const char *const now[][2] = {
		{ NULL, "[{\"role\": \"user\"}]" },
		{ "[{\"ro", "[{\"role\": \"user\"}]" },
		{ "[1, 2]", "[1, 2]" },
	};

	for (size_t i = 0; i < SP_ARRAY_LEN(now); i++) {
		struct session_handover h;
		struct fake_bridge bridge;
		const char *path;

		prepare(&h, &bridge, "port the driver");
		path = sp_path_join(h.state_dir, "history-a.json", NULL);
		SP_EXPECT_INT(session_handover_suspend(&h), 1);

		if (now[i][0])
			SP_EXPECT_INT(sp_fs_write_text(path, now[i][0]), 0);
		else
			SP_EXPECT_INT(sp_fs_unlink(path, false), 0);

		SP_EXPECT_INT(session_handover_resume(&h, "c0ffee", false), 0);
		SP_EXPECT_STR(sp_fs_read_text(path), now[i][1]);
	}
}

/**
 * @brief Runs every test of this file.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();
	SP_RUN(test_round_trip);
	SP_RUN(test_command_not_repeated);
	SP_RUN(test_other_mode);
	SP_RUN(test_same_bridge);
	SP_RUN(test_stuck);
	SP_RUN(test_silent);
	SP_RUN(test_conversations);

	return sp_test_report();
}
