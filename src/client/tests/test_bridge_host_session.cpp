/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Tests of the bridge's host_command tool: absent without the operator's
 * flag, refused in a container and off the loopback, and the real exchange
 * with the function the session host serves its clients with.
 */

#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

#include <client/bridge/bridge_host_session.h>
#include <client/bridge/chatgpt_bridge.h>
#include <client/maintenance/session.h>
#include <client/maintenance/turn_gate.h>
#include <common/sp_fs.h>
#include <common/sp_test.h>

using namespace sp_maintenance;

/**
 * @brief Builds a bridge, with or without a session host.
 *
 * @param socket_path  The socket; NULL for no session host.
 * @return The bridge.
 */

static Bridge *bridge_with(const char *socket_path)
{
	HostSession *host = NULL;

	/* Built by hand: create() refuses in the container an image is tested in. */

	if (socket_path) {
		host = SP_NEW(HostSession);
		host->socket_path = socket_path;
	}

	/* A command takes the lock of the turns, in the state directory. */

	return Bridge::create("/bin/true", Strv::of("/tmp", NULL),
			      sp_fs_mkdtemp("bridge-host-state-", "", NULL), "/tmp/x",
			      SP_TEMP(struct bridge_opts, { .host_session = host }));
}

/**
 * @brief A command is not begun during a deployment, and gives its lock back.
 */

static void test_deployment(void)
{
	Bridge *bridge = bridge_with("/nonexistent/host.sock");
	sp_val *command = sp_json_loads("{\"command\": \"true\"}");
	bool busy = false;
	int gate = turn_gate_take(bridge->state_dir, true, busy);

	SP_EXPECT(gate >= 0);
	SP_EXPECT(!bridge->call(HOST_SESSION_TOOL, command));
	SP_EXPECT(sp_contains(sp_err_msg(), "being redeployed"));
	sp_err_clear();
	turn_gate_release(gate);

	SP_EXPECT(!bridge->call(HOST_SESSION_TOOL, command));
	SP_EXPECT(!sp_contains(sp_err_msg(), "being redeployed"));
	sp_err_clear();
	gate = turn_gate_take(bridge->state_dir, true, busy);
	SP_EXPECT(gate >= 0);
	turn_gate_release(gate);
}

/**
 * @brief Without the flag the tool does not exist; with it, it is listed.
 */

static void test_activation(void)
{
	Bridge *off = bridge_with(NULL), *on = bridge_with("/nonexistent/host.sock");
	sp_val *call = sp_json_loads("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\","
				     "\"params\":{\"name\":\"host_command\",\"arguments\":"
				     "{\"command\":\"true\"}}}");
	Reply *reply;

	SP_EXPECT(!off->has_tool(HOST_SESSION_TOOL) && !off->has_tool(NULL));
	SP_EXPECT_INT(spv_len(off->tools()), spv_len(chatgpt_bridge_tools()));
	SP_EXPECT(!off->call(HOST_SESSION_TOOL, spv_dict()));
	SP_EXPECT_STR(sp_err_msg(), "unknown tool: host_command");
	sp_err_clear();
	reply = chatgpt_bridge_respond(off, call, spv_dict(), NULL);
	SP_EXPECT_INT(spv_get_int(spv_get(reply->body, "error"), "code", 0),
		      CHATGPT_BRIDGE_INVALID_PARAMS);

	SP_EXPECT(on->has_tool(HOST_SESSION_TOOL) && on->has_tool("send"));
	SP_EXPECT_INT(spv_len(on->tools()), spv_len(chatgpt_bridge_tools()) + 1);

	/* The flag alone runs nothing: no host has been activated. */

	reply = chatgpt_bridge_respond(on, call, spv_dict(), NULL);
	SP_EXPECT(spv_truthy(spv_get(spv_get(reply->body, "result"), "isError")));
}

/**
 * @brief What the operator's flag is refused for.
 */

static void test_create(void)
{
	SP_EXPECT(!HostSession::create("host.sock", "127.0.0.1"));
	SP_EXPECT(sp_err_is(&ValueError));
	sp_err_clear();
	SP_EXPECT(!HostSession::create("/x/host.sock", "0.0.0.0"));
	SP_EXPECT(sp_err_is(&ValueError));
	sp_err_clear();

	if (process_error().empty()) {
		SP_EXPECT(HostSession::create("/x/host.sock", "127.0.0.1"));
	} else {
		SP_EXPECT(!HostSession::create("/x/host.sock", "127.0.0.1"));
		SP_EXPECT(sp_err_is(&ValueError));
		sp_err_clear();
	}
}

/**
 * @brief Arguments refused before the host is reached.
 */

static void test_arguments(void)
{
	static const char *const wrong[] = {
		"{}",
		"{\"command\": \"\"}",
		"{\"command\": 3}",
		"{\"command\": \"true\", \"timeout_seconds\": 0}",
		"{\"command\": \"true\", \"timeout_seconds\": 111}",
		"{\"command\": \"true\", \"timeout_seconds\": \"5\"}",
		"{\"command\": \"true\", \"max_chars\": 10}",
	};
	Bridge *bridge = bridge_with("/nonexistent/host.sock");

	for (size_t i = 0; i < SP_ARRAY_LEN(wrong); i++) {
		SP_EXPECT(!bridge->call(HOST_SESSION_TOOL, sp_json_loads(wrong[i])));
		SP_EXPECT(sp_err_is(&chatgpt_bridge_ToolError) &&
			  sp_contains(sp_err_msg(), " must be "));
		sp_err_clear();
	}
}

/**
 * @brief Runs one tool call against a host that serves one client.
 *
 * @param bridge       The bridge.
 * @param socket_path  The socket it was given.
 * @param listener     The listening socket.
 * @param arguments    The arguments, as JSON text.
 * @return What the tool answered; NULL with a pending error.
 */

static sp_val *served(Bridge *bridge, const char *socket_path, int listener, const char *arguments)
{
	sp_val *answer;

	std::thread host([&] {
		Descriptor client(accept4(listener, NULL, NULL, SOCK_CLOEXEC));

		serve_session_client(client.fd, socket_path, getuid());
	});
	answer = bridge->call(HOST_SESSION_TOOL, sp_json_loads(arguments));
	host.join();

	return answer;
}

/**
 * @brief The real exchange, over a private and activated socket.
 */

static void test_exchange(void)
{
	char *dir = sp_path_resolve(sp_fs_mkdtemp("bridge-host-", "", NULL), false);
	char *path = sp_path_join(dir, "host.sock", NULL);
	Bridge *bridge = bridge_with(path);
	sp_val *command = sp_json_loads("{\"command\": \"true\"}");
	struct sockaddr_un addr = {};
	sp_val *answer;

	/* The native client refuses as root: nothing goes around it. */

	if (!client_process_error().empty()) {
		SP_EXPECT(!bridge->call(HOST_SESSION_TOOL, command));
		SP_EXPECT(sp_contains(sp_err_msg(), "not used as root"));
		sp_err_clear();
		sp_fs_rmtree(dir, true);

		return;
	}

	Descriptor listener(socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0));

	addr.sun_family = AF_UNIX;
	SP_EXPECT(strlen(path) < sizeof(addr.sun_path));
	strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
	SP_EXPECT(chmod(dir, 0700) == 0);
	SP_EXPECT(bind(listener.fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
	SP_EXPECT(chmod(path, 0600) == 0 && listen(listener.fd, 4) == 0);

	/* The socket alone is not enough: the host's activation is asked for. */

	SP_EXPECT(!bridge->call(HOST_SESSION_TOOL, command));
	SP_EXPECT(sp_contains(sp_err_msg(), "not activated"));
	sp_err_clear();
	SP_EXPECT(write_activation(sp_path_join(dir, "activation", NULL)).empty());

	answer = served(bridge, path, listener.fd,
			"{\"command\": \"printf hello; printf 'a\\\\000\\\\377b' >&2; exit 3\"}");
	SP_EXPECT_STR(sp_json_dumps_ex(answer, SP_JSON_UNICODE | SP_JSON_COMPACT, -1),
		      "{\"stage\":\"ended\",\"exit_code\":3,\"signal\":null,\"stopped\":false,"
		      "\"reason\":null,\"stdout\":\"hello\",\"stdout_truncated\":false,"
		      "\"stderr\":\"a\xEF\xBF\xBD\xEF\xBF\xBD" "b\",\"stderr_truncated\":false}");

	answer = served(bridge, path, listener.fd,
			"{\"command\": \"sleep 30\", \"timeout_seconds\": 1}");
	SP_EXPECT(!spv_get(answer, "exit_code"));
	SP_EXPECT_INT(spv_get_int(answer, "signal", 0), SIGKILL);
	SP_EXPECT(spv_truthy(spv_get(answer, "stopped")));

	answer = served(bridge, path, listener.fd,
			"{\"command\": \"head -c 5000 /dev/zero | tr '\\\\0' x\", "
			"\"max_chars\": 1000}");
	SP_EXPECT_INT(strlen(spv_get_str(answer, "stdout")), 1000);
	SP_EXPECT(spv_truthy(spv_get(answer, "stdout_truncated")));

	sp_fs_rmtree(dir, true);
}

/**
 * @brief Runs every test of this file.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();
	SP_RUN(test_activation);
	SP_RUN(test_create);
	SP_RUN(test_arguments);
	SP_RUN(test_deployment);
	SP_RUN(test_exchange);

	return sp_test_report();
}
