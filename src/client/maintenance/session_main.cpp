/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */

#include <client/maintenance/session.h>

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace sp_maintenance;

namespace {

// The status of a client whose command has no exit status to give.

constexpr int no_status = 125;

constexpr const char *usage =
	"spearka-session --auto\n"
	"    runs the dedicated session host in the foreground, on its\n"
	"    private Unix socket, only when its owner activates it\n"
	"spearka-session --auto --container DIR\n"
	"    the same for one container, which has DIR mounted; the launcher\n"
	"    runs it (spearka --host-session), and it ends with the launcher\n"
	"spearka-session [--client] [--socket PATH] [--timeout SECONDS] -- COMMAND\n"
	"    asks the host listening on PATH ($SPEARKA_SESSION_SOCKET by default)\n"
	"    to run COMMAND, one argument given to its shell unchanged, for at\n"
	"    most SECONDS (60 by default)\n";

/**
 * @brief Describes one output of a command.
 *
 * @param name       The name of the output.
 * @param text       What was received of it.
 * @param truncated  Whether some of it was dropped.
 * @return Its part of the report.
 */

std::string output_size(const char *name, const std::string &text, bool truncated)
{
	return std::string(", ") + name + " " + std::to_string(text.size()) + " bytes" + (truncated ? " (truncated)" : "");
}

/**
 * @brief Prints a reply: the report first, then what the command wrote.
 *
 * The report is the first line of standard error and gives the size of each
 * output, so that nothing the command wrote can pass for it.
 *
 * @param reply  The reply.
 * @return The exit status of the client.
 */

int print_reply(const SessionReply &reply)
{
	std::string line = std::string("spearka-session: ") + stage_name(reply.stage);
	int status = no_status;
	if (reply.stage == SessionStage::ended && reply.signal) {
		line += ", signal " + std::to_string(reply.signal);
		status = 128 + static_cast<int>(reply.signal);
	} else if (reply.stage == SessionStage::ended) {
		line += ", exit " + std::to_string(reply.exit_code);
		status = static_cast<int>(reply.exit_code);
	}
	if (reply.stopped)
		line += ", stopped by the host";
	line += output_size("stdout", reply.out, reply.out_truncated);
	line += output_size("stderr", reply.err, reply.err_truncated);
	if (!reply.why.empty())
		line += ": " + reply.why;

	std::fprintf(stderr, "%s\n", line.c_str());
	std::fwrite(reply.out.data(), 1, reply.out.size(), stdout);
	std::fwrite(reply.err.data(), 1, reply.err.size(), stderr);
	if (std::fflush(stdout) != 0 || std::ferror(stdout))
		return no_status;
	return status;
}

/**
 * @brief Runs the client: one request to the host of an explicit socket.
 *
 * A session the bridge drives is refused: its messages come from a remote
 * client. This is a guard against a mistake, not a barrier.
 *
 * @param args  The arguments, --client left out.
 * @return The exit status of the client; 2 on a usage error.
 */

int run_client(const std::vector<std::string> &args)
{
	const char *given = std::getenv("SPEARKA_SESSION_SOCKET");
	std::string socket_path = given ? given : "";
	uint32_t seconds = 60;
	size_t i = 0;
	for (; i + 1 < args.size() && args[i] != "--"; i += 2) {
		const std::string &value = args[i + 1];
		if (args[i] == "--socket") {
			socket_path = value;
		} else if (args[i] == "--timeout") {
			const char *end = value.data() + value.size();
			const auto parsed = std::from_chars(value.data(), end, seconds);
			if (parsed.ec != std::errc() || parsed.ptr != end || seconds == 0 ||
			    seconds > SessionLimits::max_timeout_ms / 1000) {
				std::fputs("spearka-session: --timeout takes 1 to 3600 seconds\n", stderr);
				return 2;
			}
		} else {
			break;
		}
	}
	if (i + 2 != args.size() || args[i] != "--") {
		std::fputs(usage, stderr);
		return 2;
	}
	if (std::getenv("SPEARKA_BRIDGE_SESSION")) {
		std::fputs("spearka-session: not used from a session the bridge drives\n", stderr);
		return 2;
	}
	if (socket_path.empty()) {
		std::fputs("spearka-session: no session host: give --socket PATH, or start the container with "
			   "spearka --host-session\n",
			   stderr);
		return 2;
	}

	SessionReply reply;
	const std::string error = session_client(socket_path, { seconds * 1000, args[i + 1] }, reply);
	if (!error.empty()) {
		std::fprintf(stderr, "spearka-session: no reply: %s\n", error.c_str());
		return no_status;
	}
	return print_reply(reply);
}

} // namespace

/**
 * @brief Runs the session host, or its client.
 *
 * The host is a host-native process in the foreground. It runs only when its
 * owner activates it with --auto; without that option it refuses and starts
 * nothing. The client is run when a command is given, after "--".
 *
 * @param argc  Argument count.
 * @param argv  Argument vector, the program name first.
 * @return For the host, 0 when it was stopped, 1 on a refusal; for the client,
 *         the status of the command, or 125; 2 on a usage error.
 */

int main(int argc, char **argv)
{
	const std::vector<std::string> args(argv + (argc > 0), argv + argc);
	if (!args.empty() && (args[0] == "-h" || args[0] == "--help")) {
		std::fputs(usage, stderr);
		return 0;
	}
	if (!args.empty() && args[0] == "--client")
		return run_client({ args.begin() + 1, args.end() });
	if (!args.empty() && (args[0] == "--" || args[0] == "--socket" || args[0] == "--timeout"))
		return run_client(args);

	std::string why;
	int status = 2;
	if (args.size() == 1 && args[0] == "--auto")
		status = session_host(true, why);
	else if (args.size() == 3 && args[0] == "--auto" && args[1] == "--container" && !args[2].empty())
		status = session_host(true, why, args[2]);
	else if (args.empty())
		status = session_host(false, why);
	else
		std::fputs("spearka-session: unknown option\n", stderr);

	if (!why.empty())
		std::fprintf(stderr, "spearka-session: %s\n", why.c_str());
	return status;
}
