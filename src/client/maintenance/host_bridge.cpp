/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Recognizes the bridge that runs on the host itself, and what it was started with. */
#include "controller.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sp_maintenance {

namespace fs = std::filesystem;

// Where the command line spearka-connect gives flock names what it runs.

static constexpr size_t lock_index = 4;
static constexpr size_t program_index = 5;
static constexpr size_t options_index = 8;

struct Process {
	std::string pid;
	std::vector<std::string> args;
};

/**
 * @brief Gives the value of a variable of the environment.
 *
 * @param name      The variable.
 * @param fallback  What an unset or empty one stands for.
 * @return The value.
 */

static std::string variable(const char *name, const std::string &fallback)
{
	const char *value = getenv(name);

	return value && *value ? value : fallback;
}

/**
 * @brief Checks a thinking profile, as spearka-connect keeps it.
 *
 * @param thinking  "unrestricted", "off" or "bounded N".
 * @return true when it is one.
 */

static bool thinking_ok(const std::string &thinking)
{
	const std::string bounded = "bounded ";

	if (thinking == "unrestricted" || thinking == "off")
		return true;

	if (!thinking.starts_with(bounded))
		return false;

	const std::string budget = thinking.substr(bounded.size());

	return !budget.empty() && budget.size() <= 9 && budget[0] != '0' &&
		budget.find_first_not_of("0123456789") == std::string::npos;
}

/**
 * @brief Checks the settings of a bridge of the host.
 *
 * @param host  The settings.
 * @return true when a bridge can be started with them.
 */

bool host_bridge_ok(const HostBridge &host)
{
	return (host.mode == "safe" || host.mode == "ask" || host.mode == "auto") &&
		thinking_ok(host.thinking) && (host.session.empty() || path_ok(host.session)) &&
		path_ok(host.root) && path_ok(host.run);
}

/**
 * @brief Tells whether a bridge serves a state directory, wherever it runs.
 *
 * @param state  The state directory.
 * @param held   Receives the answer.
 * @return true when it could be told.
 */

bool bridge_held(const std::string &state, bool &held)
{
	const int fd = open((state + "/connect/bridge.lock").c_str(), O_RDONLY | O_CLOEXEC);

	held = false;

	if (fd < 0)
		return errno == ENOENT;

	const bool taken = flock(fd, LOCK_SH | LOCK_NB) == 0;
	const bool busy = !taken && errno == EWOULDBLOCK;

	close(fd);
	held = busy;

	return taken || busy;
}

/**
 * @brief Finds the processes of the host that hold one lock of spearka-connect.
 *
 * A container shares the state directory and the user, and may give its own
 * process any command line: only the PID namespace of the controller counts.
 *
 * @param proc   The process file system.
 * @param lock   The path of the lock.
 * @param found  Receives them.
 * @param why    Receives the reason of a failure.
 * @return true when the processes could be read.
 */

static bool lock_holders(const std::string &proc, const std::string &lock,
			 std::vector<Process> &found, std::string &why)
{
	const std::vector<std::string> start{"flock", "-n", "-E", "75", lock};
	std::error_code ec;
	const fs::path here = fs::read_symlink(proc + "/self/ns/pid", ec);

	if (ec) {
		why = "the processes of the host cannot be read";
		return false;
	}

	fs::directory_iterator entry(proc, ec), end;

	for (; !ec && entry != end; entry.increment(ec)) {
		const std::string pid = entry->path().filename().string();
		const std::string at = entry->path().string();

		if (pid.find_first_not_of("0123456789") != std::string::npos)
			continue;

		std::ifstream in(at + "/cmdline", std::ios::binary);
		const std::string text{std::istreambuf_iterator<char>(in), {}};
		std::vector<std::string> args;

		for (size_t from = 0; from < text.size();) {
			const size_t to = std::min(text.find('\0', from), text.size());

			args.push_back(text.substr(from, to - from));
			from = to + 1;
		}

		if (args.size() <= start.size() || !std::equal(start.begin(), start.end(), args.begin()))
			continue;

		struct stat st{};

		if (stat(at.c_str(), &st) != 0 || st.st_uid != getuid())
			continue;

		std::error_code hidden;
		const fs::path there = fs::read_symlink(at + "/ns/pid", hidden);

		if (hidden && fs::exists(at)) {
			why = "it cannot be told where process " + pid + " runs";
			return false;
		}

		if (!hidden && there == here)
			found.push_back({pid, args});
	}

	if (ec)
		why = "the processes of the host cannot be listed";

	return !ec;
}

/**
 * @brief Reads the settings of a bridge from its command line.
 *
 * An option this does not know is refused: a restart would lose it.
 *
 * @param args    The command line of its lock holder.
 * @param state   The state directory it must serve.
 * @param source  The checkout it must serve.
 * @param host    Receives the settings.
 * @param why     Receives the reason of a refusal.
 * @return true when a restart can give it all of them again.
 */

static bool read_settings(const std::vector<std::string> &args, const std::string &state,
			  const std::string &source, HostBridge &host, std::string &why)
{
	const std::vector<std::pair<std::string, std::string>> fixed{
		{"--host", "127.0.0.1"},
		{"--port", variable("SPEARKA_BRIDGE_PORT", "8765")},
		{"--state-dir", state},
	};
	std::vector<std::string> roots;
	std::string budget;

	host.mode = "safe";

	for (size_t i = options_index; i < args.size(); ++i) {
		const std::string &arg = args[i];
		const size_t equal = arg.find('=');
		const std::string name = arg.substr(0, equal);

		if (equal == std::string::npos) {
			const std::string value = i + 1 < args.size() ? args[++i] : "";
			bool known = name == "--launcher" &&
				fs::path(value).filename() == "spearka-chat-container";

			for (const auto &[option, expected] : fixed)
				known = known || (name == option && value == expected);

			if (known)
				continue;
		} else {
			const std::string value = arg.substr(equal + 1);
			std::string *field = nullptr;

			if (name == "--root") {
				roots.push_back(value);
				continue;
			}

			if (host.mode == "safe" && (arg == "--spearka-arg=--ask" || arg == "--spearka-arg=--auto")) {
				host.mode = value.substr(2);
				continue;
			}

			if (name == "--thinking")
				field = &host.thinking;

			if (name == "--thinking-budget")
				field = &budget;

			if (name == "--host-session")
				field = &host.session;

			if (field && field->empty() && !value.empty()) {
				*field = value;
				continue;
			}
		}

		why = "the bridge of the host has an option a restart would lose or change: " + arg;
		return false;
	}

	if (!budget.empty())
		host.thinking += " " + budget;

	// spearka-connect names the launch directory, then the checkout when it differs.

	if (roots.empty() || roots.size() > 2 || roots.back() != source) {
		why = "the bridge of the host serves another checkout";
		return false;
	}

	host.root = roots.front();

	return true;
}

/**
 * @brief Reads the bridge of the host that serves a state directory.
 *
 * @param proc    The process file system.
 * @param state   The state directory.
 * @param source  The checkout.
 * @param host    Receives its settings; empty when no bridge runs on the host.
 * @param why     Receives the reason of a refusal.
 * @return true when there is none, or one that can be stopped and started again.
 */

bool read_host_bridge(const std::string &proc, const std::string &state, const std::string &source,
		      HostBridge &host, std::string &why)
{
	std::vector<Process> bridges, watchers;
	std::string recorded;
	bool held = false;

	host = {};

	if (!lock_holders(proc, state + "/connect/bridge.lock", bridges, why) ||
	    !lock_holders(proc, state + "/connect/supervise.lock", watchers, why))
		return false;

	if (bridges.empty())
		return true;

	const std::vector<std::string> &args = bridges[0].args;

	if (bridges.size() > 1 || args.size() <= options_index ||
	    fs::path(args[program_index]).filename() != "spearka-chat" ||
	    args[program_index + 1] != "bridge" || args[program_index + 2] != "serve") {
		why = "what holds " + args[lock_index] + " on the host is not one bridge";
		return false;
	}

	if (!bridge_held(state, held) || !held) {
		why = "the bridge of the host does not hold " + args[lock_index];
		return false;
	}

	HostBridge seen;

	if (!read_settings(args, state, source, seen, why))
		return false;

	// spearka-connect stops what it recorded: without the record of this
	// process, a stop would leave it running and say nothing.

	seen.run = variable("SPEARKA_CONNECT_RUN",
			    variable("XDG_RUNTIME_DIR", state + "/connect") + "/spearka-connect");
	std::ifstream in(seen.run + "/bridge.pid");

	if (!(in >> recorded) || recorded != bridges[0].pid) {
		why = "the bridge of the host is not the one recorded in " + seen.run;
		return false;
	}

	seen.watch = !watchers.empty();

	if (!host_bridge_ok(seen)) {
		why = "the settings of the bridge of the host are not valid";
		return false;
	}

	host = seen;

	return true;
}

}
