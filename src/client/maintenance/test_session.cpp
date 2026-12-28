/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */

#include <client/maintenance/session.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

using namespace sp_maintenance;
namespace fs = std::filesystem;

/**
 * @brief Ends the test when a condition does not hold.
 *
 * @param ok           The condition.
 * @param description  What was expected.
 */

static void require(bool ok, const std::string &description)
{
	if (!ok) {
		std::fprintf(stderr, "FAIL: %s\n", description.c_str());
		std::exit(1);
	}
}

/**
 * @brief Gives a deadline some milliseconds from now.
 *
 * @param ms  The milliseconds.
 * @return The deadline.
 */

static SessionClock::time_point after(int ms)
{
	return SessionClock::now() + std::chrono::milliseconds(ms);
}

/**
 * @brief Exchanges a request with a peer that this test plays itself.
 *
 * @param peer   What the peer does with its end of the socket.
 * @param reply  Receives the reply.
 * @return The error of the client.
 */

static std::string exchange_with(const std::function<void(int)> &peer, SessionReply &reply)
{
	int pair[2];
	require(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) == 0, "a socket pair is made");
	Descriptor client(pair[0]);
	std::thread other([&] {
		Descriptor held(pair[1]);
		peer(held.fd);
	});
	const std::string error = exchange_session(client.fd, { 5000, "true" }, reply);
	other.join();
	return error;
}

/**
 * @brief Exchanges a request with a peer that answers fixed bytes.
 *
 * @param bytes  The bytes answered to the request.
 * @param reply  Receives the reply.
 * @return The error of the client.
 */

static std::string exchange_bytes(const std::string &bytes, SessionReply &reply)
{
	return exchange_with(
		[&](int fd) {
			std::string request;
			require(receive_message(fd, 8192, after(5000), request).empty(), "the request is received");
			require(send_message(fd, after(5000), bytes).empty(), "the bytes are answered");
		},
		reply);
}

/**
 * @brief Checks the framing alone, without a socket.
 */

static void test_framing()
{
	std::string bytes;
	SessionRequest request;
	require(encode_request({ 1500, "printf 'a  b'\n" }, bytes).empty(), "a request is encoded");
	require(decode_request(bytes, request).empty() && request.timeout_ms == 1500 &&
			request.command == "printf 'a  b'\n",
		"the command is carried unchanged");

	for (size_t size = 0; size < bytes.size(); ++size)
		require(!decode_request(bytes.substr(0, size), request).empty(), "a truncated request is refused");
	require(!decode_request(bytes + "x", request).empty(), "a trailing byte is refused");

	std::string wrong = bytes;
	wrong[0] = 'X';
	require(!decode_request(wrong, request).empty(), "another protocol is refused");
	wrong = bytes;
	wrong[7] = 2;
	require(!decode_request(wrong, request).empty(), "another version is refused");
	require(!decode_request("printf hello\n", request).empty(), "the former text request is refused");

	require(!encode_request({ 1000, "" }, bytes).empty(), "an empty command is refused");
	require(!encode_request({ 1000, " \n" }, bytes).empty(), "a blank command is refused");
	require(!encode_request({ 1000, std::string("a\0b", 3) }, bytes).empty(), "a null byte is refused");
	require(!encode_request({ 0, "true" }, bytes).empty(), "no time limit is refused");
	require(!encode_request({ SessionLimits::max_timeout_ms + 1, "true" }, bytes).empty(),
		"a time limit out of range is refused");
	require(!encode_request({ 1000, std::string(SessionLimits::max_request_bytes + 1, 'x') }, bytes).empty(),
		"an oversize command is refused");

	SessionReply reply;
	reply.stage = SessionStage::ended;
	reply.exit_code = 3;
	reply.err_truncated = true;
	reply.out = std::string("a\0b\n", 4);
	reply.err = "e";
	require(encode_reply(reply, bytes).empty(), "a reply is encoded");
	SessionReply read;
	require(decode_reply(bytes, read).empty() && read.stage == SessionStage::ended && read.exit_code == 3 &&
			read.signal == 0 && !read.stopped && !read.out_truncated && read.err_truncated &&
			read.out == reply.out && read.err == "e" && read.why.empty(),
		"a reply is decoded as it was");

	for (size_t size = 0; size < bytes.size(); ++size)
		require(!decode_reply(bytes.substr(0, size), read).empty(), "a truncated reply is refused");
	require(!decode_reply(bytes + "x", read).empty(), "a trailing byte is refused");

	// The numbers of the header: version, stage, flags, exit code, signal,
	// then the sizes; the last byte of each is changed in turn.

	const struct {
		size_t offset;
		char value;
		const char *what;
	} changes[] = {
		{ 7, 9, "an unknown version" },
		{ 11, 9, "an unknown stage" },
		{ 11, 1, "a refusal that has an end" },
		{ 11, 3, "a start that has an end" },
		{ 15, 8, "an unknown flag" },
		{ 23, 9, "an exit code beside a signal" },
		{ 31, 5, "a wrong size of output" },
	};
	for (const auto &change : changes) {
		wrong = bytes;
		wrong[change.offset] = change.value;
		require(!decode_reply(wrong, read).empty(), std::string(change.what) + " is refused");
	}

	// Sizes whose sum is right only once it has wrapped around 32 bits.

	wrong = bytes;
	wrong.replace(28, 8, "\xff\xff\xff\xff\x00\x00\x00\x06", 8);
	require(!decode_reply(wrong, read).empty(), "sizes that wrap around are refused");

	SessionReply silent;
	require(!encode_reply(silent, bytes).empty(), "a refusal without a reason is refused");
	silent.why = "two\nlines";
	require(!encode_reply(silent, bytes).empty(), "a reason of two lines is refused");
}

/**
 * @brief Checks the launch of commands and the report of their end.
 */

static void test_commands()
{
	SessionReply reply = run_session_command({ 10000, "printf hello" });
	require(reply.stage == SessionStage::ended && reply.exit_code == 0 && reply.signal == 0 && !reply.stopped &&
			reply.out == "hello" && reply.err.empty() && reply.why.empty(),
		"a benign command runs and its end is reported");

	reply = run_session_command({ 10000, "printf oops >&2; exit 7" });
	require(reply.stage == SessionStage::ended && reply.exit_code == 7 && reply.err == "oops" && reply.out.empty(),
		"the real exit code and standard error are reported");

	reply = run_session_command({ 10000, "kill -TERM $$" });
	require(reply.stage == SessionStage::ended && reply.signal == SIGTERM && reply.exit_code == 0 && !reply.stopped,
		"the real signal is reported");

	reply = run_session_command({ 10000, "" });
	require(reply.stage == SessionStage::refused && !reply.why.empty(), "an empty command is refused");

	reply = run_session_command({ 10000, "cat" });
	require(reply.stage == SessionStage::ended && reply.exit_code == 0, "standard input is empty");

	// More than a pipe holds, on the output that is not read first.

	reply = run_session_command({ 10000, "head -c 300000 /dev/zero >&2; printf done" });
	require(reply.stage == SessionStage::ended && reply.err.size() == 300000 && reply.out == "done",
		"both outputs are read together");

	reply = run_session_command({ 10000, "head -c 2000000 /dev/zero; exit 4" });
	require(reply.stage == SessionStage::ended && reply.out.size() == SessionLimits::max_output_bytes &&
			reply.out_truncated && !reply.err_truncated && reply.exit_code == 4,
		"output beyond the limit is dropped, and the real end kept");

	const auto start = SessionClock::now();
	reply = run_session_command({ 200, "printf partial; sleep 30" });
	require(reply.stage == SessionStage::ended && reply.stopped && reply.signal == SIGKILL && reply.out == "partial" &&
			!reply.why.empty(),
		"a command is killed at its time limit");

	reply = run_session_command({ 200, "sleep 30 & exit 3" });
	require(reply.stage == SessionStage::ended && reply.stopped && reply.exit_code == 3 && reply.signal == 0,
		"what is left behind is killed, and the real end kept");
	require(SessionClock::now() - start < std::chrono::seconds(10), "the time limits are finite");
}

/**
 * @brief Checks the activation file.
 *
 * @param directory  The session directory of the fixture.
 */

static void test_activation(const std::string &directory)
{
	const std::string activation = directory + "/activation";
	require(!activation_error(activation).empty(), "no activation is there yet");
	require(write_activation(activation).empty(), "the activation is written");
	require(activation_error(activation).empty(), "the activation is this user's");

	struct stat st {};
	require(lstat(activation.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == getuid() &&
			!(st.st_mode & 077),
		"the activation is a private regular file");
	require(write_activation(activation).empty(), "a valid activation is kept");

	require(chmod(activation.c_str(), 0644) == 0 && !activation_error(activation).empty(),
		"an activation that is not private is refused");
	require(write_activation(activation).empty() && activation_error(activation).empty(),
		"an activation that is not private is replaced");

	require(remove_activation(activation).empty(), "the activation is removed");
	require(!activation_error(activation).empty(), "no activation is left");
}

/**
 * @brief Checks the client against peers that answer badly.
 */

static void test_bad_replies()
{
	SessionReply reply, good;
	good.stage = SessionStage::ended;
	good.out = "hello";
	std::string bytes;
	require(encode_reply(good, bytes).empty(), "a reply is encoded");

	require(exchange_bytes(bytes, reply).empty() && reply.out == "hello", "a whole reply is accepted");
	require(!exchange_bytes(bytes.substr(0, bytes.size() - 1), reply).empty() &&
			reply.stage == SessionStage::refused && reply.out.empty(),
		"a truncated reply is an error, and gives nothing");
	require(!exchange_bytes("", reply).empty(), "an empty reply is an error");
	require(!exchange_bytes("attempt\nstarted\nend 0\n", reply).empty(), "the former text reply is an error");
	require(!exchange_bytes(bytes + bytes, reply).empty(), "a second reply is an error");
	require(!exchange_with([](int) {}, reply).empty(), "a peer that goes is an error");

	int pair[2];
	require(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) == 0, "a socket pair is made");
	Descriptor one(pair[0]), two(pair[1]);
	require(!receive_message(one.fd, 100, after(50), bytes).empty(), "a silent peer is not waited for");
	require(!send_message(one.fd, after(50), std::string(8 * 1024 * 1024, 'x')).empty(),
		"a peer that does not read is not waited for");
}

/**
 * @brief Checks requests and replies over a private socket of the fixture.
 *
 * The socket is served by the function the host uses, not by the host: that
 * one refuses to run in a container, and is not made to run here.
 *
 * @param directory  The session directory of the fixture.
 */

static void test_transport(const std::string &directory)
{
	const std::string path = session_socket(directory);
	const std::string activation = directory + "/activation";
	SessionReply reply;
	Descriptor connection;

	require(!connect_session(path, getuid(), connection).empty(), "a host that is not activated is refused");
	require(write_activation(activation).empty(), "the activation is written");
	require(!connect_session(path, getuid(), connection).empty(), "an absent socket is refused");

	std::ofstream(path) << "not a socket";
	chmod(path.c_str(), 0600);
	require(!connect_session(path, getuid(), connection).empty(), "a file that is not a socket is refused");
	unlink(path.c_str());

	struct sockaddr_un addr {};
	addr.sun_family = AF_UNIX;
	require(path.size() < sizeof(addr.sun_path), "the socket path of the fixture is short enough");
	std::memcpy(addr.sun_path, path.c_str(), path.size());
	Descriptor listener(socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0));
	require(bind(listener.fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0 &&
			chmod(path.c_str(), 0600) == 0,
		"the socket of the fixture is bound");
	require(!connect_session(path, getuid(), connection).empty(), "a socket nobody listens on is refused");
	require(listen(listener.fd, 4) == 0, "the fixture listens");

	require(endpoint_error(path).empty(), "the socket of the fixture is valid");
	require(!endpoint_error("host.sock").empty(), "a relative path is refused");
	require(!endpoint_error(directory + "/../session/host.sock").empty(), "a path not canonical is refused");
	require(chmod(path.c_str(), 0666) == 0 && !endpoint_error(path).empty(), "an open socket is refused");
	require(chmod(path.c_str(), 0600) == 0 && chmod(directory.c_str(), 0755) == 0 && !endpoint_error(path).empty(),
		"an open directory is refused");
	require(chmod(directory.c_str(), 0700) == 0, "the directory is private again");

	// One request, served by the function of the host in a thread.

	const auto ask = [&](const std::string &command, uid_t accepted) {
		std::thread host([&] {
			Descriptor client(accept4(listener.fd, nullptr, nullptr, SOCK_CLOEXEC));
			serve_session_client(client.fd, path, accepted);
		});
		Descriptor client;
		std::string error = connect_session(path, getuid(), client);
		require(error.empty(), "the client connects: " + error);
		error = exchange_session(client.fd, { 10000, command }, reply);
		host.join();
		return error;
	};

	require(ask("printf 'a  b'", getuid()).empty() && reply.stage == SessionStage::ended && reply.exit_code == 0 &&
			reply.out == "a  b",
		"a benign command is asked for and reported");

	// What a command prints is output, even when it looks like a reply, like
	// the former text report or like the report of the client.

	require(ask("printf 'SPSR\\000\\000\\000\\001\\nend 0\\nsignal 9\\n';"
		    "printf 'spearka-session: refused\\nend 0\\n' >&2; exit 5",
		    getuid())
				.empty() &&
			reply.stage == SessionStage::ended && reply.exit_code == 5 && reply.signal == 0 &&
			reply.why.empty() && reply.out == std::string("SPSR\0\0\0\1\nend 0\nsignal 9\n", 24) &&
			reply.err == "spearka-session: refused\nend 0\n",
		"output cannot forge the report");

	require(ask("kill -KILL $$", getuid()).empty() && reply.signal == SIGKILL && !reply.stopped,
		"a signal is reported over the socket");

	// Each side refuses another user on its own. The identity the kernel gives
	// is this user's, so it is the owner expected that is made another one.

	const std::string marker = directory + "/marker";
	require(ask("touch '" + marker + "'", getuid() + 1).empty() && reply.stage == SessionStage::refused &&
			reply.why == "the peer is another user",
		"the host refuses another user, and says so");
	require(access(marker.c_str(), F_OK) != 0, "nothing runs for another user");
	require(!connect_session(path, getuid() + 1, connection).empty() && connection.fd < 0,
		"the client refuses a host of another user");
	const Descriptor unserved(accept4(listener.fd, nullptr, nullptr, SOCK_CLOEXEC));
	require(unserved.fd >= 0, "the connection the client gave up is taken off the queue");

	// Requests the client would not send, put on the wire by hand.

	const auto raw = [&](const std::string &bytes, bool stay) {
		int pair[2];
		require(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) == 0, "a socket pair is made");
		Descriptor client(pair[0]), host(pair[1]);
		require(send_message(client.fd, after(1000), bytes).empty(), "the bytes are sent");
		if (!stay)
			client.reset();
		serve_session_client(host.fd, path, getuid());
		host.reset();
		std::string answer;
		if (stay)
			require(receive_message(client.fd, 4096, after(1000), answer).empty() &&
					decode_reply(answer, reply).empty(),
				"a refusal is a valid reply");
	};
	std::string bytes;
	require(encode_request({ 5000, "touch '" + marker + "'" }, bytes).empty(), "a request is encoded");
	raw(bytes.substr(0, bytes.size() - 1), true);
	require(reply.stage == SessionStage::refused, "a truncated request is refused");
	raw("touch " + marker + "\n", true);
	require(reply.stage == SessionStage::refused, "a request without framing is refused");
	raw(std::string(3 * SessionLimits::max_request_bytes, 'x'), true);
	require(reply.stage == SessionStage::refused, "an oversize request is refused");
	raw(bytes, false);
	require(access(marker.c_str(), F_OK) != 0, "nothing runs for a bad request or a client that has gone");

	// The owner withdraws the activation: the host that still listens refuses.

	require(remove_activation(activation).empty(), "the activation is removed");
	raw(bytes, true);
	require(reply.stage == SessionStage::refused && access(marker.c_str(), F_OK) != 0,
		"a host whose activation is withdrawn refuses");
	require(write_activation(activation).empty(), "the activation is written again");
	raw(bytes, true);
	require(reply.stage == SessionStage::ended && access(marker.c_str(), F_OK) == 0,
		"the same request runs once it is allowed");

	unlink(path.c_str());
	remove_activation(activation);
}

int main()
{
	char home_template[] = "/tmp/spearka-session-test-XXXXXX";
	const char *home_c = mkdtemp(home_template);
	require(home_c != nullptr, "a fixture HOME is made");
	const std::string home = home_c;
	struct Cleanup {
		std::string path;
		~Cleanup()
		{
			std::filesystem::remove_all(path);
		}
	} cleanup{ home };

	require(setenv("HOME", home.c_str(), 1) == 0, "the fixture HOME is set");

	// The session directory is made private to this user, beside the journals.

	const std::string directory = session_directory();
	require(!directory.empty(), "the session directory exists");
	require(fs::is_directory(directory), "the session directory is a directory");

	struct stat st {};
	require(lstat(directory.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == getuid() &&
			!(st.st_mode & 077),
		"the session directory is private");

	// Without --auto the host refuses, and leaves no activation and no socket.

	std::string why;
	require(session_host(false, why) == 1 && !why.empty(), "no activation refuses, and says so");
	require(!activation_error(directory + "/activation").empty(), "no activation is left behind");
	require(access(session_socket(directory).c_str(), F_OK) != 0, "no socket is left behind");

	test_framing();
	test_commands();
	test_activation(directory);
	test_bad_replies();
	test_transport(directory);

	// The host runs only outside a container, as an ordinary user; its client
	// may run inside one. The host is called only where it refuses at once, so
	// that the fixture never blocks on one that would really start listening.

	SessionReply reply;
	require(!session_client(session_socket(directory), { 1000, "true" }, reply).empty(),
		"the client refuses when no host is there");
	if (!process_error().empty()) {
		require(session_host(true, why) == 1 && !why.empty(), "the host refuses here, and says so");
		require(!activation_error(directory + "/activation").empty(), "a refused host leaves no activation");
	}
	if (!client_process_error().empty())
		require(session_client(session_socket(directory), { 1000, "true" }, reply) == client_process_error(),
			"the client refuses here before it looks for a host");

	// A container's directory is held to the rules of the account's.

	const std::string shared = home + "/shared";
	require(mkdir(shared.c_str(), 0700) == 0 && chmod(shared.c_str(), 0755) == 0, "a directory is opened");
	require(session_host(true, why, shared) == 1 && !why.empty(), "a directory others can read is refused");
	require(session_host(true, why, home + "/absent") == 1 && !why.empty(), "an absent directory is refused");
	require(chmod(shared.c_str(), 0700) == 0, "the directory is closed");
	require(session_host(true, why, home + "/./shared") == 1 && !why.empty(),
		"a directory not named by its canonical path is refused");

	std::puts("Maintenance session host fixture: OK");
	return 0;
}
