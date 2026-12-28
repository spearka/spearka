/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */

#include <client/maintenance/session.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <string>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

namespace sp_maintenance {

namespace {

// The command a client asks for is text for the ordinary shell of the account,
// which resolves it: "printf" is the same command on both sides.

constexpr const char *shell_path = "/bin/sh";

constexpr const char *activation_name = "/activation";
constexpr const char *lock_name = "/lock";

// Set by the signals that stop the host. A wait is never longer than
// stop_check_ms, so that a signal that comes just before it is seen too.

volatile std::sig_atomic_t stop_requested = 0;
constexpr int stop_check_ms = 500;

/**
 * @brief Notes that the host is asked to stop.
 */

void request_stop(int)
{
	stop_requested = 1;
}

/**
 * @brief Tells whether a path is a directory of this user alone.
 *
 * @param path  The directory.
 * @return Whether it is.
 */

bool private_directory(const std::string &path)
{
	struct stat st {};
	return lstat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == getuid() && !(st.st_mode & 077);
}

/**
 * @brief Tells whether the client has closed its connection.
 *
 * A client that waits has only ended its writing half, which is not this.
 *
 * @param client  The socket; -1 for none.
 * @return Whether it has gone.
 */

bool client_gone(int client)
{
	struct pollfd state = { client, 0, 0 };
	return client >= 0 && poll(&state, 1, 0) > 0;
}

/**
 * @brief Reads what a command has written, and closes the pipe at its end.
 *
 * @param pipe_end   The reading end.
 * @param sink       Receives the output, up to the limit.
 * @param truncated  Set when some of it is dropped.
 */

void drain(Descriptor &pipe_end, std::string &sink, bool &truncated)
{
	char buffer[16384];
	const ssize_t n = read(pipe_end.fd, buffer, sizeof(buffer));
	if (n < 0 && errno == EINTR)
		return;
	if (n <= 0) {
		pipe_end.reset();
		return;
	}
	const size_t kept = std::min(static_cast<size_t>(n), SessionLimits::max_output_bytes - sink.size());
	sink.append(buffer, kept);
	if (kept < static_cast<size_t>(n))
		truncated = true;
}

/**
 * @brief Drops what a client still sends, for a second at most.
 *
 * A socket closed with unread bytes gives its peer an error in place of the
 * end of the stream, and a client refused early would not read its refusal.
 *
 * @param fd  The connected socket.
 */

void discard_input(int fd)
{
	const auto deadline = SessionClock::now() + std::chrono::seconds(1);
	char buffer[4096];
	for (;;) {
		struct pollfd ready = { fd, POLLIN, 0 };
		const int left = remaining_ms(deadline);
		if (left == 0 || poll(&ready, 1, left) <= 0)
			return;
		if (recv(fd, buffer, sizeof(buffer), MSG_DONTWAIT) <= 0)
			return;
	}
}

/**
 * @brief Becomes the shell, in the child; tells the parent if it cannot.
 *
 * @param argv      The arguments of the shell.
 * @param out       The standard output to take.
 * @param err       The standard error to take.
 * @param launched  Closed by a launch that succeeds, else given the error.
 */

[[noreturn]] void become_shell(char *const argv[], int out, int err, int launched)
{
	setpgid(0, 0);
	const int input = open("/dev/null", O_RDONLY | O_CLOEXEC);
	if (input >= 0 && dup2(input, STDIN_FILENO) >= 0 && dup2(out, STDOUT_FILENO) >= 0 &&
	    dup2(err, STDERR_FILENO) >= 0)
		execv(shell_path, argv);

	const int error = errno;
	if (write(launched, &error, sizeof(error)) < 0)
		_exit(126);
	_exit(127);
}

} // namespace

std::string process_error()
{
	if (!client_process_error().empty() || access("/.dockerenv", F_OK) == 0 ||
	    access("/run/.containerenv", F_OK) == 0)
		return "a session host is not run as root nor inside a container";
	return "";
}

std::string client_process_error()
{
	if (getuid() == 0 || getuid() != geteuid() || getgid() != getegid())
		return "a session is not used as root";
	return "";
}

std::string session_directory()
{
	const char *home = getenv("HOME");
	if (!home || home[0] != '/')
		return "";

	std::error_code ec;
	std::filesystem::path base = std::filesystem::path(home) / ".local/state";
	std::filesystem::create_directories(base, ec);
	if (ec)
		return "";
	base = std::filesystem::canonical(base, ec);
	if (ec)
		return "";

	const std::string path = (base / "spearka-maintenance").string();
	if (mkdir(path.c_str(), 0700) != 0 && errno != EEXIST)
		return "";
	if (!private_directory(path))
		return "";

	const std::string session = path + "/session";
	if (mkdir(session.c_str(), 0700) != 0 && errno != EEXIST)
		return "";
	return private_directory(session) ? session : "";
}

std::string session_socket(const std::string &directory)
{
	return directory + "/host.sock";
}

std::string activation_error(const std::string &path)
{
	struct stat st {};
	if (lstat(path.c_str(), &st) != 0) {
		if (errno == ENOENT)
			return "the host is not activated (run it with --auto)";
		return "the activation file cannot be read";
	}
	if (!S_ISREG(st.st_mode))
		return "the activation file is not a regular file";
	if (st.st_uid != getuid())
		return "the activation file belongs to another user";
	if (st.st_nlink != 1 || (st.st_mode & 077))
		return "the activation file is not private";
	return "";
}

std::string write_activation(const std::string &path)
{
	// A valid activation is kept as it is. Anything else is replaced by this
	// run's own, so it is never honoured.

	if (activation_error(path).empty())
		return "";

	unlink(path.c_str());

	Descriptor file(open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
	if (file.fd < 0)
		return "the activation file cannot be created exclusively";

	const std::string text = "activated by the owner of this account\n";
	const ssize_t written = write(file.fd, text.data(), text.size());
	if (written != static_cast<ssize_t>(text.size()) || fsync(file.fd) != 0) {
		unlink(path.c_str());
		return "the activation file cannot be written";
	}
	return "";
}

std::string remove_activation(const std::string &path)
{
	if (unlink(path.c_str()) != 0 && errno != ENOENT)
		return "the activation file cannot be removed";
	return "";
}

std::string endpoint_error(const std::string &socket_path)
{
	const std::filesystem::path path(socket_path);
	if (!path.is_absolute() || !path.has_filename())
		return "the session socket is not an absolute path";

	std::error_code ec;
	const std::string directory = path.parent_path().string();
	const std::string canonical = std::filesystem::canonical(directory, ec).string();
	if (ec || canonical != directory)
		return "the session directory is absent, or not named by its canonical path";
	if (!private_directory(directory))
		return "the session directory is not private to this user";

	const std::string error = activation_error(directory + activation_name);
	if (!error.empty())
		return error;

	struct stat st {};
	if (lstat(socket_path.c_str(), &st) != 0)
		return "the session socket is absent";
	if (!S_ISSOCK(st.st_mode))
		return "the session socket is not a socket";
	if (st.st_uid != getuid() || (st.st_mode & 077))
		return "the session socket is not private to this user";
	return "";
}

SessionReply run_session_command(const SessionRequest &request, int client)
{
	SessionReply reply;

	// The request is checked as on the wire: a caller cannot skip it.

	std::string checked;
	reply.why = encode_request(request, checked);
	if (reply.why.empty() && client_gone(client))
		reply.why = "the client has gone";
	if (!reply.why.empty())
		return reply;

	reply.stage = SessionStage::attempted;

	int out_pipe[2] = { -1, -1 };
	int err_pipe[2] = { -1, -1 };
	int launch_pipe[2] = { -1, -1 };
	const bool piped = pipe2(out_pipe, O_CLOEXEC) == 0 && pipe2(err_pipe, O_CLOEXEC) == 0 &&
			   pipe2(launch_pipe, O_CLOEXEC) == 0;
	Descriptor out_read(out_pipe[0]), out_write(out_pipe[1]);
	Descriptor err_read(err_pipe[0]), err_write(err_pipe[1]);
	Descriptor launch_read(launch_pipe[0]), launch_write(launch_pipe[1]);
	if (!piped) {
		reply.why = "the output pipes cannot be created";
		return reply;
	}

	char *const argv[] = { const_cast<char *>(shell_path), const_cast<char *>("-c"),
			       const_cast<char *>(request.command.c_str()), nullptr };
	const auto deadline = SessionClock::now() + std::chrono::milliseconds(request.timeout_ms);
	const pid_t pid = fork();
	if (pid < 0) {
		reply.why = "the command cannot be launched";
		return reply;
	}
	if (pid == 0)
		become_shell(argv, out_write.fd, err_write.fd, launch_write.fd);

	// Both sides make the group, so that it is there whichever runs first.

	setpgid(pid, pid);
	out_write.reset();
	err_write.reset();
	launch_write.reset();

	int error = 0;
	ssize_t got;
	do {
		got = read(launch_read.fd, &error, sizeof(error));
	} while (got < 0 && errno == EINTR);
	if (got != 0) {
		while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR)
			;
		reply.why = std::string("the shell cannot be launched: ") + std::strerror(error);
		return reply;
	}
	reply.stage = SessionStage::started;

	// Both outputs are read as they come: a command that fills one while the
	// other is waited for would never end. The child is only looked at, not
	// reaped, so that its group still names it if it has to be killed.

	bool exited = false;
	std::string stop;
	while (!exited || out_read.fd >= 0 || err_read.fd >= 0) {
		const int left = remaining_ms(deadline);
		if (left == 0)
			stop = "the command reached its time limit";
		else if (stop_requested)
			stop = "the host was stopped";
		else if (client_gone(client))
			stop = "the client has gone";
		if (!stop.empty())
			break;

		const bool reading = out_read.fd >= 0 || err_read.fd >= 0;
		struct pollfd ready[3] = { { out_read.fd, POLLIN, 0 }, { err_read.fd, POLLIN, 0 }, { client, 0, 0 } };
		if (poll(ready, 3, std::min(left, reading ? stop_check_ms : 10)) > 0) {
			if (ready[0].revents)
				drain(out_read, reply.out, reply.out_truncated);
			if (ready[1].revents)
				drain(err_read, reply.err, reply.err_truncated);
		}

		if (!exited) {
			siginfo_t info{};
			if (waitid(P_PID, static_cast<id_t>(pid), &info, WEXITED | WNOHANG | WNOWAIT) == 0)
				exited = info.si_pid == pid;
			else
				exited = errno != EINTR;
		}
	}

	if (!stop.empty()) {
		kill(-pid, SIGKILL);
		reply.stopped = true;
		reply.why = stop;
	}

	int status = 0;
	pid_t waited;
	do {
		waited = waitpid(pid, &status, 0);
	} while (waited < 0 && errno == EINTR);
	if (waited != pid) {
		reply.why = "the command could not be waited for";
		return reply;
	}

	reply.stage = SessionStage::ended;
	if (WIFSIGNALED(status))
		reply.signal = static_cast<uint32_t>(WTERMSIG(status));
	else
		reply.exit_code = static_cast<uint32_t>(WEXITSTATUS(status));
	return reply;
}

void serve_session_client(int fd, const std::string &socket_path, uid_t owner)
{
	const std::chrono::milliseconds message(SessionLimits::message_timeout_ms);
	const size_t limit = SessionLimits::request_header_bytes + SessionLimits::max_request_bytes;

	SessionReply reply;
	SessionRequest request;
	std::string bytes;
	reply.why = peer_error(fd, owner);
	if (reply.why.empty())
		reply.why = endpoint_error(socket_path);
	if (reply.why.empty())
		reply.why = receive_message(fd, limit, SessionClock::now() + message, bytes);
	if (reply.why.empty())
		reply.why = decode_request(bytes, request);
	if (reply.why.empty())
		reply = run_session_command(request, fd);

	std::string error = encode_reply(reply, bytes);
	if (error.empty())
		error = send_message(fd, SessionClock::now() + message, bytes);
	if (!error.empty())
		std::fprintf(stderr, "spearka session host: no reply given: %s\n", error.c_str());
	discard_input(fd);
}

int session_host(bool auto_run, std::string &why, const std::string &container)
{
	why.clear();

	if (!auto_run) {
		why = "the host runs only when its owner activates it with --auto";
		return 1;
	}

	// This is a host process, run by an ordinary user outside a container.

	why = process_error();
	if (!why.empty())
		return 1;

	std::error_code ec;
	const std::string directory = container.empty() ? session_directory() : container;
	if (directory.empty() || !private_directory(directory) ||
	    std::filesystem::canonical(directory, ec).string() != directory) {
		why = "the session directory is not private to this user, or not named by its canonical path";
		return 1;
	}
	if (!container.empty() && prctl(PR_SET_PDEATHSIG, SIGTERM) != 0) {
		why = "the session host cannot be bound to its launcher";
		return 1;
	}

	const std::string socket_path = session_socket(directory);
	struct sockaddr_un addr {};
	addr.sun_family = AF_UNIX;
	if (socket_path.size() >= sizeof(addr.sun_path)) {
		why = "the session socket path is too long";
		return 1;
	}
	std::memcpy(addr.sun_path, socket_path.c_str(), socket_path.size());

	// One host at a time. The kernel drops the lock with the process, so the
	// files found once it is held are those of a host that is gone.

	Descriptor lock(open((directory + lock_name).c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600));
	if (lock.fd < 0 || flock(lock.fd, LOCK_EX | LOCK_NB) != 0) {
		why = "another session host is already activated";
		return 1;
	}

	struct Files {
		std::string socket;
		std::string activation;

		/**
		 * @brief Removes the socket, then the activation.
		 */

		void remove() const
		{
			unlink(socket.c_str());
			remove_activation(activation);
		}
		~Files()
		{
			remove();
		}
	} files{ socket_path, directory + activation_name };
	files.remove();

	// The owner's signals end the host in order, and no wait is resumed.

	struct sigaction stop {};
	stop.sa_handler = request_stop;
	stop_requested = 0;
	for (const int number : { SIGINT, SIGTERM, SIGHUP })
		sigaction(number, &stop, nullptr);
	std::signal(SIGCHLD, SIG_DFL);

	Descriptor listener(socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
	if (listener.fd < 0) {
		why = "the session socket cannot be created";
		return 1;
	}

	// The directory is already closed to other users; so is the socket.

	if (bind(listener.fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0 ||
	    chmod(socket_path.c_str(), 0600) != 0) {
		why = "the session socket cannot be bound privately";
		return 1;
	}
	why = write_activation(files.activation);
	if (!why.empty())
		return 1;
	if (listen(listener.fd, 8) != 0) {
		why = "the session socket cannot listen";
		return 1;
	}

	std::fprintf(stderr, "spearka session host: listening on %s (pid %d)\n", socket_path.c_str(),
		     static_cast<int>(getpid()));

	while (!stop_requested) {
		struct pollfd ready = { listener.fd, POLLIN, 0 };
		const int count = poll(&ready, 1, stop_check_ms);
		if (count == 0 || (count < 0 && errno == EINTR))
			continue;

		Descriptor client(accept4(listener.fd, nullptr, nullptr, SOCK_CLOEXEC));
		if (client.fd < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED)
				continue;
			why = "the session socket cannot accept a client";
			return 1;
		}
		serve_session_client(client.fd, socket_path, getuid());
	}
	return 0;
}

} // namespace sp_maintenance
