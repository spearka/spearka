/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Native client for the explicitly activated local maintenance session.
 */

#include <client/maintenance/session.h>

#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace sp_maintenance {

std::string connect_session(const std::string &socket_path, uid_t owner, Descriptor &connection)
{
	const std::string error = endpoint_error(socket_path);
	if (!error.empty())
		return error;

	struct sockaddr_un addr {};
	addr.sun_family = AF_UNIX;
	if (socket_path.size() >= sizeof(addr.sun_path))
		return "the session socket path is too long";
	std::memcpy(addr.sun_path, socket_path.c_str(), socket_path.size());

	// Not blocking: a host whose queue is full is refused, not waited for.

	connection.reset(socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
	if (connection.fd < 0)
		return "the client socket cannot be created";
	if (connect(connection.fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
		connection.reset();
		return "no session host answers on this socket";
	}

	const std::string peer = peer_error(connection.fd, owner);
	if (!peer.empty())
		connection.reset();
	return peer;
}

std::string exchange_session(int fd, const SessionRequest &request, SessionReply &reply)
{
	reply = SessionReply{};

	std::string bytes;
	std::string error = encode_request(request, bytes);
	if (!error.empty())
		return "not sent: " + error;

	const std::chrono::milliseconds message(SessionLimits::message_timeout_ms);
	error = send_message(fd, SessionClock::now() + message, bytes);
	if (!error.empty())
		return "not run, the request was not sent whole: " + error;

	// The host is given the time of the command, then that of its messages.

	const auto deadline = SessionClock::now() + std::chrono::milliseconds(request.timeout_ms) + 2 * message;
	const size_t limit = SessionLimits::reply_header_bytes + SessionLimits::max_why_bytes +
			     2 * SessionLimits::max_output_bytes;
	error = receive_message(fd, limit, deadline, bytes);
	if (error.empty())
		error = decode_reply(bytes, reply);
	return error.empty() ? "" : "it is not known whether the command ran: " + error;
}

std::string session_client(const std::string &socket_path, const SessionRequest &request, SessionReply &reply)
{
	reply = SessionReply{};
	std::string error = client_process_error();
	if (!error.empty())
		return error;

	Descriptor connection;
	error = connect_session(socket_path, getuid(), connection);
	if (!error.empty())
		return error;
	return exchange_session(connection.fd, request, reply);
}

} // namespace sp_maintenance
