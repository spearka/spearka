/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Versioned request and reply framing for the local maintenance session.
 */

#include <client/maintenance/session_protocol.h>

#include <algorithm>
#include <cerrno>
#include <poll.h>
#include <sys/socket.h>

namespace sp_maintenance {

namespace {

constexpr const char *request_magic = "SPSQ";
constexpr const char *reply_magic = "SPSR";
constexpr size_t magic_bytes = 4;

constexpr uint32_t flag_stopped = 1;
constexpr uint32_t flag_out_truncated = 2;
constexpr uint32_t flag_err_truncated = 4;
constexpr uint32_t all_flags = flag_stopped | flag_out_truncated | flag_err_truncated;

/**
 * @brief Appends one number of a header.
 *
 * @param bytes  The message.
 * @param value  The number.
 */

void put_number(std::string &bytes, uint32_t value)
{
	for (int shift = 24; shift >= 0; shift -= 8)
		bytes += static_cast<char>((value >> shift) & 0xff);
}

/**
 * @brief Reads one number of a header.
 *
 * @param bytes  The message, long enough for its header.
 * @param index  The rank of the number after the magic.
 * @return The number.
 */

uint32_t get_number(const std::string &bytes, size_t index)
{
	uint32_t value = 0;
	for (size_t i = 0; i < 4; ++i)
		value = value << 8 | static_cast<unsigned char>(bytes[magic_bytes + 4 * index + i]);
	return value;
}

/**
 * @brief Checks the size, the magic and the version of a message.
 *
 * @param bytes   The message.
 * @param magic   The magic expected.
 * @param header  The size of the header expected.
 * @return "" when the header can be read; else the reason.
 */

std::string header_error(const std::string &bytes, const char *magic, size_t header)
{
	if (bytes.size() < header)
		return "the message is truncated in its header";
	if (bytes.compare(0, magic_bytes, magic) != 0)
		return "the message is not of the session protocol";
	if (get_number(bytes, 0) != SessionLimits::version)
		return "the message is of another protocol version";
	return "";
}

/**
 * @brief Checks a request, for the side that sends it as for the one that reads it.
 *
 * @param request  The request.
 * @return "" when it is valid; else the reason.
 */

std::string request_error(const SessionRequest &request)
{
	if (request.timeout_ms == 0 || request.timeout_ms > SessionLimits::max_timeout_ms)
		return "the time limit of the command is out of range";
	if (request.command.size() > SessionLimits::max_request_bytes)
		return "the command is too long";
	if (request.command.find('\0') != std::string::npos)
		return "the command holds a null byte";
	if (request.command.find_first_not_of(" \t\r\n") == std::string::npos)
		return "the request names no command";
	return "";
}

/**
 * @brief Checks that the parts of a reply agree with its stage.
 *
 * @param reply  The reply.
 * @return "" when it is valid; else the reason.
 */

std::string reply_error(const SessionReply &reply)
{
	if (reply.why.size() > SessionLimits::max_why_bytes || reply.out.size() > SessionLimits::max_output_bytes ||
	    reply.err.size() > SessionLimits::max_output_bytes)
		return "the reply is too long";
	for (const unsigned char c : reply.why)
		if (c < 32 || c == 127)
			return "the reason holds a control character";

	const bool has_end = reply.exit_code || reply.signal;
	const bool has_output = !reply.out.empty() || !reply.err.empty() || reply.out_truncated || reply.err_truncated;

	switch (reply.stage) {

	case SessionStage::refused:
	case SessionStage::attempted:
		if (has_end || has_output || reply.stopped || reply.why.empty())
			return "the reply reports a command that did not run";
		return "";

	case SessionStage::started:
		if (has_end || reply.why.empty())
			return "the reply reports an end that is not known";
		return "";

	case SessionStage::ended:
		if (reply.exit_code > 255 || reply.signal > 64 || (reply.exit_code && reply.signal))
			return "the reply reports an impossible end";
		return "";
	}
	return "the reply is of an unknown stage";
}

} // namespace

const char *stage_name(SessionStage stage)
{
	switch (stage) {

	case SessionStage::refused:
		return "refused";

	case SessionStage::attempted:
		return "attempted";

	case SessionStage::started:
		return "started";

	case SessionStage::ended:
		return "ended";
	}
	return "unknown";
}

std::string encode_request(const SessionRequest &request, std::string &bytes)
{
	bytes.clear();
	const std::string error = request_error(request);
	if (!error.empty())
		return error;

	bytes = request_magic;
	put_number(bytes, SessionLimits::version);
	put_number(bytes, request.timeout_ms);
	put_number(bytes, static_cast<uint32_t>(request.command.size()));
	bytes += request.command;
	return "";
}

std::string decode_request(const std::string &bytes, SessionRequest &request)
{
	request = SessionRequest{};
	const std::string error = header_error(bytes, request_magic, SessionLimits::request_header_bytes);
	if (!error.empty())
		return error;
	if (bytes.size() - SessionLimits::request_header_bytes != get_number(bytes, 2))
		return "the request does not have the size it declares";

	request.timeout_ms = get_number(bytes, 1);
	request.command = bytes.substr(SessionLimits::request_header_bytes);
	return request_error(request);
}

std::string encode_reply(const SessionReply &reply, std::string &bytes)
{
	bytes.clear();
	const std::string error = reply_error(reply);
	if (!error.empty())
		return error;

	uint32_t flags = 0;
	if (reply.stopped)
		flags |= flag_stopped;
	if (reply.out_truncated)
		flags |= flag_out_truncated;
	if (reply.err_truncated)
		flags |= flag_err_truncated;

	bytes = reply_magic;
	put_number(bytes, SessionLimits::version);
	put_number(bytes, static_cast<uint32_t>(reply.stage));
	put_number(bytes, flags);
	put_number(bytes, reply.exit_code);
	put_number(bytes, reply.signal);
	put_number(bytes, static_cast<uint32_t>(reply.why.size()));
	put_number(bytes, static_cast<uint32_t>(reply.out.size()));
	put_number(bytes, static_cast<uint32_t>(reply.err.size()));
	bytes += reply.why;
	bytes += reply.out;
	bytes += reply.err;
	return "";
}

std::string decode_reply(const std::string &bytes, SessionReply &reply)
{
	reply = SessionReply{};
	const std::string error = header_error(bytes, reply_magic, SessionLimits::reply_header_bytes);
	if (!error.empty())
		return error;

	const uint32_t flags = get_number(bytes, 2);
	if (flags & ~all_flags)
		return "the reply holds an unknown flag";

	// The sizes are added in 64 bits, so that no sum wraps around.

	const uint64_t why_size = get_number(bytes, 5);
	const uint64_t out_size = get_number(bytes, 6);
	const uint64_t err_size = get_number(bytes, 7);
	if (bytes.size() - SessionLimits::reply_header_bytes != why_size + out_size + err_size)
		return "the reply does not have the size it declares";

	SessionReply read;
	read.stage = static_cast<SessionStage>(get_number(bytes, 1));
	read.exit_code = get_number(bytes, 3);
	read.signal = get_number(bytes, 4);
	read.stopped = flags & flag_stopped;
	read.out_truncated = flags & flag_out_truncated;
	read.err_truncated = flags & flag_err_truncated;
	read.why = bytes.substr(SessionLimits::reply_header_bytes, why_size);
	read.out = bytes.substr(SessionLimits::reply_header_bytes + why_size, out_size);
	read.err = bytes.substr(SessionLimits::reply_header_bytes + why_size + out_size, err_size);

	const std::string wrong = reply_error(read);
	if (wrong.empty())
		reply = read;
	return wrong;
}

int remaining_ms(SessionClock::time_point deadline)
{
	const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - SessionClock::now()).count();
	return static_cast<int>(std::clamp<long long>(left, 0, 24LL * 3600 * 1000));
}

std::string receive_message(int fd, size_t limit, SessionClock::time_point deadline, std::string &bytes)
{
	bytes.clear();
	for (;;) {
		struct pollfd ready = { fd, POLLIN, 0 };
		const int left = remaining_ms(deadline);
		const int count = left ? poll(&ready, 1, left) : 0;
		if (count < 0 && errno == EINTR)
			continue;
		if (count == 0)
			return "the message did not come in time";
		if (count < 0)
			return "the socket cannot be waited for";

		char buffer[4096];
		const ssize_t n = recv(fd, buffer, sizeof(buffer), MSG_DONTWAIT);
		if (n == 0)
			return "";
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN)
				continue;
			return "the message cannot be read";
		}
		if (static_cast<size_t>(n) > limit - bytes.size())
			return "the message is too long";
		bytes.append(buffer, static_cast<size_t>(n));
	}
}

std::string send_message(int fd, SessionClock::time_point deadline, const std::string &bytes)
{
	size_t sent = 0;
	while (sent < bytes.size()) {
		struct pollfd ready = { fd, POLLOUT, 0 };
		const int left = remaining_ms(deadline);
		const int count = left ? poll(&ready, 1, left) : 0;
		if (count < 0 && errno == EINTR)
			continue;
		if (count == 0)
			return "the message was not taken in time";
		if (count < 0)
			return "the socket cannot be waited for";

		// A peer that has gone is an error here, not a signal that ends us.

		const ssize_t n = send(fd, bytes.data() + sent, bytes.size() - sent, MSG_DONTWAIT | MSG_NOSIGNAL);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN)
				continue;
			return "the message cannot be sent";
		}
		sent += static_cast<size_t>(n);
	}
	return shutdown(fd, SHUT_WR) == 0 ? "" : "the message cannot be ended";
}

std::string peer_error(int fd, uid_t owner)
{
	struct ucred peer {};
	socklen_t size = sizeof(peer);
	if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &size) != 0 || size != sizeof(peer))
		return "the peer cannot be authenticated";
	if (peer.uid != owner)
		return "the peer is another user";
	return "";
}

} // namespace sp_maintenance
