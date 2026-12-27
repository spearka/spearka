/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 EDGEMTech Ltd */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Shared framing, limits and execution evidence for the local session.
 */
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <sys/types.h>
#include <unistd.h>

namespace sp_maintenance {

/**
 * @brief A file descriptor closed with the object that holds it.
 */

struct Descriptor {
	int fd = -1;

	explicit Descriptor(int held = -1)
		: fd(held)
	{
	}
	Descriptor(const Descriptor &) = delete;
	Descriptor &operator=(const Descriptor &) = delete;
	~Descriptor()
	{
		reset();
	}

	/**
	 * @brief Closes the descriptor held, and holds another one.
	 *
	 * @param held  The descriptor to hold; -1 for none.
	 */

	void reset(int held = -1)
	{
		if (fd >= 0)
			close(fd);
		fd = held;
	}
};

// The framing between the session host and its client. One connection carries
// one request, then one reply; each side ends its message by shutting down its
// writing half, and a message is decoded only once it is complete.
//
// Every integer is an unsigned 32-bit number, most significant byte first.
//
//   request: "SPSQ" version timeout_ms command_size | command
//   reply:   "SPSR" version stage flags exit_code signal
//            why_size out_size err_size | why | out | err
//
// The sizes are in the fixed header, ahead of anything a command wrote, and
// must account for every byte: what a command prints cannot be taken for the
// report on that command.

struct SessionLimits {
	static constexpr uint32_t version = 1;

	// The most a command, one output stream and a reason may be, in bytes.

	static constexpr size_t max_request_bytes = 4096;
	static constexpr size_t max_output_bytes = 1024 * 1024;
	static constexpr size_t max_why_bytes = 512;

	static constexpr size_t request_header_bytes = 16;
	static constexpr size_t reply_header_bytes = 36;

	// The longest a command may run, and the time given to one message.

	static constexpr uint32_t max_timeout_ms = 3600 * 1000;
	static constexpr uint32_t message_timeout_ms = 10 * 1000;
};

using SessionClock = std::chrono::steady_clock;

struct SessionRequest {
	uint32_t timeout_ms = 0; // how long the command may run
	std::string command;	 // the text given to the shell, unchanged
};

/**
 * @brief How far a request went. Each stage implies the ones before it,
 *        except refused, which excludes them all.
 */

enum class SessionStage : uint32_t {
	refused = 1,   // nothing was attempted
	attempted = 2, // the launch was attempted and failed: nothing ran
	started = 3,   // the command ran, but how it ended is not known
	ended = 4,     // the command ran and ended as reported
};

struct SessionReply {
	SessionStage stage = SessionStage::refused;
	uint32_t exit_code = 0; // the real exit code, when signal is 0
	uint32_t signal = 0;	// the signal that ended the command, or 0
	bool stopped = false;	// the host killed what was left of the command
	bool out_truncated = false;
	bool err_truncated = false;
	std::string why; // one line; never empty unless the command ended
	std::string out;
	std::string err;
};

/**
 * @brief Gives the name of a stage, for a report.
 *
 * @param stage  The stage.
 * @return Its name.
 */

const char *stage_name(SessionStage stage);

/**
 * @brief Encodes a request.
 *
 * @param request  The request.
 * @param bytes    Receives the message.
 * @return "" on success; else the reason, and nothing is to be sent.
 */

std::string encode_request(const SessionRequest &request, std::string &bytes);

/**
 * @brief Decodes one complete request.
 *
 * @param bytes    The whole message.
 * @param request  Receives the request.
 * @return "" on success; else the reason.
 */

std::string decode_request(const std::string &bytes, SessionRequest &request);

/**
 * @brief Encodes a reply.
 *
 * @param reply  The reply.
 * @param bytes  Receives the message.
 * @return "" on success; else the reason.
 */

std::string encode_reply(const SessionReply &reply, std::string &bytes);

/**
 * @brief Decodes one complete reply, and refuses one that contradicts itself.
 *
 * @param bytes  The whole message.
 * @param reply  Receives the reply.
 * @return "" on success; else the reason.
 */

std::string decode_reply(const std::string &bytes, SessionReply &reply);

/**
 * @brief Gives the time left before a deadline, as poll() takes it.
 *
 * @param deadline  The deadline.
 * @return The milliseconds left, 0 once it is past.
 */

int remaining_ms(SessionClock::time_point deadline);

/**
 * @brief Reads a message up to the end of the stream.
 *
 * @param fd        The connected socket.
 * @param limit     The most the message may be, in bytes.
 * @param deadline  When to give up.
 * @param bytes     Receives the message.
 * @return "" on success; else the reason.
 */

std::string receive_message(int fd, size_t limit, SessionClock::time_point deadline, std::string &bytes);

/**
 * @brief Sends a whole message, then ends the writing half of the socket.
 *
 * @param fd        The connected socket.
 * @param deadline  When to give up.
 * @param bytes     The message.
 * @return "" on success; else the reason.
 */

std::string send_message(int fd, SessionClock::time_point deadline, const std::string &bytes);

/**
 * @brief Authenticates the process at the other end of a local socket.
 *
 * The kernel gives the identity (SO_PEERCRED); nothing the peer sends counts.
 *
 * @param fd     The connected socket.
 * @param owner  The only user accepted.
 * @return "" when the peer is that user; else the reason.
 */

std::string peer_error(int fd, uid_t owner);

} // namespace sp_maintenance
