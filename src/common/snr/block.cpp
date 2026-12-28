/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* SNBK framing and request order. The bounded I/O and the FP32 encoding are those of QFF1. */

#include <common/snr/block.h>
#include <common/snr/ffn.h>

#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>

namespace snr::block {

using ffn::FfnProtocol;

static_assert(protocol_magic != ffn::protocol_magic && graph_id != ffn::graph_id);

/* The QFF1 codec refuses larger tensors. */

static_assert(row_size <= ffn::max_bytes);

int Session::accept(const Header &header)
{
	uint32_t expected;

	switch (phase) {

	case Phase::HELLO:
		expected = hello_op;
		break;

	case Phase::ATTENTION:
		expected = attention_op;
		break;

	case Phase::MOE:
		expected = moe_op;
		break;

	default:
		return SP_RAISE_INT(&ValueError, "SNBK session already failed");
	}

	if (header.op != expected || header.id != last + 1) {
		phase = Phase::FAILED;
		return SP_RAISE_INT(&ValueError, "SNBK request out of order");
	}

	last = header.id;
	phase = expected == attention_op ? Phase::MOE : Phase::ATTENTION;

	return 0;
}

int Session::finish(void)
{
	const bool complete = phase == Phase::ATTENTION;

	phase = Phase::FAILED;
	if (!complete)
		return SP_RAISE_INT(&OSError, "SNBK stream ended before the hello or inside a token");

	return 0;
}

/** @brief Refuses every later request. */

void Session::fail(void)
{
	phase = Phase::FAILED;
}

int BlockProtocol::body_size(uint32_t op)
{
	switch (op) {

	case hello_op:
		return 0;

	case hello_op | response_bit:
		return static_cast<int>(caps_size);

	case attention_op:
	case attention_op | response_bit:
	case moe_op:
	case moe_op | response_bit:
		return static_cast<int>(row_size);

	default:
		return SP_RAISE_INT(&ValueError, "unknown SNBK operation");
	}
}

void BlockProtocol::pack(const Header &header, uint8_t *out)
{
	FfnProtocol::put32(out, protocol_magic);
	FfnProtocol::put32(out + 4, protocol_version);
	FfnProtocol::put32(out + 8, header.op);
	FfnProtocol::put32(out + 12, header.size);
	FfnProtocol::put32(out + 16, static_cast<uint32_t>(header.id >> 32));
	FfnProtocol::put32(out + 20, static_cast<uint32_t>(header.id));
}

int BlockProtocol::parse(const uint8_t *in, Header *header)
{
	int size;

	if (FfnProtocol::get32(in) != protocol_magic ||
	    FfnProtocol::get32(in + 4) != protocol_version)
		return SP_RAISE_INT(&ValueError, "unsupported SNBK protocol or version");

	header->op = FfnProtocol::get32(in + 8);
	header->size = FfnProtocol::get32(in + 12);
	header->id = (static_cast<uint64_t>(FfnProtocol::get32(in + 16)) << 32) |
		     FfnProtocol::get32(in + 20);

	size = body_size(header->op);
	if (size < 0)
		return -1;
	if (!header->id || header->size != static_cast<uint32_t>(size))
		return SP_RAISE_INT(&ValueError, "invalid SNBK id or body size");

	return 0;
}

int BlockProtocol::receive(int fd, Header *header)
{
	uint8_t bytes[header_size];
	int rc;

	rc = FfnProtocol::transfer(fd, bytes, sizeof(bytes), false, true);
	if (rc <= 0)
		return rc;

	return parse(bytes, header) < 0 ? -1 : 1;
}

int BlockProtocol::receive_row(int fd, std::vector<float> *row)
{
	std::vector<uint8_t> bytes(row_size);

	if (FfnProtocol::read_body(fd, bytes.data(), bytes.size()) < 0)
		return -1;

	return FfnProtocol::decode(bytes, row);
}

int BlockProtocol::send(int fd, uint32_t op, uint64_t id, const std::vector<uint8_t> &body)
{
	const int size = body_size(op);
	std::vector<uint8_t> frame(header_size + body.size());

	if (size < 0)
		return -1;
	if (!id || body.size() != static_cast<size_t>(size))
		return SP_RAISE_INT(&ValueError, "invalid outbound SNBK frame");

	pack({op, static_cast<uint32_t>(size), id}, frame.data());
	std::copy(body.begin(), body.end(), frame.begin() + header_size);

	return FfnProtocol::transfer(fd, frame.data(), frame.size(), true, false) < 0 ? -1 : 0;
}

int BlockProtocol::send_row(int fd, uint32_t op, uint64_t id, const std::vector<float> &row)
{
	std::vector<uint8_t> bytes;

	if (FfnProtocol::encode(row, &bytes) < 0)
		return -1;

	return send(fd, op, id, bytes);
}

/** @brief Answers the hello with the fixed graph and the backend. The errors are those of send(). */

static int block_send_caps(int fd, uint64_t id, uint32_t backend)
{
	std::vector<uint8_t> caps(caps_size);

	FfnProtocol::put32(caps.data(), graph_id);
	FfnProtocol::put32(caps.data() + 4, model_block);
	FfnProtocol::put32(caps.data() + 8, hidden);
	FfnProtocol::put32(caps.data() + 12, frame_tokens);
	FfnProtocol::put32(caps.data() + 16, backend);

	return BlockProtocol::send(fd, hello_op | response_bit, id, caps);
}

int BlockProtocol::serve(int in, int out, uint32_t backend, Stages *stages)
{
	Session session;
	Header header;
	std::vector<float> row, result;
	int rc;

	for (;;) {
		rc = receive(in, &header);
		if (rc < 0)
			return -1;
		if (!rc)
			return session.finish();
		if (session.accept(header) < 0)
			return -1;

		if (header.op == hello_op) {
			if (block_send_caps(out, header.id, backend) < 0)
				return -1;
			continue;
		}

		if (receive_row(in, &row) < 0)
			return -1;
		rc = header.op == attention_op ? stages->attention(row, &result) :
						 stages->experts(row, &result);
		if (rc < 0 || send_row(out, header.op | response_bit, header.id, result) < 0)
			return -1;
	}
}

/**
 * @brief Waits until a stream is readable or ended.
 * @return 0, or -1 with pending error.
 * @exception OSError on timeout or poll error.
 */

static int block_wait(int fd, unsigned seconds)
{
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
	struct pollfd pfd = {fd, POLLIN, 0};
	int64_t remaining;
	int rc;

	for (;;) {
		remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
			deadline - std::chrono::steady_clock::now()).count();
		if (remaining <= 0)
			return SP_RAISE_INT(&TimeoutError, "the SNBK worker did not become ready");

		rc = poll(&pfd, 1, static_cast<int>(remaining));
		if (rc > 0)
			return 0;
		if (rc < 0 && errno != EINTR)
			return SP_RAISE_INT(&OSError, "cannot wait for the SNBK worker");
	}
}

BlockClient::BlockClient(int input, int output) : in(input), out(output)
{
}

/** @brief Sends the next request, if the order allows it. The errors are those of send(). */

int BlockClient::request(uint32_t op, const std::vector<uint8_t> &body)
{
	if (session.accept({op, static_cast<uint32_t>(body.size()), last + 1}) < 0)
		return -1;

	last++;
	if (BlockProtocol::send(out, op, last, body) < 0)
		return -1;

	sent += header_size + body.size();

	return 0;
}

/**
 * @brief Receives the header that answers the last request.
 * @return 0, or -1 with pending error.
 * @exception ValueError if it answers something else.
 * @exception OSError on timeout, end of stream or I/O error.
 */

int BlockClient::reply(uint32_t op)
{
	Header header;
	int rc;

	rc = BlockProtocol::receive(in, &header);
	if (rc < 0)
		return -1;
	if (!rc)
		return SP_RAISE_INT(&OSError, "the SNBK worker closed the connection");
	if (header.op != (op | response_bit) || header.id != last)
		return SP_RAISE_INT(&ValueError, "SNBK answer to another request");

	return 0;
}

int BlockClient::hello(unsigned seconds, uint32_t *backend)
{
	std::vector<uint8_t> caps(caps_size);

	if (request(hello_op, {}) < 0 || block_wait(in, seconds) < 0 || reply(hello_op) < 0 ||
	    FfnProtocol::read_body(in, caps.data(), caps.size()) < 0) {
		session.fail();
		return -1;
	}

	*backend = FfnProtocol::get32(caps.data() + 16);
	if (FfnProtocol::get32(caps.data()) != graph_id ||
	    FfnProtocol::get32(caps.data() + 4) != model_block ||
	    FfnProtocol::get32(caps.data() + 8) != hidden ||
	    FfnProtocol::get32(caps.data() + 12) != frame_tokens ||
	    (*backend != backend_cpu && *backend != backend_cuda)) {
		session.fail();
		return SP_RAISE_INT(&ValueError, "unexpected SNBK capabilities");
	}

	received += header_size + caps.size();

	return 0;
}

int BlockClient::exchange(uint32_t op, const std::vector<float> &row, std::vector<float> *result)
{
	std::vector<uint8_t> body;

	if (FfnProtocol::encode(row, &body) < 0 || request(op, body) < 0 || reply(op) < 0 ||
	    BlockProtocol::receive_row(in, result) < 0) {
		session.fail();
		return -1;
	}

	received += header_size + row_size;

	return 0;
}

int BlockClient::finish(void)
{
	Header header;
	int rc;

	if (session.finish() < 0)
		return -1;

	/* The input may be the same socket: closing one descriptor would not end the stream. */

	shutdown(out, SHUT_WR);
	close(out);

	rc = BlockProtocol::receive(in, &header);
	if (rc < 0)
		return -1;
	if (rc)
		return SP_RAISE_INT(&ValueError, "SNBK frame after the last answer");

	return 0;
}

}
