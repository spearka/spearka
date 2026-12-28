/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* SNBK framing and request order. The bounded I/O and the FP32 encoding are those of QFF1. */

#include <common/snr/block.h>
#include <common/snr/ffn.h>

#include <algorithm>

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

}
