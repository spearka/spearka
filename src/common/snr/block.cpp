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

/** @brief Tells whether the header of a version has the block and the position. */

static bool block_located(uint32_t version)
{
	return version == chain_version || version == prefix_version || batched_version(version);
}

Session::Session(const Mode &selected) : mode(selected)
{
}

int Session::accept(const Header &header)
{
	const uint32_t token = block_located(mode.version) ? position : 0;
	uint32_t expected;

	if (checkpointed_version(mode.version) &&
	    (header.op == checkpoint_op || header.op == restore_op)) {
		const uint32_t slot = header.layer;
		/* Control frames occur only between complete tokens and have no body. */
		if (phase != Phase::ATTENTION || layer || header.version != mode.version ||
		    header.id != last + 1 || header.size || slot > rolling_slot ||
		    (slot == rolling_slot && (mode.context <= max_batch_context || header.position < max_batch_context)) ||
		    (slot == trial_slot && (mode.version != speculative_version || header.op != restore_op)) ||
		    header.position > mode.context ||
		    (header.op == checkpoint_op ? (!slot || !position || header.position != position) :
			(slot ? (!saved[slot] || header.position != saved[slot]) : header.position != 0))) {
			phase = Phase::FAILED;
			return SP_RAISE_INT(&ValueError, "invalid SNBK checkpoint request");
		}
		if (header.op == checkpoint_op)
			saved[slot] = position;
		else {
			position = header.position;
			/* An independent snapshot replaces the live KV prefix. */
			if (slot != trial_slot && slot != rolling_slot)
				saved[rolling_slot] = 0;
		}
		saved[trial_slot] = 0;
		last = header.id;
		return 0;
	}

	switch (phase) {

	case Phase::HELLO:
		expected = hello_op;
		break;

	case Phase::ATTENTION:
		expected = local_first(mode.version) ? grouped_op : attention_op;
		if (mode.version == speculative_version && header.op == trial_op)
			expected = trial_op;
		if (mode.version == vector_prefill_version && header.op == prefill_op)
			expected = prefill_op;
		break;

	case Phase::MOE:
		expected = moe_op;
		break;
	case Phase::GROUPED:
		expected = grouped_op;
		break;

	default:
		return SP_RAISE_INT(&ValueError, "SNBK session already failed");
	}

	if (header.version != mode.version || header.op != expected || header.id != last + 1) {
		phase = Phase::FAILED;
		return SP_RAISE_INT(&ValueError, "SNBK request out of order");
	}
	if (mode.context && position >= mode.context) {
		phase = Phase::FAILED;
		return SP_RAISE_INT(&ValueError, "SNBK context full: %u tokens", mode.context);
	}
	const uint32_t expected_layer = local_first(mode.version) && residual_op(expected) ? 1 : layer;
	if (header.layer != expected_layer || header.position != token) {
		phase = Phase::FAILED;
		return SP_RAISE_INT(&ValueError, "SNBK request for block %u at position %u, "
				    "expected block %u at position %u", header.layer, header.position,
				    expected_layer, token);
	}

	if (batched_version(mode.version) && expected != hello_op) {
		const size_t width = residual_op(expected) ? grouped_row_size : row_size;
		const uint32_t rows = static_cast<uint32_t>(header.size / width);

		if (!rows || rows > batch_capacity(mode.version) || header.size % width ||
		    rows > mode.context - position ||
		    (expected == trial_op && (rows < 2 || rows > max_trial_rows)) ||
		    ((layer || expected == moe_op) && rows != batch_rows)) {
			phase = Phase::FAILED;
			return SP_RAISE_INT(&ValueError, "invalid SNBK batch size or context");
		}
		batch_rows = rows;
	}

	last = header.id;
	phase = expected == attention_op ? Phase::MOE : Phase::ATTENTION;
	if (residual_op(expected)) {
		saved[trial_slot] = expected == trial_op ? position + 1 : 0;
		layer = 0;
		position += batch_rows;
	} else if (expected == moe_op) {
		layer++;
		if (mode.version == grouped_checkpoint_version)
			phase = Phase::GROUPED;
		if (layer == mode.blocks) {
			layer = 0;
			position += batch_rows;
		}
	}

	return 0;
}

int Session::finish(void)
{
	const bool complete = phase == Phase::ATTENTION && !layer;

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

int BlockProtocol::body_size(uint32_t op, uint32_t version)
{
	switch (op) {

	case hello_op:
		return 0;

	case hello_op | response_bit:
		return static_cast<int>((version == prefix_version || batched_version(version)) ?
					prefix_caps_size : caps_size);

	case checkpoint_op:
	case checkpoint_op | response_bit:
	case restore_op:
	case restore_op | response_bit:
		if (checkpointed_version(version))
			return 0;
		return SP_RAISE_INT(&ValueError, "SNBK checkpoint requires version 5 or later");
	case trial_op:
	case trial_op | response_bit:
		if (version == speculative_version)
			return static_cast<int>(grouped_row_size);
		return SP_RAISE_INT(&ValueError, "trial frame requires SNBK v10");

	case prefill_op:
	case prefill_op | response_bit:
		if (version == vector_prefill_version)
			return static_cast<int>(grouped_row_size);
		return SP_RAISE_INT(&ValueError, "compact prefill requires SNBK v11");

	case grouped_op:
	case grouped_op | response_bit:
		if (grouped_version(version))
			return static_cast<int>(grouped_row_size);
		return SP_RAISE_INT(&ValueError, "grouped stage requires SNBK v8");
	case attention_op:
	case attention_op | response_bit:
	case moe_op:
	case moe_op | response_bit:
		return static_cast<int>(row_size);

	default:
		return SP_RAISE_INT(&ValueError, "unknown SNBK operation");
	}
}

int BlockProtocol::check_mode(const Mode &mode)
{
	if (mode.version == protocol_version && mode.blocks == 1 && !mode.context)
		return 0;
	if (mode.version == chain_version && mode.blocks && mode.blocks <= main_blocks && !mode.context)
		return 0;
	if ((mode.version == prefix_version || batched_version(mode.version)) &&
	    mode.blocks && mode.blocks <= main_blocks &&
	    (!grouped_version(mode.version) || mode.blocks == main_blocks) &&
	    mode.context && mode.context <= context_capacity(mode.version))
		return 0;

	return SP_RAISE_INT(&ValueError, "SNBK version %u cannot run %u blocks with a context of %u",
			    mode.version, mode.blocks, mode.context);
}

size_t BlockProtocol::header_length(uint32_t version)
{
	return block_located(version) ? chain_header_size : header_size;
}

/** @brief Checks the first two words of a header. @exception ValueError if one is different. */

static int block_identity(const uint8_t *in, uint32_t version)
{
	if (FfnProtocol::get32(in) != protocol_magic || FfnProtocol::get32(in + 4) != version)
		return SP_RAISE_INT(&ValueError, "unsupported SNBK protocol or version");

	return 0;
}

/**
 * @brief Checks the fields of a header, whatever the order of the requests.
 * @return 0, or -1 with pending ValueError.
 */

static int block_check(const Header &header)
{
	const int size = BlockProtocol::body_size(header.op, header.version);
	const bool hello = (header.op & ~response_bit) == hello_op;
	const bool prefix = header.version == prefix_version || batched_version(header.version);
	const uint32_t op = header.op & ~response_bit;
	const bool control = op == checkpoint_op || op == restore_op;
	const bool batched = batched_version(header.version) && !hello && !control &&
		header.op != (prefill_op | response_bit);

	if (size < 0)
		return -1;
	const size_t width = residual_op(op) ? grouped_row_size : row_size;
	if (!header.id || (batched ? (!header.size || header.size % width ||
	    header.size > batch_capacity(header.version) * width) : header.size != static_cast<uint32_t>(size)))
		return SP_RAISE_INT(&ValueError, "invalid SNBK id or body size");
	if (control) {
		if (header.layer > rolling_slot ||
		    (header.layer == rolling_slot && header.position < max_batch_context) ||
		    (header.layer == trial_slot && (header.version != speculative_version || op != restore_op)) ||
		    header.position > context_capacity(header.version) ||
		    (op == checkpoint_op && (!header.layer || !header.position)) ||
		    (op == restore_op && !header.layer && header.position))
			return SP_RAISE_INT(&ValueError, "invalid SNBK checkpoint frame");
		return 0;
	}
	if ((hello || !block_located(header.version)) && (header.layer || header.position))
		return SP_RAISE_INT(&ValueError, "SNBK block or position in a frame that has none");
	if (header.layer >= main_blocks ||
	    header.position > (prefix ? context_capacity(header.version) - 1 : max_position))
		return SP_RAISE_INT(&ValueError, "SNBK block %u or position %u out of range",
				    header.layer, header.position);

	return 0;
}

void BlockProtocol::pack(const Header &header, uint8_t *out)
{
	FfnProtocol::put32(out, protocol_magic);
	FfnProtocol::put32(out + 4, header.version);
	FfnProtocol::put32(out + 8, header.op);
	FfnProtocol::put32(out + 12, header.size);
	FfnProtocol::put32(out + 16, static_cast<uint32_t>(header.id >> 32));
	FfnProtocol::put32(out + 20, static_cast<uint32_t>(header.id));
	if (block_located(header.version)) {
		FfnProtocol::put32(out + 24, header.layer);
		FfnProtocol::put32(out + 28, header.position);
	}
}

int BlockProtocol::parse(const uint8_t *in, Header *header, uint32_t version)
{
	const bool located = block_located(version);

	if (block_identity(in, version) < 0)
		return -1;

	header->op = FfnProtocol::get32(in + 8);
	header->size = FfnProtocol::get32(in + 12);
	header->id = (static_cast<uint64_t>(FfnProtocol::get32(in + 16)) << 32) |
		     FfnProtocol::get32(in + 20);
	header->version = version;
	header->layer = located ? FfnProtocol::get32(in + 24) : 0;
	header->position = located ? FfnProtocol::get32(in + 28) : 0;

	return block_check(*header);
}

int BlockProtocol::receive(int fd, Header *header, uint32_t version, bool wait_idle)
{
	const size_t rest = header_length(version) - header_size;
	uint8_t bytes[chain_header_size];
	int rc;

	rc = FfnProtocol::transfer(fd, bytes, header_size, false, true, wait_idle);
	if (rc <= 0)
		return rc;

	/* A peer of version 1 sends no more bytes: waiting for them would hide the reason. */

	if (block_identity(bytes, version) < 0)
		return -1;
	if (rest && FfnProtocol::read_body(fd, bytes + header_size, rest) < 0)
		return -1;

	return parse(bytes, header, version) < 0 ? -1 : 1;
}

int BlockProtocol::receive_row(int fd, std::vector<float> *row)
{
	std::vector<uint8_t> bytes(row_size);

	if (FfnProtocol::read_body(fd, bytes.data(), bytes.size()) < 0)
		return -1;

	return FfnProtocol::decode(bytes, row);
}

int BlockProtocol::receive_rows(int fd, uint32_t count, std::vector<std::vector<float>> *rows,
                                uint32_t streams)
{
	if (!count || count > max_vector_batch_rows || (streams != 1 && streams != grouped_streams))
		return SP_RAISE_INT(&ValueError, "invalid SNBK row count or stream count");
	rows->assign(count, {});
	std::vector<float> part;
	for (auto &row : *rows) {
		row.reserve(hidden * streams);
		for (uint32_t i = 0; i < streams; i++) {
			if (receive_row(fd, &part) < 0)
				return -1;
			row.insert(row.end(), part.begin(), part.end());
		}
	}
	return 0;
}

/** @brief Encodes a batch of finite FP32 rows, stream after stream. */
static int block_encode_rows(const std::vector<std::vector<float>> &rows, std::vector<uint8_t> *body,
                             uint32_t streams = 1)
{
	std::vector<uint8_t> bytes;
	if (rows.empty() || rows.size() > max_vector_batch_rows || (streams != 1 && streams != grouped_streams))
		return SP_RAISE_INT(&ValueError, "invalid SNBK row count or stream count");
	body->clear();
	body->reserve(rows.size() * row_size * streams);
	for (const auto &row : rows) {
		if (row.size() != hidden * streams)
			return SP_RAISE_INT(&ValueError, "invalid SNBK row size");
		for (uint32_t i = 0; i < streams; i++) {
			const std::vector<float> part(row.begin() + i * hidden, row.begin() + (i + 1) * hidden);
			if (FfnProtocol::encode(part, &bytes) < 0)
				return -1;
			body->insert(body->end(), bytes.begin(), bytes.end());
		}
	}
	return 0;
}

int BlockProtocol::send(int fd, Header header, const std::vector<uint8_t> &body)
{
	const size_t length = header_length(header.version);
	std::vector<uint8_t> frame(length + body.size());

	header.size = static_cast<uint32_t>(body.size());
	if (block_check(header) < 0)
		return -1;

	pack(header, frame.data());
	std::copy(body.begin(), body.end(), frame.begin() + static_cast<ptrdiff_t>(length));

	return FfnProtocol::transfer(fd, frame.data(), frame.size(), true, false) < 0 ? -1 : 0;
}

int BlockProtocol::send_row(int fd, const Header &header, const std::vector<float> &row)
{
	std::vector<uint8_t> bytes;

	if (FfnProtocol::encode(row, &bytes) < 0)
		return -1;

	return send(fd, header, bytes);
}

/**
 * @brief Gives the capabilities of a mode, which both sides must agree on.
 *
 * The second word is the block in version 1, and the number of blocks in the others.
 * Version 3 adds the context.
 */

static std::vector<uint8_t> block_caps(const Mode &mode, uint32_t backend)
{
	const bool prefix = mode.version == prefix_version || batched_version(mode.version);
	std::vector<uint8_t> caps(prefix ? prefix_caps_size : caps_size);
	uint32_t graph = graph_id;

	if (block_located(mode.version))
		graph = mode.version == vector_prefill_version ? vector_prefill_graph_id :
			mode.version == speculative_version ? speculative_graph_id :
			mode.version == local_first_version ? local_first_graph_id :
			(mode.version == grouped_checkpoint_version ? grouped_checkpoint_graph_id :
			(mode.version == large_checkpoint_version ? large_checkpoint_graph_id :
			(mode.version == wide_checkpoint_version ? wide_checkpoint_graph_id :
			(mode.version == checkpoint_version ? checkpoint_graph_id :
			(batched_version(mode.version) ? batch_graph_id : (prefix ? prefix_graph_id : chain_graph_id))))));

	FfnProtocol::put32(caps.data(), graph);
	FfnProtocol::put32(caps.data() + 4, block_located(mode.version) ? mode.blocks : model_block);
	FfnProtocol::put32(caps.data() + 8, hidden);
	FfnProtocol::put32(caps.data() + 12, batched_version(mode.version) ? batch_capacity(mode.version) : frame_tokens);
	FfnProtocol::put32(caps.data() + 16, backend);
	if (prefix)
		FfnProtocol::put32(caps.data() + 20, mode.context);

	return caps;
}

int Stages::checkpoint(uint32_t slot, uint32_t position)
{
	return SP_RAISE_INT(&ValueError, "checkpoint not implemented by these stages");
}

int Stages::restore(uint32_t slot, uint32_t position)
{
	return SP_RAISE_INT(&ValueError, "restore not implemented by these stages");
}

int Stages::grouped(const std::vector<std::vector<float>> &rows, std::vector<std::vector<float>> *results)
{
	return SP_RAISE_INT(&ValueError, "grouped stage not implemented");
}

int BlockProtocol::serve(int in, int out, uint32_t backend, Stages *stages, const Mode &mode)
{
	Session session(mode);
	Header header, answer;
	std::vector<float> row, result;
	std::vector<std::vector<float>> rows, results;
	std::vector<uint8_t> body;
	int rc;

	if (check_mode(mode) < 0)
		return -1;

	for (;;) {
		rc = receive(in, &header, mode.version, checkpointed_version(mode.version));
		if (rc < 0)
			return -1;
		if (!rc)
			return session.finish();
		if (session.accept(header) < 0)
			return -1;

		answer = header;
		answer.op |= response_bit;
		if (header.op == hello_op) {
			if (send(out, answer, block_caps(mode, backend)) < 0)
				return -1;
			continue;
		}

		if (header.op == checkpoint_op || header.op == restore_op) {
			rc = header.op == checkpoint_op ? stages->checkpoint(header.layer, header.position) :
				stages->restore(header.layer, header.position);
			if (rc < 0 || send(out, answer, {}) < 0)
				return -1;
			continue;
		}

		if (residual_op(header.op)) {
			if (receive_rows(in, static_cast<uint32_t>(header.size / grouped_row_size), &rows, grouped_streams) < 0)
				return -1;
			if (header.op == trial_op) {
				/* Only row zero is certain. The snapshot is independent of all
				 * regular prefix slots, and usable only directly after this trial. */
				std::vector<std::vector<float>> first;
				if (stages->grouped({rows.front()}, &first) < 0 || first.size() != 1 ||
				    stages->checkpoint(trial_slot, header.position + 1) < 0)
					return -1;
				rows.erase(rows.begin());
				if (stages->grouped(rows, &results) < 0 || results.size() != rows.size())
					return -1;
				results.insert(results.begin(), std::move(first.front()));
			} else if (stages->grouped(rows, &results) < 0 || results.size() != rows.size())
				return -1;
			if (header.op == prefill_op) {
				auto last_row = std::move(results.back());
				results.clear();
				results.push_back(std::move(last_row));
			}
			if (block_encode_rows(results, &body, grouped_streams) < 0 || send(out, answer, body) < 0)
				return -1;
			continue;
		}
		if (batched_version(mode.version)) {
			if (receive_rows(in, static_cast<uint32_t>(header.size / row_size), &rows) < 0)
				return -1;
			results.assign(rows.size(), {});
			for (size_t i = 0; i < rows.size(); i++) {
				rc = header.op == attention_op ? stages->attention(header.layer, rows[i], &results[i]) :
							 stages->experts(header.layer, rows[i], &results[i]);
				if (rc < 0)
					return -1;
			}
			if (block_encode_rows(results, &body) < 0 || send(out, answer, body) < 0)
				return -1;
		} else {
			if (receive_row(in, &row) < 0)
				return -1;
			rc = header.op == attention_op ? stages->attention(header.layer, row, &result) :
							 stages->experts(header.layer, row, &result);
			if (rc < 0 || send_row(out, answer, result) < 0)
				return -1;
		}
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

BlockClient::BlockClient(int input, int output, const Mode &selected)
	: in(input), out(output), mode(selected), session(selected)
{
}

/** @brief Sends the next request, if the order allows it. The errors are those of send(). */

int BlockClient::request(const Header &header, const std::vector<uint8_t> &body)
{
	if (session.accept(header) < 0)
		return -1;

	last = header.id;
	if (BlockProtocol::send(out, header, body) < 0)
		return -1;

	sent += BlockProtocol::header_length(mode.version) + body.size();

	return 0;
}

/**
 * @brief Receives the header that answers a request.
 * @return 0, or -1 with pending error.
 * @exception ValueError if it answers something else.
 * @exception OSError on timeout, end of stream or I/O error.
 */

int BlockClient::reply(const Header &asked)
{
	Header header;
	int rc;

	rc = BlockProtocol::receive(in, &header, mode.version);
	if (rc < 0)
		return -1;
	if (!rc)
		return SP_RAISE_INT(&OSError, "the SNBK worker closed the connection");
	if (header.op != (asked.op | response_bit) || header.id != asked.id ||
	    header.layer != asked.layer || header.position != asked.position ||
	    (asked.op != hello_op && header.size != (asked.op == prefill_op ? grouped_row_size : asked.size)))
		return SP_RAISE_INT(&ValueError, "SNBK answer to another request");

	return 0;
}

int BlockClient::hello(unsigned seconds, uint32_t *backend)
{
	const Header header = {hello_op, 0, last + 1, mode.version};
	std::vector<uint8_t> caps((mode.version == prefix_version || batched_version(mode.version)) ?
				  prefix_caps_size : caps_size);

	if (BlockProtocol::check_mode(mode) < 0 || request(header, {}) < 0 ||
	    block_wait(in, seconds) < 0 || reply(header) < 0 ||
	    FfnProtocol::read_body(in, caps.data(), caps.size()) < 0) {
		session.fail();
		return -1;
	}

	*backend = FfnProtocol::get32(caps.data() + 16);
	if ((*backend != backend_cpu && *backend != backend_cuda) ||
	    caps != block_caps(mode, *backend)) {
		session.fail();
		return SP_RAISE_INT(&ValueError, "unexpected SNBK capabilities");
	}

	received += BlockProtocol::header_length(mode.version) + caps.size();

	return 0;
}

int BlockClient::exchange(uint32_t op, uint32_t layer, uint32_t position,
			  const std::vector<float> &row, std::vector<float> *result)
{
	const Header header = {op, static_cast<uint32_t>(row_size), last + 1, mode.version, layer,
			       block_located(mode.version) ? position : 0};
	std::vector<uint8_t> body;

	if (FfnProtocol::encode(row, &body) < 0 || request(header, body) < 0 || reply(header) < 0 ||
	    BlockProtocol::receive_row(in, result) < 0) {
		session.fail();
		return -1;
	}

	received += BlockProtocol::header_length(mode.version) + row_size;

	return 0;
}

int BlockClient::control(uint32_t op, uint32_t slot, uint32_t position)
{
	if (!checkpointed_version(mode.version) || (op != checkpoint_op && op != restore_op))
		return SP_RAISE_INT(&ValueError, "invalid SNBK checkpoint operation");
	const Header header = {op, 0, last + 1, mode.version, slot, position};

	if (request(header, {}) < 0 || reply(header) < 0) {
		session.fail();
		return -1;
	}
	received += BlockProtocol::header_length(mode.version);
	return 0;
}

int BlockClient::exchange_rows(uint32_t op, uint32_t layer, uint32_t position,
			       const std::vector<std::vector<float>> &rows,
			       std::vector<std::vector<float>> *results)
{
	std::vector<uint8_t> body;

	if (!batched_version(mode.version)) {
		session.fail();
		return SP_RAISE_INT(&ValueError, "SNBK batch requires version 4 or later");
	}
	const uint32_t streams = residual_op(op) ? grouped_streams : 1;
	if (block_encode_rows(rows, &body, streams) < 0) {
		session.fail();
		return -1;
	}
	const Header header = {op, static_cast<uint32_t>(body.size()), last + 1, mode.version, layer,
			       position};
	const uint32_t response_rows = op == prefill_op ? 1 : static_cast<uint32_t>(rows.size());
	if (request(header, body) < 0 || reply(header) < 0 ||
	    BlockProtocol::receive_rows(in, response_rows, results, streams) < 0) {
		session.fail();
		return -1;
	}
	received += BlockProtocol::header_length(mode.version) + response_rows * row_size * streams;
	if (op == prefill_op) {
		auto last_row = std::move(results->front());
		results->assign(rows.size(), {});
		results->back() = std::move(last_row);
	}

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

	rc = BlockProtocol::receive(in, &header, mode.version);
	if (rc < 0)
		return -1;
	if (rc)
		return SP_RAISE_INT(&ValueError, "SNBK frame after the last answer");

	return 0;
}

}
