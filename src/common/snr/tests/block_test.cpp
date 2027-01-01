/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Checks the SNBK frames, the request order and the serving loop, without GGML or a model. */

#include <common/snr/block.h>
#include <common/snr/ffn.h>
#include <common/sp_app.h>
#include <common/sp_core.h>

#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstring>

using snr::block::BlockClient;
using snr::block::BlockProtocol;
using snr::block::Header;
using snr::block::Mode;
using snr::block::Session;
using snr::ffn::FfnProtocol;

using snr::block::attention_op;
using snr::block::chain_header_size;
using snr::block::chain_version;
using snr::block::header_size;
using snr::block::hello_op;
using snr::block::hidden;
using snr::block::moe_op;
using snr::block::prefix_version;
using snr::block::response_bit;
using snr::block::row_size;

typedef std::vector<uint8_t> bytes;
typedef std::vector<float> floats;

/* The blocks 0 and 1 on one connection. */

constexpr Mode two_blocks = {chain_version, 2};

/* The blocks 0 to 3, for at most two tokens. */

constexpr Mode four_blocks = {prefix_version, 4, 2};

/* All the main blocks, for at most two tokens. */

constexpr Mode all_blocks = {prefix_version, snr::block::main_blocks, 2};

static int failures;

/** @brief Counts and prints a failed condition. */

static void check(bool ok, const char *what)
{
	if (ok)
		return;

	failures++;
	fprintf(stderr, "FAIL %s%s%s\n", what, sp_err() ? ": " : "", sp_err_format());
	sp_err_clear();
}

/** @brief Checks that a call failed with the given pending error, then clears it. */

static void check_rejected(int rc, const struct sp_exc_type *type, const char *what)
{
	check(rc == -1 && sp_err_is(type), what);
	sp_err_clear();
}

/**
 * @brief Stages with a visible state for each block.
 *
 * The attention adds the number of tokens that its block has seen, plus 100 for each
 * block before it. The MoE doubles the values, then adds the block.
 */

class FakeStages final : public snr::block::Stages
{
	int tokens[snr::block::main_blocks] = {};
	int saved[snr::block::checkpoint_slots + 1][snr::block::main_blocks] = {};

public:
	int attention_calls = 0;
	int moe_calls = 0;
	bool bad_value = false;
	bool bad_shape = false;

	int checkpoint(uint32_t slot, uint32_t) override
	{
		memcpy(saved[slot], tokens, sizeof(tokens));
		return 0;
	}
	int restore(uint32_t slot, uint32_t) override
	{
		memcpy(tokens, saved[slot], sizeof(tokens));
		return 0;
	}

	int attention(uint32_t layer, const floats &row, floats *result) override
	{
		attention_calls++;
		tokens[layer]++;
		*result = row;
		for (float &value : *result)
			value += static_cast<float>(tokens[layer]) + 100.0f * static_cast<float>(layer);
		if (bad_value)
			result->back() = NAN;
		if (bad_shape)
			result->pop_back();

		return 0;
	}

	int experts(uint32_t layer, const floats &row, floats *result) override
	{
		moe_calls++;
		*result = row;
		for (float &value : *result)
			value = value * 2 + static_cast<float>(layer);

		return 0;
	}
};

/** @brief Appends a frame with any header values, valid or not. */

static void add_header(bytes *stream, Header header, const bytes &body)
{
	uint8_t raw[chain_header_size];

	header.size = static_cast<uint32_t>(body.size());
	BlockProtocol::pack(header, raw);
	stream->insert(stream->end(), raw, raw + BlockProtocol::header_length(header.version));
	stream->insert(stream->end(), body.begin(), body.end());
}

/** @brief Appends a frame of version 1. */

static void add_frame(bytes *stream, uint32_t op, uint64_t id, const bytes &body)
{
	add_header(stream, {op, 0, id}, body);
}

/** @brief Appends a frame of version 2. */

static void add_chain(bytes *stream, uint32_t op, uint64_t id, uint32_t layer, uint32_t position,
		      const bytes &body)
{
	add_header(stream, {op, 0, id, chain_version, layer, position}, body);
}

/** @brief Gives the body of a row whose values are all the same. */

static bytes row_body(float value)
{
	bytes body;

	check(!FfnProtocol::encode(floats(hidden, value), &body), "encode a row");

	return body;
}

/** @brief Gives a stream of a hello and the given number of complete tokens. */

static bytes valid_stream(unsigned tokens)
{
	bytes stream;
	uint64_t id = 1;
	unsigned t;

	add_frame(&stream, hello_op, id++, {});
	for (t = 0; t < tokens; t++) {
		add_frame(&stream, attention_op, id++, row_body(1.5f));
		add_frame(&stream, moe_op, id++, row_body(-0.25f));
	}

	return stream;
}

/** @brief Gives a stream of version 2 with the given number of complete tokens, for two blocks. */

static bytes chain_stream(uint32_t tokens)
{
	bytes stream;
	uint64_t id = 1;
	uint32_t t, layer;

	add_chain(&stream, hello_op, id++, 0, 0, {});
	for (t = 0; t < tokens; t++) {
		for (layer = 0; layer < two_blocks.blocks; layer++) {
			add_chain(&stream, attention_op, id++, layer, t, row_body(1.5f));
			add_chain(&stream, moe_op, id++, layer, t, row_body(-0.25f));
		}
	}

	return stream;
}

/** @brief Gives a stream of version 3 with the given number of complete tokens. */

static bytes prefix_stream(const Mode &mode, uint32_t tokens)
{
	bytes stream;
	uint64_t id = 1;
	uint32_t t, layer;

	add_header(&stream, {hello_op, 0, id++, prefix_version}, {});
	for (t = 0; t < tokens; t++) {
		for (layer = 0; layer < mode.blocks; layer++) {
			add_header(&stream, {attention_op, 0, id++, prefix_version, layer, t}, row_body(1.5f));
			add_header(&stream, {moe_op, 0, id++, prefix_version, layer, t}, row_body(-0.25f));
		}
	}

	return stream;
}

/** @brief Serves a whole stream. Files have no capacity limit, unlike pipes. */

static int serve(const bytes &stream, FakeStages *stages, bytes *replies, const Mode &mode = {})
{
	FILE *in = tmpfile(), *out = tmpfile();
	int rc = -1;
	long size;

	replies->clear();
	if (!in || !out || fwrite(stream.data(), 1, stream.size(), in) != stream.size() ||
	    fflush(in) || lseek(fileno(in), 0, SEEK_SET)) {
		check(false, "prepare the streams");
	} else {
		rc = BlockProtocol::serve(fileno(in), fileno(out), snr::block::backend_cpu, stages,
					  mode);
		size = static_cast<long>(lseek(fileno(out), 0, SEEK_END));
		if (size > 0) {
			replies->resize(static_cast<size_t>(size));
			if (pread(fileno(out), replies->data(), replies->size(), 0) != size)
				check(false, "read the replies");
		}
	}

	if (in)
		fclose(in);
	if (out)
		fclose(out);

	return rc;
}

static void test_header(void)
{
	static const uint8_t golden[header_size] = {
		0x53, 0x4e, 0x42, 0x4b, 0x00, 0x00, 0x00, 0x01,
		0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x20, 0x00,
		0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08
	};
	static const uint32_t ops[] = {
		hello_op, attention_op, moe_op, hello_op | response_bit,
		attention_op | response_bit, moe_op | response_bit
	};
	uint8_t raw[header_size];
	Header header = {};

	BlockProtocol::pack({attention_op, 8192, 0x0102030405060708}, raw);
	check(!memcmp(raw, golden, sizeof(raw)), "golden header");
	check(!BlockProtocol::parse(golden, &header) && header.op == attention_op &&
	      header.size == 8192 && header.id == 0x0102030405060708, "parse the golden header");

	memcpy(raw, golden, sizeof(raw));
	FfnProtocol::put32(raw, snr::ffn::protocol_magic);
	check_rejected(BlockProtocol::parse(raw, &header), &ValueError, "parse accepts a QFF1 magic");
	for (uint32_t version : {0u, 2u}) {
		memcpy(raw, golden, sizeof(raw));
		FfnProtocol::put32(raw + 4, version);
		check_rejected(BlockProtocol::parse(raw, &header), &ValueError,
			       "parse accepts another version");
	}
	for (uint32_t op : {0u, 4u, response_bit, response_bit | 4u}) {
		memcpy(raw, golden, sizeof(raw));
		FfnProtocol::put32(raw + 8, op);
		check_rejected(BlockProtocol::parse(raw, &header), &ValueError,
			       "parse accepts an unknown operation");
	}
	memcpy(raw, golden, sizeof(raw));
	memset(raw + 16, 0, 8);
	check_rejected(BlockProtocol::parse(raw, &header), &ValueError, "parse accepts the id 0");

	/* Each operation has a single valid size. */

	for (uint32_t op : ops) {
		const uint32_t size = static_cast<uint32_t>(BlockProtocol::body_size(op));

		BlockProtocol::pack({op, size, 1}, raw);
		check(!BlockProtocol::parse(raw, &header), "parse a valid size");
		for (uint32_t wrong : {size + 1, size - 1, size + 4, 0xffffffffu}) {
			BlockProtocol::pack({op, wrong, 1}, raw);
			check_rejected(BlockProtocol::parse(raw, &header), &ValueError,
				       "parse accepts a wrong size");
		}
	}
}

static void test_session(void)
{
	Session session;

	check(!session.accept({hello_op, 0, 1}), "hello");
	check(!session.accept({attention_op, 8192, 2}), "first attention");
	check(!session.accept({moe_op, 8192, 3}), "first MoE");
	check(!session.accept({attention_op, 8192, 4}), "second attention");
	check(!session.accept({moe_op, 8192, 5}), "second MoE");
	check(!session.finish(), "end between two tokens");

	session = Session();
	check_rejected(session.finish(), &OSError, "end before the hello");

	session = Session();
	check(!session.accept({hello_op, 0, 1}) && !session.accept({attention_op, 8192, 2}),
	      "start a token");
	check_rejected(session.finish(), &OSError, "end inside a token");

	/* A refusal is final, even for the request that was expected. */

	session = Session();
	check_rejected(session.accept({attention_op, 8192, 1}), &ValueError, "attention before hello");
	check_rejected(session.accept({hello_op, 0, 1}), &ValueError, "hello after a refusal");
	check_rejected(session.finish(), &OSError, "clean end after a refusal");

	for (Header bad : {Header{hello_op, 0, 2}, Header{moe_op, 8192, 2},
			   Header{attention_op | response_bit, 8192, 2},
			   Header{attention_op, 8192, 1}, Header{attention_op, 8192, 3}}) {
		session = Session();
		check(!session.accept({hello_op, 0, 1}), "hello");
		check_rejected(session.accept(bad), &ValueError, "request out of order after hello");
	}

	session = Session();
	check(!session.accept({hello_op, 0, 1}) && !session.accept({attention_op, 8192, 2}),
	      "start a token");
	check_rejected(session.accept({attention_op, 8192, 3}), &ValueError, "attention twice");
}

static void test_serve(void)
{
	static const uint8_t golden_caps[] = {
		0x53, 0x4e, 0x42, 0x4b, 0x00, 0x00, 0x00, 0x01,
		0x80, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x14,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
		0x51, 0x42, 0x4c, 0x30, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x01,
		0x00, 0x00, 0x00, 0x01
	};
	const bytes caps(golden_caps, golden_caps + sizeof(golden_caps));
	FakeStages stages;
	bytes want = caps, got;

	check(!serve(valid_stream(0), &stages, &got) && got == caps, "hello only");

	/* The second attention result shows that the state lasts for the connection. */

	add_frame(&want, attention_op | response_bit, 2, row_body(2.5f));
	add_frame(&want, moe_op | response_bit, 3, row_body(-0.5f));
	add_frame(&want, attention_op | response_bit, 4, row_body(3.5f));
	add_frame(&want, moe_op | response_bit, 5, row_body(-0.5f));
	check(!serve(valid_stream(2), &stages, &got), "serve two tokens");
	check(got == want, "replies of two tokens");
	check(stages.attention_calls == 2 && stages.moe_calls == 2, "calls of two tokens");
}

/** @brief Checks that a stream fails after the hello, before any stage runs. */

static void check_refused_row(const bytes &stream, const struct sp_exc_type *type, const char *what)
{
	FakeStages stages;
	bytes replies;

	check_rejected(serve(stream, &stages, &replies), type, what);
	check(!stages.attention_calls && !stages.moe_calls, "a refused request runs a stage");
	check(replies.size() == header_size + snr::block::caps_size, "a refused request has a reply");
}

static void test_refusals(void)
{
	const bytes hello = valid_stream(0), token = valid_stream(1);
	FakeStages stages;
	bytes stream, body, replies;

	check_rejected(serve({}, &stages, &replies), &OSError, "serve accepts an empty stream");
	check_rejected(serve(bytes(hello.begin(), hello.end() - 1), &stages, &replies), &OSError,
		       "serve accepts a truncated hello");
	check(replies.empty(), "a refused hello has a reply");

	stream.assign(token.begin(), token.begin() + 2 * header_size - 1);
	check_refused_row(stream, &OSError, "serve accepts a truncated header");
	stream.assign(token.begin(), token.begin() + 2 * header_size);
	check_refused_row(stream, &OSError, "serve accepts a missing body");
	stream.assign(token.begin(), token.begin() + 2 * header_size + row_size - 1);
	check_refused_row(stream, &OSError, "serve accepts a truncated body");

	stream = hello;
	add_frame(&stream, moe_op, 2, row_body(1));
	check_refused_row(stream, &ValueError, "serve accepts a MoE request first");
	stream = hello;
	add_frame(&stream, attention_op, 2, bytes(row_size - 4));
	check_refused_row(stream, &ValueError, "serve accepts a short row");
	for (uint32_t value : {0x7fc00000u, 0x7f800000u, 0xff800000u}) {
		body = row_body(1);
		FfnProtocol::put32(body.data() + row_size - 4, value);
		stream = hello;
		add_frame(&stream, attention_op, 2, body);
		check_refused_row(stream, &ValueError, "serve accepts a non-finite value");
	}

	/* The attention is answered, then the stream ends before the MoE request. */

	stream.assign(token.begin(), token.begin() + 2 * header_size + row_size);
	check_rejected(serve(stream, &stages, &replies), &OSError, "serve accepts half a token");
	check(stages.attention_calls == 1 && !stages.moe_calls, "calls of half a token");

	/* An invalid result is not sent, not even its header. */

	stages.bad_value = true;
	check_rejected(serve(token, &stages, &replies), &ValueError, "serve sends a NaN result");
	check(replies.size() == header_size + snr::block::caps_size, "a NaN result is sent");
	stages.bad_value = false;
	stages.bad_shape = true;
	check_rejected(serve(token, &stages, &replies), &ValueError, "serve sends a short result");
	check(replies.size() == header_size + snr::block::caps_size, "a short result is sent");
}

/** @brief Checks the header of version 2, and that each version refuses the other one. */

static void test_chain_header(void)
{
	static const uint8_t golden[chain_header_size] = {
		0x53, 0x4e, 0x42, 0x4b, 0x00, 0x00, 0x00, 0x02,
		0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x20, 0x00,
		0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
		0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x07
	};
	const Header valid = {attention_op, 8192, 0x0102030405060708, chain_version, 1, 7};
	uint8_t raw[chain_header_size];
	Header header = {};

	BlockProtocol::pack(valid, raw);
	check(!memcmp(raw, golden, sizeof(raw)), "golden header of version 2");
	check(!BlockProtocol::parse(golden, &header, chain_version) && header.op == attention_op &&
	      header.id == valid.id && header.version == chain_version && header.layer == 1 &&
	      header.position == 7, "parse the golden header of version 2");
	check_rejected(BlockProtocol::parse(golden, &header), &ValueError,
		       "version 1 accepts a header of version 2");
	BlockProtocol::pack({attention_op, 8192, 1}, raw);
	check_rejected(BlockProtocol::parse(raw, &header, chain_version), &ValueError,
		       "version 2 accepts a header of version 1");

	/* The first index of the MTP blocks, then the bounds of the fields. */

	for (Header bad : {Header{attention_op, 8192, 1, chain_version, snr::block::main_blocks, 0},
			   Header{moe_op, 8192, 1, chain_version, UINT32_MAX, 0},
			   Header{moe_op, 8192, 1, chain_version, 0, snr::block::max_position + 1},
			   Header{hello_op, 0, 1, chain_version, 1, 0},
			   Header{hello_op, 0, 1, chain_version, 0, 1}}) {
		BlockProtocol::pack(bad, raw);
		check_rejected(BlockProtocol::parse(raw, &header, chain_version), &ValueError,
			       "parse accepts a wrong block or position");
	}

	check(!BlockProtocol::check_mode({}) && !BlockProtocol::check_mode(two_blocks) &&
	      !BlockProtocol::check_mode({chain_version, 40}), "valid modes");
	for (Mode bad : {Mode{1, 2}, Mode{chain_version, 0}, Mode{chain_version, 41}, Mode{3, 1}})
		check_rejected(BlockProtocol::check_mode(bad), &ValueError, "an invalid mode is accepted");
}

static void test_chain_session(void)
{
	const Header hello = {hello_op, 0, 1, chain_version};
	const Header first = {attention_op, 8192, 2, chain_version};
	const Header second = {moe_op, 8192, 3, chain_version};
	const Header third = {attention_op, 8192, 4, chain_version, 1, 0};
	Session session(two_blocks);

	check(!session.accept(hello) && !session.accept(first) && !session.accept(second) &&
	      !session.accept(third) && !session.accept({moe_op, 8192, 5, chain_version, 1, 0}) &&
	      !session.accept({attention_op, 8192, 6, chain_version, 0, 1}), "order of two blocks");

	/* Each header is wrong for the first request of block 1, then the refusal is final. */

	for (Header bad : {Header{attention_op, 8192, 4, chain_version, 0, 0},
			   Header{attention_op, 8192, 4, chain_version, 0, 1},
			   Header{attention_op, 8192, 4, chain_version, 2, 0},
			   Header{attention_op, 8192, 4, chain_version, 1, 1},
			   Header{moe_op, 8192, 4, chain_version, 1, 0},
			   Header{attention_op, 8192, 5, chain_version, 1, 0},
			   Header{attention_op, 8192, 4}}) {
		session = Session(two_blocks);
		check(!session.accept(hello) && !session.accept(first) && !session.accept(second),
		      "start a token of two blocks");
		check_rejected(session.accept(bad), &ValueError, "request out of order after block 0");
		check_rejected(session.accept(third), &ValueError, "request after a refusal");
	}

	/* Between two blocks, the token is not complete. */

	session = Session(two_blocks);
	check(!session.accept(hello) && !session.accept(first) && !session.accept(second),
	      "start a token of two blocks");
	check_rejected(session.finish(), &OSError, "end between two blocks");

	/* A position is neither repeated nor skipped. */

	for (uint32_t position : {0u, 2u}) {
		session = Session({chain_version, 1});
		check(!session.accept(hello) && !session.accept(first) && !session.accept(second),
		      "first token of one block");
		check_rejected(session.accept({attention_op, 8192, 4, chain_version, 0, position}),
			       &ValueError, "wrong position of the second token");
	}

	/* Version 1 has no block 1. */

	session = Session();
	check(!session.accept({hello_op, 0, 1}), "hello");
	check_rejected(session.accept({attention_op, 8192, 2, 1, 1, 0}), &ValueError,
		       "version 1 accepts block 1");
}

/** @brief Gives the exact replies of version 2 to chain_stream(2). */

static bytes chain_replies(void)
{
	static const float attention[2][2] = {{2.5f, 102.5f}, {3.5f, 103.5f}};
	static const float experts[2] = {-0.5f, 0.5f};
	bytes caps(snr::block::caps_size), replies;
	uint64_t id = 2;
	uint32_t t, layer;

	FfnProtocol::put32(caps.data(), 0x51424c31);
	FfnProtocol::put32(caps.data() + 4, 2);
	FfnProtocol::put32(caps.data() + 8, 2048);
	FfnProtocol::put32(caps.data() + 12, 1);
	FfnProtocol::put32(caps.data() + 16, 1);
	add_chain(&replies, hello_op | response_bit, 1, 0, 0, caps);
	for (t = 0; t < 2; t++) {
		for (layer = 0; layer < 2; layer++) {
			add_chain(&replies, attention_op | response_bit, id++, layer, t,
				  row_body(attention[t][layer]));
			add_chain(&replies, moe_op | response_bit, id++, layer, t,
				  row_body(experts[layer]));
		}
	}

	return replies;
}

/** @brief Serves two blocks: their states are independent, and wrong streams run no other stage. */

static void test_chain_serve(void)
{
	const size_t caps = chain_header_size + snr::block::caps_size;
	const size_t row = chain_header_size + row_size;
	const bytes hello = chain_stream(0), tokens = chain_stream(2);
	FakeStages stages;
	bytes stream, got;

	check(!serve(tokens, &stages, &got, two_blocks), "serve two tokens of two blocks");
	check(got == chain_replies(), "replies of two tokens of two blocks");
	check(stages.attention_calls == 4 && stages.moe_calls == 4, "calls of two blocks");

	stages = FakeStages();
	check_rejected(serve(valid_stream(1), &stages, &got, two_blocks), &ValueError,
		       "version 2 serves a client of version 1");
	check(got.empty(), "a refused hello of version 1 has a reply");
	check_rejected(serve(tokens, &stages, &got), &ValueError,
		       "version 1 serves a client of version 2");
	check(got.empty(), "a refused hello of version 2 has a reply");
	check_rejected(serve(hello, &stages, &got, {chain_version, 41}), &ValueError,
		       "serve accepts 41 blocks");

	stream.assign(hello.begin(), hello.end() - 1);
	check_rejected(serve(stream, &stages, &got, two_blocks), &OSError,
		       "serve accepts a truncated header of version 2");

	for (uint32_t layer : {1u, 2u, 40u}) {
		stream = hello;
		add_chain(&stream, attention_op, 2, layer, 0, row_body(1));
		check_rejected(serve(stream, &stages, &got, two_blocks), &ValueError,
			       "serve starts with another block");
		check(got.size() == caps, "a refused block has a reply");
	}
	stream = hello;
	add_chain(&stream, attention_op, 2, 0, 1, row_body(1));
	check_rejected(serve(stream, &stages, &got, two_blocks), &ValueError,
		       "serve starts at another position");
	check(!stages.attention_calls && !stages.moe_calls, "a refused request of version 2 runs a stage");

	/* Block 0 is complete and answered, but not the token. */

	stream.assign(tokens.begin(), tokens.begin() + static_cast<ptrdiff_t>(hello.size() + 2 * row));
	check_rejected(serve(stream, &stages, &got, two_blocks), &OSError,
		       "serve accepts an end between two blocks");
	check(got.size() == caps + 2 * row, "replies of block 0");
	check(stages.attention_calls == 1 && stages.moe_calls == 1, "calls of block 0");
}

/** @brief A client over files: the answers are ready before the requests. */

class RecordedWorker
{
	FILE *in = tmpfile();
	FILE *out = tmpfile();

public:
	/** @brief Writes the answers. @return Whether the files are ready. */

	bool create(const bytes &replies)
	{
		return in && out && fwrite(replies.data(), 1, replies.size(), in) == replies.size() &&
		       !fflush(in) && !lseek(fileno(in), 0, SEEK_SET);
	}

	void close(void)
	{
		if (in)
			fclose(in);
		if (out)
			fclose(out);
	}

	int input(void) const
	{
		return fileno(in);
	}

	/** @brief Gives a descriptor that the client may close. */

	int output(void) const
	{
		return dup(fileno(out));
	}

	/** @brief Gives everything that the client has sent. */

	bytes requests(void) const
	{
		const off_t size = lseek(fileno(out), 0, SEEK_END);
		bytes data(size > 0 ? static_cast<size_t>(size) : 0);

		if (pread(fileno(out), data.data(), data.size(), 0) != size)
			check(false, "read the requests");

		return data;
	}
};

/** @brief Checks that the client sends exactly chain_stream() and reads the right answers. */

static void test_chain_client(void)
{
	RecordedWorker worker;
	uint32_t backend = 0, t, layer;
	floats result;

	if (!worker.create(chain_replies())) {
		check(false, "prepare the recorded worker");
		worker.close();
		return;
	}

	BlockClient client(worker.input(), worker.output(), two_blocks);

	check(!client.hello(1, &backend) && backend == snr::block::backend_cpu, "client hello");
	for (t = 0; t < 2; t++) {
		for (layer = 0; layer < 2; layer++) {
			check(!client.exchange(attention_op, layer, t, floats(hidden, 1.5f), &result) &&
			      result == floats(hidden, static_cast<float>(t) + 2.5f +
						       100.0f * static_cast<float>(layer)),
			      "client attention");
			check(!client.exchange(moe_op, layer, t, floats(hidden, -0.25f), &result) &&
			      result == floats(hidden, layer ? 0.5f : -0.5f), "client MoE");
		}
	}
	check(!client.finish(), "client end");
	check(worker.requests() == chain_stream(2), "requests of the client");
	check(client.sent == chain_stream(2).size() && client.received == chain_replies().size(),
	      "byte counts of the client");
	worker.close();
}

/** @brief Checks that a client refuses the hello answer of a worker of another mode. */

static void check_refused_worker(const Mode &worker_mode, const Mode &client_mode, const char *what)
{
	bytes hello = worker_mode.version == chain_version ? chain_stream(0) : valid_stream(0);
	RecordedWorker worker;
	FakeStages stages;
	bytes replies;
	uint32_t backend;
	floats result;
	int out;

	if (worker_mode.version == prefix_version)
		hello = prefix_stream(worker_mode, 0);
	check(!serve(hello, &stages, &replies, worker_mode), "hello of the other worker");
	if (!worker.create(replies)) {
		check(false, "prepare the other worker");
		worker.close();
		return;
	}

	out = worker.output();
	BlockClient client(worker.input(), out, client_mode);

	check_rejected(client.hello(1, &backend), &ValueError, what);
	check_rejected(client.exchange(attention_op, 0, 0, floats(hidden, 1), &result), &ValueError,
		       "exchange after a refused hello");
	close(out);
	worker.close();
}

/** @brief Checks the refusals of the client, before and after a request is sent. */

static void test_chain_client_refusals(void)
{
	bytes replies = chain_replies();
	uint32_t backend;
	floats result;
	int out;

	check_refused_worker({}, two_blocks, "a client of version 2 accepts a worker of version 1");
	check_refused_worker(two_blocks, {}, "a client of version 1 accepts a worker of version 2");
	check_refused_worker({chain_version, 3}, two_blocks, "a client accepts another block count");

	/* The first attention answer names block 1. The layer follows the 24 common bytes. */

	replies[chain_header_size + snr::block::caps_size + header_size + 3] = 1;
	for (uint32_t layer : {0u, 1u}) {
		RecordedWorker worker;

		if (!worker.create(replies)) {
			check(false, "prepare the wrong worker");
			worker.close();
			return;
		}
		out = worker.output();
		BlockClient client(worker.input(), out, two_blocks);

		check(!client.hello(1, &backend), "hello of the wrong worker");
		check_rejected(client.exchange(attention_op, layer, 0, floats(hidden, 1), &result),
			       &ValueError, "exchange accepts a wrong block");

		/* A request out of order is not sent at all. */

		check(worker.requests().size() ==
		      chain_header_size + (layer ? 0 : chain_header_size + row_size),
		      "requests before the refusal");
		close(out);
		worker.close();
	}
}

/** @brief Checks the limits of version 3, in the mode and in the header. */

static void test_prefix_limits(void)
{
	const uint32_t max_context = snr::block::max_context;
	uint8_t raw[chain_header_size];
	Header header = {};
	uint32_t blocks;

	for (blocks = 1; blocks <= 40; blocks++)
		check(!BlockProtocol::check_mode({prefix_version, blocks, 1}) &&
		      !BlockProtocol::check_mode({prefix_version, blocks, max_context}),
		      "valid modes of version 3");
	for (Mode bad : {Mode{prefix_version, 0, 16}, Mode{prefix_version, 41, 16},
			 Mode{prefix_version, 40, 0}, Mode{prefix_version, 40, max_context + 1},
			 Mode{prefix_version, 4, 0}, Mode{prefix_version, 4, max_context + 1},
			 Mode{chain_version, 2, 16}, Mode{1, 1, 16}, Mode{7, 4, 16}})
		check_rejected(BlockProtocol::check_mode(bad), &ValueError,
			       "an invalid mode with a context is accepted");

	BlockProtocol::pack({moe_op, 8192, 9, prefix_version, 39, max_context - 1}, raw);
	check(!BlockProtocol::parse(raw, &header, prefix_version) && header.op == moe_op &&
	      header.id == 9 && header.version == prefix_version && header.layer == 39 &&
	      header.position == max_context - 1, "parse a header of version 3");
	check_rejected(BlockProtocol::parse(raw, &header, chain_version), &ValueError,
		       "version 2 accepts a header of version 3");
	BlockProtocol::pack({moe_op, 8192, 9, chain_version, 1, 0}, raw);
	check_rejected(BlockProtocol::parse(raw, &header, prefix_version), &ValueError,
		       "version 3 accepts a header of version 2");

	for (Header bad : {Header{attention_op, 8192, 1, prefix_version, 40, 0},
			   Header{attention_op, 8192, 1, prefix_version, 0, max_context},
			   Header{attention_op, 8188, 1, prefix_version, 0, 0},
			   Header{hello_op, 0, 1, prefix_version, 0, 1},
			   Header{hello_op | response_bit, 20, 1, prefix_version, 0, 0}}) {
		BlockProtocol::pack(bad, raw);
		check_rejected(BlockProtocol::parse(raw, &header, prefix_version), &ValueError,
			       "version 3 accepts a header out of its limits");
	}
}

/** @brief Gives the exact replies of version 3 to prefix_stream(). */

static bytes prefix_replies(const Mode &mode, uint32_t tokens)
{
	bytes caps(24), replies;
	uint64_t id = 2;
	uint32_t t, layer;

	FfnProtocol::put32(caps.data(), 0x51424c32);
	FfnProtocol::put32(caps.data() + 4, mode.blocks);
	FfnProtocol::put32(caps.data() + 8, 2048);
	FfnProtocol::put32(caps.data() + 12, 1);
	FfnProtocol::put32(caps.data() + 16, 1);
	FfnProtocol::put32(caps.data() + 20, mode.context);
	add_header(&replies, {hello_op | response_bit, 0, 1, prefix_version}, caps);
	for (t = 0; t < tokens; t++) {
		for (layer = 0; layer < mode.blocks; layer++) {
			add_header(&replies, {attention_op | response_bit, 0, id++, prefix_version, layer, t},
				   row_body(2.5f + static_cast<float>(t) +
					    100.0f * static_cast<float>(layer)));
			add_header(&replies, {moe_op | response_bit, 0, id++, prefix_version, layer, t},
				   row_body(-0.5f + static_cast<float>(layer)));
		}
	}

	return replies;
}

/** @brief Serves each prefix up to its context, then one token more. */

static void test_prefix_serve(void)
{
	bytes got;

	for (uint32_t blocks : {1u, 2u, 3u, 4u, 5u, 40u}) {
		const Mode mode = {prefix_version, blocks, 2};
		const int calls = static_cast<int>(2 * blocks);
		FakeStages stages;

		check(!serve(prefix_stream(mode, 2), &stages, &got, mode), "serve a prefix");
		check(got == prefix_replies(mode, 2), "replies of a prefix");
		check(stages.attention_calls == calls && stages.moe_calls == calls, "calls of a prefix");

		stages = FakeStages();
		check_rejected(serve(prefix_stream(mode, 3), &stages, &got, mode), &ValueError,
			       "serve goes over the context");
		check(got == prefix_replies(mode, 2), "replies of a full context");
		check(stages.attention_calls == calls && stages.moe_calls == calls,
		      "a token over the context runs a stage");
	}
}

/** @brief Checks the wrong requests of version 3 at the start of block 3, and the other versions. */

static void test_prefix_refusals(void)
{
	const size_t hello = chain_header_size, row = chain_header_size + row_size;
	const size_t replies = chain_header_size + snr::block::prefix_caps_size + 6 * row;
	const bytes token = prefix_stream(four_blocks, 1);
	const bytes start(token.begin(), token.begin() + static_cast<ptrdiff_t>(hello + 6 * row));
	FakeStages stages;
	bytes stream, got;

	/* The expected request has id 8, block 3 and position 0. */

	for (Header bad : {Header{attention_op, 0, 8, prefix_version, 2, 0},
			   Header{attention_op, 0, 8, prefix_version, 3, 1},
			   Header{attention_op, 0, 8, prefix_version, 4, 0},
			   Header{attention_op, 0, 8, prefix_version, 0, 1},
			   Header{attention_op, 0, 9, prefix_version, 3, 0},
			   Header{moe_op, 0, 8, prefix_version, 3, 0},
			   Header{attention_op, 0, 8, chain_version, 3, 0}}) {
		stages = FakeStages();
		stream = start;
		add_header(&stream, bad, row_body(1));
		check_rejected(serve(stream, &stages, &got, four_blocks), &ValueError,
			       "serve accepts a wrong request for block 3");
		check(got.size() == replies && stages.attention_calls == 3 && stages.moe_calls == 3,
		      "a wrong request for block 3 runs a stage");
	}

	check_rejected(serve(start, &stages, &got, four_blocks), &OSError,
		       "serve accepts an end before block 3");

	stages = FakeStages();
	check_rejected(serve(chain_stream(1), &stages, &got, four_blocks), &ValueError,
		       "version 3 serves a client of version 2");
	check(got.empty(), "a refused hello of version 2 has a reply");
	check_rejected(serve(token, &stages, &got, two_blocks), &ValueError,
		       "version 2 serves a client of version 3");
	check(got.empty(), "a refused hello of version 3 has a reply");
	check(!stages.attention_calls && !stages.moe_calls, "a refused hello runs a stage");
}

/** @brief Checks wrong requests at the last main block, and an end just before it. */

static void test_last_block_refusals(void)
{
	const size_t row = chain_header_size + row_size;
	const size_t replies = chain_header_size + snr::block::prefix_caps_size + 78 * row;
	const bytes token = prefix_stream(all_blocks, 1);
	const bytes start(token.begin(), token.end() - static_cast<ptrdiff_t>(2 * row));
	FakeStages stages;
	bytes stream, got;

	/* The expected request has id 80, block 39 and position 0. */

	for (Header bad : {Header{attention_op, 0, 80, prefix_version, 38, 0},
			   Header{attention_op, 0, 80, prefix_version, 40, 0},
			   Header{attention_op, 0, 80, prefix_version, 0, 1},
			   Header{attention_op, 0, 80, prefix_version, 39, 1},
			   Header{attention_op, 0, 81, prefix_version, 39, 0},
			   Header{moe_op, 0, 80, prefix_version, 39, 0}}) {
		stages = FakeStages();
		stream = start;
		add_header(&stream, bad, row_body(1));
		check_rejected(serve(stream, &stages, &got, all_blocks), &ValueError,
			       "serve accepts a wrong request for block 39");
		check(got.size() == replies && stages.attention_calls == 39 && stages.moe_calls == 39,
		      "a wrong request for block 39 runs a stage");
	}

	check_rejected(serve(start, &stages, &got, all_blocks), &OSError,
		       "serve accepts an end before block 39");
}

/** @brief Checks the client of version 3, up to the token that its context of two refuses. */

static void test_prefix_client(const Mode &mode)
{
	RecordedWorker worker;
	uint32_t backend = 0, t, layer;
	floats result;
	int out;

	if (!worker.create(prefix_replies(mode, 2))) {
		check(false, "prepare the recorded worker");
		worker.close();
		return;
	}

	out = worker.output();
	BlockClient client(worker.input(), out, mode);

	check(!client.hello(1, &backend) && backend == snr::block::backend_cpu, "client hello");
	for (t = 0; t < 2; t++)
		for (layer = 0; layer < mode.blocks; layer++)
			check(!client.exchange(attention_op, layer, t, floats(hidden, 1.5f), &result) &&
			      !client.exchange(moe_op, layer, t, floats(hidden, -0.25f), &result) &&
			      result == floats(hidden, -0.5f + static_cast<float>(layer)),
			      "client of a prefix");
	check(client.received == prefix_replies(mode, 2).size(), "bytes received by the client");

	/* The refused token is not sent, and the connection cannot end well after it. */

	check_rejected(client.exchange(attention_op, 0, 2, floats(hidden, 1.5f), &result), &ValueError,
		       "exchange goes over the context");
	check(worker.requests() == prefix_stream(mode, 2), "requests of the client");
	check_rejected(client.finish(), &OSError, "clean end after a full context");
	close(out);
	worker.close();
}

/** @brief Checks that a client of version 3 refuses the workers of the other modes. */

static void test_prefix_workers(void)
{
	check_refused_worker({prefix_version, 39, 2}, all_blocks, "a client accepts 39 blocks for 40");
	check_refused_worker(four_blocks, all_blocks, "a client accepts 4 blocks for 40");
	check_refused_worker({prefix_version, 4, 3}, four_blocks, "a client accepts another context");
	check_refused_worker({prefix_version, 3, 2}, four_blocks, "a client accepts a shorter prefix");
	check_refused_worker({chain_version, 4}, four_blocks,
			     "a client of version 3 accepts a worker of version 2");
	check_refused_worker(four_blocks, {chain_version, 4},
			     "a client of version 2 accepts a worker of version 3");
}

/** @brief Verifies layer-major batches, including a short final batch and invalid frames. */

static void test_batch(void)
{
	using namespace snr::block;
	const Mode mode = {batch_version, 2, 3};
	uint8_t limit_raw[chain_header_size];
	Header limit_header = {};

	check(!BlockProtocol::check_mode({batch_version, 40, max_batch_context}), "v4 extended context");
	check_rejected(BlockProtocol::check_mode({batch_version, 40, max_batch_context + 1}),
		       &ValueError, "v4 excessive context");
	BlockProtocol::pack({attention_op, row_size, 2, batch_version, 39, max_batch_context - 1}, limit_raw);
	check(!BlockProtocol::parse(limit_raw, &limit_header, batch_version), "v4 last position");
	BlockProtocol::pack({attention_op, row_size, 2, batch_version, 39, max_batch_context}, limit_raw);
	check_rejected(BlockProtocol::parse(limit_raw, &limit_header, batch_version), &ValueError,
		       "v4 excess position");
	bytes requests, replies, caps(prefix_caps_size), input, output, got;
	uint64_t id = 1;

	check(!BlockProtocol::check_mode(mode), "valid batch mode");
	check_rejected(BlockProtocol::check_mode({batch_version, 2, 0}), &ValueError,
		       "batch mode without context");
	add_header(&requests, {hello_op, 0, id, batch_version}, {});
	FfnProtocol::put32(caps.data(), 0x51424c33);
	FfnProtocol::put32(caps.data() + 4, 2);
	FfnProtocol::put32(caps.data() + 8, 2048);
	FfnProtocol::put32(caps.data() + 12, 8);
	FfnProtocol::put32(caps.data() + 16, 1);
	FfnProtocol::put32(caps.data() + 20, 3);
	add_header(&replies, {hello_op | response_bit, 0, id++, batch_version}, caps);
	for (uint32_t position : {0u, 2u}) {
		const uint32_t count = position == 0 ? 2 : 1;

		for (uint32_t layer = 0; layer < mode.blocks; layer++) {
			for (uint32_t op : {attention_op, moe_op}) {
				input.clear();
				output.clear();
				for (uint32_t i = 0; i < count; i++) {
					const bytes row = row_body(1.5f + static_cast<float>(i));
					const float value = 1.5f + static_cast<float>(i);
					const bytes result = row_body(op == attention_op ?
						value + static_cast<float>(position + i + 1 + 100 * layer) :
						value * 2 + static_cast<float>(layer));

					input.insert(input.end(), row.begin(), row.end());
					output.insert(output.end(), result.begin(), result.end());
				}
				add_header(&requests, {op, 0, id, batch_version, layer, position}, input);
				add_header(&replies, {op | response_bit, 0, id++, batch_version, layer, position},
					   output);
			}
		}
	}
	FakeStages stages;
	check(!serve(requests, &stages, &got, mode) && got == replies, "batch exact replies");
	check(stages.attention_calls == 6 && stages.moe_calls == 6, "batch per-layer state");

	RecordedWorker worker;
	uint32_t backend = 0;
	std::vector<floats> rows, results;
	check(worker.create(replies), "batch recorded worker");
	const int out = worker.output();
	BlockClient client(worker.input(), out, mode);
	check(!client.hello(1, &backend) && backend == backend_cpu, "batch hello");
	for (uint32_t position : {0u, 2u}) {
		rows = {floats(hidden, 1.5f)};
		if (!position)
			rows.push_back(floats(hidden, 2.5f));
		for (uint32_t layer = 0; layer < mode.blocks; layer++) {
			check(!client.exchange_rows(attention_op, layer, position, rows, &results) &&
			      results.size() == rows.size(), "batch attention");
			check(!client.exchange_rows(moe_op, layer, position, rows, &results) &&
			      results[0] == floats(hidden, 3.0f + static_cast<float>(layer)), "batch MoE");
		}
	}
	check(worker.requests() == requests && client.sent == requests.size() &&
	      client.received == replies.size(), "batch exact frame bytes");
	check(!client.finish(), "batch clean end");
	worker.close();

	Session rejected(mode);
	const uint32_t two_rows = static_cast<uint32_t>(2 * row_size);
	check(!rejected.accept({hello_op, 0, 1, batch_version}) &&
	      !rejected.accept({attention_op, two_rows, 2, batch_version}), "batch start");
	check_rejected(rejected.accept({moe_op, row_size, 3, batch_version}), &ValueError,
		       "batch size cannot change inside block");
	check_rejected(rejected.finish(), &OSError, "failed batch cannot finish");
	rejected = Session(mode);
	check(!rejected.accept({hello_op, 0, 1, batch_version}), "batch hello again");
	check_rejected(rejected.accept({attention_op, 4 * row_size, 2, batch_version}), &ValueError,
		       "batch exceeds context");
	uint8_t raw[chain_header_size];
	Header decoded;
	for (uint32_t size : {0u, 8193u, static_cast<uint32_t>(9 * row_size)}) {
		BlockProtocol::pack({attention_op, size, 2, batch_version}, raw);
		check_rejected(BlockProtocol::parse(raw, &decoded, batch_version), &ValueError,
			       "invalid batch frame size");
	}
	bytes malformed, invalid = row_body(1.5f);
	const bytes second = row_body(2.5f);
	invalid.insert(invalid.end(), second.begin(), second.end());
	FfnProtocol::put32(invalid.data() + row_size, 0x7fc00000);
	add_header(&malformed, {hello_op, 0, 1, batch_version}, {});
	add_header(&malformed, {attention_op, 0, 2, batch_version}, invalid);
	stages = FakeStages();
	check_rejected(serve(malformed, &stages, &got, mode), &ValueError, "non-finite second row");
	check(!stages.attention_calls && !stages.moe_calls, "validate all rows before computation");
	check_refused_worker(four_blocks, mode, "version 4 accepts version 3");
}

/** @brief Checkpoint order, wire replies, state restoration, and implicit empty state. */
static void test_checkpoints(void)
{
	using namespace snr::block;
	const Mode mode = {checkpoint_version, 1, 4};
	const bytes row = row_body(1);
	bytes requests, replies, caps(prefix_caps_size), got;
	FfnProtocol::put32(caps.data(), checkpoint_graph_id);
	FfnProtocol::put32(caps.data() + 4, 1);
	FfnProtocol::put32(caps.data() + 8, hidden);
	FfnProtocol::put32(caps.data() + 12, max_batch_rows);
	FfnProtocol::put32(caps.data() + 16, backend_cpu);
	FfnProtocol::put32(caps.data() + 20, mode.context);
	uint64_t id = 1;
	auto frame = [&](uint32_t op, uint32_t slot, uint32_t position,
			 const bytes &body, const bytes &answer) {
		add_header(&requests, {op, 0, id, checkpoint_version, slot, position}, body);
		add_header(&replies, {op | response_bit, 0, id++, checkpoint_version, slot, position}, answer);
	};
	auto token = [&](uint32_t pos) {
		frame(attention_op, 0, pos, row, row_body(2 + pos));
		frame(moe_op, 0, pos, row, row_body(2));
	};
	frame(hello_op, 0, 0, {}, caps);
	token(0);
	frame(checkpoint_op, 1, 1, {}, {});
	token(1);
	frame(restore_op, 1, 1, {}, {});
	token(1);
	frame(restore_op, 0, 0, {}, {});
	token(0);
	FakeStages stages;
	check(!serve(requests, &stages, &got, mode) && got == replies, "v5 restores exact state");
	RecordedWorker worker;
	uint32_t backend = 0;
	floats result, input(hidden, 1);
	check(worker.create(replies), "v5 recorded worker");
	BlockClient client(worker.input(), worker.output(), mode);
	check(!client.hello(1, &backend), "v5 hello");
	auto exchange = [&](uint32_t pos) {
		check(!client.exchange(attention_op, 0, pos, input, &result) &&
		      result == floats(hidden, 2 + pos), "v5 attention");
		check(!client.exchange(moe_op, 0, pos, input, &result), "v5 MoE");
	};
	exchange(0);
	check(!client.control(checkpoint_op, 1, 1), "v5 save slot");
	exchange(1);
	check(!client.control(restore_op, 1, 1), "v5 restore slot");
	exchange(1);
	check(!client.control(restore_op, 0, 0), "v5 reset");
	exchange(0);
	check(worker.requests() == requests, "v5 exact client frames");
	check(!client.finish(), "v5 complete");
	worker.close();

	Session missing(mode);
	check(!missing.accept({hello_op, 0, 1, checkpoint_version}), "v5 initial hello");
	check_rejected(missing.accept({restore_op, 0, 2, checkpoint_version, 1, 1}),
		       &ValueError, "v5 missing slot");
	Session partial(mode);
	check(!partial.accept({hello_op, 0, 1, checkpoint_version}), "v5 partial hello");
	check(!partial.accept({attention_op, row_size, 2, checkpoint_version}), "v5 first stage");
	check_rejected(partial.accept({restore_op, 0, 3, checkpoint_version}), &ValueError,
		       "v5 cannot restore inside token");
}

/** @brief Wider frames are opt-in and do not change the v5 wire contract. */
static void test_wide_checkpoint(void)
{
	using namespace snr::block;
	const Mode mode = {wide_checkpoint_version, 1, 64};
	const uint32_t size = max_wide_batch_rows * row_size;
	Session session(mode);
	check(!BlockProtocol::check_mode(mode), "v6 valid mode");
	check(!session.accept({hello_op, 0, 1, wide_checkpoint_version}), "v6 hello");
	check(!session.accept({attention_op, size, 2, wide_checkpoint_version}), "v6 32 rows");
	check(!session.accept({moe_op, size, 3, wide_checkpoint_version}), "v6 32 expert rows");
	check(!session.accept({checkpoint_op, 0, 4, wide_checkpoint_version, 1, 32}), "v6 save 32 rows");
	check(!session.accept({restore_op, 0, 5, wide_checkpoint_version, 1, 32}), "v6 restore 32 rows");
	check_rejected(session.accept({attention_op, size + row_size, 6, wide_checkpoint_version, 0, 32}),
		       &ValueError, "v6 refuses 33 rows");
	Session legacy({checkpoint_version, 1, 64});
	check(!legacy.accept({hello_op, 0, 1, checkpoint_version}), "v5 hello unchanged");
	check_rejected(legacy.accept({attention_op, size, 2, checkpoint_version}), &ValueError,
		       "v5 still refuses wide frames");
}

/** @brief v7/v8 keep checkpoint order and bound the grouped request. */
static void test_grouped_checkpoint(void)
{
	using namespace snr::block;
	const uint32_t v = grouped_checkpoint_version;
	const Mode mode = {v, main_blocks, 512};
	const uint32_t size = max_large_batch_rows * row_size;
	const uint32_t group_size = max_large_batch_rows * grouped_row_size;
	check(!BlockProtocol::check_mode(mode), "v8 valid 40-block mode");
	check_rejected(BlockProtocol::check_mode({v, 39, 512}), &ValueError, "v8 requires 40 blocks");
	Session valid(mode);
	check(!valid.accept({hello_op, 0, 1, v}), "v8 hello");
	check(!valid.accept({attention_op, size, 2, v}), "v8 block0 attention");
	check(!valid.accept({moe_op, size, 3, v}), "v8 block0 moe");
	check(!valid.accept({grouped_op, group_size, 4, v, 1, 0}), "v8 128 grouped rows");
	check(!valid.accept({checkpoint_op, 0, 5, v, 1, 128}), "v8 full checkpoint");
	check(!valid.accept({restore_op, 0, 6, v, 1, 128}), "v8 full restore");
	check(!valid.finish(), "v8 session complete");
	Session wrong(mode);
	check(!wrong.accept({hello_op, 0, 1, v}), "v8 wrong hello");
	check(!wrong.accept({attention_op, row_size, 2, v}), "v8 wrong attention");
	check(!wrong.accept({moe_op, row_size, 3, v}), "v8 wrong moe");
	check_rejected(wrong.accept({grouped_op, 2 * grouped_row_size, 4, v, 1, 0}),
		       &ValueError, "v8 refuses mismatched grouped rows");
	Session partial(mode);
	check(!partial.accept({hello_op, 0, 1, v}), "v8 partial hello");
	check(!partial.accept({attention_op, row_size, 2, v}), "v8 partial attention");
	check(!partial.accept({moe_op, row_size, 3, v}), "v8 partial moe");
	check_rejected(partial.accept({checkpoint_op, 0, 4, v, 1, 1}), &ValueError,
		       "v8 refuses checkpoint before grouped stage");
	const uint32_t large = large_checkpoint_version;
	Session wide({large, 1, 512});
	check(!wide.accept({hello_op, 0, 1, large}), "v7 hello");
	check(!wide.accept({attention_op, size, 2, large}), "v7 128 rows");
	check(!wide.accept({moe_op, size, 3, large}), "v7 128 moe rows");
	check_rejected(wide.accept({attention_op, size + row_size, 4, large, 0, 128}),
		       &ValueError, "v7 refuses 129 rows");
}

SP_PROGRAM int main(void)
{
	sp_init();

	test_header();
	test_session();
	test_serve();
	test_refusals();
	test_chain_header();
	test_chain_session();
	test_chain_serve();
	test_chain_client();
	test_chain_client_refusals();
	test_prefix_limits();
	test_prefix_serve();
	test_prefix_refusals();
	test_last_block_refusals();
	test_prefix_client(four_blocks);
	test_prefix_client(all_blocks);
	test_prefix_workers();
	test_batch();
	test_checkpoints();
	test_wide_checkpoint();
	test_grouped_checkpoint();

	fprintf(stderr, "SNR block protocol: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
