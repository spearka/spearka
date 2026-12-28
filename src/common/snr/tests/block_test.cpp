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

using snr::block::BlockProtocol;
using snr::block::Header;
using snr::block::Session;
using snr::ffn::FfnProtocol;

using snr::block::attention_op;
using snr::block::header_size;
using snr::block::hello_op;
using snr::block::hidden;
using snr::block::moe_op;
using snr::block::response_bit;
using snr::block::row_size;

typedef std::vector<uint8_t> bytes;
typedef std::vector<float> floats;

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

/** @brief Stages with a visible state: the attention adds the number of tokens so far. */

class FakeStages final : public snr::block::Stages
{
public:
	int attention_calls = 0;
	int moe_calls = 0;
	bool bad_value = false;
	bool bad_shape = false;

	int attention(const floats &row, floats *result) override
	{
		attention_calls++;
		*result = row;
		for (float &value : *result)
			value += static_cast<float>(attention_calls);
		if (bad_value)
			result->back() = NAN;
		if (bad_shape)
			result->pop_back();

		return 0;
	}

	int experts(const floats &row, floats *result) override
	{
		moe_calls++;
		*result = row;
		for (float &value : *result)
			value *= 2;

		return 0;
	}
};

/** @brief Appends a frame with any header values, valid or not. */

static void add_frame(bytes *stream, uint32_t op, uint64_t id, const bytes &body)
{
	uint8_t header[header_size];

	BlockProtocol::pack({op, static_cast<uint32_t>(body.size()), id}, header);
	stream->insert(stream->end(), header, header + sizeof(header));
	stream->insert(stream->end(), body.begin(), body.end());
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

/** @brief Serves a whole stream. Files have no capacity limit, unlike pipes. */

static int serve(const bytes &stream, FakeStages *stages, bytes *replies)
{
	FILE *in = tmpfile(), *out = tmpfile();
	int rc = -1;
	long size;

	replies->clear();
	if (!in || !out || fwrite(stream.data(), 1, stream.size(), in) != stream.size() ||
	    fflush(in) || lseek(fileno(in), 0, SEEK_SET)) {
		check(false, "prepare the streams");
	} else {
		rc = BlockProtocol::serve(fileno(in), fileno(out), snr::block::backend_cpu, stages);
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

SP_PROGRAM int main(void)
{
	sp_init();

	test_header();
	test_session();
	test_serve();
	test_refusals();

	fprintf(stderr, "SNR block protocol: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
