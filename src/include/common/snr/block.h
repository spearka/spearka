/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* SNBK binary protocol: the two server stages of Qwen4exp block 0, one token at a time. */

#ifndef SNR_BLOCK_H
#define SNR_BLOCK_H

#include <common/sp_core.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace snr::block {

/* "SNBK" and "QBL0". Neither is a QFF1 value, so the two protocols refuse each other. */

constexpr uint32_t protocol_magic = 0x534e424b;
constexpr uint32_t protocol_version = 1;
constexpr uint32_t graph_id = 0x51424c30;

constexpr uint32_t model_block = 0;
constexpr uint32_t hidden = 2048;
constexpr uint32_t frame_tokens = 1;

constexpr uint32_t hello_op = 1;
constexpr uint32_t attention_op = 2;
constexpr uint32_t moe_op = 3;
constexpr uint32_t response_bit = 0x80000000;

constexpr uint32_t backend_cpu = 1;
constexpr uint32_t backend_cuda = 2;

constexpr size_t header_size = 24;
constexpr size_t caps_size = 20;
constexpr size_t row_size = hidden * frame_tokens * sizeof(float);

/** @brief Decoded SNBK frame header. */

struct Header {
	uint32_t op;
	uint32_t size;
	uint64_t id;
};

/**
 * @brief Order of the requests of one connection.
 *
 * A hello, then an attention and a MoE request for each token. The first id is 1
 * and each request adds 1. The first refusal is final.
 */

class Session
{
	enum class Phase {
		HELLO,
		ATTENTION,
		MOE,
		FAILED
	};

	Phase phase = Phase::HELLO;
	uint64_t last = 0;

public:
	/**
	 * @brief Accepts the next request and advances.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the operation or the id is not the expected one.
	 */

	int accept(const Header &header);

	/**
	 * @brief Checks that the stream may end here: after the hello, between two tokens.
	 * @return 0, or -1 with pending error.
	 * @exception OSError if it may not.
	 */

	int finish(void);

	/** @brief Refuses every later request, after an error outside the request order. */

	void fail(void);
};

/** @brief The computations behind the protocol. They own the state of the sequence. */

class Stages
{
protected:
	~Stages() = default;

public:
	/** @brief Computes the token mixer and advances its state. @return 0, or -1 with pending error. */

	virtual int attention(const std::vector<float> &row, std::vector<float> *result) = 0;

	/** @brief Computes the mixture of experts. @return 0, or -1 with pending error. */

	virtual int experts(const std::vector<float> &row, std::vector<float> *result) = 0;
};

/** @brief SNBK frames over a pair of byte streams. */

class BlockProtocol
{
public:
	/**
	 * @brief Gives the only body size allowed for an operation, request or response.
	 * @return The size, or -1 with pending error.
	 * @exception ValueError if the operation is unknown.
	 */

	static int body_size(uint32_t op);

	/** @brief Writes the header_size bytes of a header. */

	static void pack(const Header &header, uint8_t *out);

	/**
	 * @brief Reads and checks header_size bytes.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError for a wrong magic, version, operation, size or id.
	 */

	static int parse(const uint8_t *in, Header *header);

	/**
	 * @brief Receives a checked header.
	 * @return 1, 0 on an end of stream before the header, or -1 with pending error.
	 * @exception ValueError if the header is invalid.
	 * @exception OSError on timeout, truncation or I/O error.
	 */

	static int receive(int fd, Header *header);

	/**
	 * @brief Receives the body of an attention or MoE frame.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a value is not finite.
	 * @exception OSError on timeout, truncation or I/O error.
	 */

	static int receive_row(int fd, std::vector<float> *row);

	/**
	 * @brief Sends one frame.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the frame is invalid; nothing is sent.
	 * @exception OSError on timeout or I/O error.
	 */

	static int send(int fd, uint32_t op, uint64_t id, const std::vector<uint8_t> &body);

	/** @brief Sends one row of finite values. The result and the errors are those of send(). */

	static int send_row(int fd, uint32_t op, uint64_t id, const std::vector<float> &row);

	/**
	 * @brief Serves one connection until its end or the first error.
	 *
	 * No error frame exists: after a failure, the caller must close the streams.
	 *
	 * @param backend  backend_cpu or backend_cuda, for the capabilities.
	 * @return 0 if the stream ends between two tokens, -1 with pending error otherwise.
	 * @exception ValueError if a request or a result is invalid.
	 * @exception OSError if the stream is broken or ends elsewhere.
	 */

	static int serve(int in, int out, uint32_t backend, Stages *stages);
};

/**
 * @brief The requesting side of one connection, in the order of Session.
 *
 * Any error is final: later calls fail too.
 */

class BlockClient
{
	int in;
	int out;
	uint64_t last = 0;
	Session session;

	int request(uint32_t op, const std::vector<uint8_t> &body);
	int reply(uint32_t op);

public:
	/* Bytes of the complete frames, headers included. */

	uint64_t sent = 0;
	uint64_t received = 0;

	/** @brief Uses two distinct descriptors, which may refer to the same socket. */

	BlockClient(int input, int output);

	/**
	 * @brief Sends the hello and checks the capabilities.
	 *
	 * @param seconds  Longest wait for the answer: the worker loads its weights first.
	 * @param backend  Receives backend_cpu or backend_cuda.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the answer or a capability is not the expected one.
	 * @exception OSError on timeout, end of stream or I/O error.
	 */

	int hello(unsigned seconds, uint32_t *backend);

	/**
	 * @brief Runs one remote stage on one row.
	 *
	 * @param op      attention_op, then moe_op, for each token.
	 * @param row     Block input, hidden finite values.
	 * @param result  Receives the stage output, hidden finite values.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the order, the row or the answer is invalid.
	 * @exception OSError on timeout, end of stream or I/O error.
	 */

	int exchange(uint32_t op, const std::vector<float> &row, std::vector<float> *result);

	/**
	 * @brief Closes the output, then waits for the worker to end the stream.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the worker sends another frame.
	 * @exception OSError if a token is not complete, or on timeout or I/O error.
	 */

	int finish(void);
};

}

#endif
