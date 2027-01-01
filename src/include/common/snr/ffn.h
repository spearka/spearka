/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* QFF1 binary protocol and client-side shared-expert activation. */

#ifndef SNR_FFN_H
#define SNR_FFN_H

#include <common/sp_core.h>

#include <vector>

namespace snr::ffn {

constexpr unsigned hidden = 2048;
constexpr unsigned inner = 512;
constexpr unsigned max_bytes = hidden * sizeof(float);
constexpr uint32_t protocol_magic = 0x534e5231;
constexpr uint32_t graph_id = 0x51464631;
constexpr uint32_t caps_op = 1;
constexpr uint32_t gate_up_op = 2;
constexpr uint32_t down_op = 3;
constexpr uint32_t reference_op = 4;
constexpr uint32_t response_bit = 0x80000000;
constexpr size_t header_size = 24;

/** @brief Decoded QFF1 frame header. */

struct Header {
	uint32_t op;
	uint32_t size;
	uint64_t id;
};

/** @brief Maximum and RMS absolute errors against a CPU reference. */

struct Error {
	double max_abs;
	double peak;
	double rms;
};

/** @brief Protocol over either a socket or a pair of byte streams. */

class FfnProtocol
{
public:
	/** @brief Writes one network-order word into a validated buffer. */

	static void put32(uint8_t *out, uint32_t value);

	/** @brief Reads one network-order word from a validated buffer. */

	static uint32_t get32(const uint8_t *in);

	/**
	 * @brief Transfers exactly size bytes, with a 30-second frame deadline.
	 *
	 * The descriptor becomes non-blocking.
	 *
	 * @param allow_eof  Accept an end of stream before the first byte read.
	 * @param wait_idle  For a server request header, wait without a deadline for the first byte;
	 *                   the normal deadline starts then. Partial frames remain bounded.
	 * @return 1 on success, 0 only on that clean end, -1 with pending error.
	 * @exception OSError on timeout, truncation or I/O error.
	 */

	static int transfer(int fd, uint8_t *buf, size_t size, bool writing, bool allow_eof,
			    bool wait_idle = false);

	/**
	 * @brief Reads a bounded header; 0 means clean EOF, 1 means a header.
	 * @return 1, 0, or -1 with pending error.
	 * @exception ValueError if the frame is invalid.
	 * @exception OSError on timeout, truncation or I/O error.
	 */

	static int receive(int fd, Header *header);

	/**
	 * @brief Reads exactly size bytes with an I/O deadline.
	 * @return 0, or -1 on failure.
	 * @exception OSError on timeout, truncation or I/O error.
	 */

	static int read_body(int fd, uint8_t *body, size_t size);

	/**
	 * @brief Sends a bounded frame.
	 * @return 0, or -1 on failure.
	 * @exception ValueError for an invalid frame.
	 * @exception OSError on timeout or I/O failure.
	 */

	static int send(int fd, uint32_t op, uint64_t id, const uint8_t *body, size_t size);

	/**
	 * @brief Exchanges one frame and refuses mismatched replies.
	 * @return 0, or -1 on failure.
	 * @exception ValueError on mismatched operation, id or size.
	 * @exception OSError on I/O failure.
	 */

	static int transact(int in, int out, uint32_t op, uint64_t id,
			    const std::vector<uint8_t> &body, size_t expected,
			    std::vector<uint8_t> *reply);

	/**
	 * @brief Encodes finite floats in network order.
	 * @return 0, or -1 on failure.
	 * @exception ValueError for an invalid value or length.
	 */

	static int encode(const std::vector<float> &values, std::vector<uint8_t> *bytes);

	/**
	 * @brief Decodes finite network-order floats.
	 * @return 0, or -1 on failure.
	 * @exception ValueError for invalid lengths or values.
	 */

	static int decode(const std::vector<uint8_t> &bytes, std::vector<float> *values);

	/** @brief Generates deterministic synthetic input for tests only. */

	static void sample(unsigned seed, std::vector<float> *values);

	/**
	 * @brief Executes the local SwiGLU cut.
	 * @return 0, or -1 on failure.
	 * @exception ValueError if the input or output is invalid.
	 */

	static int activate(const std::vector<float> &paired, std::vector<float> *values);

	/**
	 * @brief Compares two equally shaped finite vectors.
	 * @return 0, or -1 on failure.
	 * @exception ValueError if a shape or value is invalid.
	 */

	static int compare(const std::vector<float> &actual, const std::vector<float> &reference,
			   Error *error);

	/**
	 * @brief Parses a bounded decimal CLI option.
	 * @return 0, or -1 on failure.
	 * @exception ValueError if the option is outside the permitted range.
	 */

	static int number(const char *text, unsigned minimum, unsigned maximum, unsigned *value);
};

}

#endif
