/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* The QFF1 frame transport, shared by the laptop and the worker. */

#include <common/snr/ffn.h>

#include <arpa/inet.h>
#include <poll.h>
#include <fcntl.h>
#include <unistd.h>
#include <cmath>
#include <cerrno>
#include <cstdlib>
#include <algorithm>
#include <limits>
#include <time.h>

namespace snr::ffn {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

/** @brief Deadline clock shared by all partial transfers of a frame. */

static int64_t ffn_milliseconds(void)
{
	struct timespec now;

	clock_gettime(CLOCK_MONOTONIC, &now);

	return now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

/**
 * @brief Transfers a bounded buffer, keeping the deadline across partial reads.
 * @return 1 on success, 0 only on clean EOF, -1 on failure.
 * @exception OSError if I/O fails, times out or ends inside a frame.
 */

int FfnProtocol::transfer(int fd, uint8_t *buf, size_t size, bool writing, bool allow_eof,
			  bool wait_idle)
{
	size_t done = 0;
	int64_t deadline = ffn_milliseconds() + 30000, remaining;
	struct pollfd pfd;
	int rc, flags;
	ssize_t n;

	/* A readiness notification alone cannot bound a blocking pipe write. */

	flags = fcntl(fd, F_GETFL);
	if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0)
		return SP_RAISE_INT(&OSError, "cannot configure SNR stream");

	pfd = {fd, static_cast<short>(writing ? POLLOUT : POLLIN), 0};
	while (done < size) {
		/* Between requests a persistent worker may remain idle while a
		 * human or an agent tool runs. Bound a partial frame, not the idle. */
		const bool idle = wait_idle && !writing && !done;

		remaining = idle ? -1 : deadline - ffn_milliseconds();
		if (!idle && remaining <= 0)
			return SP_RAISE_INT(&TimeoutError, "SNR frame transfer timed out");

		rc = poll(&pfd, 1, static_cast<int>(remaining));
		if (rc < 0 && errno == EINTR)
			continue;
		if (rc <= 0 || (pfd.revents & (POLLERR | POLLNVAL)))
			return SP_RAISE_INT(&OSError, "SNR frame transfer failed");

		n = writing ? write(fd, buf + done, size - done) :
			      read(fd, buf + done, size - done);
		if (n < 0 && (errno == EINTR || errno == EAGAIN))
			continue;
		if (n == 0 && !done && allow_eof && !writing)
			return 0;
		if (n <= 0)
			return SP_RAISE_INT(&OSError, "SNR frame was interrupted or truncated");

		if (idle)
			deadline = ffn_milliseconds() + 30000;
		done += static_cast<size_t>(n);
	}

	return 1;
}

/** @brief Writes a single big-endian word. */

void FfnProtocol::put32(uint8_t *out, uint32_t value)
{
	value = htonl(value);
	memcpy(out, &value, sizeof(value));
}

/** @brief Reads a single big-endian word. */

uint32_t FfnProtocol::get32(const uint8_t *in)
{
	uint32_t value;

	memcpy(&value, in, sizeof(value));

	return ntohl(value);
}

/**
 * @brief Checks the magic, version, sequence number and body bound before allocation.
 * @exception ValueError for a malformed header.
 * @exception OSError on a partial frame or I/O failure.
 */

int FfnProtocol::receive(int fd, Header *header)
{
	uint8_t bytes[header_size];
	int rc;

	rc = transfer(fd, bytes, sizeof(bytes), false, true);
	if (rc <= 0)
		return rc;

	if (get32(bytes) != protocol_magic || get32(bytes + 4) != 1)
		return SP_RAISE_INT(&ValueError, "unsupported QFF1 protocol");

	header->op = get32(bytes + 8);
	header->size = get32(bytes + 12);
	header->id = (static_cast<uint64_t>(get32(bytes + 16)) << 32) | get32(bytes + 20);
	if (!header->id || header->size > max_bytes)
		return SP_RAISE_INT(&ValueError, "invalid QFF1 frame");

	return 1;
}

/** @brief Reads exactly one bounded frame body. @exception OSError on I/O failure. */

int FfnProtocol::read_body(int fd, uint8_t *body, size_t size)
{
	return transfer(fd, body, size, false, false) < 0 ? -1 : 0;
}

/**
 * @brief Sends one complete frame without exposing its contents in logs.
 * @exception ValueError for invalid frame metadata.
 * @exception OSError on failed transfer.
 */

int FfnProtocol::send(int fd, uint32_t op, uint64_t id, const uint8_t *body, size_t size)
{
	uint8_t bytes[header_size];

	if (!id || size > max_bytes)
		return SP_RAISE_INT(&ValueError, "invalid outbound QFF1 frame");

	put32(bytes, protocol_magic);
	put32(bytes + 4, 1);
	put32(bytes + 8, op);
	put32(bytes + 12, static_cast<uint32_t>(size));
	put32(bytes + 16, static_cast<uint32_t>(id >> 32));
	put32(bytes + 20, static_cast<uint32_t>(id));
	if (transfer(fd, bytes, sizeof(bytes), true, false) < 0 ||
	    transfer(fd, const_cast<uint8_t *>(body), size, true, false) < 0)
		return -1;

	return 0;
}

/**
 * @brief Refuses replies from a different request or graph.
 * @exception ValueError for invalid replies.
 * @exception OSError on I/O failure.
 */

int FfnProtocol::transact(int in, int out, uint32_t op, uint64_t id,
			  const std::vector<uint8_t> &body, size_t expected,
			  std::vector<uint8_t> *reply)
{
	Header header;
	int rc;

	if (send(out, op, id, body.data(), body.size()) < 0)
		return -1;

	rc = receive(in, &header);
	if (rc < 0)
		return -1;
	if (!rc || header.id != id || header.op != (op | response_bit) ||
	    header.size != expected)
		return SP_RAISE_INT(&ValueError, "invalid QFF1 reply");

	reply->resize(header.size);

	return read_body(in, reply->data(), reply->size());
}

/** @brief Encodes finite FP32 values. @exception ValueError for malformed data. */

int FfnProtocol::encode(const std::vector<float> &values, std::vector<uint8_t> *bytes)
{
	size_t i;
	uint32_t value;

	if (values.size() > max_bytes / sizeof(float))
		return SP_RAISE_INT(&ValueError, "QFF1 tensor too large");

	bytes->resize(values.size() * sizeof(float));
	for (i = 0; i < values.size(); i++) {
		if (!std::isfinite(values[i]))
			return SP_RAISE_INT(&ValueError, "non-finite QFF1 value");

		memcpy(&value, &values[i], sizeof(value));
		put32(bytes->data() + i * sizeof(value), value);
	}

	return 0;
}

/** @brief Decodes finite FP32 values. @exception ValueError for malformed data. */

int FfnProtocol::decode(const std::vector<uint8_t> &bytes, std::vector<float> *values)
{
	size_t i;
	uint32_t value;

	if (bytes.size() > max_bytes || bytes.size() % sizeof(float))
		return SP_RAISE_INT(&ValueError, "invalid QFF1 tensor length");

	values->resize(bytes.size() / sizeof(float));
	for (i = 0; i < values->size(); i++) {
		value = get32(bytes.data() + i * sizeof(value));
		memcpy(&(*values)[i], &value, sizeof(value));
		if (!std::isfinite((*values)[i]))
			return SP_RAISE_INT(&ValueError, "non-finite QFF1 value");
	}

	return 0;
}

/** @brief Generates synthetic input, independently of model or vocabulary. */

void FfnProtocol::sample(unsigned seed, std::vector<float> *values)
{
	unsigned i;

	values->resize(hidden);
	for (i = 0; i < hidden; i++)
		(*values)[i] = static_cast<float>(
			static_cast<int>((i * 31 + seed * 53 + ((i ^ seed) * 11)) % 127) - 63) / 64;
}

/** @brief Computes SwiGLU on the laptop. @exception ValueError on invalid data. */

int FfnProtocol::activate(const std::vector<float> &paired, std::vector<float> *values)
{
	unsigned i;
	float g;

	if (paired.size() != 2 * inner)
		return SP_RAISE_INT(&ValueError, "wrong gate/up shape");

	values->resize(inner);
	for (i = 0; i < inner; i++) {
		g = paired[i];
		(*values)[i] = (g / (1 + std::exp(-g))) * paired[i + inner];
		if (!std::isfinite((*values)[i]))
			return SP_RAISE_INT(&ValueError, "non-finite SwiGLU");
	}

	return 0;
}

/** @brief Compares full output vectors. @exception ValueError on invalid data. */

int FfnProtocol::compare(const std::vector<float> &actual, const std::vector<float> &reference,
			 Error *error)
{
	size_t i;
	double diff;

	if (actual.size() != reference.size() || actual.empty())
		return SP_RAISE_INT(&ValueError, "invalid FFN reference");

	*error = {};
	for (i = 0; i < actual.size(); i++) {
		if (!std::isfinite(actual[i]) || !std::isfinite(reference[i]))
			return SP_RAISE_INT(&ValueError, "non-finite FFN reference");

		diff = static_cast<double>(actual[i]) - static_cast<double>(reference[i]);
		error->max_abs = std::max(error->max_abs, std::abs(diff));
		error->peak = std::max(error->peak, std::abs(static_cast<double>(reference[i])));
		error->rms += diff * diff;
	}
	error->rms = std::sqrt(error->rms / static_cast<double>(actual.size()));

	return 0;
}

/** @brief Parses an unsigned decimal argument. @exception ValueError on invalid input. */

int FfnProtocol::number(const char *text, unsigned minimum, unsigned maximum, unsigned *value)
{
	char *end;
	unsigned long parsed;

	if (!text || !*text || *text < '0' || *text > '9')
		return SP_RAISE_INT(&ValueError, "invalid unsigned SNR option");

	errno = 0;
	parsed = strtoul(text, &end, 10);
	if (errno || *end || parsed < minimum || parsed > maximum)
		return SP_RAISE_INT(&ValueError, "SNR option outside permitted range");

	*value = static_cast<unsigned>(parsed);

	return 0;
}

}
