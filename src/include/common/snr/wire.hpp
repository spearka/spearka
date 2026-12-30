/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Wire format and loopback helpers of the synthetic SNR proof of concept (SNR0). */

#pragma once

#include <arpa/inet.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace snr {

constexpr uint32_t magic = 0x534e5230; // "SNR0"
constexpr uint32_t version = 1;
constexpr uint32_t ping_op = 1;
constexpr uint32_t linear_op = 2;
constexpr uint32_t response_bit = 0x80000000;
constexpr uint32_t width = 1024;
constexpr uint32_t model_id = 1; // synthetic, immutable W; not a GGUF model
constexpr uint32_t max_payload = 4 * width;
constexpr size_t header_size = 24;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

/** @brief Owns one socket descriptor, which is closed at the end of its scope. */

class Fd
{
	int fd_ = -1;

public:
	/** @brief Takes ownership of a valid descriptor, or raises on a failed socket call. */

	explicit Fd(int fd) : fd_(fd)
	{
		if (fd < 0)
			throw std::runtime_error("socket operation failed");
	}

	/** @brief Closes the descriptor if ownership has not been transferred. */

	~Fd()
	{
		if (fd_ >= 0)
			::close(fd_);
	}

	/** @brief Copying would duplicate ownership of the same descriptor. */

	Fd(const Fd &) = delete;

	/** @brief Copy assignment is prohibited for the same reason. */

	Fd &operator=(const Fd &) = delete;

	/** @brief Transfers ownership without copying the descriptor. */

	Fd(Fd &&o) noexcept : fd_(std::exchange(o.fd_, -1))
	{
	}

	/** @brief Returns the descriptor without transferring ownership. */

	int get() const
	{
		return fd_;
	}
};

/**
 * @brief Parses a complete unsigned decimal option within its allowed inclusive range.
 *
 * @exception std::runtime_error on an invalid or out-of-range option.
 */

inline unsigned parse_uint(std::string_view s, unsigned lo, unsigned hi)
{
	unsigned n{};
	auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), n);

	if (ec != std::errc{} || p != s.data() + s.size() || n < lo || n > hi)
		throw std::runtime_error("numeric option outside permitted range");

	return n;
}

/** @brief Writes one 32-bit field in network byte order at the caller-checked offset. */

inline void put32(std::span<uint8_t> out, size_t pos, uint32_t v)
{
	auto net = htonl(v);

	std::memcpy(out.data() + pos, &net, sizeof(net));
}

/** @brief Reads one 32-bit network-order field at the caller-checked offset. */

inline uint32_t get32(std::span<const uint8_t> in, size_t pos)
{
	uint32_t net{};

	std::memcpy(&net, in.data() + pos, sizeof(net));

	return ntohl(net);
}

/** @brief A decoded SNR0 header, with no implicit native-layout padding on the wire. */

struct Header
{
	uint32_t op;
	uint32_t size;
	uint64_t id;
};

/** @brief Encodes the header as the fixed 24-byte network representation. */

inline std::array<uint8_t, header_size> encode(Header h)
{
	std::array<uint8_t, header_size> a{};

	put32(a, 0, magic);
	put32(a, 4, version);
	put32(a, 8, h.op);
	put32(a, 12, h.size);
	put32(a, 16, static_cast<uint32_t>(h.id >> 32));
	put32(a, 20, static_cast<uint32_t>(h.id));

	return a;
}

/**
 * @brief Decodes a complete header and rejects its invalid fields before any payload is read.
 *
 * @exception std::runtime_error for the wrong version, length, or sequence identifier.
 */

inline Header decode(std::span<const uint8_t> a)
{
	if (a.size() != header_size || get32(a, 0) != magic || get32(a, 4) != version)
		throw std::runtime_error("invalid header");

	Header h{get32(a, 8), get32(a, 12), (uint64_t(get32(a, 16)) << 32) | get32(a, 20)};

	if (h.size > max_payload || h.id == 0)
		throw std::runtime_error("invalid request length or id");

	return h;
}

/**
 * @brief Receives exactly the specified number of bytes, retrying interrupted calls.
 *
 * @return false only for a clean initial EOF when explicitly allowed, true for a full read.
 * @exception std::runtime_error for a truncated frame or failed socket call.
 */

inline bool recv_exact(int fd, std::span<uint8_t> data, bool allow_eof = false)
{
	size_t done = 0;

	while (done < data.size()) {
		auto n = ::recv(fd, data.data() + done, data.size() - done, 0);

		if (n == 0 && done == 0 && allow_eof)
			return false;
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			throw std::runtime_error("socket read failed or truncated");
		done += static_cast<size_t>(n);
	}

	return true;
}

/**
 * @brief Sends the whole buffer, retrying interrupted calls without raising SIGPIPE.
 *
 * @exception std::runtime_error on a failed write.
 */

inline void send_exact(int fd, std::span<const uint8_t> data)
{
	size_t done = 0;

	while (done < data.size()) {
		auto n = ::send(fd, data.data() + done, data.size() - done, MSG_NOSIGNAL);

		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			throw std::runtime_error("socket write failed");
		done += static_cast<size_t>(n);
	}
}

/**
 * @brief Sends one header and one bounded payload.
 *
 * @exception std::runtime_error for an oversized payload or a failed write.
 */

inline void send_frame(int fd, uint32_t op, uint64_t id, std::span<const uint8_t> body = {})
{
	if (body.size() > max_payload)
		throw std::runtime_error("outbound frame too large");

	auto h = encode({op, static_cast<uint32_t>(body.size()), id});

	send_exact(fd, h);
	send_exact(fd, body);
}

/**
 * @brief Bounds the socket wait and disables Nagle's algorithm for request latency.
 *
 * @exception std::runtime_error if a required socket option cannot be set.
 */

inline void socket_options(int fd)
{
	timeval tv{};

	tv.tv_sec = 5;
	int one = 1;

	if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0 ||
	    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0 ||
	    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0)
		throw std::runtime_error("socket configuration failed");
}

/** @brief Builds an IPv4 address restricted to the local loopback interface. */

inline sockaddr_in loopback(unsigned port)
{
	sockaddr_in a{};

	a.sin_family = AF_INET;
	a.sin_port = htons(static_cast<uint16_t>(port));
	a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

	return a;
}

/**
 * @brief Connects to the loopback worker with the required socket options.
 *
 * @exception std::runtime_error if connection or socket configuration fails.
 */

inline Fd dial(unsigned port)
{
	Fd s(::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0));
	auto a = loopback(port);

	if (::connect(s.get(), reinterpret_cast<sockaddr *>(&a), sizeof(a)) != 0)
		throw std::runtime_error("loopback connection failed");
	socket_options(s.get());

	return s;
}

/**
 * @brief Encodes finite IEEE-754 float values in network byte order.
 *
 * @exception std::runtime_error if a value is not finite.
 */

inline std::vector<uint8_t> float_bytes(std::span<const float> values)
{
	std::vector<uint8_t> body(values.size() * 4);

	for (size_t i = 0; i < values.size(); ++i) {
		if (!std::isfinite(values[i]))
			throw std::runtime_error("non-finite value");
		put32(body, i * 4, std::bit_cast<uint32_t>(values[i]));
	}

	return body;
}

/**
 * @brief Decodes complete finite IEEE-754 floats from their network representation.
 *
 * @exception std::runtime_error on a partial value or a non-finite result.
 */

inline std::vector<float> read_floats(std::span<const uint8_t> bytes)
{
	if (bytes.size() % 4 != 0)
		throw std::runtime_error("invalid tensor length");

	std::vector<float> v(bytes.size() / 4);

	for (size_t i = 0; i < v.size(); ++i) {
		v[i] = std::bit_cast<float>(get32(bytes, i * 4));
		if (!std::isfinite(v[i]))
			throw std::runtime_error("non-finite value");
	}

	return v;
}

/**
 * @brief Deterministic synthetic row-major weights, independent of the input.
 *
 * Powers of two keep values exactly representable in IEEE-754.
 */

inline float weight(unsigned row, unsigned col)
{
	return static_cast<float>(int((row * 13 + col * 17 + (row ^ col) * 7) % 97) - 48)
		/ 1024.0f;
}

/** @brief Generates one deterministic synthetic row for the supplied seed. */

inline std::vector<float> sample(unsigned seed)
{
	std::vector<float> x(width);

	for (unsigned i = 0; i < width; ++i) {
		x[i] = static_cast<float>(int((i * 31 + seed * 53 + ((i ^ seed) * 11)) % 127)
					  - 63) / 64.0f;
	}

	return x;
}
} // namespace snr
