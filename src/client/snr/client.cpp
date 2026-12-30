/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Synthetic SNR proof of concept: independent scalar check and round-trip measurements. */

#include <common/snr/wire.hpp>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>

namespace {

/**
 * @brief Exchanges one request and checks its response before accepting the payload.
 *
 * @param fd             Connected socket.
 * @param op             Request operation.
 * @param id             Request sequence number.
 * @param payload        Request bytes.
 * @param response_size  Expected size of the response.
 * @return The response body.
 * @exception std::runtime_error on a malformed response or socket failure.
 */

std::vector<uint8_t> transact(int fd, uint32_t op, uint64_t id, std::span<const uint8_t> payload,
			      uint32_t response_size)
{
	snr::send_frame(fd, op, id, payload);
	std::array<uint8_t, snr::header_size> ah{};

	snr::recv_exact(fd, ah);
	const auto h = snr::decode(ah);

	if (h.op != (op | snr::response_bit) || h.id != id || h.size != response_size)
		throw std::runtime_error("invalid response");

	std::vector<uint8_t> out(h.size);

	snr::recv_exact(fd, out);

	return out;
}

/** @brief Compares an output row against the independent double-precision scalar product. */

double maximum_error(std::span<const float> x, std::span<const float> y)
{
	double max_error = 0;

	for (unsigned i = 0; i < snr::width; ++i) {
		double ref = 0;

		for (unsigned j = 0; j < snr::width; ++j)
			ref += double(snr::weight(i, j)) * double(x[j]);
		max_error = std::max(max_error, std::abs(ref - double(y[i])));
	}

	return max_error;
}
} // namespace

/**
 * @brief Runs the synthetic numerical and application-wire latency test.
 *
 * @return 0 on success or help, 1 on a protocol, numeric or socket failure.
 */

int main(int argc, char **argv)
{
	try {
		unsigned port = 39127, rounds = 100;

		for (int i = 1; i < argc; ++i) {
			std::string_view arg = argv[i];

			if (arg == "--help") {
				std::cout << "snr-client [--port PORT] [--rounds N]\n";

				return 0;
			}
			if (++i >= argc)
				throw std::runtime_error("option requires argument");

			std::string_view v = argv[i];

			if (arg == "--port")
				port = snr::parse_uint(v, 1024, 65535);
			else if (arg == "--rounds")
				rounds = snr::parse_uint(v, 1, 10000);
			else
				throw std::runtime_error("unknown option");
		}
		auto conn = snr::dial(port);
		auto caps = transact(conn.get(), snr::ping_op, 1, {}, 16);

		if (snr::get32(caps, 0) != snr::width || snr::get32(caps, 4) != snr::width ||
		    (snr::get32(caps, 8) != 1 && snr::get32(caps, 8) != 2) ||
		    snr::get32(caps, 12) != snr::model_id)
			throw std::runtime_error("unexpected capabilities");

		constexpr unsigned warmups = 5;
		std::vector<double> times;

		times.reserve(rounds);
		double max_error = 0;

		for (unsigned i = 0; i < rounds + warmups; ++i) {
			const auto x = snr::sample(i + 1);
			auto body = snr::float_bytes(x);
			const auto begin = std::chrono::steady_clock::now();
			const auto out = transact(conn.get(), snr::linear_op, uint64_t(i) + 2,
						  body, snr::max_payload);
			const auto end = std::chrono::steady_clock::now();
			const auto y = snr::read_floats(out);

			max_error = std::max(max_error, maximum_error(x, y));
			if (i >= warmups)
				times.push_back(std::chrono::duration<double, std::milli>(
							end - begin).count());
		}
		std::sort(times.begin(), times.end());
		const double mean = std::accumulate(times.begin(), times.end(), 0.0)
				    / double(times.size());
		const auto p95 = times[(95 * times.size() + 99) / 100 - 1];

		std::cout << std::fixed << std::setprecision(6)
			  << "backend=" << (snr::get32(caps, 8) == 1 ? "cpu" : "cuda")
			  << " rounds=" << rounds << " shape=1024x1024"
			  << " application_wire_bytes_per_request="
			  << 2 * (snr::header_size + snr::max_payload)
			  << "\nmax_abs_error=" << max_error
			  << " mean_ms=" << mean << " p50_ms=" << times[times.size() / 2]
			  << " p95_ms=" << p95 << '\n';

		if (max_error > 1e-3)
			throw std::runtime_error("numerical validation failed");
		std::cout << "PASS: all remote outputs match independent local reference within 1e-3\n";

		return 0;
	} catch (const std::exception &e) {
		std::cerr << "client error: " << e.what() << '\n';

		return 1;
	}
}
