/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Exercises QFF1 over a persistent connection, executing SwiGLU locally. */

#include <common/snr/ffn.h>
#include <common/sp_app.h>

#include <arpa/inet.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>

namespace snr::ffn {

/** @brief Opens the loopback side of an operator's tunnel. @exception OSError on failure. */

static int ffn_dial(unsigned port)
{
	int fd;
	struct sockaddr_in addr = {};

	fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return SP_RAISE_INT(&OSError, "socket failed");

	addr.sin_family = AF_INET;
	addr.sin_port = htons(static_cast<uint16_t>(port));
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (connect(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr))) {
		close(fd);
		return SP_RAISE_INT(&OSError, "QFF1 loopback connection failed");
	}

	return fd;
}

/**
 * @brief Exercises one persistent stream with independent synthetic requests.
 * @return 0 on success, -1 with pending error otherwise.
 * @exception ValueError if the peer or tensor shape is invalid.
 * @exception RuntimeError if numerical verification fails.
 * @exception OSError if transport fails.
 */

static int ffn_run(int in, int out, unsigned rounds, bool verify)
{
	uint64_t id = 1;
	uint32_t code;
	unsigned i;
	std::vector<uint8_t> input, body, reply;
	std::vector<float> x, paired, z, result, reference;
	std::vector<double> timings;
	double worst = 0, worst_rms = 0;
	Error error;
	std::chrono::steady_clock::time_point start;

	if (FfnProtocol::transact(in, out, caps_op, id++, body, 20, &reply) < 0)
		return -1;

	code = FfnProtocol::get32(reply.data() + 8);
	if (FfnProtocol::get32(reply.data()) != hidden ||
	    FfnProtocol::get32(reply.data() + 4) != inner ||
	    FfnProtocol::get32(reply.data() + 12) != graph_id || (code != 1 && code != 2) ||
	    (verify && FfnProtocol::get32(reply.data() + 16) != 1))
		return SP_RAISE_INT(&ValueError, "unexpected QFF1 capabilities");

	for (i = 0; i < rounds; i++) {
		FfnProtocol::sample(i + 1, &x);
		start = std::chrono::steady_clock::now();
		if (FfnProtocol::encode(x, &input) < 0 ||
		    FfnProtocol::transact(in, out, gate_up_op, id++, input,
					  2 * inner * 4, &reply) < 0 ||
		    FfnProtocol::decode(reply, &paired) < 0 ||
		    FfnProtocol::activate(paired, &z) < 0 ||
		    FfnProtocol::encode(z, &body) < 0 ||
		    FfnProtocol::transact(in, out, down_op, id++, body, hidden * 4, &reply) < 0 ||
		    FfnProtocol::decode(reply, &result) < 0)
			return -1;

		timings.push_back(std::chrono::duration<double, std::milli>(
			std::chrono::steady_clock::now() - start).count());
		if (verify) {
			if (FfnProtocol::transact(in, out, reference_op, id++, input,
						  hidden * 4, &reply) < 0 ||
			    FfnProtocol::decode(reply, &reference) < 0 ||
			    FfnProtocol::compare(result, reference, &error) < 0)
				return -1;

			worst = std::max(worst, error.max_abs);
			worst_rms = std::max(worst_rms, error.rms);
			if (error.max_abs > (code == 2 ? 0.002 + 0.05 * error.peak :
							   0.0001 + 0.002 * error.peak))
				return SP_RAISE_INT(&RuntimeError, "FFN reference tolerance exceeded");
		}
	}

	std::sort(timings.begin(), timings.end());
	fprintf(stderr, "backend=%s rounds=%u bytes_per_split=%zu p50_ms=%.9g p95_ms=%.9g "
		"max_abs=%.9g worst_rms=%.9g verified=%d\n", code == 2 ? "cuda" : "cpu", rounds,
		(hidden * 2 + inner * 3) * sizeof(float) + 4 * header_size,
		timings[timings.size() / 2], timings[(95 * timings.size() + 99) / 100 - 1],
		worst, worst_rms, verify);

	return 0;
}

}

/** @brief Runs the laptop client; protocol output and diagnostics use separate streams. */

SP_PROGRAM int main(int argc, char **argv)
{
	using namespace snr::ffn;
	unsigned port = 39128, rounds = 10;
	bool verify = false, stdio = false;
	int i, fd = -1, rc = -1;

	sp_init();
	for (i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--help")) {
			printf("snr-ffn-client [--stdio|--port PORT] [--rounds N] [--verify]\n");
			return 0;
		}
		if (!strcmp(argv[i], "--verify")) {
			verify = true;
			continue;
		}
		if (!strcmp(argv[i], "--stdio")) {
			stdio = true;
			continue;
		}
		if (i + 1 >= argc) {
			sp_raise(&ValueError, "missing client option value");
			goto done;
		}
		if (!strcmp(argv[i], "--port")) {
			if (FfnProtocol::number(argv[++i], 1024, 65535, &port) < 0)
				goto done;
		} else if (!strcmp(argv[i], "--rounds")) {
			if (FfnProtocol::number(argv[++i], 1, 10000, &rounds) < 0)
				goto done;
		} else {
			sp_raise(&ValueError, "invalid client option");
			goto done;
		}
	}
	if (stdio)
		rc = ffn_run(STDIN_FILENO, STDOUT_FILENO, rounds, verify);
	else {
		fd = ffn_dial(port);
		if (fd >= 0)
			rc = ffn_run(fd, fd, rounds, verify);
	}

done:
	if (fd >= 0)
		close(fd);
	if (rc < 0)
		fprintf(stderr, "SNR: %s\n", sp_err_format());

	return rc < 0 ? 1 : 0;
}
