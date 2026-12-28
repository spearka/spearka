/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Exercises QFF1 over a persistent connection, executing SwiGLU locally. */

#include <common/snr/ffn.h>
#include <common/sp_app.h>
#include <common/sp_fs.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>

namespace snr::ffn {

constexpr unsigned max_rows = 4096;

/**
 * @brief Loads and validates all local native FP32 rows before any exchange.
 * @return 0 on success, -1 with pending error otherwise.
 * @exception ValueError if the file is not 1 to 4096 complete finite rows.
 * @exception OSError on file access failure.
 */

static int ffn_load(const char *path, std::vector<float> *rows)
{
	int fd, rc = -1;
	struct stat st;
	size_t size, done = 0;
	ssize_t n;

	/* Without O_NONBLOCK, opening a FIFO would wait for a writer. */

	fd = sp_fd_open(path, O_RDONLY | O_NONBLOCK, 0);
	if (fd < 0)
		return -1;

	if (fstat(fd, &st) || !S_ISREG(st.st_mode)) {
		sp_raise(&OSError, "FP32 input is not a regular file");
		goto done;
	}
	if (st.st_size <= 0 || st.st_size % max_bytes || st.st_size / max_bytes > max_rows) {
		sp_raise(&ValueError, "FP32 input must hold 1 to %u complete rows of %u values",
			 max_rows, hidden);
		goto done;
	}

	size = static_cast<size_t>(st.st_size);
	rows->resize(size / sizeof(float));
	while (done < size) {
		n = sp_fd_read(fd, reinterpret_cast<uint8_t *>(rows->data()) + done, size - done);
		if (n < 0)
			goto done;
		if (!n) {
			sp_raise(&ValueError, "truncated FP32 input");
			goto done;
		}

		done += static_cast<size_t>(n);
	}

	for (float value : *rows) {
		if (!std::isfinite(value)) {
			sp_raise(&ValueError, "non-finite FP32 input");
			goto done;
		}
	}
	rc = 0;

done:
	close(fd);

	return rc;
}

/**
 * @brief Writes the result rows to a new private file, removed if incomplete.
 * @return 0 on success, -1 with pending error otherwise.
 * @exception OSError if the file exists or cannot be written.
 */

static int ffn_save(const char *path, const std::vector<float> &rows)
{
	int fd, rc;

	fd = sp_fd_open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
	if (fd < 0)
		return -1;

	rc = sp_fd_write_all(fd, rows.data(), rows.size() * sizeof(float));
	if (sp_fd_close(fd) < 0)
		rc = -1;
	if (rc < 0)
		unlink(path);

	return rc;
}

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
 * @brief Exercises one persistent stream with independent requests.
 * @param rounds  Number of requests; the number of rows when rows is not empty.
 * @param rows    Local input rows; empty selects the synthetic input.
 * @param results Receives one result row per input row; unused for synthetic input.
 * @return 0 on success, -1 with pending error otherwise.
 * @exception ValueError if the peer or tensor shape is invalid.
 * @exception RuntimeError if numerical verification fails.
 * @exception OSError if transport fails.
 */

static int ffn_run(int in, int out, unsigned rounds, bool verify,
		   const std::vector<float> &rows, std::vector<float> *results)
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
		if (rows.empty())
			FfnProtocol::sample(i + 1, &x);
		else
			x.assign(rows.data() + i * hidden, rows.data() + (i + 1) * hidden);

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
		if (!rows.empty())
			results->insert(results->end(), result.begin(), result.end());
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
	bool verify = false, stdio = false, rounds_set = false;
	int i, fd = -1, rc = -1;
	const char *input_path = NULL, *output_path = NULL;
	struct stat st;
	std::vector<float> rows, results;

	sp_init();
	for (i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--help")) {
			printf("snr-ffn-client [--stdio|--port PORT] [--verify] "
			       "[--rounds N | --input-f32 FILE --output-f32 FILE]\n");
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
			rounds_set = true;
		} else if (!strcmp(argv[i], "--input-f32")) {
			input_path = argv[++i];
		} else if (!strcmp(argv[i], "--output-f32")) {
			output_path = argv[++i];
		} else {
			sp_raise(&ValueError, "invalid client option");
			goto done;
		}
	}
	if (!input_path != !output_path || (input_path && rounds_set)) {
		sp_raise(&ValueError, "--input-f32 and --output-f32 go together, without --rounds");
		goto done;
	}
	if (input_path) {
		/* Early refusal only: O_EXCL is what prevents overwriting. */

		if (!lstat(output_path, &st) || errno != ENOENT) {
			sp_raise(&OSError, "FP32 output exists or its path is not usable");
			goto done;
		}
		if (ffn_load(input_path, &rows) < 0)
			goto done;

		rounds = static_cast<unsigned>(rows.size() / hidden);
	}
	if (stdio)
		rc = ffn_run(STDIN_FILENO, STDOUT_FILENO, rounds, verify, rows, &results);
	else {
		fd = ffn_dial(port);
		if (fd >= 0)
			rc = ffn_run(fd, fd, rounds, verify, rows, &results);
	}
	if (!rc && output_path)
		rc = ffn_save(output_path, results);

done:
	if (fd >= 0)
		close(fd);
	if (rc < 0)
		fprintf(stderr, "SNR: %s\n", sp_err_format());

	return rc < 0 ? 1 : 0;
}
