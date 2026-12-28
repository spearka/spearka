/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Qwen4exp block 0 on local rows: hyper-connections here, attention and MoE on the worker. */

#include <client/snr/hc.h>
#include <common/snr/block.h>
#include <common/snr/ffn.h>
#include <common/sp_app.h>
#include <common/sp_fs.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <vector>

namespace snr::block {

typedef std::vector<float> floats;

constexpr size_t max_rows = 4096;
constexpr size_t streams = 4;
constexpr size_t residual_values = hidden * streams;

/* The worker reads about 1 GB of weights before it answers the hello. */

constexpr unsigned setup_seconds = 600;

/** @brief The measured steps of a row. The two cuts include the network and the worker. */

enum Step {
	STEP_INIT,
	STEP_ATTN_PRE,
	STEP_ATTENTION,
	STEP_ATTN_POST,
	STEP_FFN_PRE,
	STEP_MOE,
	STEP_FFN_POST,
	STEP_ROW,
	STEP_COUNT
};

static const char *const step_names[STEP_COUNT] = {
	"hc_init", "hc_attn_pre", "attention_cut", "hc_attn_post",
	"hc_ffn_pre", "moe_cut", "hc_ffn_post", "row_end_to_end"
};

/** @brief Parsed client options. */

struct Options {
	const char *package = NULL;
	const char *input = NULL;
	const char *output = NULL;
	bool stdio = false;
};

/** @brief Durations outside the rows, in milliseconds. */

struct Setup {
	double load;
	double hello;
	double close;
	double save;
};

static double block_now(void)
{
	const std::chrono::duration<double, std::milli> time =
		std::chrono::steady_clock::now().time_since_epoch();

	return time.count();
}

/** @brief The local half of block 0, with the duration of each step. */

class BlockRunner
{
	hc::HyperConnection attn = {};
	hc::HyperConnection ffn = {};
	std::vector<double> timings[STEP_COUNT];

	void lap(Step step, double *mark);

public:
	/**
	 * @brief Loads both hyper-connection modules. Call close() even on failure.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the package does not match the protocol.
	 * @exception OSError if the package cannot be opened.
	 */

	int create(const char *package);

	/** @brief Releases the weights. */

	void close(void);

	/**
	 * @brief Runs one row through the block and appends its residual streams.
	 *
	 * @param client    Connection; its worker keeps the recurrent state.
	 * @param row       Input row, hidden values.
	 * @param residual  Receives residual_values more values, stream after stream.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a value or an answer is invalid.
	 * @exception RuntimeError if GGML fails.
	 * @exception OSError if the transport fails.
	 */

	int run(BlockClient *client, const floats &row, floats *residual);

	/** @brief Prints the median, the 95th percentile and the sum of each step. */

	void report(void);
};

int BlockRunner::create(const char *package)
{
	if (hc::HyperConnection::create(&attn, package, "attn") < 0 ||
	    hc::HyperConnection::create(&ffn, package, "ffn") < 0)
		return -1;

	if (attn.hidden != static_cast<int64_t>(hidden) ||
	    attn.streams != static_cast<int64_t>(streams))
		return SP_RAISE_INT(&ValueError, "SNBK needs an HC package of 4 streams of %u values",
				    hidden);

	return 0;
}

void BlockRunner::close(void)
{
	attn.close();
	ffn.close();
}

/** @brief Records the time since the mark and moves the mark. */

void BlockRunner::lap(Step step, double *mark)
{
	const double now = block_now();

	timings[step].push_back(now - *mark);
	*mark = now;
}

int BlockRunner::run(BlockClient *client, const floats &row, floats *residual)
{
	floats initial, middle, last, mixed, inject, result;
	double mark = block_now();
	double start = mark;

	if (attn.init(row, &initial) < 0)
		return -1;
	lap(STEP_INIT, &mark);

	if (attn.pre(initial, &mixed, &inject) < 0)
		return -1;
	lap(STEP_ATTN_PRE, &mark);

	if (client->exchange(attention_op, mixed, &result) < 0)
		return -1;
	lap(STEP_ATTENTION, &mark);

	if (attn.post(initial, result, inject, &middle) < 0)
		return -1;
	lap(STEP_ATTN_POST, &mark);

	if (ffn.pre(middle, &mixed, &inject) < 0)
		return -1;
	lap(STEP_FFN_PRE, &mark);

	if (client->exchange(moe_op, mixed, &result) < 0)
		return -1;
	lap(STEP_MOE, &mark);

	if (ffn.post(middle, result, inject, &last) < 0)
		return -1;
	lap(STEP_FFN_POST, &mark);

	if (last.size() != residual_values)
		return SP_RAISE_INT(&ValueError, "unexpected residual size");

	residual->insert(residual->end(), last.begin(), last.end());
	lap(STEP_ROW, &start);

	return 0;
}

void BlockRunner::report(void)
{
	double total;
	size_t step, count;

	for (step = 0; step < STEP_COUNT; step++) {
		std::vector<double> &values = timings[step];

		total = 0;
		for (double value : values)
			total += value;

		count = values.size();
		std::sort(values.begin(), values.end());
		fprintf(stderr, "SNBK step=%s p50_ms=%.6g p95_ms=%.6g total_ms=%.6g\n",
			step_names[step], values[count / 2], values[(95 * count + 99) / 100 - 1],
			total);
	}
}

/**
 * @brief Loads and checks all the local native FP32 rows.
 * @return 0, or -1 with pending error.
 * @exception ValueError if the file is not 1 to max_rows complete finite rows.
 * @exception OSError if the file cannot be read.
 */

static int block_load(const char *path, floats *rows)
{
	struct stat st;
	int fd, rc;

	/* Without O_NONBLOCK, opening a FIFO would wait for a writer. */

	fd = sp_fd_open(path, O_RDONLY | O_NONBLOCK, 0);
	if (fd < 0)
		return -1;

	if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
	    static_cast<size_t>(st.st_size) % row_size ||
	    static_cast<size_t>(st.st_size) / row_size > max_rows) {
		close(fd);
		return SP_RAISE_INT(&ValueError, "the input must be a file of 1 to %zu rows of %u FP32",
				    max_rows, hidden);
	}

	rows->resize(static_cast<size_t>(st.st_size) / sizeof(float));
	rc = ffn::FfnProtocol::read_body(fd, reinterpret_cast<uint8_t *>(rows->data()),
					 static_cast<size_t>(st.st_size));
	close(fd);
	if (rc < 0)
		return -1;

	for (float value : *rows)
		if (!std::isfinite(value))
			return SP_RAISE_INT(&ValueError, "non-finite FP32 input");

	return 0;
}

/**
 * @brief Publishes the complete result as a new file of mode 0600.
 *
 * The final name appears only once the content is on disk. link() refuses an
 * existing name, which rename() would replace.
 *
 * @return 0, or -1 with pending error; the final name then does not exist.
 * @exception OSError if the output exists or cannot be written.
 */

static int block_save(const char *path, const floats &rows)
{
	const char *dir = sp_path_dirname(path);
	char *temporary;
	int fd, rc;

	fd = sp_fs_mkstemp(".snr-block-", NULL, *dir ? dir : ".", &temporary);
	if (fd < 0)
		return -1;

	rc = sp_fd_write_all(fd, rows.data(), rows.size() * sizeof(float));
	if (!rc)
		rc = sp_fd_fsync(fd);
	if (sp_fd_close(fd) < 0)
		rc = -1;
	if (!rc && link(temporary, path)) {
		sp_raise_errno(errno, path);
		rc = -1;
	}

	unlink(temporary);

	return rc;
}

/** @brief Parses the arguments. @exception ValueError on invalid options. */

static int block_options(int argc, char **argv, Options *opts)
{
	const char **value;
	int i;

	for (i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--stdio")) {
			opts->stdio = true;
			continue;
		}

		if (!strcmp(argv[i], "--hc-package"))
			value = &opts->package;
		else if (!strcmp(argv[i], "--input-f32"))
			value = &opts->input;
		else if (!strcmp(argv[i], "--output-f32"))
			value = &opts->output;
		else
			return SP_RAISE_INT(&ValueError, "invalid client option");

		if (++i >= argc)
			return SP_RAISE_INT(&ValueError, "missing client option value");
		*value = argv[i];
	}
	if (!opts->stdio || !opts->package || !opts->input || !opts->output)
		return SP_RAISE_INT(&ValueError, "--stdio, --hc-package, --input-f32 and --output-f32 "
				    "are required");

	return 0;
}

/**
 * @brief Keeps the standard output for the frames: anything else goes to stderr.
 * @return The descriptor of the frames, or -1 with pending OSError.
 */

static int block_output(void)
{
	const int out = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);

	if (out < 0)
		return SP_RAISE_INT(&OSError, "cannot duplicate the standard output");
	if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
		close(out);
		return SP_RAISE_INT(&OSError, "cannot redirect the standard output");
	}

	return out;
}

/**
 * @brief Checks the local files, runs every row, then publishes the result.
 * @return 0, or -1 with pending error and no output file.
 */

static int block_run(const Options &opts, BlockRunner *runner)
{
	floats rows, row, residual;
	Setup setup;
	struct stat st;
	uint32_t backend;
	uint64_t setup_sent, setup_received;
	size_t i, count;
	double mark;
	int out;

	mark = block_now();

	/* Early refusal only: link() is what prevents overwriting. */

	if (!lstat(opts.output, &st) || errno != ENOENT)
		return SP_RAISE_INT(&OSError, "the output exists or its path is not usable");
	if (block_load(opts.input, &rows) < 0 || runner->create(opts.package) < 0)
		return -1;
	setup.load = block_now() - mark;

	out = block_output();
	if (out < 0)
		return -1;

	BlockClient client(STDIN_FILENO, out);

	mark = block_now();
	if (client.hello(setup_seconds, &backend) < 0)
		return -1;
	setup.hello = block_now() - mark;
	setup_sent = client.sent;
	setup_received = client.received;

	count = rows.size() / hidden;
	residual.reserve(count * residual_values);
	for (i = 0; i < count; i++) {
		row.assign(rows.data() + i * hidden, rows.data() + (i + 1) * hidden);
		if (runner->run(&client, row, &residual) < 0)
			return -1;
	}

	mark = block_now();
	if (client.finish() < 0)
		return -1;
	setup.close = block_now() - mark;

	mark = block_now();
	if (block_save(opts.output, residual) < 0)
		return -1;
	setup.save = block_now() - mark;

	fprintf(stderr, "SNBK setup load_ms=%.6g hello_ms=%.6g close_ms=%.6g save_ms=%.6g "
		"sent_bytes=%" PRIu64 " received_bytes=%" PRIu64 "\n", setup.load, setup.hello,
		setup.close, setup.save, setup_sent, setup_received);
	runner->report();
	fprintf(stderr, "SNBK rows=%zu backend=%s sent_bytes=%" PRIu64 " received_bytes=%" PRIu64
		"\n", count, backend == backend_cuda ? "cuda" : "cpu", client.sent - setup_sent,
		client.received - setup_received);

	return 0;
}

}

/** @brief Runs the laptop side of block 0. */

SP_PROGRAM int main(int argc, char **argv)
{
	snr::block::Options opts;
	snr::block::BlockRunner runner;
	int rc;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-block-client --stdio --hc-package FILE --input-f32 FILE "
		       "--output-f32 FILE\n");
		return 0;
	}

	rc = snr::block::block_options(argc, argv, &opts);
	if (!rc)
		rc = snr::block::block_run(opts, &runner);

	runner.close();
	if (rc < 0)
		fprintf(stderr, "SNR: %s\n", sp_err_format());

	return rc < 0 ? 1 : 0;
}
