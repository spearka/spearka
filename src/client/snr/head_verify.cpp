/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Runs the output head on a local file of residual streams. It opens no connection. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <common/sp_fs.h>
#include <client/snr/head.h>

#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <vector>

using snr::head::OutputHead;

typedef std::vector<float> floats;

/* The largest context of the block client. */

constexpr size_t max_rows = 4096;

/* As the reference and the worker, so that all split the work in the same way. */

constexpr int default_threads = 2;

/** @brief Parsed options. */

struct Options {
	const char *package = NULL;
	const char *embedding = NULL;
	const char *input = NULL;
	const char *output = NULL;
	const char *backend = NULL;
	const char *device = NULL;
	const char *memory_limit = NULL;
	snr::head::Placement placement;
	int threads = default_threads;
};

/** @brief Parses the arguments. @exception ValueError on invalid options. */

static int parse_options(int argc, char **argv, Options *opts)
{
	const char *value;
	int i;

	for (i = 1; i < argc; i += 2) {
		if (i + 1 >= argc)
			return SP_RAISE_INT(&ValueError, "missing option value");
		value = argv[i + 1];

		if (!strcmp(argv[i], "--head-package") && !opts->package) {
			opts->package = value;
		} else if (!strcmp(argv[i], "--client-package") && !opts->embedding) {
			opts->embedding = value;
		} else if (!strcmp(argv[i], "--input-f32") && !opts->input) {
			opts->input = value;
		} else if (!strcmp(argv[i], "--output-f32") && !opts->output) {
			opts->output = value;
		} else if (!strcmp(argv[i], "--backend") && !opts->backend) {
			opts->backend = value;
		} else if (!strcmp(argv[i], "--device") && !opts->device) {
			opts->device = value;
		} else if (!strcmp(argv[i], "--memory-limit") && !opts->memory_limit) {
			opts->memory_limit = value;
		} else if (!strcmp(argv[i], "--threads")) {
			if (strlen(value) != 1 || value[0] < '1' || value[0] > '0' + snr::head::max_threads)
				return SP_RAISE_INT(&ValueError, "--threads must be 1 to %d",
						    snr::head::max_threads);
			opts->threads = value[0] - '0';
		} else {
			return SP_RAISE_INT(&ValueError, "invalid or repeated option");
		}
	}

	if (!opts->package || !opts->input || !opts->output)
		return SP_RAISE_INT(&ValueError,
				    "--head-package, --input-f32 and --output-f32 are required");

	return opts->placement.parse(opts->backend, opts->device, opts->memory_limit);
}

/**
 * @brief Opens the input and counts its rows.
 * @return The number of rows, or -1 with pending error.
 * @exception OSError if the file cannot be opened.
 * @exception ValueError if it does not hold 1 to max_rows complete rows.
 */

static ssize_t open_input(const char *path, size_t row_bytes, FILE **file)
{
	struct stat st;
	size_t size;

	*file = fopen(path, "rb");
	if (!*file)
		return SP_RAISE_INT(&OSError, "cannot open the residual streams");
	if (fstat(fileno(*file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0)
		return SP_RAISE_INT(&ValueError, "the residual streams are not a regular file");

	size = static_cast<size_t>(st.st_size);
	if (size % row_bytes || size / row_bytes > max_rows)
		return SP_RAISE_INT(&ValueError, "the input must hold 1 to %zu rows of %zu bytes", max_rows,
				    row_bytes);

	return static_cast<ssize_t>(size / row_bytes);
}

/**
 * @brief Computes the rows one after the other, with one row of streams and logits in memory.
 * @return 0, or -1 with pending error.
 */

static int run_rows(const OutputHead &head, const Options &opts, FILE *input, size_t rows, int fd)
{
	floats x(static_cast<size_t>(head.hidden * head.streams)), logits;
	size_t row;

	for (row = 0; row < rows; row++) {
		if (fread(x.data(), sizeof(float), x.size(), input) != x.size())
			return SP_RAISE_INT(&OSError, "cannot read row %zu", row);
		if (head.run(x, opts.threads, NULL, &logits) < 0 ||
		    sp_fd_write_all(fd, logits.data(), logits.size() * sizeof(float)) < 0)
			return -1;
	}

	return sp_fd_fsync(fd);
}

/**
 * @brief Writes the logits as a new file of mode 0600, which appears only when complete.
 * @return 0, or -1 with pending error; the final name is then not created.
 * @exception OSError if the output exists or cannot be written.
 */

static int publish(const OutputHead &head, const Options &opts, FILE *input, size_t rows)
{
	const char *dir = sp_path_dirname(opts.output);
	char *temporary;
	int fd, rc;

	fd = sp_fs_mkstemp(".snr-head-", NULL, *dir ? dir : ".", &temporary);
	if (fd < 0)
		return -1;

	rc = run_rows(head, opts, input, rows, fd);
	if (sp_fd_close(fd) < 0)
		rc = -1;

	/* Unlike rename(), link() refuses an existing name. */

	if (!rc && link(temporary, opts.output)) {
		sp_raise_errno(errno, opts.output);
		rc = -1;
	}

	unlink(temporary);

	return rc;
}

/** @brief Loads the weights, then runs the file. @return 0, or -1 with pending error. */

static int verify(const Options &opts, OutputHead *head, FILE **input)
{
	struct stat st;
	ssize_t rows;

	/* Fail before the weights are read: link() is what prevents overwriting. */

	if (!lstat(opts.output, &st) || errno != ENOENT)
		return SP_RAISE_INT(&OSError, "the output exists or its path is not usable");

	if (OutputHead::create(head, opts.package, opts.embedding) < 0)
		return -1;
	rows = open_input(opts.input, static_cast<size_t>(head->hidden * head->streams) * sizeof(float),
			  input);
	if (rows < 0 || head->place(opts.placement) < 0)
		return -1;

	const auto start = std::chrono::steady_clock::now();

	if (publish(*head, opts, *input, static_cast<size_t>(rows)) < 0)
		return -1;

	const std::chrono::duration<double, std::milli> elapsed =
		std::chrono::steady_clock::now() - start;

	fprintf(stderr, "SNR head: rows=%zd vocabulary=%lld tied=%d projection=%s threads=%d "
		"total_ms=%.3f backend=%s device_bytes=%zu\n", rows,
		static_cast<long long>(head->vocabulary), head->tied,
		ggml_type_name(head->projection_type()), opts.threads, elapsed.count(),
		opts.placement.cuda ? "cuda" : "cpu", head->device_bytes());

	return 0;
}

SP_PROGRAM int main(int argc, char **argv)
{
	Options opts;
	OutputHead head = {};
	FILE *input = NULL;
	int rc;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-head-verify --head-package GGUF [--client-package GGUF] --input-f32 FILE "
		       "--output-f32 FILE [--threads 1..%d]\n"
		       "    [--backend cpu|cuda [--device 0..%u] [--memory-limit MIB]]\n"
		       "The client package is required only if the model ties its output.\n"
		       "--backend cuda: the output projection runs on a local device, the rest on the CPU.\n",
		       snr::head::max_threads, snr::head::max_device);
		return 0;
	}

	rc = parse_options(argc, argv, &opts);
	if (!rc)
		rc = verify(opts, &head, &input);

	if (input)
		fclose(input);
	head.close();
	if (rc < 0)
		fprintf(stderr, "SNR head: %s\n", sp_err_format());

	return rc < 0 ? 1 : 0;
}
