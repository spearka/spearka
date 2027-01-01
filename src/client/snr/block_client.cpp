/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Qwen4exp block 0 on local rows: hyper-connections here, attention and MoE on the worker.
 * The chain adds the PLE, computed here from the fixture tokens, then the next blocks on
 * the same connection.
 */

#include <client/snr/model.h>
#include <common/snr/block.h>
#include <common/snr/ffn.h>
#include <common/snr/ple_fixture.h>
#include <common/sp_app.h>
#include <common/sp_fs.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <vector>

namespace snr::block {

typedef std::vector<float> floats;

constexpr size_t max_rows = 4096;

/* Without an explicit prefix, the chain is block 0, the PLE that starts block 1, then block 1. */

constexpr uint32_t chain_blocks = 2;

/* The options that name the HC package of a block after block 0. */

constexpr size_t named_blocks = 3;

static const char *const named_options[named_blocks] = {
	"--block1-hc-package", "--block2-hc-package", "--block3-hc-package"
};

/**
 * @brief Parsed client options.
 *
 * The HC packages are in block order, and the mode has as many blocks. The named ones join
 * them at the end of the parsing.
 */

struct Options {
	Packages packages;
	const char *named[named_blocks] = {};
	const char *input = NULL;
	const char *output = NULL;
	const char *worker_backend = NULL;
	Mode mode;
	bool stdio = false;
};

/** @brief Durations outside the rows, in milliseconds. */

struct Setup {
	double load;
	double hello;
	double close;
	double save;
};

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

/**
 * @brief Adds the named HC packages to the list of the repeated option.
 *
 * The two forms do not mix: the block of a package would not be obvious.
 *
 * @return 0, or -1 with pending ValueError.
 */

static int block_packages(Options *opts)
{
	size_t i, count = 0;

	for (const char *path : opts->named)
		count += path != NULL;
	if (!count)
		return 0;
	if (opts->packages.hc.size() != 1)
		return SP_RAISE_INT(&ValueError, "repeat --hc-package for every block, or give it once and "
				    "name the packages of the next blocks");

	for (i = 0; i < count; i++) {
		if (!opts->named[i])
			return SP_RAISE_INT(&ValueError, "%s is missing before a later block",
					    named_options[i]);
		opts->packages.hc.push_back(opts->named[i]);
	}

	return 0;
}

/**
 * @brief Selects the protocol version, and checks that each block has its package.
 *
 * Without an explicit prefix, the packages select version 1 or 2, as they did before
 * version 3.
 *
 * @param blocks   Value of --blocks, or NULL.
 * @param context  Value of --context, or NULL.
 * @return 0, or -1 with pending ValueError.
 */

static int block_mode(const char *blocks, const char *context, Options *opts)
{
	if (block_packages(opts) < 0)
		return -1;
	if ((opts->packages.hc.size() > ple_layer) != (opts->packages.ple != NULL))
		return SP_RAISE_INT(&ValueError, "the HC package of block %u and --ple-package go together",
				    ple_layer);
	if (!blocks != !context)
		return SP_RAISE_INT(&ValueError, "--blocks and --context go together");

	if (blocks) {
		opts->mode.version = prefix_version;
		if (ffn::FfnProtocol::number(blocks, 1, main_blocks, &opts->mode.blocks) < 0 ||
		    ffn::FfnProtocol::number(context, 1, max_context, &opts->mode.context) < 0)
			return -1;
	} else if (opts->packages.ple) {
		opts->mode = {chain_version, chain_blocks};
	}

	/* The metadata of each package then tells whether it is at the right place. */

	if (opts->packages.hc.size() != opts->mode.blocks)
		return SP_RAISE_INT(&ValueError, "the number of HC packages, %zu, does not match the %u "
				    "blocks to run", opts->packages.hc.size(), opts->mode.blocks);

	return 0;
}

/**
 * @brief Gives the place of the value of an option, or NULL if the option is unknown.
 *
 * Each --hc-package has a new place. The place is valid until the next call.
 */

static const char **block_value(const char *name, const char **blocks, const char **context,
				Options *opts)
{
	size_t i;

	if (!strcmp(name, "--hc-package"))
		return &opts->packages.hc.emplace_back(nullptr);
	for (i = 0; i < named_blocks; i++)
		if (!strcmp(name, named_options[i]))
			return &opts->named[i];

	if (!strcmp(name, "--input-f32"))
		return &opts->input;
	if (!strcmp(name, "--output-f32"))
		return &opts->output;
	if (!strcmp(name, "--ple-package"))
		return &opts->packages.ple;
	if (!strcmp(name, "--worker-backend"))
		return &opts->worker_backend;
	if (!strcmp(name, "--blocks"))
		return blocks;
	if (!strcmp(name, "--context"))
		return context;

	return NULL;
}

/** @brief Parses the arguments. @exception ValueError on invalid options. */

static int block_options(int argc, char **argv, Options *opts)
{
	const char *blocks = NULL, *context = NULL;
	const char **value;
	int i;

	for (i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--stdio")) {
			opts->stdio = true;
			continue;
		}

		value = block_value(argv[i], &blocks, &context, opts);
		if (!value)
			return SP_RAISE_INT(&ValueError, "invalid client option");
		if (*value)
			return SP_RAISE_INT(&ValueError, "repeated client option: %s", argv[i]);

		if (++i >= argc)
			return SP_RAISE_INT(&ValueError, "missing client option value");
		*value = argv[i];
	}
	if (!opts->stdio || opts->packages.hc.empty() || !opts->input || !opts->output)
		return SP_RAISE_INT(&ValueError, "--stdio, --hc-package, --input-f32 and --output-f32 "
				    "are required");

	return block_mode(blocks, context, opts);
}

/**
 * @brief Checks the local files, runs every row, then publishes the result.
 * @return 0, or -1 with pending error and no output file.
 */

static int block_run(const Options &opts, ModelRunner *runner)
{
	const bool chain = opts.packages.ple != NULL;
	floats rows, row, residual;
	Setup setup;
	struct stat st;
	uint32_t backend;
	uint64_t setup_sent, setup_received;
	size_t i, count;
	double mark;
	int out;

	mark = now_ms();

	/* Early refusal only: link() is what prevents overwriting. */

	if (!lstat(opts.output, &st) || errno != ENOENT)
		return SP_RAISE_INT(&OSError, "the output exists or its path is not usable");
	if (block_load(opts.input, &rows) < 0)
		return -1;

	/* The PLE pairs each row with a token of the fixture. */

	count = rows.size() / hidden;
	if (chain && count != ple_fixture::count)
		return SP_RAISE_INT(&ValueError, "the chain needs one row for each of the %zu fixture tokens",
				    ple_fixture::count);
	if (opts.mode.context && count > opts.mode.context)
		return SP_RAISE_INT(&ValueError, "%zu rows exceed the context of %u tokens", count,
				    opts.mode.context);
	if (runner->create(opts.packages) < 0)
		return -1;
	if (chain && runner->ple_eos() != ple_fixture::eos)
		return SP_RAISE_INT(&ValueError, "the EOS token of the package is not that of the fixture");
	setup.load = now_ms() - mark;

	out = claim_stdout();
	if (out < 0)
		return -1;

	BlockClient client(STDIN_FILENO, out, opts.mode);

	mark = now_ms();
	if (hello_backend(&client, opts.worker_backend, &backend) < 0)
		return -1;
	setup.hello = now_ms() - mark;
	setup_sent = client.sent;
	setup_received = client.received;

	residual.reserve(count * residual_values);
	for (i = 0; i < count; i++) {
		row.assign(rows.data() + i * hidden, rows.data() + (i + 1) * hidden);

		/* Block 0 alone may have more rows than the fixture has tokens, and uses none. */

		if (runner->run(&client, static_cast<uint32_t>(i), chain ? ple_fixture::tokens[i] : 0, row,
				&residual) < 0)
			return -1;
	}

	mark = now_ms();
	if (client.finish() < 0)
		return -1;
	setup.close = now_ms() - mark;

	mark = now_ms();
	if (block_save(opts.output, residual) < 0)
		return -1;
	setup.save = now_ms() - mark;

	fprintf(stderr, "SNBK setup load_ms=%.6g hello_ms=%.6g close_ms=%.6g save_ms=%.6g "
		"sent_bytes=%" PRIu64 " received_bytes=%" PRIu64 "\n", setup.load, setup.hello,
		setup.close, setup.save, setup_sent, setup_received);
	runner->report();
	fprintf(stderr, "SNBK rows=%zu backend=%s sent_bytes=%" PRIu64 " received_bytes=%" PRIu64
		"\n", count, backend_name(backend), client.sent - setup_sent,
		client.received - setup_received);

	return 0;
}

}

/** @brief Runs the laptop side of block 0, or of the chain of the first blocks. */

SP_PROGRAM int main(int argc, char **argv)
{
	snr::block::Options opts;
	snr::block::ModelRunner runner;
	int rc;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-block-client --stdio --hc-package FILE --input-f32 FILE "
		       "--output-f32 FILE [--block1-hc-package FILE --ple-package FILE]\n"
		       "    [--blocks 1..%u --context 1..%u [--block2-hc-package FILE "
		       "[--block3-hc-package FILE]]]\n"
		       "    [--worker-backend cpu|cuda|auto]\n"
		       "Instead of the --blockN-hc-package options, --hc-package may be repeated, once "
		       "for each block, in order.\n"
		       "The client stops if the worker does not run on --worker-backend (default: cpu).\n",
		       snr::block::main_blocks, snr::block::max_context);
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
