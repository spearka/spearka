/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Qwen4exp block 0 on local rows: hyper-connections here, attention and MoE on the worker.
 * The chain adds the PLE, computed here from the fixture tokens, then the next blocks on
 * the same connection.
 */

#include <client/snr/hc.h>
#include <client/snr/ple.h>
#include <common/snr/block.h>
#include <common/snr/ffn.h>
#include <common/snr/ple_fixture.h>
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
#include <string>
#include <vector>

namespace snr::block {

typedef std::vector<float> floats;

constexpr size_t max_rows = 4096;
constexpr size_t streams = 4;
constexpr size_t residual_values = hidden * streams;

/*
 * The worker reads about 1 GB of weights per block before it answers the hello. If it
 * stops, the stream ends and the client does not wait.
 */

constexpr unsigned setup_seconds = 1800;

/* Without an explicit prefix, the chain is block 0, the PLE that starts block 1, then block 1. */

constexpr uint32_t chain_blocks = 2;
constexpr uint32_t ple_layer = 1;

/** @brief The measured steps of a block. The two cuts include the network and the worker. */

enum Step {
	STEP_ATTN_PRE,
	STEP_ATTENTION,
	STEP_ATTN_POST,
	STEP_FFN_PRE,
	STEP_MOE,
	STEP_FFN_POST,
	STEP_COUNT
};

static const char *const step_names[STEP_COUNT] = {
	"hc_attn_pre", "attention_cut", "hc_attn_post", "hc_ffn_pre", "moe_cut", "hc_ffn_post"
};

/* The options that name the HC package of a block after block 0. */

constexpr size_t named_blocks = 3;

static const char *const named_options[named_blocks] = {
	"--block1-hc-package", "--block2-hc-package", "--block3-hc-package"
};

/**
 * @brief Parsed client options.
 *
 * The packages are in block order, and the mode has as many blocks. The named ones join
 * them at the end of the parsing.
 */

struct Options {
	std::vector<const char *> packages;
	const char *named[named_blocks] = {};
	const char *input = NULL;
	const char *output = NULL;
	const char *ple_package = NULL;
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

static double block_now(void)
{
	const std::chrono::duration<double, std::milli> time =
		std::chrono::steady_clock::now().time_since_epoch();

	return time.count();
}

/** @brief Records the time since the mark and moves the mark. */

static void block_lap(std::vector<double> *timings, double *mark)
{
	const double now = block_now();

	timings->push_back(now - *mark);
	*mark = now;
}

/** @brief Prints the median, the 95th percentile and the sum of a step, and sorts its values. */

static void block_report(const char *prefix, const char *name, std::vector<double> *values)
{
	const size_t count = values->size();
	double total = 0;

	for (double value : *values)
		total += value;

	std::sort(values->begin(), values->end());
	fprintf(stderr, "SNBK step=%s%s p50_ms=%.6g p95_ms=%.6g total_ms=%.6g\n", prefix, name,
		(*values)[count / 2], (*values)[(95 * count + 99) / 100 - 1], total);
}

/** @brief The local half of one block, with the duration of each step. */

class BlockRunner
{
	hc::HyperConnection attn = {};
	hc::HyperConnection ffn = {};
	std::vector<double> timings[STEP_COUNT];
	uint32_t layer = 0;

public:
	/**
	 * @brief Loads both hyper-connection modules. Call close() even on failure.
	 *
	 * @param index  Block that the package must hold, from 0.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the package does not match the protocol.
	 * @exception OSError if the package cannot be opened.
	 */

	int create(const char *package, uint32_t index);

	/** @brief Releases the weights. */

	void close(void);

	/** @brief Makes the residual streams of an input row. @return 0, or -1 with pending error. */

	int init(const floats &row, floats *initial) const;

	/**
	 * @brief Runs one token through the block.
	 *
	 * @param client    Connection; its worker keeps the recurrent state.
	 * @param position  Position of the token, from 0.
	 * @param initial   Residual streams before the block.
	 * @param last      Receives those after the block, stream after stream.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a value or an answer is invalid.
	 * @exception RuntimeError if GGML fails.
	 * @exception OSError if the transport fails.
	 */

	int run(BlockClient *client, uint32_t position, const floats &initial, floats *last);

	/** @brief Prints the durations of the steps, each name after a prefix. */

	void report(const char *prefix);
};

int BlockRunner::create(const char *package, uint32_t index)
{
	layer = index;
	if (hc::HyperConnection::create(&attn, package, "attn", layer) < 0 ||
	    hc::HyperConnection::create(&ffn, package, "ffn", layer) < 0)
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

int BlockRunner::init(const floats &row, floats *initial) const
{
	return attn.init(row, initial);
}

int BlockRunner::run(BlockClient *client, uint32_t position, const floats &initial, floats *last)
{
	floats middle, mixed, inject, result;
	double mark = block_now();

	if (attn.pre(initial, &mixed, &inject) < 0)
		return -1;
	block_lap(&timings[STEP_ATTN_PRE], &mark);

	if (client->exchange(attention_op, layer, position, mixed, &result) < 0)
		return -1;
	block_lap(&timings[STEP_ATTENTION], &mark);

	if (attn.post(initial, result, inject, &middle) < 0)
		return -1;
	block_lap(&timings[STEP_ATTN_POST], &mark);

	if (ffn.pre(middle, &mixed, &inject) < 0)
		return -1;
	block_lap(&timings[STEP_FFN_PRE], &mark);

	if (client->exchange(moe_op, layer, position, mixed, &result) < 0)
		return -1;
	block_lap(&timings[STEP_MOE], &mark);

	if (ffn.post(middle, result, inject, last) < 0)
		return -1;
	block_lap(&timings[STEP_FFN_POST], &mark);

	return 0;
}

void BlockRunner::report(const char *prefix)
{
	size_t step;

	for (step = 0; step < STEP_COUNT; step++)
		block_report(prefix, step_names[step], &timings[step]);
}

/**
 * @brief The local work of one sequence: block 0, then the PLE and the next blocks in the chain.
 *
 * The tokens of the chain are those of the fixture. Only the PLE reads them, here.
 */

class ModelRunner
{
	BlockRunner blocks[main_blocks];
	uint32_t count = 0;
	ple::PleStage memory = {};
	ple::SequenceState history = {};
	std::vector<double> init_times;
	std::vector<double> ple_times;
	std::vector<double> row_times;

public:
	/**
	 * @brief Loads the packages and starts the sequence. Call close() even on failure.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a package does not match the protocol or the fixture.
	 * @exception OSError if a package cannot be opened.
	 */

	int create(const Options &opts);

	/** @brief Releases the weights. */

	void close(void);

	/**
	 * @brief Runs the next row and appends the residual streams after the last block.
	 *
	 * @param position  Position of the row, from 0. In the chain, it also selects the token.
	 * @param row       Input row, hidden values.
	 * @param residual  Receives residual_values more values, stream after stream.
	 * @return 0, or -1 with pending error. The errors are those of BlockRunner::run().
	 */

	int run(BlockClient *client, uint32_t position, const floats &row, floats *residual);

	/** @brief Prints the durations of the steps. */

	void report(void);
};

int ModelRunner::create(const Options &opts)
{
	uint32_t layer;

	count = opts.mode.blocks;
	for (layer = 0; layer < count; layer++)
		if (blocks[layer].create(opts.packages[layer], layer) < 0)
			return -1;
	if (count <= ple_layer)
		return 0;

	if (ple::PleStage::create(&memory, opts.ple_package, ple_layer) < 0)
		return -1;
	if (memory.hidden != static_cast<int64_t>(hidden) ||
	    memory.streams != static_cast<int64_t>(streams))
		return SP_RAISE_INT(&ValueError, "SNBK needs a PLE package of 4 streams of %u values",
				    hidden);
	if (memory.eos_token() != ple_fixture::eos)
		return SP_RAISE_INT(&ValueError, "the EOS token of the package is not that of the fixture");

	memory.reset(&history);

	return 0;
}

void ModelRunner::close(void)
{
	for (BlockRunner &block : blocks)
		block.close();
	memory.close();
}

int ModelRunner::run(BlockClient *client, uint32_t position, const floats &row, floats *residual)
{
	floats current, next;
	double mark = block_now();
	double start = mark;
	uint32_t layer;

	if (blocks[0].init(row, &current) < 0)
		return -1;
	block_lap(&init_times, &mark);

	for (layer = 0; layer < count; layer++) {
		if (layer == ple_layer) {
			mark = block_now();
			if (memory.run({ple_fixture::tokens[position]}, position, current, &history,
				       &next) < 0)
				return -1;
			block_lap(&ple_times, &mark);
			current.swap(next);
		}

		if (blocks[layer].run(client, position, current, &next) < 0)
			return -1;
		current.swap(next);
	}

	if (current.size() != residual_values)
		return SP_RAISE_INT(&ValueError, "unexpected residual size");

	residual->insert(residual->end(), current.begin(), current.end());
	block_lap(&row_times, &start);

	return 0;
}

void ModelRunner::report(void)
{
	uint32_t layer;

	block_report("", "hc_init", &init_times);
	blocks[0].report("");
	if (count > ple_layer)
		block_report("", "ple", &ple_times);
	for (layer = 1; layer < count; layer++)
		blocks[layer].report(("block" + std::to_string(layer) + "_").c_str());
	block_report("", "row_end_to_end", &row_times);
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
	if (opts->packages.size() != 1)
		return SP_RAISE_INT(&ValueError, "repeat --hc-package for every block, or give it once and "
				    "name the packages of the next blocks");

	for (i = 0; i < count; i++) {
		if (!opts->named[i])
			return SP_RAISE_INT(&ValueError, "%s is missing before a later block",
					    named_options[i]);
		opts->packages.push_back(opts->named[i]);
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
	if ((opts->packages.size() > ple_layer) != (opts->ple_package != NULL))
		return SP_RAISE_INT(&ValueError, "the HC package of block %u and --ple-package go together",
				    ple_layer);
	if (!blocks != !context)
		return SP_RAISE_INT(&ValueError, "--blocks and --context go together");

	if (blocks) {
		opts->mode.version = prefix_version;
		if (ffn::FfnProtocol::number(blocks, 1, main_blocks, &opts->mode.blocks) < 0 ||
		    ffn::FfnProtocol::number(context, 1, max_context, &opts->mode.context) < 0)
			return -1;
	} else if (opts->ple_package) {
		opts->mode = {chain_version, chain_blocks};
	}

	/* The metadata of each package then tells whether it is at the right place. */

	if (opts->packages.size() != opts->mode.blocks)
		return SP_RAISE_INT(&ValueError, "the number of HC packages, %zu, does not match the %u "
				    "blocks to run", opts->packages.size(), opts->mode.blocks);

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
		return &opts->packages.emplace_back(nullptr);
	for (i = 0; i < named_blocks; i++)
		if (!strcmp(name, named_options[i]))
			return &opts->named[i];

	if (!strcmp(name, "--input-f32"))
		return &opts->input;
	if (!strcmp(name, "--output-f32"))
		return &opts->output;
	if (!strcmp(name, "--ple-package"))
		return &opts->ple_package;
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
	if (!opts->stdio || opts->packages.empty() || !opts->input || !opts->output)
		return SP_RAISE_INT(&ValueError, "--stdio, --hc-package, --input-f32 and --output-f32 "
				    "are required");

	return block_mode(blocks, context, opts);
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

static int block_run(const Options &opts, ModelRunner *runner)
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
	if (block_load(opts.input, &rows) < 0)
		return -1;

	/* The PLE pairs each row with a token of the fixture. */

	count = rows.size() / hidden;
	if (opts.ple_package && count != ple_fixture::count)
		return SP_RAISE_INT(&ValueError, "the chain needs one row for each of the %zu fixture tokens",
				    ple_fixture::count);
	if (opts.mode.context && count > opts.mode.context)
		return SP_RAISE_INT(&ValueError, "%zu rows exceed the context of %u tokens", count,
				    opts.mode.context);
	if (runner->create(opts) < 0)
		return -1;
	setup.load = block_now() - mark;

	out = block_output();
	if (out < 0)
		return -1;

	BlockClient client(STDIN_FILENO, out, opts.mode);

	mark = block_now();
	if (client.hello(setup_seconds, &backend) < 0)
		return -1;
	setup.hello = block_now() - mark;
	setup_sent = client.sent;
	setup_received = client.received;

	residual.reserve(count * residual_values);
	for (i = 0; i < count; i++) {
		row.assign(rows.data() + i * hidden, rows.data() + (i + 1) * hidden);
		if (runner->run(&client, static_cast<uint32_t>(i), row, &residual) < 0)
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
		       "Instead of the --blockN-hc-package options, --hc-package may be repeated, once "
		       "for each block, in order.\n", snr::block::main_blocks, snr::block::max_context);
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
