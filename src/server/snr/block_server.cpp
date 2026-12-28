/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Qwen4exp block-0 worker: one SNBK connection and one sequence on the standard streams. */

#include <common/snr/block.h>
#include <common/snr/ffn.h>
#include <common/sp_app.h>
#include <server/snr/linear_attn.h>
#include <server/snr/moe.h>

#include <ggml-backend.h>
#include <ggml-cpu.h>
#ifdef SNR_CUDA
#include <ggml-cuda.h>
#endif

#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <string>

namespace snr::block {

/** @brief The two stages of block 0 and the recurrent state of the connection. */

class BlockWorker final : public Stages
{
	linear::RecurrentStage mixer = {};
	linear::RecurrentState state = {};
	moe::Stage mixture = {};
	moe::Result scratch;

public:
	/**
	 * @brief Loads both stages and starts the sequence. Call close() even on failure.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the model does not match the protocol.
	 * @exception OSError if a shard cannot be read.
	 * @exception RuntimeError if GGML cannot allocate the weights.
	 */

	int create(ggml_backend_t backend, const std::vector<std::string> &paths);

	/** @brief Releases the weights, not the backend. */

	void close(void);

	int attention(const std::vector<float> &row, std::vector<float> *result) override;
	int experts(const std::vector<float> &row, std::vector<float> *result) override;
};

int BlockWorker::create(ggml_backend_t backend, const std::vector<std::string> &paths)
{
	if (linear::RecurrentStage::create(&mixer, backend, paths) < 0 ||
	    moe::Stage::create(&mixture, backend, paths) < 0)
		return -1;

	if (mixer.stage().hidden != hidden || mixture.hidden != hidden)
		return SP_RAISE_INT(&ValueError, "SNBK needs a model of hidden size %u", hidden);

	mixer.reset(&state);

	return 0;
}

void BlockWorker::close(void)
{
	mixture.close();
	mixer.close();
}

int BlockWorker::attention(const std::vector<float> &row, std::vector<float> *result)
{
	return mixer.run(row, &state, result);
}

int BlockWorker::experts(const std::vector<float> &row, std::vector<float> *result)
{
	if (mixture.run(row, &scratch) < 0)
		return -1;

	result->swap(scratch.output);

	return 0;
}

/** @brief Parsed worker options. */

struct Options {
	unsigned threads = 2;
	unsigned device = 0;
	bool cuda = false;
	std::vector<std::string> paths;
};

/** @brief Parses the worker arguments. @exception ValueError on invalid options. */

static int block_options(int argc, char **argv, Options *opts)
{
	const char *key, *value;
	int i;

	for (i = 1; i < argc; i += 2) {
		key = argv[i];
		if (i + 1 >= argc)
			return SP_RAISE_INT(&ValueError, "missing option value");

		value = argv[i + 1];
		if (!strcmp(key, "--shard")) {
			opts->paths.emplace_back(value);
		} else if (!strcmp(key, "--backend") &&
			   (!strcmp(value, "cpu") || !strcmp(value, "cuda"))) {
			opts->cuda = !strcmp(value, "cuda");
		} else if (!strcmp(key, "--threads")) {
			if (ffn::FfnProtocol::number(value, 1, 32, &opts->threads) < 0)
				return -1;
		} else if (!strcmp(key, "--device")) {
			if (ffn::FfnProtocol::number(value, 0, 63, &opts->device) < 0)
				return -1;
		} else {
			return SP_RAISE_INT(&ValueError, "unknown or invalid block option");
		}
	}
	if (opts->paths.empty())
		return SP_RAISE_INT(&ValueError, "provide the ordered GGUF shards");

	return 0;
}

/**
 * @brief Starts exactly the requested backend, without a fallback.
 * @return The backend, or NULL with pending RuntimeError.
 */

static ggml_backend_t block_backend(const Options &opts)
{
	ggml_backend_t backend = NULL;

	if (opts.cuda) {
#ifdef SNR_CUDA
		if (opts.device < static_cast<unsigned>(ggml_backend_cuda_get_device_count()))
			backend = ggml_backend_cuda_init(static_cast<int>(opts.device));
#endif
	} else {
		backend = ggml_backend_cpu_init();
		if (backend)
			ggml_backend_cpu_set_n_threads(backend, static_cast<int>(opts.threads));
	}
	if (!backend)
		sp_raise(&RuntimeError, "requested backend unavailable");

	return backend;
}

/**
 * @brief Keeps the standard output for the protocol only.
 *
 * A library that prints to stdout would corrupt the frames: its output goes to
 * stderr instead.
 *
 * @return The descriptor of the protocol, or -1 with pending OSError.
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

/** @brief Loads the model, then serves the connection. @return 0, or -1 with pending error. */

static int block_run(const Options &opts, int out)
{
	ggml_backend_t backend;
	BlockWorker worker;
	int rc;

	backend = block_backend(opts);
	if (!backend)
		return -1;

	rc = worker.create(backend, opts.paths);
	if (!rc) {
		fprintf(stderr, "SNBK ready backend=%s\n", opts.cuda ? "cuda" : "cpu");
		rc = BlockProtocol::serve(STDIN_FILENO, out, opts.cuda ? backend_cuda : backend_cpu,
					  &worker);
	}

	worker.close();
	ggml_backend_free(backend);

	return rc;
}

}

/** @brief Runs the block-0 worker. */

SP_PROGRAM int main(int argc, char **argv)
{
	snr::block::Options opts;
	int out, rc = -1;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-block-server --shard FILE ... [--backend cpu|cuda] [--device N] "
		       "[--threads N]\n");
		return 0;
	}

	out = snr::block::block_output();
	if (out >= 0) {
		if (!snr::block::block_options(argc, argv, &opts))
			rc = snr::block::block_run(opts, out);
		close(out);
	}
	if (rc < 0) {
		fprintf(stderr, "SNR: %s\n", sp_err_format());
		return 1;
	}

	return 0;
}
