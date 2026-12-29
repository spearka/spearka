/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Worker of the first Qwen4exp blocks: one SNBK connection, one sequence, standard streams. */

#include <common/snr/block.h>
#include <common/snr/ffn.h>
#include <common/sp_app.h>
#include <server/snr/full_attn.h>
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
#include <deque>
#include <string>

namespace snr::block {

static_assert(max_context <= attention::max_positions);

/**
 * @brief The two stages of one block and its own state.
 *
 * A linear block uses mixer and state, a full-attention one full and cache.
 */

struct BlockStages {
	linear::RecurrentStage mixer = {};
	linear::RecurrentState state = {};
	attention::Stage full = {};
	attention::Sequence cache;
	bool cached = false;
	moe::Stage mixture = {};
};

/** @brief The stages of the blocks 0 to n - 1, for the sequence of the connection. */

class BlockWorker final : public Stages
{
	/* A cache points to its stage, so the blocks must not move. */

	std::deque<BlockStages> blocks;
	moe::Result scratch;

	int create_mixer(BlockStages *block, ggml_backend_t backend,
			 const std::vector<std::string> &paths, uint32_t layer, const Mode &mode);

public:
	/**
	 * @brief Loads the stages and starts the sequence. Call close() even on failure.
	 *
	 * @param mode  Blocks to load, from block 0, and the size of the attention cache.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the model does not match the protocol, or if a block does
	 *                       not have the attention of the mode or is not a main block.
	 * @exception OSError if a shard cannot be read.
	 * @exception RuntimeError if GGML cannot allocate the weights or the cache.
	 */

	int create(ggml_backend_t backend, const std::vector<std::string> &paths, const Mode &mode);

	/** @brief Releases the states and the weights, not the backend. */

	void close(void);

	int attention(uint32_t layer, const std::vector<float> &row,
		      std::vector<float> *result) override;
	int experts(uint32_t layer, const std::vector<float> &row,
		    std::vector<float> *result) override;
};

/**
 * @brief Loads the token mixer of a block and starts its state.
 *
 * Only version 3 has a full-attention block, because only it bounds the cache. Each
 * loader refuses a block of the other kind.
 *
 * @return 0, or -1 with pending error. The errors are those of create().
 */

int BlockWorker::create_mixer(BlockStages *block, ggml_backend_t backend,
			      const std::vector<std::string> &paths, uint32_t layer, const Mode &mode)
{
	block->cached = mode.version == prefix_version && layer == full_block;
	if (block->cached) {
		if (attention::Stage::create(&block->full, backend, paths, layer) < 0)
			return -1;

		return block->full.open(&block->cache, mode.context);
	}

	if (linear::RecurrentStage::create(&block->mixer, backend, paths, layer) < 0)
		return -1;
	block->mixer.reset(&block->state);

	return 0;
}

int BlockWorker::create(ggml_backend_t backend, const std::vector<std::string> &paths,
			const Mode &mode)
{
	uint32_t layer;
	int64_t width;

	for (layer = 0; layer < mode.blocks; layer++) {
		BlockStages &block = blocks.emplace_back();

		if (create_mixer(&block, backend, paths, layer, mode) < 0 ||
		    moe::Stage::create(&block.mixture, backend, paths, layer) < 0)
			return -1;

		width = block.cached ? block.full.hidden : block.mixer.stage().hidden;
		if (width != hidden || block.mixture.hidden != hidden)
			return SP_RAISE_INT(&ValueError, "SNBK needs a model of hidden size %u", hidden);
	}

	return 0;
}

void BlockWorker::close(void)
{
	for (BlockStages &block : blocks) {
		block.mixture.close();
		block.cache.close();
		block.full.close();
		block.mixer.close();
	}
}

int BlockWorker::attention(uint32_t layer, const std::vector<float> &row,
			   std::vector<float> *result)
{
	BlockStages &block = blocks[layer];

	return block.cached ? block.full.run(row, &block.cache, result) :
			      block.mixer.run(row, &block.state, result);
}

int BlockWorker::experts(uint32_t layer, const std::vector<float> &row,
			 std::vector<float> *result)
{
	if (blocks[layer].mixture.run(row, &scratch) < 0)
		return -1;

	result->swap(scratch.output);

	return 0;
}

/** @brief Parsed worker options. */

struct Options {
	unsigned threads = 2;
	unsigned device = 0;
	bool cuda = false;
	Mode mode;
	std::vector<std::string> paths;
};

/** @brief Parses the worker arguments. @exception ValueError on invalid options. */

static int block_options(int argc, char **argv, Options *opts)
{
	const char *key, *value;
	unsigned blocks = 0, context = 0;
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
		} else if (!strcmp(key, "--blocks")) {
			if (ffn::FfnProtocol::number(value, 1, main_blocks, &blocks) < 0)
				return -1;
		} else if (!strcmp(key, "--context")) {
			if (ffn::FfnProtocol::number(value, 1, max_context, &context) < 0)
				return -1;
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
	if (context && !blocks)
		return SP_RAISE_INT(&ValueError, "--context needs --blocks");
	if (blocks)
		opts->mode = {context ? prefix_version : chain_version, blocks, context};

	return BlockProtocol::check_mode(opts->mode);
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

	rc = worker.create(backend, opts.paths, opts.mode);
	if (!rc) {
		fprintf(stderr, "SNBK ready backend=%s version=%u blocks=%u context=%u\n",
			opts.cuda ? "cuda" : "cpu", opts.mode.version, opts.mode.blocks,
			opts.mode.context);
		rc = BlockProtocol::serve(STDIN_FILENO, out, opts.cuda ? backend_cuda : backend_cpu,
					  &worker, opts.mode);
	}

	worker.close();
	ggml_backend_free(backend);

	return rc;
}

}

/** @brief Runs the worker: version 1, version 2 with --blocks, or 3 with --context too. */

SP_PROGRAM int main(int argc, char **argv)
{
	snr::block::Options opts;
	int out, rc = -1;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-block-server --shard FILE ... [--blocks N [--context N]] [--backend cpu|cuda] "
		       "[--device N] [--threads N]\n");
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
