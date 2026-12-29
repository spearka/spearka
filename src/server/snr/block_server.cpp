/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Worker of the first Qwen4exp blocks: one SNBK connection, one sequence, standard streams. */

#include <common/snr/block.h>
#include <common/snr/ffn.h>
#include <common/sp_app.h>
#include <server/snr/block_plan.h>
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
			 const std::vector<std::string> &paths, uint32_t layer, uint32_t context);

public:
	/**
	 * @brief Loads the stages and starts the sequence. Call close() even on failure.
	 *
	 * @param plan     Blocks to load, from block 0, and the attention of each.
	 * @param context  Size of the attention caches, in tokens.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the model does not match the protocol or the plan.
	 * @exception OSError if a shard cannot be read.
	 * @exception RuntimeError if GGML cannot allocate the weights or a cache.
	 */

	int create(ggml_backend_t backend, const std::vector<std::string> &paths,
		   const BlockPlan &plan, uint32_t context);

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
 * The plan gives the kind of the block in cached. Each loader also refuses a block of the
 * other kind.
 *
 * @return 0, or -1 with pending error. The errors are those of create().
 */

int BlockWorker::create_mixer(BlockStages *block, ggml_backend_t backend,
			      const std::vector<std::string> &paths, uint32_t layer,
			      uint32_t context)
{
	if (block->cached) {
		if (attention::Stage::create(&block->full, backend, paths, layer) < 0)
			return -1;

		return block->full.open(&block->cache, context);
	}

	if (linear::RecurrentStage::create(&block->mixer, backend, paths, layer) < 0)
		return -1;
	block->mixer.reset(&block->state);

	return 0;
}

int BlockWorker::create(ggml_backend_t backend, const std::vector<std::string> &paths,
			const BlockPlan &plan, uint32_t context)
{
	uint32_t layer;
	int64_t width;

	for (layer = 0; layer < plan.full.size(); layer++) {
		BlockStages &block = blocks.emplace_back();

		block.cached = plan.full[layer];
		if (create_mixer(&block, backend, paths, layer, context) < 0 ||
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

/* Largest value of --memory-limit, in MiB: 16 TiB. */

constexpr unsigned max_memory_limit = 16 * 1024 * 1024;

/** @brief Parsed worker options. The memory limit is in MiB, and 0 means none. */

struct Options {
	unsigned threads = 2;
	unsigned memory_limit = 0;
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
		} else if (!strcmp(key, "--memory-limit")) {
			if (ffn::FfnProtocol::number(value, 1, max_memory_limit, &opts->memory_limit) < 0)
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

/**
 * @brief Reads the plan of the blocks, prints it and checks its memory.
 * @return 0, or -1 with pending error. The errors are those of BlockPlan.
 */

static int block_prepare(const Options &opts, BlockPlan *plan)
{
	size_t full = 0;

	if (BlockPlan::create(plan, opts.paths, opts.mode) < 0)
		return -1;

	for (bool cached : plan->full)
		full += cached;
	fprintf(stderr, "SNBK plan blocks=%zu linear=%zu full=%zu weights_bytes=%llu "
		"states_bytes=%llu total_bytes=%llu\n", plan->full.size(), plan->full.size() - full, full,
		static_cast<unsigned long long>(plan->weights),
		static_cast<unsigned long long>(plan->states),
		static_cast<unsigned long long>(plan->total()));

	return plan->check_memory(opts.memory_limit, !opts.cuda);
}

/** @brief Loads the model, then serves the connection. @return 0, or -1 with pending error. */

static int block_run(const Options &opts, int out)
{
	ggml_backend_t backend;
	BlockPlan plan;
	BlockWorker worker;
	int rc;

	/* A run that cannot succeed must not take the memory of the host first. */

	if (block_prepare(opts, &plan) < 0)
		return -1;

	backend = block_backend(opts);
	if (!backend)
		return -1;

	rc = worker.create(backend, opts.paths, plan, opts.mode.context);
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
		       "[--device N] [--threads N] [--memory-limit MIB]\n");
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
