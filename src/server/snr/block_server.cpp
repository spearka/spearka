/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Worker of the first Qwen4exp blocks: one SNBK connection, one sequence, standard streams. */

#include <common/snr/block.h>
#include <client/snr/hc.h>
#include <common/snr/ffn.h>
#include <common/sp_app.h>
#include <server/snr/block_plan.h>
#include <server/snr/device_preflight.h>
#include <server/snr/full_attn.h>
#include <server/snr/linear_attn.h>
#include <server/snr/moe.h>

#include <ggml-backend.h>
#include <ggml-cpu.h>
#ifdef SNR_CUDA
#include <ggml-cuda.h>
#endif

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <new>
#include <string>

namespace snr::block {

static_assert(max_persistent_context <= attention::max_positions);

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
	hc::HyperConnection attn_hc = {}, ffn_hc = {};
};

/** @brief One block's checkpoint: recurrent history or exact attention cache. */
struct BlockCheckpoint {
	linear::RecurrentState linear;
	attention::Snapshot full;
};

/* Host-memory budget for the private checkpoint slots. */
constexpr size_t grouped_hc_budget = size_t{1024} * 1024 * 1024;

constexpr size_t checkpoint_budget = size_t{1024} * 1024 * 1024;

/** @brief The stages of the blocks 0 to n - 1, for the sequence of the connection. */

class BlockWorker final : public Stages
{
	/* A cache points to its stage, so the blocks must not move. */

	std::deque<BlockStages> blocks;
	std::array<std::vector<BlockCheckpoint>, rolling_slot + 1> saved;
	std::array<size_t, rolling_slot + 1> saved_bytes = {};
	moe::Result scratch;
	bool device_graphs = false;
	bool vector_prefill = false;
	std::array<double, 5> prefill_ms = {};
	size_t prefill_batches = 0;
	uint32_t first_layer = 0;
	uint32_t trial_position = 0;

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
		   const BlockPlan &plan, uint32_t context, const std::string &hc_dir, bool first_on_client, bool vectorized, bool speculative);

	/** @brief Releases the states and the weights, not the backend. */

	void close(void);

	int attention(uint32_t layer, const std::vector<float> &row,
		      std::vector<float> *result) override;
	int experts(uint32_t layer, const std::vector<float> &row,
		    std::vector<float> *result) override;
	int checkpoint(uint32_t slot, uint32_t position) override;
	int grouped(const std::vector<std::vector<float>> &rows,
		    std::vector<std::vector<float>> *results) override;
	int restore(uint32_t slot, uint32_t position) override;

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
	if (!ggml_backend_is_cpu(backend) && block->mixer.enable_device_state() < 0)
		return -1;
	block->mixer.reset(&block->state);

	return 0;
}

int BlockWorker::create(ggml_backend_t backend, const std::vector<std::string> &paths,
			const BlockPlan &plan, uint32_t context, const std::string &hc_dir, bool first_on_client, bool vectorized, bool speculative)
{
	uint32_t layer;
	int64_t width;
	/* The resident reusable graphs share a bounded part of the CUDA working reserve. */
	size_t device_graph_budget = static_cast<size_t>(256 * mebibyte);
	size_t hc_remaining = grouped_hc_budget;
	const bool cuda = !ggml_backend_is_cpu(backend);
	device_graphs = cuda;
	vector_prefill = cuda && vectorized;
	first_layer = first_on_client ? 1 : 0;

	for (layer = 0; layer < plan.full.size(); layer++) {
		BlockStages &block = blocks.emplace_back();

		if (layer < first_layer)
			continue;
		block.cached = plan.full[layer];
		if (create_mixer(&block, backend, paths, layer, context) < 0 ||
		    moe::Stage::create(&block.mixture, backend, paths, layer) < 0)
			return -1;

		if (cuda && block.mixture.enable_device_graph(&device_graph_budget) < 0)
			return -1;
		if (layer && !hc_dir.empty()) {
			const std::string package = hc_dir + "/" + std::to_string(layer) + ".gguf";
			if (hc::HyperConnection::create(&block.attn_hc, package.c_str(), "attn", layer) < 0 ||
			    hc::HyperConnection::create(&block.ffn_hc, package.c_str(), "ffn", layer) < 0)
				return -1;
			if (block.attn_hc.hidden != hidden || block.attn_hc.streams != grouped_streams ||
			    block.ffn_hc.hidden != hidden || block.ffn_hc.streams != grouped_streams)
				return SP_RAISE_INT(&ValueError, "invalid grouped HC shape");
			if (cuda && (block.attn_hc.place(backend, &hc_remaining) < 0 ||
			    block.ffn_hc.place(backend, &hc_remaining) < 0))
				return -1;
		}
		if (cuda && !block.cached) {
			const auto mix = block.attn_hc.device_mix();
			if (block.mixer.enable_device_graph(&device_graph_budget, mix.input, mix.mixed, mix.scatter, speculative) < 0)
				return -1;
		}
		width = block.cached ? block.full.hidden : block.mixer.stage().hidden;
		if (width != hidden || block.mixture.hidden != hidden)
			return SP_RAISE_INT(&ValueError, "SNBK needs a model of hidden size %u", hidden);
	}

	if (cuda)
		fprintf(stderr, "SNBK reusable_device_graph_bytes=%zu\n", static_cast<size_t>(256 * mebibyte) - device_graph_budget);
	return 0;
}

void BlockWorker::close(void)
{
	if (prefill_batches)
		fprintf(stderr, "SNBK vector_batches=%zu attn_hc_ms=%.6g attention_ms=%.6g ffn_hc_ms=%.6g moe_ms=%.6g residual_ms=%.6g\n",
			prefill_batches, prefill_ms[0], prefill_ms[1], prefill_ms[2], prefill_ms[3], prefill_ms[4]);
	for (BlockStages &block : blocks) {
		block.mixer.close();
		block.attn_hc.close();
		block.ffn_hc.close();
		block.mixture.close();
		block.cache.close();
		block.full.close();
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
	if (device_graphs)
		return blocks[layer].mixture.run_output(row, result);
	if (blocks[layer].mixture.run(row, &scratch) < 0)
		return -1;

	result->swap(scratch.output);

	return 0;
}

int BlockWorker::grouped(const std::vector<std::vector<float>> &rows,
                         std::vector<std::vector<float>> *results)
{
	if (blocks.size() != main_blocks || rows.empty())
		return SP_RAISE_INT(&ValueError, "invalid grouped worker state");
	*results = rows;
	if (vector_prefill && rows.size() > 1)
		prefill_batches++;
	for (uint32_t layer = 1; layer < blocks.size(); layer++) {
		BlockStages &block = blocks[layer];
		if (vector_prefill && results->size() > 1) {
			/* All stages consume token-major rows. Only full attention needs
			 * to limit its span further as the causal mask grows. */
			auto mark = std::chrono::steady_clock::now();
			auto lap = [&](size_t phase) {
				const auto now = std::chrono::steady_clock::now();
				prefill_ms[phase] += std::chrono::duration<double, std::milli>(now - mark).count();
				mark = now;
			};
			const size_t count = results->size();
			const size_t grouped_values = static_cast<size_t>(hidden) * grouped_streams;
			std::vector<float> residual, mixed, inject, attended, middle, projected, final;
			residual.reserve(count * grouped_values);
			for (const auto &row : *results)
				residual.insert(residual.end(), row.begin(), row.end());
			if (block.attn_hc.pre(residual, &mixed, &inject) < 0)
				return -1;
			lap(0);
			if (block.cached) {
				/* Bound the size of a mask to ~16M cells regardless of context.
				 * A single row retains the already qualified decode path. */
				const size_t limit = 16 * 1024 * 1024 / (static_cast<size_t>(block.cache.tokens) + count + 256);
				const size_t chunk = std::max<size_t>(1, std::min(count, limit));
				attended.reserve(count * hidden);
				for (size_t i = 0; i < count; i += chunk) {
					const size_t end = std::min(count, i + chunk);
					const std::vector<float> span(mixed.begin() + i * hidden, mixed.begin() + end * hidden);
					std::vector<float> output;
					if (attention(layer, span, &output) < 0)
						return -1;
					attended.insert(attended.end(), output.begin(), output.end());
				}
			} else if (attention(layer, mixed, &attended) < 0) {
				return -1;
			}
			lap(1);
			if (block.attn_hc.post(residual, attended, inject, &middle) < 0 ||
			    block.ffn_hc.pre(middle, &mixed, &inject) < 0)
				return -1;
			lap(2);
			if (experts(layer, mixed, &projected) < 0)
				return -1;
			lap(3);
			if (block.ffn_hc.post(middle, projected, inject, &final) < 0)
				return -1;
			if (final.size() != count * grouped_values)
				return SP_RAISE_INT(&RuntimeError, "invalid batched residual output");
			for (size_t i = 0; i < count; i++)
				(*results)[i].assign(final.begin() + i * grouped_values, final.begin() + (i + 1) * grouped_values);
			lap(4);
			continue;
		}
		for (auto &row : *results) {
			std::vector<float> mixed, inject, result, middle;
			if (device_graphs && !block.cached) {
				if (block.mixer.run_mixed(row, &block.state, &inject, &result) < 0)
					return -1;
			} else if (block.attn_hc.pre(row, &mixed, &inject) < 0 ||
				   attention(layer, mixed, &result) < 0) {
				return -1;
			}
			if (block.attn_hc.post(row, result, inject, &middle) < 0 ||
			    block.ffn_hc.pre(middle, &mixed, &inject) < 0 ||
			    experts(layer, mixed, &result) < 0 ||
			    block.ffn_hc.post(middle, result, inject, &row) < 0)
				return -1;
		}
	}
	return 0;
}

int BlockWorker::checkpoint(uint32_t slot, uint32_t position)
{
	size_t bytes = 0, others = 0;
	if (!slot || slot > rolling_slot)
		return SP_RAISE_INT(&ValueError, "invalid checkpoint slot");
	for (size_t index = first_layer; index < blocks.size(); index++) {
		const BlockStages &block = blocks[index];
		if (block.cached) {
			if (block.cache.tokens != position)
				return SP_RAISE_INT(&ValueError, "misaligned full-attention state");
			if (slot <= checkpoint_slots)
				bytes += block.full.snapshot_bytes(block.cache);
		} else {
			if (block.state.input.tokens != position)
				return SP_RAISE_INT(&ValueError, "misaligned recurrent state");
			bytes += sizeof(float) * (block.state.input.history.size() + block.state.delta.size());
		}
	}
	if (slot == trial_slot && device_graphs) {
		/* Attention only appends to the cache. Save recurrent tensors on
		 * device within the reusable graph budget, without a host snapshot. */
		for (size_t i = first_layer; i < blocks.size(); i++)
			if (!blocks[i].cached && blocks[i].mixer.copy_trial(false) < 0)
				return -1;
		trial_position = position;
		return 0;
	}
	for (uint32_t i = 1; i <= rolling_slot; i++)
		if (i != slot)
			others += saved_bytes[i];
	if (bytes > checkpoint_budget - others)
		return SP_RAISE_INT(&MemoryError, "SNR checkpoint memory budget exceeded");
	try {
		/* Release the old allocation first so replacement never exceeds the budget. */
		std::vector<BlockCheckpoint>().swap(saved[slot]);
		saved_bytes[slot] = 0;
		saved[slot].resize(blocks.size());
		for (size_t i = first_layer; i < blocks.size(); i++) {
			const BlockStages &block = blocks[i];
			BlockCheckpoint &state = saved[slot][i];
			if (block.cached) {
				/* Trial and rolling slots are valid only on this live branch. */
				if (slot > checkpoint_slots)
					state.full.tokens = position;
				else if (block.full.save(block.cache, &state.full) < 0)
					return -1;
			} else {
				if (block.mixer.save(block.state, &state.linear) < 0)
					return -1;
			}
		}
		saved_bytes[slot] = bytes;
	} catch (const std::bad_alloc &) {
		return SP_RAISE_INT(&MemoryError, "cannot allocate SNR checkpoint");
	}
	return 0;
}

int BlockWorker::restore(uint32_t slot, uint32_t position)
{
	if (slot == trial_slot && device_graphs) {
		if (!position || trial_position != position)
			return SP_RAISE_INT(&ValueError, "invalid device trial position");
		for (size_t i = first_layer; i < blocks.size(); i++) {
			BlockStages &block = blocks[i];
			if (block.cached) {
				if (block.full.truncate(&block.cache, position) < 0)
					return -1;
			} else {
				if (block.mixer.copy_trial(true) < 0)
					return -1;
				block.state.input.tokens = position;
			}
		}
		trial_position = 0;
		return 0;
	}
	if (slot > rolling_slot || (slot && saved[slot].size() != blocks.size()) ||
	    (!slot && position))
		return SP_RAISE_INT(&ValueError, "invalid checkpoint restore");
	for (size_t i = first_layer; i < blocks.size(); i++) {
		BlockStages &block = blocks[i];
		if (block.cached) {
			const attention::Snapshot empty;
			const auto &state = slot ? saved[slot][i].full : empty;
			if (state.tokens != position)
				return SP_RAISE_INT(&ValueError, "invalid attention checkpoint position");
			if ((slot > checkpoint_slots ? block.full.truncate(&block.cache, position) :
			     block.full.restore(&block.cache, state)) < 0)
				return -1;
		} else if (slot) {
			if (saved[slot][i].linear.input.tokens != position)
				return SP_RAISE_INT(&ValueError, "invalid recurrent checkpoint position");
			block.mixer.restore(saved[slot][i].linear, &block.state);
		} else {
			block.mixer.reset(&block.state);
		}
	}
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
	bool automatic = false;
	bool vectorized = false;
	Mode mode;
	std::vector<std::string> paths;
	std::string hc_dir;
};

/** @brief Parses the worker arguments. @exception ValueError on invalid options. */

static int block_options(int argc, char **argv, Options *opts)
{
	const char *key, *value;
	unsigned blocks = 0, context = 0, protocol = 0;
	int i;

	for (i = 1; i < argc; i += 2) {
		key = argv[i];
		if (i + 1 >= argc)
			return SP_RAISE_INT(&ValueError, "missing option value");

		value = argv[i + 1];
		if (!strcmp(key, "--shard")) {
			opts->paths.emplace_back(value);
		} else if (!strcmp(key, "--hc-dir") && *value == '/' && opts->hc_dir.empty()) {
			opts->hc_dir = value;
		} else if (!strcmp(key, "--vectorized-prefill") && !strcmp(value, "1")) {
			opts->vectorized = true;
		} else if (!strcmp(key, "--backend") &&
			   (!strcmp(value, "cpu") || !strcmp(value, "cuda") || !strcmp(value, "auto"))) {
			opts->automatic = !strcmp(value, "auto");
			opts->cuda = !strcmp(value, "cuda");
		} else if (!strcmp(key, "--blocks")) {
			if (ffn::FfnProtocol::number(value, 1, main_blocks, &blocks) < 0)
				return -1;
		} else if (!strcmp(key, "--context")) {
			if (ffn::FfnProtocol::number(value, 1, max_persistent_context, &context) < 0)
				return -1;
		} else if (!strcmp(key, "--protocol")) {
			if (protocol || ffn::FfnProtocol::number(value, batch_version, vector_prefill_version, &protocol) < 0)
				return SP_RAISE_INT(&ValueError, "--protocol explicitly selects SNBK version 4 through 10");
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
	if (protocol && !context)
		return SP_RAISE_INT(&ValueError, "--protocol 4..10 needs --blocks and --context");
	if (blocks)
		opts->mode = {protocol ? protocol : (context ? prefix_version : chain_version), blocks, context};

	if (BlockProtocol::check_mode(opts->mode) < 0)
		return -1;
	if ((grouped_version(opts->mode.version)) != !opts->hc_dir.empty())
		return SP_RAISE_INT(&ValueError, "SNBK v8..10 requires --hc-dir; other versions refuse it");
	if (opts->mode.version == vector_prefill_version && !opts->vectorized)
		return SP_RAISE_INT(&ValueError, "SNBK v11 requires vectorized prefill");
	if (opts->vectorized && (!grouped_version(opts->mode.version) || opts->mode.version == speculative_version))
		return SP_RAISE_INT(&ValueError, "vectorized prefill needs SNBK v8, v9 or v11");
	if (!opts->cuda)
		return 0;
	if (opts->mode.version == batch_version)
		return SP_RAISE_INT(&ValueError, "CUDA batched prefill needs SNBK version 5..10");

	return DevicePreflight::check_options(opts->mode, opts->memory_limit,
					      getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY"));
}

#ifdef SNR_CUDA

/** @brief The answers of the CUDA backend. The device index is below count(). */

class CudaProbe final : public DeviceProbe
{
public:
	unsigned count(void) override
	{
		const int devices = ggml_backend_cuda_get_device_count();

		return devices > 0 ? static_cast<unsigned>(devices) : 0;
	}

	bool dedicated(unsigned device) override
	{
		return ggml_backend_dev_type(ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device)) ==
		       GGML_BACKEND_DEVICE_TYPE_GPU;
	}

	/* This starts the CUDA context, so the free memory already excludes it. */

	void memory(unsigned device, uint64_t *available, uint64_t *total) override
	{
		size_t free_bytes = 0, all_bytes = 0;

		ggml_backend_dev_memory(ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
					&free_bytes, &all_bytes);
		*available = free_bytes;
		*total = all_bytes;
	}
};

/** @brief Checks the memory of the device, then opens it. @return The backend, or NULL with pending error. */

static ggml_backend_t block_cuda(const Options &opts, uint64_t needed)
{
	CudaProbe probe;
	ggml_backend_t backend;

	if (DevicePreflight::check_device(&probe, opts.device, needed) < 0)
		return NULL;

	backend = ggml_backend_cuda_init(static_cast<int>(opts.device));
	if (backend && (!ggml_backend_is_cuda(backend) || ggml_backend_get_device(backend) !=
			ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), opts.device))) {
		ggml_backend_free(backend);
		backend = NULL;
	}
	if (!backend)
		sp_raise(&RuntimeError, "requested backend unavailable");

	return backend;
}

#else

/** @brief Refuses the CUDA backend. @return NULL with pending RuntimeError. */

static ggml_backend_t block_cuda(const Options &, uint64_t)
{
	sp_raise(&RuntimeError, "requested backend unavailable: this worker was built without CUDA");

	return NULL;
}

#endif

/**
 * @brief Starts exactly the requested backend, without a fallback.
 *
 * @param needed  Device memory of the plan in bytes, for CUDA only.
 * @return The backend, or NULL with pending error.
 * @exception MemoryError if the free memory of the CUDA device is too small.
 * @exception RuntimeError if the backend or the device is not available.
 */

static ggml_backend_t block_backend(const Options &opts, uint64_t needed)
{
	ggml_backend_t backend;

	if (opts.cuda)
		return block_cuda(opts, needed);

	backend = ggml_backend_cpu_init();
	if (backend)
		ggml_backend_cpu_set_n_threads(backend, static_cast<int>(opts.threads));
	else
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
 * @brief Reads and prints the plan of the blocks without allocating a device.
 *
 * @return 0, or -1 with pending error. The errors are those of BlockPlan.
 */

static int block_prepare(const Options &opts, BlockPlan *plan)
{
	size_t full = 0;

	if (BlockPlan::create(plan, opts.paths, opts.mode) < 0)
		return -1;
	if (!opts.hc_dir.empty()) {
		uint64_t bytes = 0;
		for (uint32_t layer = 1; layer < main_blocks; layer++) {
			const std::string path = opts.hc_dir + "/" + std::to_string(layer) + ".gguf";
			struct stat st;
			if (stat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0)
				return SP_RAISE_INT(&ValueError, "missing grouped HC package for layer %u", layer);
			if (BlockPlan::add(&bytes, static_cast<uint64_t>(st.st_size)) < 0)
				return -1;
		}
		if (bytes > grouped_hc_budget)
			return SP_RAISE_INT(&MemoryError, "grouped HC packages exceed host memory budget");
		if (BlockPlan::add(&plan->weights, grouped_hc_budget) < 0)
			return -1;
	}

	for (bool cached : plan->full)
		full += cached;
	fprintf(stderr, "SNBK plan blocks=%zu linear=%zu full=%zu weights_bytes=%llu "
		"states_bytes=%llu total_bytes=%llu\n", plan->full.size(), plan->full.size() - full, full,
		static_cast<unsigned long long>(plan->weights),
		static_cast<unsigned long long>(plan->states),
		static_cast<unsigned long long>(plan->total()));

	return 0;
}

/** @brief Reports a failed CUDA placement before using the CPU. */
static void block_fallback(void)
{
	fprintf(stderr, "SNBK auto fallback to CPU: %s\n", sp_err_msg());
	sp_err_clear();
}

/** @brief Loads the model, then serves the connection. Never retries after serving starts. */
static int block_run(const Options &opts, int out)
{
	Options selected = opts;
	BlockPlan plan;
	uint64_t needed = 0;
	if (block_prepare(opts, &plan) < 0)
		return -1;

	if (selected.automatic) {
		selected.cuda = true;
		if (selected.mode.version == batch_version) {
			selected.cuda = false;
			fprintf(stderr, "SNBK auto fallback to CPU: version 4 is CPU-only\n");
		} else if (DevicePreflight::check_options(selected.mode, selected.memory_limit,
				getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY")) < 0) {
			block_fallback();
			selected.cuda = false;
		}
	}

	for (;;) {
		ggml_backend_t backend = NULL;
		if (selected.cuda) {
			if (!DevicePreflight::check_plan(plan, selected.memory_limit, &needed))
				backend = block_backend(selected, needed);
			if (!backend && selected.automatic) {
				block_fallback();
				selected.cuda = false;
				continue;
			}
		} else if (!plan.check_memory(selected.memory_limit)) {
			backend = block_backend(selected, 0);
		}
		if (!backend)
			return -1;

		BlockWorker worker;
		int rc = worker.create(backend, opts.paths, plan, opts.mode.context, opts.hc_dir, local_first(opts.mode.version), opts.vectorized,
				       opts.mode.version == speculative_version);
		if (rc < 0 && selected.cuda && selected.automatic &&
		    (sp_err_is(&MemoryError) || sp_err_is(&RuntimeError))) {
			worker.close();
			ggml_backend_free(backend);
			block_fallback();
			selected.cuda = false;
			continue;
		}
		if (!rc) {
			fprintf(stderr, "SNBK ready backend=%s version=%u blocks=%u context=%u\n",
				selected.cuda ? "cuda" : "cpu", opts.mode.version, opts.mode.blocks, opts.mode.context);
			rc = BlockProtocol::serve(STDIN_FILENO, out, selected.cuda ? backend_cuda : backend_cpu,
					  &worker, opts.mode);
		}
		worker.close();
		ggml_backend_free(backend);
		return rc;
	}
}

}

/** @brief Runs the worker: version 1, version 2 with --blocks, or 3 with --context too. */

SP_PROGRAM int main(int argc, char **argv)
{
	snr::block::Options opts;
	int out, rc = -1;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-block-server --shard FILE ... [--blocks N [--context N [--protocol 4|5|6|7|8|9|10]]] [--backend cpu|cuda|auto] "
		       "[--hc-dir ABSOLUTE] [--device N] [--threads N] [--memory-limit MIB]\n");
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
