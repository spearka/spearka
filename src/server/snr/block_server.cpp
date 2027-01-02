/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* SNBK block worker: private streams or resident weights with private connection states. */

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
#include <sys/socket.h>
#include <sys/un.h>
#include <poll.h>
#include <signal.h>
#include <cerrno>
#include <atomic>
#include <algorithm>
#include <mutex>
#include <set>
#include <condition_variable>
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
 * Stages own weights and graphs; the active connection supplies its mutable state.
 */

struct BlockStages {
	linear::RecurrentStage mixer = {};
	attention::Stage full = {};
	struct BlockPrivate *sequence = nullptr;
	bool cached = false;
	moe::Stage mixture = {};
	hc::HyperConnection attn_hc = {}, ffn_hc = {};
};

/** @brief One block's checkpoint: recurrent history or exact attention cache. */
struct BlockCheckpoint {
	linear::RecurrentState linear;
	attention::Snapshot full;
};

/** @brief Only mutable inference state belongs to a connection. */
struct BlockPrivate {
	linear::RecurrentState state = {};
	linear::DeviceState device;
	attention::Sequence cache;
};

struct ConnectionState {
	std::deque<BlockPrivate> blocks;
	std::array<std::vector<BlockCheckpoint>, rolling_slot + 1> saved;
	std::array<size_t, rolling_slot + 1> saved_bytes = {};
	uint32_t trial_position = 0;
	uint32_t context = 0;
	uint32_t capacity = 0;
	uint64_t reserved = 0;
	bool initialized = false;
	bool shared = false;
};

/** @brief A single-token frame and its private state; the caller owns the buffers. */
struct DecodeFrame {
	ConnectionState *state;
	const std::vector<std::vector<float>> *rows;
	std::vector<std::vector<float>> *results;
};

/* Host-memory budget for the private checkpoint slots. */
constexpr size_t grouped_hc_budget = size_t{1024} * 1024 * 1024;

constexpr size_t checkpoint_budget = size_t{1024} * 1024 * 1024;

/** @brief The stages of blocks 0 to n - 1, shared by the admitted connections. */

class BlockWorker final : public Stages
{
	/* A cache points to its stage, so the blocks must not move. */

	std::deque<BlockStages> blocks;
	ConnectionState *active = nullptr;
	uint64_t state_budget = 0, state_reserved = 0, fixed_bytes = 0, cache_bytes = 0;
	uint32_t model_context = 0, full_count = 0;
	ggml_backend_t placement = NULL;
	bool room(uint64_t bytes) const;
	uint64_t estimate(uint32_t capacity) const;
	int ensure_capacity(ConnectionState *state, uint32_t rows);
	void activate_shared_layer(uint32_t layer, ConnectionState *state);
	moe::Result scratch;
	bool device_graphs = false;
	bool vector_prefill = false;
	std::array<double, 5> prefill_ms = {};
	size_t prefill_batches = 0;
	uint32_t first_layer = 0;

	int create_mixer(BlockStages *block, ggml_backend_t backend,
			 const std::vector<std::string> &paths, uint32_t layer);

public:
	/**
	 * @brief Loads the stages once. Open a connection state separately; close even on failure.
	 *
	 * @param plan     Blocks to load, from block 0, and the attention of each.
	 * @param context  Size of the attention caches, in tokens.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the model does not match the protocol or the plan.
	 * @exception OSError if a shard cannot be read.
	 * @exception RuntimeError if GGML cannot allocate the weights or a cache.
	 */

	int create(ggml_backend_t backend, const std::vector<std::string> &paths,
		   const BlockPlan &plan, uint32_t context, const std::string &hc_dir, bool first_on_client, bool vectorized, bool speculative, unsigned decode_batch);

	/** @brief Releases the weights and graphs, not the backend or the private states. */

	void close(void);
	void shared_budget(const BlockPlan &plan, uint32_t context, uint64_t bytes);
	int open_state(ConnectionState *state, uint32_t context, uint32_t initial, bool shared);
	void release_state(ConnectionState *state);
	void activate(ConnectionState *state);


	int attention(uint32_t layer, const std::vector<float> &row,
		      std::vector<float> *result) override;
	int experts(uint32_t layer, const std::vector<float> &row,
		    std::vector<float> *result) override;
	int checkpoint(uint32_t slot, uint32_t position) override;
	int grouped(const std::vector<std::vector<float>> &rows,
		    std::vector<std::vector<float>> *results) override;
	int restore(uint32_t slot, uint32_t position) override;

	/** @brief Decode independent one-token frames with shared, stateless MoE rows. */
	int grouped_decode(DecodeFrame *const *frames, size_t count);
};

/**
 * @brief Loads the token mixer of a block, without opening a private state.
 *
 * The plan gives the kind of the block in cached. Each loader also refuses a block of the
 * other kind.
 *
 * @return 0, or -1 with pending error. The errors are those of create().
 */

int BlockWorker::create_mixer(BlockStages *block, ggml_backend_t backend,
			      const std::vector<std::string> &paths, uint32_t layer)
{
	if (block->cached) {
		if (attention::Stage::create(&block->full, backend, paths, layer) < 0)
			return -1;

		return 0;
	}

	if (linear::RecurrentStage::create(&block->mixer, backend, paths, layer) < 0)
		return -1;
	if (!ggml_backend_is_cpu(backend) && block->mixer.enable_device_state() < 0)
		return -1;

	return 0;
}

int BlockWorker::create(ggml_backend_t backend, const std::vector<std::string> &paths,
			const BlockPlan &plan, uint32_t context, const std::string &hc_dir, bool first_on_client, bool vectorized, bool speculative, unsigned decode_batch)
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
	model_context = context;
	placement = backend;

	for (layer = 0; layer < plan.full.size(); layer++) {
		BlockStages &block = blocks.emplace_back();

		if (layer < first_layer)
			continue;
		block.cached = plan.full[layer];
		full_count += block.cached;
		if (create_mixer(&block, backend, paths, layer) < 0 ||
		    moe::Stage::create(&block.mixture, backend, paths, layer) < 0)
			return -1;

		if (cuda)
			for (unsigned rows = 1; rows <= decode_batch; rows++)
				if (block.mixture.enable_device_graph(&device_graph_budget, rows) < 0)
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
		block.full.close();
	}
}

void BlockWorker::shared_budget(const BlockPlan &plan, uint32_t context, uint64_t bytes)
{
	state_budget = bytes;
	fixed_bytes = plan.recurrent_states;
	cache_bytes = plan.states - fixed_bytes;
	model_context = context;
}

uint64_t BlockWorker::estimate(uint32_t capacity) const
{
	const uint64_t cells = (static_cast<uint64_t>(capacity) + 255) / 256;
	const uint64_t maximum = (static_cast<uint64_t>(model_context) + 255) / 256;
	return fixed_bytes + (cache_bytes * cells + maximum - 1) / maximum;
}

bool BlockWorker::room(uint64_t bytes) const
{
	if (device_graphs) {
		size_t available = 0, total = 0;
		ggml_backend_dev_memory(ggml_backend_get_device(placement), &available, &total);
		return available >= device_margin && bytes <= available - device_margin;
	}
	return true;
}

int BlockWorker::open_state(ConnectionState *state, uint32_t context, uint32_t initial, bool shared)
{
	state->context = context;
	state->capacity = initial;
	state->shared = shared;
	if (shared) {
		const uint64_t bytes = estimate(initial);
		if (bytes > state_budget - state_reserved || !room(bytes))
			return SP_RAISE_INT(&MemoryError, "SNR shared session memory budget exhausted");
		state_reserved += bytes;
		state->reserved = bytes;
	}
	state->blocks.resize(blocks.size());
	for (size_t i = first_layer; i < blocks.size(); i++) {
		BlockStages &block = blocks[i];
		BlockPrivate &seq = state->blocks[i];
		if (block.cached) {
			if (block.full.open(&seq.cache, initial) < 0)
				return -1;
		} else if (shared) {
			block.mixer.init_state(&seq.state);
			if (block.mixer.open_slot(&seq.device) < 0)
				return -1;
		}
	}
	return 0;
}

void BlockWorker::release_state(ConnectionState *state)
{
	if (active == state) {
		active = nullptr;
		for (BlockStages &block : blocks)
			block.sequence = nullptr;
	}
	for (BlockPrivate &seq : state->blocks) {
		seq.cache.close();
		seq.device.close();
	}
	state_reserved -= state->reserved;
	state->reserved = 0;
	state->blocks.clear();
}

void BlockWorker::activate(ConnectionState *state)
{
	if (active == state)
		return;
	for (size_t i = first_layer; i < blocks.size(); i++) {
		BlockStages &block = blocks[i];
		BlockPrivate &seq = state->blocks[i];
		if (!block.cached) {
			if (active && active->shared)
				block.mixer.copy_slot(&active->blocks[i].device, false);
			if (state->shared)
				block.mixer.copy_slot(&seq.device, true);
			else if (!state->initialized)
				block.mixer.reset(&seq.state);
		}
		block.sequence = &seq;
	}
	state->initialized = true;
	active = state;
}

int BlockWorker::ensure_capacity(ConnectionState *state, uint32_t rows)
{
	if (!state->shared)
		return 0;
	uint64_t end = 0;
	for (size_t i = first_layer; i < blocks.size(); i++)
		if (blocks[i].cached) {
			end = static_cast<uint64_t>(state->blocks[i].cache.tokens) + rows;
			break;
		}
	if (end <= state->capacity)
		return 0;
	if (end > state->context)
		return SP_RAISE_INT(&ValueError, "shared SNR context exceeded");
	const uint32_t capacity = static_cast<uint32_t>(std::min<uint64_t>(state->context,
		std::max<uint64_t>(end, static_cast<uint64_t>(state->capacity) * 2)));
	const uint64_t bytes = estimate(capacity);
	const uint64_t transient = (state->reserved - fixed_bytes + full_count - 1) / full_count;
	if (bytes - state->reserved + transient > state_budget - state_reserved ||
	    !room(bytes - state->reserved + transient))
		return SP_RAISE_INT(&MemoryError, "SNR shared cache growth exceeds memory budget");
	state_reserved += bytes - state->reserved;
	state->reserved = bytes;
	for (size_t i = first_layer; i < blocks.size(); i++)
		if (blocks[i].cached && blocks[i].full.grow(&state->blocks[i].cache, capacity) < 0)
			return -1;
	state->capacity = capacity;
	fprintf(stderr, "SNBK shared cache capacity=%u reserved_bytes=%llu\n", capacity,
		static_cast<unsigned long long>(state_reserved));
	return 0;
}

int BlockWorker::attention(uint32_t layer, const std::vector<float> &row,
			   std::vector<float> *result)
{
	BlockStages &block = blocks[layer];

	return block.cached ? block.full.run(row, &block.sequence->cache, result) :
			      block.mixer.run(row, &block.sequence->state, result);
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
	if (ensure_capacity(active, static_cast<uint32_t>(rows.size())) < 0)
		return -1;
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
				const size_t limit = 16 * 1024 * 1024 / (static_cast<size_t>(block.sequence->cache.tokens) + count + 256);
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
				if (block.mixer.run_mixed(row, &block.sequence->state, &inject, &result) < 0)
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

/**
 * @brief Switch just one recurrent stage during a multi-session decode.
 *
 * Every resident recurrent tensor has exactly one owner, recorded by sequence.
 * This is used only for shared sessions. At a frame boundary all stages
 * are normalized to a single active connection, as for the serial worker.
 */
void BlockWorker::activate_shared_layer(uint32_t layer, ConnectionState *state)
{
	BlockStages &block = blocks[layer];
	BlockPrivate *next = &state->blocks[layer];
	if (block.sequence == next)
		return;
	if (!block.cached) {
		if (block.sequence)
			block.mixer.copy_slot(&block.sequence->device, false);
		block.mixer.copy_slot(&next->device, true);
	}
	block.sequence = next;
}

/** @brief Selectively batch stateless experts, not the causal mixers. */
int BlockWorker::grouped_decode(DecodeFrame *const *frames, size_t count)
{
	if (!device_graphs || count < 2 || count > 3 || blocks.size() != main_blocks)
		return SP_RAISE_INT(&ValueError, "invalid shared decode batch");
	for (size_t n = 0; n < count; n++) {
		if (!frames[n]->state->shared || frames[n]->rows->size() != 1)
			return SP_RAISE_INT(&ValueError, "shared decode requires one row and a private state");
		if (ensure_capacity(frames[n]->state, 1) < 0)
			return -1;
		*frames[n]->results = *frames[n]->rows;
	}
	/* Once computation starts, any error closes every participating stream.
	 * Normalize resident ownership even if a layer failed or allocation threw,
	 * so subsequent unrelated sessions never see a mixed active connection. */
	/* Start with the current owner, when present, saving one round-trip
	 * through the recurrent slots for every layer. Keep the row map intact. */
	size_t first = 0;
	for (size_t n = 0; n < count; n++)
		if (frames[n]->state == active)
			first = n;
	auto normalize = [&]() {
		ConnectionState *last = frames[(first + count - 1) % count]->state;
		for (uint32_t layer = 1; layer < blocks.size(); layer++)
			activate_shared_layer(layer, last);
		last->initialized = true;
		active = last;
	};
	auto compute = [&]() -> int {
		std::array<std::vector<float>, 3> middle, inject;
		std::vector<float> mixed, attended, expert_input, projected, row_output;
		expert_input.reserve(count * hidden);
		for (uint32_t layer = 1; layer < blocks.size(); layer++) {
			BlockStages &block = blocks[layer];
			expert_input.clear();
			expert_input.resize(count * hidden);
			for (size_t k = 0; k < count; k++) {
				const size_t n = (first + k) % count;
				ConnectionState *state = frames[n]->state;
				auto &row = frames[n]->results->front();
				activate_shared_layer(layer, state);
				if (!block.cached) {
					if (block.mixer.run_mixed(row, &block.sequence->state, &inject[n], &attended) < 0)
						return -1;
				} else if (block.attn_hc.pre(row, &mixed, &inject[n]) < 0 ||
					   attention(layer, mixed, &attended) < 0) {
					return -1;
				}
				if (block.attn_hc.post(row, attended, inject[n], &middle[n]) < 0 ||
				    block.ffn_hc.pre(middle[n], &mixed, &inject[n]) < 0)
					return -1;
				if (mixed.size() != hidden)
					return SP_RAISE_INT(&RuntimeError, "invalid shared expert input size");
				std::copy(mixed.begin(), mixed.end(), expert_input.begin() + n * hidden);
				state->initialized = true;
			}
			if (block.mixture.run_independent(expert_input, &projected) < 0)
				return -1;
			if (projected.size() != count * hidden)
				return SP_RAISE_INT(&RuntimeError, "invalid shared expert output size");
			for (size_t n = 0; n < count; n++) {
				row_output.assign(projected.begin() + n * hidden, projected.begin() + (n + 1) * hidden);
				if (block.ffn_hc.post(middle[n], row_output, inject[n], &frames[n]->results->front()) < 0)
					return -1;
			}
		}
		return 0;
	};
	try {
		const int rc = compute();
		normalize();
		return rc;
	} catch (const std::bad_alloc &) {
		normalize();
		return SP_RAISE_INT(&MemoryError, "cannot allocate shared decode batch");
	}
}

int BlockWorker::checkpoint(uint32_t slot, uint32_t position)
{
	size_t bytes = 0, others = 0;
	if (!slot || slot > rolling_slot)
		return SP_RAISE_INT(&ValueError, "invalid checkpoint slot");
	for (size_t index = first_layer; index < blocks.size(); index++) {
		const BlockStages &block = blocks[index];
		if (block.cached) {
			if (block.sequence->cache.tokens != position)
				return SP_RAISE_INT(&ValueError, "misaligned full-attention state");
			if (slot <= checkpoint_slots)
				bytes += block.full.snapshot_bytes(block.sequence->cache);
		} else {
			if (block.sequence->state.input.tokens != position)
				return SP_RAISE_INT(&ValueError, "misaligned recurrent state");
			bytes += sizeof(float) * (block.sequence->state.input.history.size() + block.sequence->state.delta.size());
		}
	}
	if (slot == trial_slot && device_graphs) {
		/* Attention only appends to the cache. Save recurrent tensors on
		 * device within the reusable graph budget, without a host snapshot. */
		for (size_t i = first_layer; i < blocks.size(); i++)
			if (!blocks[i].cached && blocks[i].mixer.copy_trial(false) < 0)
				return -1;
		active->trial_position = position;
		return 0;
	}
	for (uint32_t i = 1; i <= rolling_slot; i++)
		if (i != slot)
			others += active->saved_bytes[i];
	if (bytes > checkpoint_budget - others)
		return SP_RAISE_INT(&MemoryError, "SNR checkpoint memory budget exceeded");
	try {
		/* Release the old allocation first so replacement never exceeds the budget. */
		std::vector<BlockCheckpoint>().swap(active->saved[slot]);
		active->saved_bytes[slot] = 0;
		active->saved[slot].resize(blocks.size());
		for (size_t i = first_layer; i < blocks.size(); i++) {
			const BlockStages &block = blocks[i];
			BlockCheckpoint &state = active->saved[slot][i];
			if (block.cached) {
				/* Trial and rolling slots are valid only on this live branch. */
				if (slot > checkpoint_slots)
					state.full.tokens = position;
				else if (block.full.save(block.sequence->cache, &state.full) < 0)
					return -1;
			} else {
				if (block.mixer.save(block.sequence->state, &state.linear) < 0)
					return -1;
			}
		}
		active->saved_bytes[slot] = bytes;
	} catch (const std::bad_alloc &) {
		return SP_RAISE_INT(&MemoryError, "cannot allocate SNR checkpoint");
	}
	return 0;
}

int BlockWorker::restore(uint32_t slot, uint32_t position)
{
	if (slot == trial_slot && device_graphs) {
		if (!position || active->trial_position != position)
			return SP_RAISE_INT(&ValueError, "invalid device trial position");
		for (size_t i = first_layer; i < blocks.size(); i++) {
			BlockStages &block = blocks[i];
			if (block.cached) {
				if (block.full.truncate(&block.sequence->cache, position) < 0)
					return -1;
			} else {
				if (block.mixer.copy_trial(true) < 0)
					return -1;
				block.sequence->state.input.tokens = position;
			}
		}
		active->trial_position = 0;
		return 0;
	}
	if (slot > rolling_slot || (slot && active->saved[slot].size() != blocks.size()) ||
	    (!slot && position))
		return SP_RAISE_INT(&ValueError, "invalid checkpoint restore");
	for (size_t i = first_layer; i < blocks.size(); i++) {
		BlockStages &block = blocks[i];
		if (block.cached) {
			const attention::Snapshot empty;
			const auto &state = slot ? active->saved[slot][i].full : empty;
			if (state.tokens != position)
				return SP_RAISE_INT(&ValueError, "invalid attention checkpoint position");
			if ((slot > checkpoint_slots ? block.full.truncate(&block.sequence->cache, position) :
			     block.full.restore(&block.sequence->cache, state)) < 0)
				return -1;
		} else if (slot) {
			if (active->saved[slot][i].linear.input.tokens != position)
				return SP_RAISE_INT(&ValueError, "invalid recurrent checkpoint position");
			block.mixer.restore(active->saved[slot][i].linear, &block.sequence->state);
		} else {
			block.mixer.reset(&block.sequence->state);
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
	std::string listen_path, connect_path;
	unsigned max_sessions = 3, initial_context = 4096;
	unsigned decode_batch = 1, batch_wait_us = 0;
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
		} else if (!strcmp(key, "--listen") && *value == '/' && opts->listen_path.empty()) {
			opts->listen_path = value;
		} else if (!strcmp(key, "--connect") && *value == '/' && opts->connect_path.empty()) {
			opts->connect_path = value;
		} else if (!strcmp(key, "--max-sessions")) {
			if (ffn::FfnProtocol::number(value, 1, 32, &opts->max_sessions) < 0)
				return -1;
		} else if (!strcmp(key, "--decode-batch")) {
			if (ffn::FfnProtocol::number(value, 1, 3, &opts->decode_batch) < 0)
				return -1;
		} else if (!strcmp(key, "--batch-wait-us")) {
			if (ffn::FfnProtocol::number(value, 0, 10000, &opts->batch_wait_us) < 0)
				return -1;
		} else if (!strcmp(key, "--initial-context")) {
			if (ffn::FfnProtocol::number(value, 1, max_persistent_context, &opts->initial_context) < 0)
				return -1;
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
	if ((!opts->listen_path.empty() || !opts->connect_path.empty()) &&
	    (opts->mode.version != vector_prefill_version || !opts->memory_limit ||
	     (!opts->listen_path.empty() && !opts->connect_path.empty())))
		return SP_RAISE_INT(&ValueError, "shared SNR requires v11, a memory limit and one socket mode");
	if (opts->decode_batch > 1 && opts->listen_path.empty())
		return SP_RAISE_INT(&ValueError, "decode batching requires a shared listener");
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

/** @brief A canonical private handshake binds a proxy to the exact daemon model. */
static std::string shared_identity(const Options &opts)
{
	std::string result = std::to_string(opts.mode.version) + ":" +
		std::to_string(opts.mode.blocks) + ":" + std::to_string(opts.mode.context) + ":" +
		std::to_string(opts.threads) + ":" + std::to_string(opts.memory_limit) + ":" +
		std::to_string(opts.device) + ":" + std::to_string(opts.cuda) + ":" +
		std::to_string(opts.automatic) + ":" + std::to_string(opts.vectorized);
	auto add = [&](const std::string &part) {
		result += ":" + std::to_string(part.size()) + ":" + part;
	};
	add(opts.hc_dir);
	for (const auto &path : opts.paths)
		add(path);
	return result;
}

/** @brief FIFO frame coordinator; consecutive single-token CUDA frames may coalesce.
 *
 * Admission, release, checkpoint, restore and multi-row prefill use Guard
 * barriers. A leader owns backend access until every selected frame completes.
 * Waiters retain their buffers and never run another operation concurrently.
 */
class SharedGate {
	struct Entry {
		DecodeFrame *decode = nullptr;
		bool done = false;
		int result = -1;
	};
	std::mutex mutex;
	std::condition_variable changed;
	std::deque<Entry *> queue;
	bool busy = false;
	std::array<size_t, 4> completed = {};
	bool ready(Entry *entry) const {
		return !busy && !queue.empty() && queue.front() == entry;
	}
public:
	class Guard {
		SharedGate &gate;
		Entry entry;
	public:
		explicit Guard(SharedGate &g) : gate(g) {
			std::unique_lock<std::mutex> lock(g.mutex);
			g.queue.push_back(&entry);
			g.changed.notify_all();
			g.changed.wait(lock, [&] { return g.ready(&entry); });
			g.queue.pop_front();
			g.busy = true;
		}
		~Guard() {
			std::lock_guard<std::mutex> lock(gate.mutex);
			gate.busy = false;
			gate.changed.notify_all();
		}
		Guard(const Guard &) = delete;
	};

	int decode(BlockWorker &worker, DecodeFrame *frame, unsigned limit,
		   unsigned wait_us, const std::atomic<unsigned> &clients) {
		Entry entry;
		entry.decode = frame;
		std::unique_lock<std::mutex> lock(mutex);
		queue.push_back(&entry);
		changed.notify_all();
		changed.wait(lock, [&] { return entry.done || ready(&entry); });
		if (entry.done)
			return entry.result < 0 ? SP_RAISE_INT(&RuntimeError, "shared decode batch failed") : 0;

		/* While the head waits, no following entry can start or skip a barrier. */
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(wait_us);
		auto pending = [&]() {
			size_t n = 0;
			for (const Entry *candidate : queue) {
				if (!candidate->decode)
					return static_cast<size_t>(limit);
				if (++n >= limit)
					break;
			}
			return n;
		};
		if (clients.load() > 1 && pending() < limit)
			changed.wait_until(lock, deadline, [&] {
				return pending() >= std::min(limit, clients.load());
			});
		std::array<Entry *, 3> batch = {};
		std::array<DecodeFrame *, 3> frames = {};
		size_t n = 0;
		while (n < limit && !queue.empty() && queue.front()->decode) {
			batch[n] = queue.front();
			frames[n] = batch[n]->decode;
			queue.pop_front();
			n++;
		}
		busy = true;
		lock.unlock();
		int rc;
		try {
			if (n == 1) {
				worker.activate(frame->state);
				rc = worker.grouped(*frame->rows, frame->results);
			} else {
				rc = worker.grouped_decode(frames.data(), n);
			}
		} catch (const std::bad_alloc &) {
			rc = SP_RAISE_INT(&MemoryError, "cannot allocate shared decode frame");
		}
		lock.lock();
		if (rc == 0)
			completed[n]++;
		for (size_t i = 0; i < n; i++) {
			batch[i]->result = rc;
			batch[i]->done = true;
		}
		busy = false;
		changed.notify_all();
		return rc;
	}
	void report() const {
		fprintf(stderr, "SNBK shared decode batches single=%zu dual=%zu triple=%zu\n",
			completed[1], completed[2], completed[3]);
	}
};

struct SharedServer {
	BlockWorker &worker;
	const Options &opts;
	uint32_t backend;
	std::string identity;
	SharedGate gate;
	std::atomic<unsigned> count{0};
	std::mutex connections_mutex;
	std::set<int> connections;

	SharedServer(BlockWorker &w, const Options &o, uint32_t b)
		: worker(w), opts(o), backend(b), identity(shared_identity(o)) {}
};

class SharedConnection final : public Stages {
public:
	SharedServer &server;
	int fd;
	ConnectionState state;
	SharedConnection(SharedServer &s, int socket) : server(s), fd(socket) {}

	int attention(uint32_t, const std::vector<float> &, std::vector<float> *) override {
		return SP_RAISE_INT(&ValueError, "shared worker requires grouped frames");
	}
	int experts(uint32_t, const std::vector<float> &, std::vector<float> *) override {
		return SP_RAISE_INT(&ValueError, "shared worker requires grouped frames");
	}
	int grouped(const std::vector<std::vector<float>> &rows,
		    std::vector<std::vector<float>> *results) override {
		if (server.backend == backend_cuda && server.opts.decode_batch > 1 && rows.size() == 1) {
			DecodeFrame frame{&state, &rows, results};
			return server.gate.decode(server.worker, &frame, server.opts.decode_batch,
				server.opts.batch_wait_us, server.count);
		}
		SharedGate::Guard guard(server.gate);
		server.worker.activate(&state);
		return server.worker.grouped(rows, results);
	}
	int checkpoint(uint32_t slot, uint32_t position) override {
		SharedGate::Guard guard(server.gate);
		server.worker.activate(&state);
		return server.worker.checkpoint(slot, position);
	}
	int restore(uint32_t slot, uint32_t position) override {
		SharedGate::Guard guard(server.gate);
		server.worker.activate(&state);
		return server.worker.restore(slot, position);
	}
};

/** @brief Private socket handshake, with the same deadline as an SNBK frame. */
static bool shared_check(int fd, const std::string &identity)
{
	uint8_t header[4];
	if (ffn::FfnProtocol::transfer(fd, header, sizeof(header), false, false) < 0)
		return false;
	const uint32_t size = ffn::FfnProtocol::get32(header);
	if (size != identity.size() || size > 65536)
		return false;
	std::string incoming(size, '\0');
	if (ffn::FfnProtocol::read_body(fd, reinterpret_cast<uint8_t *>(incoming.data()), size) < 0)
		return false;
	return incoming == identity;
}

static void *shared_client(void *arg)
{
	auto *connection = static_cast<SharedConnection *>(arg);
	SharedServer &server = connection->server;
	const int fd = connection->fd;
	int rc = -1;
	try {
		if (shared_check(fd, server.identity)) {
			SharedGate::Guard guard(server.gate);
			rc = server.worker.open_state(&connection->state, server.opts.mode.context,
				std::min(server.opts.mode.context, server.opts.initial_context), true);
		}
		uint8_t ack = rc == 0 ? 0 : 1;
		if (ffn::FfnProtocol::transfer(fd, &ack, 1, true, false) == 1 && !rc) {
			fprintf(stderr, "SNBK shared session admitted active=%u\n", server.count.load());
			rc = BlockProtocol::serve(fd, fd, server.backend, connection, server.opts.mode);
		}
	} catch (const std::bad_alloc &) {
		rc = SP_RAISE_INT(&MemoryError, "SNR shared session allocation failed");
	}
	if (rc < 0)
		fprintf(stderr, "SNBK shared session closed with error: %s\n", sp_err_msg());
	{
		SharedGate::Guard guard(server.gate);
		server.worker.release_state(&connection->state);
	}
	{
		std::lock_guard<std::mutex> lock(server.connections_mutex);
		server.connections.erase(fd);
		close(fd);
	}
	delete connection;
	const unsigned remaining = --server.count;
	fprintf(stderr, "SNBK shared session closed active=%u\n", remaining);
	sp_err_clear();
	return nullptr;
}

static int shared_address(const std::string &path, struct sockaddr_un *addr)
{
	if (path.size() >= sizeof(addr->sun_path))
		return SP_RAISE_INT(&ValueError, "SNR socket path is too long");
	addr->sun_family = AF_UNIX;
	memcpy(addr->sun_path, path.c_str(), path.size() + 1);
	return 0;
}

static volatile sig_atomic_t shared_stop = 0;

static void shared_signal(int)
{
	shared_stop = 1;
}

static int shared_listen(BlockWorker &worker, const Options &opts, uint32_t backend)
{
	struct sockaddr_un addr = {};
	if (shared_address(opts.listen_path, &addr) < 0)
		return -1;
	int listener = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (listener < 0)
		return SP_RAISE_INT(&OSError, "cannot create SNR shared socket");
	mode_t old = umask(0077);
	const int bound = bind(listener, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr));
	umask(old);
	if (bound < 0) {
		close(listener);
		return SP_RAISE_INT(&OSError, "cannot bind SNR shared socket (is another daemon running?)");
	}
	if (listen(listener, static_cast<int>(opts.max_sessions)) < 0) {
		close(listener);
		unlink(opts.listen_path.c_str());
		return SP_RAISE_INT(&OSError, "cannot listen on SNR shared socket");
	}
	struct sigaction stop = {};
	stop.sa_handler = shared_signal;
	sigaction(SIGTERM, &stop, NULL);
	sigaction(SIGINT, &stop, NULL);
	signal(SIGPIPE, SIG_IGN);
	SharedServer server(worker, opts, backend);
	fprintf(stderr, "SNBK shared ready backend=%s sessions=%u context=%u initial=%u decode_batch=%u wait_us=%u\n",
		backend == backend_cuda ? "cuda" : "cpu", opts.max_sessions, opts.mode.context, opts.initial_context,
		backend == backend_cuda ? opts.decode_batch : 1, opts.batch_wait_us);
	int result = 0;
	while (!shared_stop) {
		struct pollfd ready = {listener, POLLIN, 0};
		const int available = poll(&ready, 1, 500);
		if (available < 0 && errno != EINTR) {
			result = SP_RAISE_INT(&OSError, "SNR shared listener failed");
			break;
		}
		if (available <= 0)
			continue;
		const int fd = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
		if (fd < 0)
			continue;
		if (server.count.load() >= opts.max_sessions) {
			fprintf(stderr, "SNBK shared session limit reached\n");
			close(fd);
			continue;
		}
		auto *connection = new (std::nothrow) SharedConnection(server, fd);
		if (!connection) {
			close(fd);
			continue;
		}
		server.count++;
		{
			std::lock_guard<std::mutex> lock(server.connections_mutex);
			server.connections.insert(fd);
		}
		unsigned long thread;
		if (sp_thread_create(&thread, shared_client, connection)) {
			std::lock_guard<std::mutex> lock(server.connections_mutex);
			server.connections.erase(fd);
			close(fd);
			delete connection;
			server.count--;
			continue;
		}
		sp_thread_detach(thread);
	}
	close(listener);
	unlink(opts.listen_path.c_str());
	{
		std::lock_guard<std::mutex> lock(server.connections_mutex);
		for (int fd : server.connections)
			shutdown(fd, SHUT_RDWR);
	}
	while (server.count.load())
		usleep(10000);
	server.gate.report();
	return result;
}

/** @brief Relay an already authorized SSH stream without changing SNBK frames. */
static int shared_proxy(const Options &opts, int out)
{
	struct sockaddr_un addr = {};
	if (shared_address(opts.connect_path, &addr) < 0)
		return -1;
	int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return SP_RAISE_INT(&OSError, "cannot create SNR proxy socket");
	signal(SIGPIPE, SIG_IGN);
	int rc = -1;
	if (connect(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) < 0) {
		close(fd);
		return SP_RAISE_INT(&OSError, "SNR shared worker unavailable");
	}
	std::string identity = shared_identity(opts);
	uint8_t header[4], ack = 1;
	ffn::FfnProtocol::put32(header, static_cast<uint32_t>(identity.size()));
	if (ffn::FfnProtocol::transfer(fd, header, 4, true, false) < 0 ||
	    ffn::FfnProtocol::transfer(fd, reinterpret_cast<uint8_t *>(identity.data()), identity.size(), true, false) < 0 ||
	    ffn::FfnProtocol::transfer(fd, &ack, 1, false, false) < 0 || ack) {
		close(fd);
		return SP_RAISE_INT(&RuntimeError, "SNR shared admission refused (capacity or configuration)");
	}
	/* FfnProtocol put the socket in non-blocking mode. Relay complete
	 * available chunks with a bounded write deadline, one direction at a time. */
	struct pollfd fds[] = {{STDIN_FILENO, POLLIN, 0}, {fd, POLLIN, 0}};
	uint8_t buf[65536];
	for (;;) {
		const int ready = poll(fds, 2, -1);
		if (ready < 0 && errno == EINTR)
			continue;
		if (ready <= 0)
			break;
		if (fds[0].revents) {
			const ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
			if (n <= 0) {
				shutdown(fd, SHUT_WR);
				fds[0].fd = -1;
			} else if (ffn::FfnProtocol::transfer(fd, buf, static_cast<size_t>(n), true, false) < 0)
				break;
		}
		if (fds[1].revents) {
			const ssize_t n = read(fd, buf, sizeof(buf));
			if (n == 0) { rc = 0; break; }
			if (n < 0) {
				if (errno == EAGAIN || errno == EINTR)
					continue;
				break;
			}
			if (ffn::FfnProtocol::transfer(out, buf, static_cast<size_t>(n), true, false) < 0)
				break;
		}
	}
	close(fd);
	return rc;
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
				       opts.mode.version == speculative_version, opts.decode_batch);
		ConnectionState single;
		if (!rc && opts.listen_path.empty())
			rc = worker.open_state(&single, opts.mode.context, opts.mode.context, false);
		if (rc < 0 && selected.cuda && selected.automatic &&
		    (sp_err_is(&MemoryError) || sp_err_is(&RuntimeError))) {
			worker.release_state(&single);
			worker.close();
			ggml_backend_free(backend);
			block_fallback();
			selected.cuda = false;
			continue;
		}
		if (!rc && !opts.listen_path.empty()) {
			const uint64_t overhead = (selected.cuda ? needed : plan.total()) - plan.states +
				plan.recurrent_states;
			const uint64_t budget = static_cast<uint64_t>(opts.memory_limit) * mebibyte;
			if (budget <= overhead)
				rc = SP_RAISE_INT(&MemoryError, "SNR shared budget leaves no session memory");
			else {
				worker.shared_budget(plan, opts.mode.context, budget - overhead);
				rc = shared_listen(worker, opts, selected.cuda ? backend_cuda : backend_cpu);
			}
		} else if (!rc) {
			worker.activate(&single);
			fprintf(stderr, "SNBK ready backend=%s version=%u blocks=%u context=%u\n",
				selected.cuda ? "cuda" : "cpu", opts.mode.version, opts.mode.blocks, opts.mode.context);
			rc = BlockProtocol::serve(STDIN_FILENO, out, selected.cuda ? backend_cuda : backend_cpu,
					  &worker, opts.mode);
		}
		worker.release_state(&single);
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
		       "[--hc-dir ABSOLUTE] [--device N] [--threads N] [--memory-limit MIB] "
		       "[--listen SOCKET [--max-sessions N] [--initial-context N] [--decode-batch 1|2|3] [--batch-wait-us N] | --connect SOCKET]\n");
		return 0;
	}

	out = snr::block::block_output();
	if (out >= 0) {
		if (!snr::block::block_options(argc, argv, &opts))
			rc = opts.connect_path.empty() ? snr::block::block_run(opts, out) :
				snr::block::shared_proxy(opts, out);
		close(out);
	}
	if (rc < 0) {
		fprintf(stderr, "SNR: %s\n", sp_err_format());
		return 1;
	}

	return 0;
}
