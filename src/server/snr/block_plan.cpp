/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* What the block worker must load, and the memory it needs, from the shard headers only. */

#include <server/snr/block_plan.h>
#include <server/snr/block_roster.h>

#include <cstdio>

namespace snr::block {

/* The full-attention stage pads its cache to this number of tokens. */

constexpr uint64_t cache_padding = 256;

/* The weights that the stages read. Those of the HC and the PLE stay on the client. */

static const char *const stage_prefixes[] = {"attn_", "ssm_", "indexer.", "ffn_"};

/**
 * @brief Finds a weight whose dimensions give the size of a state.
 * @return Its header, or NULL with pending ValueError.
 */

static const ggml_tensor *plan_weight(const WeightShards &shards, uint32_t layer, const char *suffix)
{
	const std::string name = BlockRoster::name(layer, suffix);
	const ggml_tensor *tensor = shards.find(name);

	if (!tensor)
		sp_raise(&ValueError, "missing weight: %s", name.c_str());

	return tensor;
}

int BlockPlan::add(uint64_t *sum, uint64_t bytes)
{
	if (__builtin_add_overflow(*sum, bytes, sum))
		return SP_RAISE_INT(&OverflowError, "the memory of the blocks does not fit in 64 bits");

	return 0;
}

/** @brief Multiplies a size. @return 0, or -1 with pending OverflowError. */

static int plan_scale(uint64_t *bytes, uint64_t factor)
{
	if (__builtin_mul_overflow(*bytes, factor, bytes))
		return SP_RAISE_INT(&OverflowError, "the state of a block does not fit in 64 bits");

	return 0;
}

/**
 * @brief Adds an upper bound of the state of a block.
 * @return 0, or -1 with pending error.
 * @exception ValueError if a weight is missing.
 * @exception OverflowError if the sum does not fit in 64 bits.
 */

int BlockPlan::add_state(const WeightShards &shards, uint32_t layer, const Mode &mode)
{
	const ggml_tensor *first, *second, *conv;
	uint64_t bytes, cells;

	if (full[layer]) {
		first = plan_weight(shards, layer, "attn_k.weight");
		if (!first)
			return -1;
		second = plan_weight(shards, layer, "indexer.k_proj.weight");
		if (!second)
			return -1;

		/*
		 * Keys and values, then raw and pooled index keys, all in FP16. There are never
		 * more pooled rows than cells.
		 */

		cells = (mode.context + cache_padding - 1) / cache_padding * cache_padding;
		bytes = static_cast<uint64_t>(first->ne[1]) + static_cast<uint64_t>(second->ne[1]);
		if (plan_scale(&bytes, cells * 2 * sizeof(ggml_fp16_t)) < 0)
			return -1;

		return add(&states, bytes);
	}

	first = plan_weight(shards, layer, "ssm_norm.weight");
	if (!first)
		return -1;
	second = plan_weight(shards, layer, "ssm_out.weight");
	if (!second)
		return -1;
	conv = plan_weight(shards, layer, "ssm_conv1d.weight");
	if (!conv)
		return -1;

	/* The delta state, then the convolution history, one row shorter than its FP32 kernel. */

	bytes = static_cast<uint64_t>(first->ne[0]);
	if (plan_scale(&bytes, static_cast<uint64_t>(second->ne[0])) < 0 ||
	    plan_scale(&bytes, sizeof(float)) < 0 || add(&states, bytes) < 0)
		return -1;

	if (add(&recurrent_states, bytes) < 0 || add(&recurrent_states, ggml_nbytes(conv)) < 0)
		return -1;
	return add(&states, ggml_nbytes(conv));
}

/** @brief Reads the plan from opened shards. The errors are those of create(). */

int BlockPlan::read(const WeightShards &shards, const Mode &mode)
{
	const gguf_context *meta = shards.metadata();
	BlockRoster roster;
	uint64_t sum = working_memory;
	uint32_t layer;
	bool linear;

	for (layer = 0; layer < mode.blocks; layer++) {
		if (BlockRoster::create(&roster, meta, layer) < 0 || roster.attention(meta, &linear) < 0)
			return -1;
		if (!linear && mode.version != prefix_version && !batched_version(mode.version))
			return SP_RAISE_INT(&ValueError, "block %u is a full-attention block: SNBK version %u "
					    "has no context for it", layer, mode.version);

		full.push_back(!linear);
		for (const char *prefix : stage_prefixes)
			if (add(&weights, shards.bytes(BlockRoster::name(layer, prefix))) < 0)
				return -1;
		if (add_state(shards, layer, mode) < 0)
			return -1;
	}

	/* total() can then add them without a check. */

	if (add(&sum, weights) < 0 || add(&sum, states) < 0)
		return -1;

	return 0;
}

int BlockPlan::create(BlockPlan *self, const std::vector<std::string> &paths, const Mode &mode)
{
	WeightShards shards = {};
	int rc;

	rc = WeightShards::open(&shards, paths);
	if (!rc)
		rc = self->read(shards, mode);
	shards.close();

	return rc;
}

uint64_t BlockPlan::round_up(uint64_t bytes)
{
	return bytes / mebibyte + (bytes % mebibyte ? 1 : 0);
}

uint64_t BlockPlan::total(void) const
{
	return weights + states + working_memory;
}

/** @brief Reads the memory that the kernel can give without swapping. @exception OSError */

static int plan_available(uint64_t *bytes)
{
	FILE *file = fopen("/proc/meminfo", "r");
	unsigned long long kibibytes = 0;
	bool found = false;
	char line[128];

	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open /proc/meminfo");

	while (!found && fgets(line, sizeof(line), file))
		found = sscanf(line, "MemAvailable: %llu kB", &kibibytes) == 1;
	fclose(file);
	if (!found)
		return SP_RAISE_INT(&OSError, "no available memory in /proc/meminfo");

	*bytes = static_cast<uint64_t>(kibibytes) * 1024;

	return 0;
}

int BlockPlan::check_memory(uint64_t limit) const
{
	const unsigned long long needed = round_up(total());
	uint64_t available;

	if (limit && needed > limit)
		return SP_RAISE_INT(&MemoryError, "the blocks need %llu MiB, over the limit of %llu MiB",
				    needed, static_cast<unsigned long long>(limit));

	if (plan_available(&available) < 0)
		return -1;
	if (needed > available / mebibyte)
		return SP_RAISE_INT(&MemoryError, "the blocks need %llu MiB, but the host has %llu MiB "
				    "available", needed,
				    static_cast<unsigned long long>(available / mebibyte));

	return 0;
}

}
