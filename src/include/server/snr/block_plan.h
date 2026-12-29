/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* What the block worker must load, and the memory it needs, from the shard headers only. */

#ifndef SNR_BLOCK_PLAN_H
#define SNR_BLOCK_PLAN_H

#include <common/snr/block.h>
#include <server/snr/weight_shards.h>

#include <cstdint>
#include <string>
#include <vector>

namespace snr::block {

/** @brief The kinds of the blocks 0 to n - 1, and upper bounds of their memory in bytes. */

class BlockPlan
{
	int read(const WeightShards &shards, const Mode &mode);
	int add_state(const WeightShards &shards, uint32_t layer, const Mode &mode);

public:
	/** @brief One entry per block: true for full attention, false for linear attention. */

	std::vector<bool> full;

	uint64_t weights = 0;

	/** @brief The recurrent states and the whole attention caches. */

	uint64_t states = 0;

	/**
	 * @brief Reads the headers of all the shards. No weight is read or allocated.
	 *
	 * The stages check their own weights later. This only stops a run that cannot
	 * succeed before the first block is loaded.
	 *
	 * @param self   New object.
	 * @param paths  All the shards, in order.
	 * @param mode   Blocks to run, from block 0, and the size of the attention caches.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a block is not a main block of the model, if the model does
	 *                       not give its kind, if a version without a context has a
	 *                       full-attention block, or if a shard is invalid.
	 * @exception OSError if a shard cannot be opened.
	 */

	static int create(BlockPlan *self, const std::vector<std::string> &paths, const Mode &mode);

	/** @brief Gives the memory of the worker: weights, states and a fixed working part. */

	uint64_t total(void) const;

	/**
	 * @brief Checks the total against a limit and the available memory of the host.
	 *
	 * @param limit  Limit in MiB, or 0 for none.
	 * @param host   Whether the weights go to the memory of the host.
	 * @return 0, or -1 with pending error.
	 * @exception MemoryError if the total is larger.
	 * @exception OSError if the available memory cannot be read.
	 */

	int check_memory(uint64_t limit, bool host) const;
};

}

#endif
