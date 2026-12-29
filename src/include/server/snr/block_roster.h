/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Position of one main block in a Qwen4exp model, from the metadata of its first shard. */

#ifndef SNR_BLOCK_ROSTER_H
#define SNR_BLOCK_ROSTER_H

#include <common/sp_core.h>

#include <gguf.h>

#include <cstdint>
#include <string>

namespace snr {

/** @brief A main block and the number of blocks of its model. */

class BlockRoster
{
public:
	uint32_t layer;

	/** @brief Declared blocks, the final MTP ones included, or 0 if the model does not say. */

	uint32_t blocks;

	/**
	 * @brief Checks that a layer is one of the main blocks of the model.
	 *
	 * The final MTP blocks are not main blocks. Block 0 is also accepted in a model
	 * without a block count, since every model has it.
	 *
	 * @param self   Receives the block.
	 * @param meta   Metadata of the first shard.
	 * @param layer  Index of the block, from 0.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a count is missing or invalid, or the layer is out of range.
	 */

	static int create(BlockRoster *self, const gguf_context *meta, uint32_t layer);

	/**
	 * @brief Checks that an array field has one entry per block, MTP blocks included.
	 * @param id  Index of an array field.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if the length is different.
	 */

	int check_array(const gguf_context *meta, int64_t id) const;

	/**
	 * @brief Reads the kind of attention of the block from the list of the model.
	 *
	 * The reference derives an absent list from an interval. It is refused here: the
	 * converter always writes the list of a model whose layer types it knows.
	 *
	 * @param linear  Receives true for linear attention, false for full attention.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if the list is missing, mistyped or of another length.
	 */

	int attention(const gguf_context *meta, bool *linear) const;

	/** @brief Gives the full name of a tensor of a block, such as "blk.3.ssm_a". */

	static std::string name(uint32_t layer, const char *suffix);

	/** @brief Tells whether a shard holds a tensor of a block. */

	static bool holds(const gguf_context *meta, uint32_t layer, const char *suffix);
};

}

#endif
