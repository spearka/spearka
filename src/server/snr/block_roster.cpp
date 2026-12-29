/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Main-block range of a model, following load_hparams() and n_layer() of llama.cpp. */

#include <server/snr/block_roster.h>

namespace snr {

constexpr const char *key_blocks = "qwen4exp.block_count";
constexpr const char *key_nextn = "qwen4exp.nextn_predict_layers";
constexpr const char *key_recurrent = "qwen4exp.attention.recurrent_layers";

/** @brief Reads a uint32 field. @exception ValueError if it is missing or mistyped. */

static int roster_u32(const gguf_context *meta, const char *key, uint32_t *value)
{
	const int64_t id = gguf_find_key(meta, key);

	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped metadata: %s", key);

	*value = gguf_get_val_u32(meta, id);

	return 0;
}

int BlockRoster::create(BlockRoster *self, const gguf_context *meta, uint32_t layer)
{
	uint32_t nextn = 0;

	self->layer = layer;
	self->blocks = 0;
	if (!layer && gguf_find_key(meta, key_blocks) < 0)
		return 0;

	if (roster_u32(meta, key_blocks, &self->blocks) < 0)
		return -1;
	if (gguf_find_key(meta, key_nextn) >= 0 && roster_u32(meta, key_nextn, &nextn) < 0)
		return -1;
	if (nextn >= self->blocks)
		return SP_RAISE_INT(&ValueError, "invalid block count: %u, with %u MTP blocks",
				    self->blocks, nextn);
	if (layer >= self->blocks - nextn)
		return SP_RAISE_INT(&ValueError, "layer %u is out of range: the model has %u main blocks",
				    layer, self->blocks - nextn);

	return 0;
}

int BlockRoster::check_array(const gguf_context *meta, int64_t id) const
{
	const size_t entries = gguf_get_arr_n(meta, id);

	/* Without a block count, the layer is 0: one entry is enough. */

	if (!entries || (blocks && entries != blocks))
		return SP_RAISE_INT(&ValueError, "%s has %zu entries for %u blocks",
				    gguf_get_key(meta, id), entries, blocks);

	return 0;
}

int BlockRoster::attention(const gguf_context *meta, bool *linear) const
{
	const int64_t id = gguf_find_key(meta, key_recurrent);

	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_ARRAY ||
	    gguf_get_arr_type(meta, id) != GGUF_TYPE_BOOL)
		return SP_RAISE_INT(&ValueError, "missing or mistyped metadata: %s", key_recurrent);
	if (check_array(meta, id) < 0)
		return -1;

	*linear = static_cast<const int8_t *>(gguf_get_arr_data(meta, id))[layer] != 0;

	return 0;
}

std::string BlockRoster::name(uint32_t layer, const char *suffix)
{
	return "blk." + std::to_string(layer) + "." + suffix;
}

bool BlockRoster::holds(const gguf_context *meta, uint32_t layer, const char *suffix)
{
	return gguf_find_tensor(meta, name(layer, suffix).c_str()) >= 0;
}

}
