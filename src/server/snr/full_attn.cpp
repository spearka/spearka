/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Full attention of one block, following build_layer_attn(), build_qsa_sel() and
 * build_attn_qsa() of qwen4exp.cpp, llama.cpp revision 489b7443.
 */

#include <server/snr/block_roster.h>
#include <server/snr/full_attn.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace snr::attention {

/* The reference pads its graphs to these numbers of cells and pools. */

constexpr int64_t cell_padding = 256;
constexpr int64_t pool_padding = 64;

/* More than the tensors of the largest graph, whose pooling loop has max_ratio steps. */

constexpr size_t graph_tensors = 160;

/* Fields that change the attention or the RoPE, and that no known Qwen4exp model has. */

static const char *const refused_keys[] = {
	"qwen4exp.rope.scale_linear",
	"qwen4exp.rope.section_order",
	"qwen4exp.attention.scale",
	"qwen4exp.attention.causal"
};

static const char *const refused_prefix = "qwen4exp.rope.scaling.";

/* Merged projection, biases, and a weight that only a linear-attention block has. */

static const char *const refused_weights[] = {
	"attn_qkv.weight",
	"attn_qkv.bias",
	"attn_q.bias",
	"attn_k.bias",
	"attn_v.bias",
	"attn_output.bias",
	"ssm_out.weight"
};

/** @brief Reads a bounded, non-zero integer. @exception ValueError if it is invalid. */

static int attention_integer(const gguf_context *meta, const char *key, int64_t maximum,
			     int64_t *value)
{
	const int64_t id = gguf_find_key(meta, key);

	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped metadata: %s", key);

	*value = gguf_get_val_u32(meta, id);
	if (!*value || *value > maximum)
		return SP_RAISE_INT(&ValueError, "unsupported value: %s", key);

	return 0;
}

/** @brief Reads a finite, positive number. @exception ValueError if it is invalid. */

static int attention_float(const gguf_context *meta, const char *key, float *value)
{
	const int64_t id = gguf_find_key(meta, key);

	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_FLOAT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped metadata: %s", key);

	*value = gguf_get_val_f32(meta, id);
	if (!std::isfinite(*value) || *value <= 0.0f)
		return SP_RAISE_INT(&ValueError, "unsupported value: %s", key);

	return 0;
}

/** @brief Finds an array of 32-bit integers. @exception ValueError if it is not one. */

static int attention_array(const gguf_context *meta, const char *key, int64_t *id)
{
	*id = gguf_find_key(meta, key);
	if (*id < 0 || gguf_get_kv_type(meta, *id) != GGUF_TYPE_ARRAY ||
	    (gguf_get_arr_type(meta, *id) != GGUF_TYPE_INT32 &&
	     gguf_get_arr_type(meta, *id) != GGUF_TYPE_UINT32))
		return SP_RAISE_INT(&ValueError, "missing or mistyped metadata: %s", key);

	return 0;
}

/** @brief Gives an entry of such an array. A large unsigned value becomes negative. */

static int32_t attention_entry(const gguf_context *meta, int64_t id, size_t index)
{
	return static_cast<const int32_t *>(gguf_get_arr_data(meta, id))[index];
}

/** @brief Reads the sizes of the block. @exception ValueError if one is not supported. */

int Stage::read_dimensions(const gguf_context *meta)
{
	int64_t value_dim;

	if (attention_integer(meta, "qwen4exp.embedding_length", max_hidden, &hidden) < 0 ||
	    attention_integer(meta, "qwen4exp.context_length", INT32_MAX, &context) < 0 ||
	    attention_integer(meta, "qwen4exp.attention.head_count", max_heads, &heads) < 0 ||
	    attention_integer(meta, "qwen4exp.attention.head_count_kv", max_heads, &kv_heads) < 0 ||
	    attention_integer(meta, "qwen4exp.attention.key_length", max_head_dim, &head_dim) < 0 ||
	    attention_integer(meta, "qwen4exp.attention.value_length", max_head_dim,
			      &value_dim) < 0 ||
	    attention_integer(meta, "qwen4exp.attention.indexer.head_count", max_index_heads,
			      &index_heads) < 0 ||
	    attention_integer(meta, "qwen4exp.attention.indexer.key_length", max_index_dim,
			      &index_dim) < 0 ||
	    attention_integer(meta, "qwen4exp.attention.indexer.top_k", max_budget, &budget) < 0 ||
	    attention_float(meta, "qwen4exp.attention.layer_norm_rms_epsilon", &eps) < 0)
		return -1;

	/* GGML aborts on a query whose rows are not aligned on 16 bytes. */

	if (heads % kv_heads || value_dim != head_dim || head_dim % 4 || index_dim % 2)
		return SP_RAISE_INT(&ValueError, "inconsistent attention dimensions");

	return 0;
}

/**
 * @brief Reads the interleaved M-RoPE, IMRoPE.
 *
 * Every rotated pair must belong to the time, height or width section. The other
 * pairs would use a fourth position, which a text token does not define.
 *
 * @return 0 on success, -1 with pending ValueError.
 */

int Stage::read_rope(const gguf_context *meta)
{
	const char *const key = "qwen4exp.rope.dimension_sections";
	int64_t id, pair, sum = 0;
	size_t i;

	if (attention_integer(meta, "qwen4exp.rope.dimension_count", max_head_dim, &rotary) < 0 ||
	    attention_float(meta, "qwen4exp.rope.freq_base", &freq_base) < 0 ||
	    attention_array(meta, key, &id) < 0)
		return -1;
	if (rotary % 2 || rotary > head_dim || rotary > index_dim)
		return SP_RAISE_INT(&ValueError, "inconsistent RoPE dimensions");
	if (gguf_get_arr_n(meta, id) != GGML_MROPE_SECTIONS)
		return SP_RAISE_INT(&ValueError, "%s must have %d entries", key, GGML_MROPE_SECTIONS);

	for (i = 0; i < GGML_MROPE_SECTIONS; i++) {
		sections[i] = attention_entry(meta, id, i);
		if (sections[i] < 0 || sections[i] > max_head_dim)
			return SP_RAISE_INT(&ValueError, "unsupported value: %s", key);
		sum += sections[i];
	}
	if (sum != rotary / 2)
		return SP_RAISE_INT(&ValueError, "%s does not cover the rotated dimensions", key);
	for (pair = 0; pair < sum; pair++)
		if (pair >= 3 * static_cast<int64_t>(sections[pair % 3]))
			return SP_RAISE_INT(&ValueError, "%s cannot be interleaved", key);

	return 0;
}

/** @brief Reads the pool size of the block. @exception ValueError if it is not supported. */

int Stage::read_ratio(const gguf_context *meta)
{
	const char *const ratios = "qwen4exp.attention.compress_ratios";
	BlockRoster roster;
	int64_t id, common = 0;
	int32_t entry;
	size_t i;
	bool linear;

	if (BlockRoster::create(&roster, meta, layer) < 0 || roster.attention(meta, &linear) < 0)
		return -1;
	if (linear)
		return SP_RAISE_INT(&ValueError, "block %u is a linear-attention block, not a full one",
				    layer);

	if (attention_array(meta, ratios, &id) < 0 || roster.check_array(meta, id) < 0)
		return -1;
	for (i = 0; i < gguf_get_arr_n(meta, id); i++) {
		entry = attention_entry(meta, id, i);
		if (!entry)
			continue;

		/* The reference needs one ratio for all the QSA blocks, above 1. */

		if (entry < 2 || entry > max_ratio || (common && entry != common) || budget % entry)
			return SP_RAISE_INT(&ValueError, "unsupported value: %s", ratios);
		common = entry;
	}
	ratio = attention_entry(meta, id, layer);

	return 0;
}

/** @brief Checks the model and reads its fields. @exception ValueError if one is refused. */

int Stage::read_metadata(const gguf_context *meta)
{
	int64_t id;

	id = gguf_find_key(meta, "general.architecture");
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_STRING ||
	    strcmp(gguf_get_val_str(meta, id), "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "expected qwen4exp");

	for (const char *key : refused_keys)
		if (gguf_find_key(meta, key) >= 0)
			return SP_RAISE_INT(&ValueError, "unsupported metadata: %s", key);
	for (id = 0; id < gguf_get_n_kv(meta); id++)
		if (!strncmp(gguf_get_key(meta, id), refused_prefix, strlen(refused_prefix)))
			return SP_RAISE_INT(&ValueError, "unsupported metadata: %s",
					    gguf_get_key(meta, id));

	if (read_dimensions(meta) < 0 || read_rope(meta) < 0)
		return -1;

	return read_ratio(meta);
}

/** @brief Checks and loads the weights, once the shards are open. See create(). */

int Stage::load(const WeightShards &shards)
{
	std::vector<WeightSpec> specs(weight_count);

	if (read_metadata(shards.metadata()) < 0)
		return -1;
	for (const char *suffix : refused_weights)
		if (shards.holds(BlockRoster::name(layer, suffix)))
			return SP_RAISE_INT(&ValueError, "unsupported tensor: %s",
					    BlockRoster::name(layer, suffix).c_str());

	/* The query projection also gives the output gate, interleaved for each head. */

	specs[weight_q] = {"attn_q.weight", hidden, 2 * head_dim * heads, true};
	specs[weight_k] = {"attn_k.weight", hidden, head_dim * kv_heads, true};
	specs[weight_v] = {"attn_v.weight", hidden, head_dim * kv_heads, true};
	specs[weight_out] = {"attn_output.weight", head_dim * heads, hidden, true};
	specs[weight_q_norm] = {"attn_q_norm.weight", head_dim, 1, false};
	specs[weight_k_norm] = {"attn_k_norm.weight", head_dim, 1, false};
	specs[weight_index_q] = {"indexer.q_proj.weight", hidden, index_dim * index_heads, true};
	specs[weight_index_k] = {"indexer.k_proj.weight", hidden, index_dim, true};
	specs[weight_index_q_norm] = {"indexer.q_norm.weight", index_dim, 1, false};
	specs[weight_index_k_norm] = {"indexer.k_norm.weight", index_dim, 1, false};
	for (WeightSpec &spec : specs)
		spec.name = BlockRoster::name(layer, spec.name.c_str());

	return shards.load(specs, backend, &ctx, &buffer, weights);
}

int Stage::create(Stage *self, ggml_backend_t backend, const std::vector<std::string> &paths,
		  uint32_t layer)
{
	WeightShards shards = {};
	int rc;

	if (!backend)
		return SP_RAISE_INT(&ValueError, "provide a backend");

	self->backend = backend;
	self->layer = layer;
	rc = WeightShards::open(&shards, paths);
	if (!rc)
		rc = self->load(shards);
	shards.close();

	/* A partly loaded stage must not run. */

	if (rc < 0)
		self->close();

	return rc;
}

void Stage::close(void)
{
	if (buffer)
		ggml_backend_buffer_free(buffer);
	if (ctx)
		ggml_free(ctx);

	buffer = NULL;
	ctx = NULL;
}

int Stage::open(Sequence *sequence, int64_t capacity) const
{
	ggml_init_params params = {4 * ggml_tensor_overhead(), NULL, true};
	const int64_t width = head_dim * kv_heads;
	int64_t cells;

	if (!buffer)
		return SP_RAISE_INT(&ValueError, "the attention weights are not loaded");
	if (sequence->ctx)
		return SP_RAISE_INT(&ValueError, "the sequence is already open");
	if (capacity < 1 || capacity > max_positions || capacity > context)
		return SP_RAISE_INT(&ValueError, "unsupported sequence capacity: %lld",
				    static_cast<long long>(capacity));

	sequence->ctx = ggml_init(params);
	if (!sequence->ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the cache context");

	cells = GGML_PAD(capacity, cell_padding);
	sequence->keys = ggml_new_tensor_2d(sequence->ctx, GGML_TYPE_F16, width, cells);
	sequence->values = ggml_new_tensor_2d(sequence->ctx, GGML_TYPE_F16, width, cells);
	if (ratio) {
		sequence->raw = ggml_new_tensor_2d(sequence->ctx, GGML_TYPE_F16, index_dim, cells);
		sequence->pooled = ggml_new_tensor_2d(sequence->ctx, GGML_TYPE_F16, index_dim,
						      GGML_PAD(cells / ratio + 1, pool_padding));
	}

	sequence->buffer = ggml_backend_alloc_ctx_tensors(sequence->ctx, backend);
	if (!sequence->buffer) {
		sequence->close();
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the cache");
	}
	ggml_backend_buffer_clear(sequence->buffer, 0);

	sequence->owner = this;
	sequence->capacity = capacity;
	sequence->tokens = 0;

	return 0;
}

int Stage::grow(Sequence *sequence, int64_t capacity) const
{
	if (sequence->owner != this || capacity <= sequence->capacity)
		return SP_RAISE_INT(&ValueError, "invalid cache growth");
	std::vector<uint8_t> chunk(4 * 1024 * 1024);
	Sequence next;
	if (open(&next, capacity) < 0)
		return -1;
	const ggml_tensor *src[] = {sequence->keys, sequence->values, sequence->raw, sequence->pooled};
	ggml_tensor *dst[] = {next.keys, next.values, next.raw, next.pooled};
	/* Bounded staging, even for a long context; copy only valid FP16 rows. */
	for (size_t i = 0; i < 4; i++) {
		if (!src[i])
			continue;
		const int64_t n = i == 3 ? sequence->tokens / ratio : sequence->tokens;
		const size_t bytes = static_cast<size_t>(n) * src[i]->nb[1];
		for (size_t pos = 0; pos < bytes; pos += chunk.size()) {
			const size_t size = std::min(chunk.size(), bytes - pos);
			ggml_backend_tensor_get(src[i], chunk.data(), pos, size);
			ggml_backend_tensor_set(dst[i], chunk.data(), pos, size);
		}
	}
	next.tokens = sequence->tokens;
	using std::swap;
	swap(sequence->ctx, next.ctx);
	swap(sequence->buffer, next.buffer);
	swap(sequence->keys, next.keys);
	swap(sequence->values, next.values);
	swap(sequence->raw, next.raw);
	swap(sequence->pooled, next.pooled);
	swap(sequence->capacity, next.capacity);
	next.close();
	return 0;
}

void Sequence::close(void)
{
	if (buffer)
		ggml_backend_buffer_free(buffer);
	if (ctx)
		ggml_free(ctx);

	buffer = NULL;
	ctx = NULL;
	owner = NULL;
	keys = NULL;
	values = NULL;
	raw = NULL;
	pooled = NULL;
	tokens = 0;
	capacity = 0;
}

size_t Stage::snapshot_bytes(const Sequence &sequence) const
{
	size_t bytes = static_cast<size_t>(sequence.tokens) *
		(sequence.keys->nb[1] + sequence.values->nb[1]);
	if (ratio)
		bytes += static_cast<size_t>(sequence.tokens) * sequence.raw->nb[1] +
			static_cast<size_t>(sequence.tokens / ratio) * sequence.pooled->nb[1];
	return bytes;
}

int Stage::save(const Sequence &sequence, Snapshot *snapshot) const
{
	if (sequence.owner != this || sequence.tokens < 0 || sequence.tokens > sequence.capacity)
		return SP_RAISE_INT(&ValueError, "invalid sequence for checkpoint");
	const ggml_tensor *tensors[] = {sequence.keys, sequence.values, sequence.raw, sequence.pooled};
	snapshot->tokens = sequence.tokens;
	for (size_t i = 0; i < 4; i++) {
		const int64_t count = i == 3 && ratio ? sequence.tokens / ratio : sequence.tokens;
		auto &rows = snapshot->rows[i];
		rows.resize(tensors[i] ? static_cast<size_t>(count) * tensors[i]->nb[1] : 0);
		if (!rows.empty())
			ggml_backend_tensor_get(tensors[i], rows.data(), 0, rows.size());
	}
	return 0;
}

int Stage::restore(Sequence *sequence, const Snapshot &snapshot) const
{
	if (sequence->owner != this || snapshot.tokens < 0 || snapshot.tokens > sequence->capacity)
		return SP_RAISE_INT(&ValueError, "invalid checkpoint for sequence");
	ggml_tensor *tensors[] = {sequence->keys, sequence->values, sequence->raw, sequence->pooled};
	for (size_t i = 0; i < 4; i++) {
		const int64_t count = i == 3 && ratio ? snapshot.tokens / ratio : snapshot.tokens;
		const size_t expected = tensors[i] ? static_cast<size_t>(count) * tensors[i]->nb[1] : 0;
		if (snapshot.rows[i].size() != expected)
			return SP_RAISE_INT(&ValueError, "invalid checkpoint cache size");
	}
	/* Padding is included in GGML matrix operations, even for masked cells. */
	ggml_backend_buffer_clear(sequence->buffer, 0);
	for (size_t i = 0; i < 4; i++)
		if (!snapshot.rows[i].empty())
			ggml_backend_tensor_set(tensors[i], snapshot.rows[i].data(), 0, snapshot.rows[i].size());
	sequence->tokens = snapshot.tokens;
	return 0;
}

Stage::Span Stage::span(const Sequence &sequence, int64_t tokens) const
{
	const int64_t total = sequence.tokens + tokens;
	Span span = {};

	span.first = sequence.tokens;
	span.tokens = tokens;
	span.cells = GGML_PAD(total, cell_padding);
	if (ratio) {
		span.old_pools = span.first / ratio;
		span.pools = total / ratio;

		/* The padding is never empty, so the graph always has a pool to score. */

		span.slots = GGML_PAD(span.pools + 1, pool_padding);
	}

	return span;
}

Stage::Inputs Stage::inputs(ggml_context *run, const Span &span) const
{
	const int64_t added = span.pools - span.old_pools;
	Inputs in = {};

	in.rows = ggml_new_tensor_2d(run, GGML_TYPE_F32, hidden, span.tokens);
	in.positions = ggml_new_tensor_1d(run, GGML_TYPE_I32, 4 * span.tokens);
	in.mask = ggml_new_tensor_2d(run, GGML_TYPE_F16, ratio ? span.slots : span.cells,
				     span.tokens);
	if (ratio) {
		in.blocks = ggml_new_tensor_2d(run, GGML_TYPE_I32, ratio, span.slots);
		in.tail = ggml_new_tensor_2d(run, GGML_TYPE_I32, ratio - 1, span.tokens);
	}
	if (added)
		in.pool_positions = ggml_new_tensor_1d(run, GGML_TYPE_I32, 4 * added);

	return in;
}

/**
 * @brief Gives the M-RoPE positions of text: time, height, width, then the unused one.
 *
 * The first three are equal, as libllama expands the position of a text token.
 */

static std::vector<int32_t> attention_positions(int64_t first, int64_t step, int64_t count)
{
	std::vector<int32_t> positions(static_cast<size_t>(4 * count));
	int64_t plane, i;

	for (plane = 0; plane < 3; plane++)
		for (i = 0; i < count; i++)
			positions[static_cast<size_t>(plane * count + i)] =
				static_cast<int32_t>(first + i * step);

	return positions;
}

/** @brief Copies a whole host array to a tensor of the same size. */

template <typename T> static void attention_set(ggml_tensor *tensor, const std::vector<T> &values)
{
	ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

void Stage::set_inputs(const Inputs &in, const Span &span, const std::vector<float> &rows) const
{
	const ggml_fp16_t hidden_cell = ggml_fp32_to_fp16(-INFINITY);
	const int32_t missing = static_cast<int32_t>(span.cells);
	std::vector<ggml_fp16_t> mask(static_cast<size_t>(ggml_nelements(in.mask)), hidden_cell);
	std::vector<int32_t> blocks, tail;
	int64_t t, i, seen, visible;

	/* A token sees the pools complete up to it, or without QSA all the cells up to it. */

	for (t = 0; t < span.tokens; t++) {
		seen = span.first + t + 1;
		visible = ratio ? seen / ratio : seen;
		for (i = 0; i < visible; i++)
			mask[static_cast<size_t>(t * in.mask->ne[0] + i)] = ggml_fp32_to_fp16(0.0f);

		/* The cells after the last complete pool, newest first. */

		for (i = 0; ratio && i < ratio - 1; i++)
			tail.push_back(i < seen % ratio ? static_cast<int32_t>(seen - 1 - i) : missing);
	}
	for (i = 0; i < span.slots * ratio; i++)
		blocks.push_back(i < span.pools * ratio ? static_cast<int32_t>(i) : missing);

	attention_set(in.rows, rows);
	attention_set(in.positions, attention_positions(span.first, 1, span.tokens));
	attention_set(in.mask, mask);
	if (ratio) {
		attention_set(in.blocks, blocks);
		attention_set(in.tail, tail);
	}

	/* A pooled key takes the position of its first token. */

	if (in.pool_positions)
		attention_set(in.pool_positions, attention_positions(span.old_pools * ratio, ratio,
								     span.pools - span.old_pools));
}

/** @brief Adds an RMS norm with a weight for each dimension. */

static ggml_tensor *attention_norm(ggml_context *run, ggml_tensor *rows, ggml_tensor *weight,
				   float eps)
{
	return ggml_mul(run, ggml_rms_norm(run, rows, eps), weight);
}

/** @brief Gives consecutive rows of a cache tensor. */

static ggml_tensor *attention_cells(ggml_context *run, ggml_tensor *cache, int64_t first,
				    int64_t count)
{
	return ggml_view_2d(run, cache, cache->ne[0], count, cache->nb[1],
			    static_cast<size_t>(first) * cache->nb[1]);
}

/** @brief Adds the rotation of [dim, heads, tokens] rows, without any scaling. */

ggml_tensor *Stage::rope(ggml_context *run, ggml_tensor *rows, ggml_tensor *positions) const
{
	int32_t split[GGML_MROPE_SECTIONS];

	memcpy(split, sections, sizeof(split));

	return ggml_rope_multi(run, rows, positions, NULL, static_cast<int>(rotary), split,
			       GGML_ROPE_TYPE_IMROPE, static_cast<int>(context), freq_base, 1.0f,
			       0.0f, 1.0f, 32.0f, 1.0f);
}

/** @brief Adds the pooled keys of the pools that this run completes, and caches them. */

void Stage::pool(ggml_context *run, ggml_cgraph *graph, const Sequence &sequence, const Span &span,
		 const Inputs &in) const
{
	const int64_t added = span.pools - span.old_pools;
	ggml_tensor *members, *member, *mean;
	int64_t i;

	members = ggml_cast(run, attention_cells(run, sequence.raw, span.old_pools * ratio,
						 added * ratio), GGML_TYPE_F32);
	members = ggml_reshape_3d(run, members, index_dim, ratio, added);

	/* Members are added in the order of the reference, for the same rounding. */

	mean = ggml_cont(run, ggml_view_2d(run, members, index_dim, added, members->nb[2], 0));
	for (i = 1; i < ratio; i++) {
		member = ggml_view_2d(run, members, index_dim, added, members->nb[2],
				      static_cast<size_t>(i) * members->nb[1]);
		mean = ggml_add(run, mean, member);
	}
	mean = ggml_scale(run, mean, 1.0f / static_cast<float>(ratio));

	/* The norm and the rotation come after the mean, so the raw keys have neither. */

	mean = attention_norm(run, mean, weights[weight_index_k_norm], eps);
	mean = rope(run, ggml_reshape_3d(run, mean, index_dim, 1, added), in.pool_positions);
	mean = ggml_reshape_2d(run, mean, index_dim, added);
	ggml_build_forward_expand(graph, ggml_cpy(run, mean, attention_cells(run, sequence.pooled,
									     span.old_pools, added)));
}

/**
 * @brief Adds the QSA selection.
 *
 * The score of a pool is the sum over the index heads of max(q k, 0) / sqrt(index_dim).
 *
 * @param scores  Receives the tensor of the scores, [slots, tokens].
 * @return The attention mask, [cells, tokens]: 0 for the cells of the best pools and
 *         of the incomplete one, -inf for the others.
 */

ggml_tensor *Stage::select(ggml_context *run, ggml_cgraph *graph, const Sequence &sequence,
			   const Span &span, const Inputs &in, ggml_tensor **scores) const
{
	const int64_t best = std::min(span.slots, budget / ratio);
	ggml_tensor *key, *query, *scale, *score, *top, *keep;

	key = ggml_mul_mat(run, weights[weight_index_k], in.rows);
	ggml_build_forward_expand(graph, ggml_cpy(run, key, attention_cells(run, sequence.raw,
									    span.first, span.tokens)));
	if (span.pools > span.old_pools)
		pool(run, graph, sequence, span, in);

	key = ggml_cast(run, attention_cells(run, sequence.pooled, 0, span.slots), GGML_TYPE_F32);
	key = ggml_reshape_3d(run, key, index_dim, 1, span.slots);

	query = ggml_mul_mat(run, weights[weight_index_q], in.rows);
	query = ggml_reshape_3d(run, query, index_dim, index_heads, span.tokens);
	query = rope(run, attention_norm(run, query, weights[weight_index_q_norm], eps), in.positions);

	scale = ggml_fill(run, ggml_new_tensor_2d(run, GGML_TYPE_F32, index_heads, span.tokens),
			  1.0f / sqrtf(static_cast<float>(index_dim)));
	score = ggml_lightning_indexer(run, query, key, scale, in.mask);
	top = ggml_top_k(run, score, static_cast<int>(best));
	keep = ggml_fill(run, ggml_new_tensor_1d(run, GGML_TYPE_F16, span.cells), 0.0f);
	*scores = score;

	return ggml_top_k_mask(run, keep, top, score, in.blocks, in.tail);
}

/** @brief Adds the attention over the cells that the mask keeps, its gate and the output. */

ggml_tensor *Stage::attend(ggml_context *run, ggml_cgraph *graph, const Sequence &sequence,
			   const Span &span, const Inputs &in, ggml_tensor *mask) const
{
	const int64_t tokens = span.tokens;
	const size_t cached_head = ggml_row_size(GGML_TYPE_F16, head_dim);
	ggml_tensor *both, *query, *key, *value, *gate, *out;

	/* Each head has its query, then its gate. */

	both = ggml_mul_mat(run, weights[weight_q], in.rows);
	query = ggml_view_3d(run, both, head_dim, heads, tokens,
			     ggml_row_size(both->type, 2 * head_dim), both->nb[1], 0);
	gate = ggml_view_3d(run, both, head_dim, heads, tokens,
			    ggml_row_size(both->type, 2 * head_dim), both->nb[1],
			    ggml_row_size(both->type, head_dim));
	gate = ggml_sigmoid(run, ggml_cont_2d(run, gate, head_dim * heads, tokens));

	key = ggml_mul_mat(run, weights[weight_k], in.rows);
	key = ggml_reshape_3d(run, key, head_dim, kv_heads, tokens);
	value = ggml_mul_mat(run, weights[weight_v], in.rows);

	query = rope(run, attention_norm(run, query, weights[weight_q_norm], eps), in.positions);
	key = rope(run, attention_norm(run, key, weights[weight_k_norm], eps), in.positions);
	key = ggml_reshape_2d(run, key, head_dim * kv_heads, tokens);

	/* The nodes run in the order they are added: the cache is written before it is read. */

	ggml_build_forward_expand(graph, ggml_cpy(run, key, attention_cells(run, sequence.keys,
									    span.first, tokens)));
	ggml_build_forward_expand(graph, ggml_cpy(run, value, attention_cells(run, sequence.values,
									      span.first, tokens)));

	key = ggml_view_3d(run, sequence.keys, head_dim, kv_heads, span.cells, cached_head,
			   sequence.keys->nb[1], 0);
	value = ggml_view_3d(run, sequence.values, head_dim, kv_heads, span.cells, cached_head,
			     sequence.values->nb[1], 0);
	out = ggml_flash_attn_ext(run, ggml_permute(run, query, 0, 2, 1, 3),
				  ggml_permute(run, key, 0, 2, 1, 3),
				  ggml_permute(run, value, 0, 2, 1, 3), mask,
				  1.0f / sqrtf(static_cast<float>(head_dim)), 0.0f, 0.0f);
	ggml_prec_set_acc(out, GGML_PREC_F32);

	out = ggml_reshape_2d(run, out, head_dim * heads, tokens);

	return ggml_mul_mat(run, weights[weight_out], ggml_mul(run, out, gate));
}

/** @brief Checks the operations of an allocated graph and computes it. @exception RuntimeError */

int Stage::execute(ggml_cgraph *graph) const
{
	int i;

	for (i = 0; i < ggml_graph_n_nodes(graph); i++)
		if (!ggml_backend_supports_op(backend, ggml_graph_node(graph, i)))
			return SP_RAISE_INT(&RuntimeError, "operation not supported by the backend: %s",
					    ggml_op_desc(ggml_graph_node(graph, i)));

	if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "full-attention graph failed");

	return 0;
}

/** @brief Tells whether consecutive FP16 rows of a cache tensor are finite. */

static bool attention_finite(const ggml_tensor *cache, int64_t first, int64_t count)
{
	const size_t stride = cache->nb[1];
	std::vector<ggml_fp16_t> cells(static_cast<size_t>(count * cache->ne[0]));

	if (!count)
		return true;

	ggml_backend_tensor_get(cache, cells.data(), static_cast<size_t>(first) * stride,
				static_cast<size_t>(count) * stride);
	for (ggml_fp16_t cell : cells)
		if (!std::isfinite(ggml_fp16_to_fp32(cell)))
			return false;

	return true;
}

/**
 * @brief Checks the rows that a run added to the cache.
 *
 * A value can overflow FP16 and stay out of the results until a later token selects it.
 *
 * @return 0 on success, -1 with pending ValueError.
 */

int Stage::check_cache(const Sequence &sequence, const Span &span) const
{
	bool finite;

	finite = attention_finite(sequence.keys, span.first, span.tokens) &&
		 attention_finite(sequence.values, span.first, span.tokens);
	if (ratio)
		finite = finite && attention_finite(sequence.raw, span.first, span.tokens) &&
			 attention_finite(sequence.pooled, span.old_pools, span.pools - span.old_pools);
	if (!finite)
		return SP_RAISE_INT(&ValueError, "non-finite attention cache");

	return 0;
}

/** @brief Clears consecutive rows of a cache tensor. */

static void attention_clear(ggml_tensor *cache, int64_t first, int64_t count)
{
	if (count)
		ggml_backend_tensor_memset(cache, 0, static_cast<size_t>(first) * cache->nb[1],
					   static_cast<size_t>(count) * cache->nb[1]);
}

/**
 * @brief Clears the rows of a failed run.
 *
 * GGML multiplies the masked rows too: a NaN left there would reach the next results.
 */

void Stage::wipe(const Sequence &sequence, const Span &span) const
{
	attention_clear(sequence.keys, span.first, span.tokens);
	attention_clear(sequence.values, span.first, span.tokens);
	if (ratio) {
		attention_clear(sequence.raw, span.first, span.tokens);
		attention_clear(sequence.pooled, span.old_pools, span.pools - span.old_pools);
	}
}

int Stage::truncate(Sequence *sequence, int64_t position) const
{
	if (sequence->owner != this || position < 0 || position > sequence->tokens)
		return SP_RAISE_INT(&ValueError, "invalid attention truncation");
	Span excess = {};
	excess.first = position;
	excess.tokens = sequence->tokens - position;
	if (ratio) {
		excess.old_pools = position / ratio;
		excess.pools = sequence->tokens / ratio;
	}
	wipe(*sequence, excess);
	sequence->tokens = position;
	return 0;
}

/** @brief Tells whether all the values are finite. */

static bool attention_finite(const std::vector<float> &values)
{
	for (float value : values)
		if (!std::isfinite(value))
			return false;

	return true;
}

/** @brief Copies the scores and the mask of a computed graph. */

static void attention_selection(const ggml_tensor *score, const ggml_tensor *mask, int64_t first,
				Selection *selection)
{
	std::vector<ggml_fp16_t> cells(static_cast<size_t>(ggml_nelements(mask)));

	selection->first = first;
	selection->tokens = mask->ne[1];
	selection->cells = mask->ne[0];
	selection->slots = score->ne[0];
	selection->scores.resize(static_cast<size_t>(ggml_nelements(score)));
	selection->kept.clear();

	ggml_backend_tensor_get(score, selection->scores.data(), 0, ggml_nbytes(score));
	ggml_backend_tensor_get(mask, cells.data(), 0, ggml_nbytes(mask));
	for (ggml_fp16_t cell : cells)
		selection->kept.push_back(ggml_fp16_to_fp32(cell) > -INFINITY);
}

/**
 * @brief Allocates and executes the graph of one run, then checks what it wrote.
 *
 * Each tensor has its own memory, so the selection can be read after the run.
 *
 * @return 0 on success, -1 with pending error; the new rows are then not valid.
 * @exception ValueError if a result is not finite.
 * @exception RuntimeError if the backend lacks an operation or fails.
 */

int Stage::compute(ggml_context *run, const std::vector<float> &rows, const Sequence &sequence,
		   const Span &span, std::vector<float> *out, Selection *selection) const
{
	const Inputs in = inputs(run, span);
	ggml_cgraph *graph = ggml_new_graph(run);
	ggml_tensor *mask, *output, *score = NULL;
	ggml_backend_buffer_t memory;
	int rc;

	mask = ratio ? select(run, graph, sequence, span, in, &score) : in.mask;
	output = attend(run, graph, sequence, span, in, mask);
	ggml_build_forward_expand(graph, output);

	memory = ggml_backend_alloc_ctx_tensors(run, backend);
	if (!memory)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the full-attention graph");

	set_inputs(in, span, rows);
	rc = execute(graph);
	if (!rc) {
		out->resize(rows.size());
		ggml_backend_tensor_get(output, out->data(), 0, ggml_nbytes(output));
		if (!attention_finite(*out))
			rc = SP_RAISE_INT(&ValueError, "non-finite full-attention result");
		else
			rc = check_cache(sequence, span);
	}
	if (!rc && selection)
		attention_selection(score, mask, span.first, selection);
	ggml_backend_buffer_free(memory);

	return rc;
}

/** @brief Checks the input and the sequence of a run. @exception ValueError if one is invalid. */

int Stage::check(const std::vector<float> &rows, const Sequence &sequence) const
{
	const size_t width = static_cast<size_t>(hidden);

	if (!buffer)
		return SP_RAISE_INT(&ValueError, "the attention weights are not loaded");
	if (sequence.owner != this)
		return SP_RAISE_INT(&ValueError, "the sequence was not opened by this stage");
	if (rows.empty() || rows.size() % width ||
	    rows.size() / width > static_cast<size_t>(max_tokens))
		return SP_RAISE_INT(&ValueError, "input must hold 1 to %d complete tokens",
				    static_cast<int>(max_tokens));
	if (static_cast<int64_t>(rows.size() / width) > sequence.capacity - sequence.tokens)
		return SP_RAISE_INT(&ValueError, "the sequence is full: %lld tokens of %lld",
				    static_cast<long long>(sequence.tokens),
				    static_cast<long long>(sequence.capacity));
	if (!attention_finite(rows))
		return SP_RAISE_INT(&ValueError, "non-finite input");

	return 0;
}

int Stage::run(const std::vector<float> &rows, Sequence *sequence, std::vector<float> *out,
	       Selection *selection) const
{
	ggml_init_params params = {graph_tensors * ggml_tensor_overhead() + ggml_graph_overhead(),
				   NULL, true};
	ggml_context *run_ctx;
	Span added;
	int rc;

	if (check(rows, *sequence) < 0)
		return -1;
	if (selection && !ratio)
		return SP_RAISE_INT(&ValueError, "a dense block has no QSA selection");

	run_ctx = ggml_init(params);
	if (!run_ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the graph context");

	added = span(*sequence, static_cast<int64_t>(rows.size()) / hidden);
	rc = compute(run_ctx, rows, *sequence, added, out, selection);
	ggml_free(run_ctx);

	/* The new rows join the sequence only after a complete run. */

	if (rc < 0)
		wipe(*sequence, added);
	else
		sequence->tokens += added.tokens;

	return rc;
}

}
