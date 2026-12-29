/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Export the n-gram hash embedding (PLE) as the package read by client/snr/ple.cpp. */

#include <common/sp_core.h>
#include <common/sp_app.h>
#include <client/snr/ple.h>

#include <ggml.h>
#include <gguf.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

using namespace snr::ple;

constexpr int max_shards = 32;

/* The table takes 11.5 GB: the weights are only copied through a buffer of this size. */

constexpr size_t buffer_size = 1024 * 1024;

constexpr const char *key_arch = "general.architecture";
constexpr const char *key_blocks = "qwen4exp.block_count";
constexpr const char *key_nextn = "qwen4exp.nextn_predict_layers";
constexpr const char *key_hidden = "qwen4exp.embedding_length";
constexpr const char *key_head_dim = "qwen4exp.embedding_length_per_layer_input";
constexpr const char *key_streams = "qwen4exp.hyper_connection.count";
constexpr const char *key_eps = "qwen4exp.attention.layer_norm_rms_epsilon";
constexpr const char *key_layers = "qwen4exp.ple.layers";
constexpr const char *key_ngram = "qwen4exp.ple.ngram_size";
constexpr const char *key_per_gram = "qwen4exp.ple.heads_per_ngram";
constexpr const char *key_kernel = "qwen4exp.ple.conv_kernel";
constexpr const char *key_eos = "qwen4exp.ple.eos_token_id";
constexpr const char *key_image = "qwen4exp.ple.image_token_id";
constexpr const char *key_multipliers = "qwen4exp.ple.layer_multipliers";
constexpr const char *key_offsets = "qwen4exp.ple.head_offsets";
constexpr const char *key_vocab_sizes = "qwen4exp.ple.head_vocab_sizes";

/* All the fields that the package copies from the model. */

static const char *const copied_keys[] = {
	key_arch, key_hidden, key_head_dim, key_streams, key_eps, key_layers, key_ngram, key_per_gram,
	key_kernel, key_eos, key_image, key_multipliers, key_offsets, key_vocab_sizes
};

/* The order of WeightId, without the block prefix. The table and its scale have none. */

static const char *const weight_names[weight_count] = {
	"ple_key.weight",
	"ple_value.weight",
	"ple_norm_key.weight",
	"ple_norm_query.weight",
	"ple_norm_conv.weight",
	"ple_conv1d.weight",
	"per_layer_token_embd.weight",
	"per_layer_token_embd.scale"
};

/** @brief Descriptor of one weight and the place of its bytes in the model. */

struct WeightSource {
	ggml_tensor tensor;
	FILE *file;
	uint64_t start;
	uint64_t bytes;
	bool found;
};

/** @brief The package being built. The shards stay open until the end of the copy. */

struct PleExport {
	gguf_context *package;
	FILE *files[max_shards];
	WeightSource weights[weight_count];
	uint32_t blocks;
	uint32_t nextn;
	uint32_t layer;
	int64_t hidden;
	int64_t streams;
	int64_t heads;
	int64_t head_dim;
	int64_t kernel;
	int64_t rows;
	int64_t declared;
	int64_t total;
};

/** @brief Gives the complete name of a weight. */

static void ple_export_name(char *name, size_t size, int id, uint32_t layer)
{
	if (id < weight_table)
		snprintf(name, size, "blk.%u.%s", layer, weight_names[id]);
	else
		snprintf(name, size, "%s", weight_names[id]);
}

/** @brief Reads a uint32 field. @exception ValueError if it is missing or mistyped. */

static int ple_export_u32(const gguf_context *meta, const char *key, uint32_t *value)
{
	int64_t id;

	id = gguf_find_key(meta, key);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped PLE metadata: %s", key);

	*value = gguf_get_val_u32(meta, id);

	return 0;
}

/** @brief Copies a uint32 field within bounds. @exception ValueError if it is invalid. */

static int ple_export_bounded(gguf_context *package, const gguf_context *meta, const char *key,
			      int64_t minimum, int64_t maximum, int64_t *value)
{
	uint32_t read;

	if (ple_export_u32(meta, key, &read) < 0)
		return -1;
	if (read < minimum || read > maximum)
		return SP_RAISE_INT(&ValueError, "unsupported PLE value: %s", key);

	*value = read;
	gguf_set_val_u32(package, key, read);

	return 0;
}

/** @brief Copies a uint64 array of a known length. @exception ValueError if it is invalid. */

static int ple_export_array(gguf_context *package, const gguf_context *meta, const char *key,
			    int64_t count, uint64_t *values)
{
	const size_t length = static_cast<size_t>(count);
	int64_t id;

	id = gguf_find_key(meta, key);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_ARRAY ||
	    gguf_get_arr_type(meta, id) != GGUF_TYPE_UINT64)
		return SP_RAISE_INT(&ValueError, "missing or mistyped PLE array: %s", key);
	if (gguf_get_arr_n(meta, id) != length)
		return SP_RAISE_INT(&ValueError, "wrong length of the PLE array: %s", key);

	memcpy(values, gguf_get_arr_data(meta, id), length * sizeof(*values));
	gguf_set_arr_data(package, key, GGUF_TYPE_UINT64, values, length);

	return 0;
}

/**
 * @brief Finds the PLE block of the model. The reference supports only one.
 *
 * The block count includes the final MTP blocks, whose number is optional.
 *
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the block is missing, not unique or not a main one.
 */

static int ple_export_layer(PleExport *self, const gguf_context *meta)
{
	int64_t id;
	gguf_type type;

	id = gguf_find_key(meta, key_layers);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_ARRAY)
		return SP_RAISE_INT(&ValueError, "missing or mistyped PLE array: %s", key_layers);
	type = gguf_get_arr_type(meta, id);
	if (type != GGUF_TYPE_UINT32 && type != GGUF_TYPE_INT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped PLE array: %s", key_layers);
	if (gguf_get_arr_n(meta, id) != 1)
		return SP_RAISE_INT(&ValueError, "wrong length of the PLE array: %s", key_layers);
	memcpy(&self->layer, gguf_get_arr_data(meta, id), sizeof(self->layer));

	if (ple_export_u32(meta, key_blocks, &self->blocks) < 0)
		return -1;
	if (gguf_find_key(meta, key_nextn) >= 0 && ple_export_u32(meta, key_nextn, &self->nextn) < 0)
		return -1;
	if (self->blocks > INT32_MAX || self->nextn >= self->blocks)
		return SP_RAISE_INT(&ValueError, "invalid block count: %u, with %u MTP blocks",
				    self->blocks, self->nextn);
	if (self->layer >= self->blocks - self->nextn)
		return SP_RAISE_INT(&ValueError, "PLE block %u is out of range: the model has %u blocks",
				    self->layer, self->blocks - self->nextn);

	gguf_set_arr_data(self->package, key_layers, type, &self->layer, 1);
	gguf_set_val_u32(self->package, "snr.ple_package.version", 1);
	gguf_set_val_u32(self->package, "snr.ple_package.layer", self->layer);

	return 0;
}

/**
 * @brief Copies the constants of the hash and computes the rows that the table must have.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a field is invalid or a head range exceeds an int32 index.
 */

static int ple_export_hash(PleExport *self, const gguf_context *meta)
{
	uint64_t multipliers[max_ngram], offsets[max_heads], sizes[max_heads];
	int64_t ngram, per_gram, token, h;

	if (ple_export_bounded(self->package, meta, key_ngram, 2, max_ngram, &ngram) < 0 ||
	    ple_export_bounded(self->package, meta, key_per_gram, 1, max_heads, &per_gram) < 0 ||
	    ple_export_bounded(self->package, meta, key_eos, 0, INT32_MAX, &token) < 0)
		return -1;
	if (gguf_find_key(meta, key_image) >= 0 &&
	    ple_export_bounded(self->package, meta, key_image, 0, INT32_MAX, &token) < 0)
		return -1;

	self->heads = (ngram - 1) * per_gram;
	if (self->heads > max_heads)
		return SP_RAISE_INT(&ValueError, "too many PLE heads");

	if (ple_export_array(self->package, meta, key_multipliers, ngram, multipliers) < 0 ||
	    ple_export_array(self->package, meta, key_offsets, self->heads, offsets) < 0 ||
	    ple_export_array(self->package, meta, key_vocab_sizes, self->heads, sizes) < 0)
		return -1;

	for (h = 0; h < self->heads; h++) {
		if (!sizes[h] || sizes[h] > INT32_MAX || offsets[h] > INT32_MAX ||
		    offsets[h] + sizes[h] > INT32_MAX)
			return SP_RAISE_INT(&ValueError, "PLE head %d has an invalid row range",
					    static_cast<int>(h));
		self->rows = std::max(self->rows, static_cast<int64_t>(offsets[h] + sizes[h]));
	}

	return 0;
}

/**
 * @brief Checks the metadata of the first shard and copies what the client needs.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a field is missing, mistyped or out of range.
 */

static int ple_export_metadata(PleExport *self, const gguf_context *meta)
{
	int64_t id;
	float eps;

	id = gguf_find_key(meta, key_arch);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_STRING ||
	    strcmp(gguf_get_val_str(meta, id), "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "expected qwen4exp");
	gguf_set_val_str(self->package, key_arch, "qwen4exp");

	if (ple_export_layer(self, meta) < 0 || ple_export_hash(self, meta) < 0)
		return -1;
	if (ple_export_bounded(self->package, meta, key_hidden, 1, max_hidden, &self->hidden) < 0 ||
	    ple_export_bounded(self->package, meta, key_streams, 2, max_streams, &self->streams) < 0 ||
	    ple_export_bounded(self->package, meta, key_head_dim, 1, max_hidden, &self->head_dim) < 0 ||
	    ple_export_bounded(self->package, meta, key_kernel, 2, max_kernel, &self->kernel) < 0)
		return -1;
	if (self->head_dim * self->heads != self->hidden)
		return SP_RAISE_INT(&ValueError, "the PLE heads do not fill one embedding");

	id = gguf_find_key(meta, key_eps);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_FLOAT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped PLE metadata: %s", key_eps);
	eps = gguf_get_val_f32(meta, id);
	if (!std::isfinite(eps) || eps <= 0)
		return SP_RAISE_INT(&ValueError, "invalid RMSNorm epsilon");
	gguf_set_val_f32(self->package, key_eps, eps);

	return 0;
}

/** @brief Tells whether a field has the type and the value of the one in the package. */

static bool ple_export_same(const gguf_context *package, int64_t own, const gguf_context *meta,
			    int64_t id)
{
	gguf_type type = gguf_get_kv_type(package, own);
	size_t count;

	if (gguf_get_kv_type(meta, id) != type)
		return false;
	if (type == GGUF_TYPE_STRING)
		return !strcmp(gguf_get_val_str(meta, id), gguf_get_val_str(package, own));

	/* Every scalar of the package has 32 bits. An array has 32 or 64. */

	if (type != GGUF_TYPE_ARRAY)
		return !memcmp(gguf_get_val_data(meta, id), gguf_get_val_data(package, own),
			       sizeof(uint32_t));

	type = gguf_get_arr_type(package, own);
	count = gguf_get_arr_n(package, own);

	return gguf_get_arr_type(meta, id) == type && gguf_get_arr_n(meta, id) == count &&
	       !memcmp(gguf_get_arr_data(meta, id), gguf_get_arr_data(package, own),
		       count * (type == GGUF_TYPE_UINT64 ? sizeof(uint64_t) : sizeof(uint32_t)));
}

/**
 * @brief Checks that a later shard does not contradict the metadata of the first one.
 *
 * A split model normally has it only in its first shard.
 *
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a field is added, or repeated with another type or value.
 */

static int ple_export_same_metadata(const PleExport *self, const gguf_context *meta)
{
	uint32_t blocks = self->blocks, nextn = self->nextn;
	int64_t id, own;

	/* These two counts are not copied to the package. */

	if ((gguf_find_key(meta, key_blocks) >= 0 && ple_export_u32(meta, key_blocks, &blocks) < 0) ||
	    (gguf_find_key(meta, key_nextn) >= 0 && ple_export_u32(meta, key_nextn, &nextn) < 0))
		return -1;
	if (blocks != self->blocks || nextn != self->nextn)
		return SP_RAISE_INT(&ValueError, "conflicting metadata between shards: block count");

	for (const char *key : copied_keys) {
		id = gguf_find_key(meta, key);
		if (id < 0)
			continue;

		own = gguf_find_key(self->package, key);
		if (own < 0 || !ple_export_same(self->package, own, meta, id))
			return SP_RAISE_INT(&ValueError, "conflicting metadata between shards: %s", key);
	}

	return 0;
}

/**
 * @brief Checks the position of a shard in the split. A single file may be unsplit.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the shards are incomplete, reordered or inconsistent.
 */

static int ple_export_split(PleExport *self, const gguf_context *meta, int index, int count)
{
	int64_t field, declared;

	field = gguf_find_key(meta, "split.count");
	if (field < 0 && count == 1) {
		self->declared = gguf_get_n_tensors(meta);
		return 0;
	}
	if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_UINT16 ||
	    gguf_get_val_u16(meta, field) != count)
		return SP_RAISE_INT(&ValueError, "incorrect split count");

	field = gguf_find_key(meta, "split.no");
	if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_UINT16 ||
	    gguf_get_val_u16(meta, field) != index)
		return SP_RAISE_INT(&ValueError, "incorrect split order");

	field = gguf_find_key(meta, "split.tensors.count");
	if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_INT32)
		return SP_RAISE_INT(&ValueError, "invalid split tensor count");
	declared = gguf_get_val_i32(meta, field);
	if (!index)
		self->declared = declared;
	if (declared <= 0 || declared != self->declared)
		return SP_RAISE_INT(&ValueError, "inconsistent split tensor count");

	return 0;
}

/** @brief Tells whether a tensor belongs to the PLE module, of any block. */

static bool ple_export_selects(const char *name)
{
	return !strncmp(name, "per_layer_token_embd.", strlen("per_layer_token_embd.")) ||
	       (!strncmp(name, "blk.", strlen("blk.")) && strstr(name, ".ple_"));
}

/** @brief Tells whether a weight has the dimensions and a type that the client accepts. */

static bool ple_export_matches(const PleExport *self, int id, const ggml_tensor *tensor)
{
	const int64_t width = self->hidden * self->streams;
	const ggml_type type = tensor->type;
	const int64_t *ne = tensor->ne;

	switch (id) {

	case weight_key:
	case weight_value:
		return (type == GGML_TYPE_F32 || type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0) &&
		       ne[0] == self->hidden &&
		       ne[1] == (id == weight_key ? width : self->hidden) &&
		       ne[2] == 1 && ne[3] == 1;

	case weight_conv:

		/* The converter may write one channel dimension: [kernel, 1, width]. */

		return (type == GGML_TYPE_F32 || type == GGML_TYPE_BF16) && ne[0] == self->kernel &&
		       (ne[1] == width || (ne[1] == 1 && ne[2] == width)) &&
		       ggml_nelements(tensor) == self->kernel * width;

	case weight_table:
		return (type == GGML_TYPE_F32 || type == GGML_TYPE_IQ4_NL) &&
		       ne[0] == self->head_dim && ne[1] <= INT32_MAX && ne[2] == 1 && ne[3] == 1;

	case weight_scale:
		return type == GGML_TYPE_F32 && ggml_nelements(tensor) == 1;

	default:
		return type == GGML_TYPE_F32 && (ne[0] == width || ne[0] == self->hidden) &&
		       ggml_nelements(tensor) == width;
	}
}

/**
 * @brief Checks one weight and records where its bytes are. It does not read them.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the weight is unknown, duplicate, incompatible or truncated.
 */

static int ple_export_weight(PleExport *self, FILE *file, uint64_t file_size,
			     const gguf_context *meta, int64_t index, const ggml_tensor *tensor)
{
	const char *name = gguf_get_tensor_name(meta, index);
	char known[GGML_MAX_NAME];
	WeightSource *weight;
	uint64_t data, offset, bytes;
	int id;

	for (id = 0; id < weight_count; id++) {
		ple_export_name(known, sizeof(known), id, self->layer);
		if (!strcmp(name, known))
			break;
	}
	if (id == weight_count)
		return SP_RAISE_INT(&ValueError, "unknown PLE tensor: %s", name);

	weight = &self->weights[id];
	if (weight->found)
		return SP_RAISE_INT(&ValueError, "duplicate PLE tensor: %s", name);
	if (!tensor || !ple_export_matches(self, id, tensor))
		return SP_RAISE_INT(&ValueError, "PLE weight shape/type mismatch: %s", name);
	if (id == weight_table && tensor->ne[1] < self->rows)
		return SP_RAISE_INT(&ValueError, "the PLE table is shorter than its head ranges");

	data = gguf_get_data_offset(meta);
	offset = gguf_get_tensor_offset(meta, index);
	bytes = ggml_nbytes(tensor);
	if (offset % gguf_get_alignment(meta))
		return SP_RAISE_INT(&ValueError, "misaligned PLE tensor: %s", name);
	if (bytes != gguf_get_tensor_size(meta, index) || data > file_size ||
	    offset > file_size - data || bytes > file_size - data - offset)
		return SP_RAISE_INT(&ValueError, "truncated PLE tensor: %s", name);

	weight->tensor = *tensor;
	weight->file = file;
	weight->start = data + offset;
	weight->bytes = bytes;
	weight->found = true;

	return 0;
}

/**
 * @brief Checks one opened shard and records its PLE weights.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the shard does not belong to a compatible model.
 */

static int ple_export_tensors(PleExport *self, FILE *file, uint64_t file_size,
			      const gguf_context *meta, ggml_context *ctx, int index, int count)
{
	const char *name;
	int64_t id;

	if (gguf_get_version(meta) != 3)
		return SP_RAISE_INT(&ValueError, "expected GGUF v3");
	if (ple_export_split(self, meta, index, count) < 0)
		return -1;
	if ((index ? ple_export_same_metadata(self, meta) : ple_export_metadata(self, meta)) < 0)
		return -1;

	for (id = 0; id < gguf_get_n_tensors(meta); id++) {
		name = gguf_get_tensor_name(meta, id);
		if (ple_export_selects(name) &&
		    ple_export_weight(self, file, file_size, meta, id, ggml_get_tensor(ctx, name)) < 0)
			return -1;
	}
	self->total += gguf_get_n_tensors(meta);

	return 0;
}

/**
 * @brief Opens one shard and processes its header. The caller closes the file.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the file is not a GGUF shard of a compatible model.
 * @exception OSError if the file cannot be opened.
 */

static int ple_export_shard(PleExport *self, const char *path, int index, int count)
{
	FILE *file;
	struct stat st;
	gguf_context *meta;
	ggml_context *ctx = NULL;
	gguf_init_params params = {true, &ctx};
	int rc;

	file = fopen(path, "rb");
	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open model shard: %s", path);
	self->files[index] = file;
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode))
		return SP_RAISE_INT(&ValueError, "model shard is not a regular file: %s", path);

	meta = gguf_init_from_file_ptr(file, params);
	if (meta && ctx)
		rc = ple_export_tensors(self, file, static_cast<uint64_t>(st.st_size), meta, ctx,
					index, count);
	else
		rc = SP_RAISE_INT(&ValueError, "invalid GGUF shard: %s", path);

	if (meta)
		gguf_free(meta);
	if (ctx)
		ggml_free(ctx);

	return rc;
}

/**
 * @brief Checks that the model is complete, then adds the descriptors to the package.
 *
 * The table comes after the small weights, so an error in one of them is found
 * before the long copy.
 *
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a shard tensor or a weight is missing, or the package is too large.
 */

static int ple_export_complete(PleExport *self)
{
	const uint64_t alignment = gguf_get_alignment(self->package);

	/* A margin for the header, which holds a few kilobytes. */

	uint64_t left = static_cast<uint64_t>(INT64_MAX) - buffer_size;
	char name[GGML_MAX_NAME];
	int id;

	if (self->total != self->declared)
		return SP_RAISE_INT(&ValueError, "incomplete GGUF split");

	for (id = 0; id < weight_count; id++) {
		const WeightSource *weight = &self->weights[id];

		if (!weight->found) {
			if (id == weight_scale)
				continue;
			ple_export_name(name, sizeof(name), id, self->layer);
			return SP_RAISE_INT(&ValueError, "missing PLE weight: %s", name);
		}

		if (left < alignment || weight->bytes > left - alignment)
			return SP_RAISE_INT(&ValueError, "PLE package size overflow");
		left -= GGML_PAD(weight->bytes, alignment);
		gguf_add_tensor(self->package, &weight->tensor);
	}

	return 0;
}

/** @brief Reads an exact span. @exception OSError or ValueError if it is not available. */

static int ple_export_read(FILE *file, uint8_t *data, size_t size, uint64_t offset)
{
	ssize_t got;

	while (size) {
		got = pread(fileno(file), data, size, static_cast<off_t>(offset));
		if (got < 0 && errno == EINTR)
			continue;
		if (got < 0)
			return SP_RAISE_INT(&OSError, "cannot read model shard");
		if (!got)
			return SP_RAISE_INT(&ValueError, "model shard truncated during the export");

		data += got;
		size -= static_cast<size_t>(got);
		offset += static_cast<uint64_t>(got);
	}

	return 0;
}

/**
 * @brief Copies the bytes of one weight unchanged, and checks its values on the way.
 *
 * The client cannot check the whole table, because it reads only some rows.
 *
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a value is invalid or the shard was truncated meanwhile.
 * @exception OSError if a read or a write fails.
 */

static int ple_export_copy(const WeightSource *weight, std::vector<uint8_t> *buffer, FILE *output)
{
	const ggml_type type = weight->tensor.type;

	/* Whole quantized blocks only, as the check of the values requires. */

	const uint64_t chunk = buffer->size() - buffer->size() % ggml_type_size(type);
	uint64_t done;
	size_t size;

	for (done = 0; done < weight->bytes; done += size) {
		size = static_cast<size_t>(std::min(chunk, weight->bytes - done));
		if (ple_export_read(weight->file, buffer->data(), size, weight->start + done) < 0)
			return -1;
		if (!ggml_validate_row_data(type, buffer->data(), size))
			return SP_RAISE_INT(&ValueError, "invalid values in %s", weight->tensor.name);
		if (fwrite(buffer->data(), 1, size, output) != size)
			return SP_RAISE_INT(&OSError, "cannot write PLE package");
	}

	return 0;
}

/**
 * @brief Writes the header, then each weight at the offset that the header gives.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a weight is invalid.
 * @exception OSError if a read or a write fails.
 */

static int ple_export_content(const PleExport *self, FILE *output)
{
	static const uint8_t zeros[GGUF_DEFAULT_ALIGNMENT] = {};
	const uint64_t data = gguf_get_meta_size(self->package);
	const uint64_t alignment = gguf_get_alignment(self->package);
	std::vector<uint8_t> buffer(buffer_size);
	int64_t index = 0;
	size_t padding;

	if (alignment != sizeof(zeros))
		return SP_RAISE_INT(&RuntimeError, "unexpected GGUF alignment");
	if (!gguf_write_to_file_ptr(self->package, output, true))
		return SP_RAISE_INT(&OSError, "cannot write PLE package");

	for (const WeightSource &weight : self->weights) {
		if (!weight.found)
			continue;

		if (ftello(output) != static_cast<off_t>(data + gguf_get_tensor_offset(self->package, index)))
			return SP_RAISE_INT(&OSError, "unexpected offset in the PLE package: %s",
					    weight.tensor.name);
		if (ple_export_copy(&weight, &buffer, output) < 0)
			return -1;

		padding = static_cast<size_t>(GGML_PAD(weight.bytes, alignment) - weight.bytes);
		if (fwrite(zeros, 1, padding, output) != padding)
			return SP_RAISE_INT(&OSError, "cannot write PLE package");
		index++;
	}

	return 0;
}

/**
 * @brief Writes a private file atomically without overwriting an existing package.
 * @return 0 on success, -1 with pending error. A failure leaves no file.
 * @exception ValueError if a weight is invalid.
 * @exception OSError if a file operation fails or the destination exists.
 */

static int ple_export_write(const PleExport *self, const char *path)
{
	std::string tmp = std::string(path) + ".tmp.XXXXXX";
	int fd, rc;
	FILE *file;

	/* mkstemp() creates the file with mode 0600. */

	fd = mkstemp(tmp.data());
	if (fd < 0)
		return SP_RAISE_INT(&OSError, "cannot create PLE package");

	file = fdopen(fd, "wb");
	if (!file) {
		close(fd);
		unlink(tmp.c_str());
		return SP_RAISE_INT(&OSError, "cannot open temporary package");
	}

	rc = ple_export_content(self, file);
	if (!rc && (fflush(file) || fsync(fd)))
		rc = SP_RAISE_INT(&OSError, "cannot write PLE package");
	if (fclose(file) && !rc)
		rc = SP_RAISE_INT(&OSError, "cannot write PLE package");
	if (!rc && link(tmp.c_str(), path))
		rc = SP_RAISE_INT(&OSError, "cannot publish PLE package (destination must not exist)");

	unlink(tmp.c_str());

	return rc;
}

/**
 * @brief Exports the PLE weights of the ordered shards.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError for an incompatible or incomplete model.
 * @exception OSError for unreadable shards or an unwritable destination.
 */

static int ple_export(const char *output, char **shards, int count)
{
	PleExport self = {};
	struct stat st;
	int i, rc = 0;

	/* Only link() decides at the end: this avoids a long copy that is bound to fail. */

	if (!lstat(output, &st))
		return SP_RAISE_INT(&OSError, "cannot publish PLE package (destination must not exist)");

	self.package = gguf_init_empty();
	if (!self.package)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate GGUF package");

	for (i = 0; !rc && i < count; i++)
		rc = ple_export_shard(&self, shards[i], i, count);
	if (!rc)
		rc = ple_export_complete(&self);
	if (!rc)
		rc = ple_export_write(&self, output);
	if (!rc)
		fprintf(stderr, "exported %lld block-%u PLE tensors, table of %llu bytes\n",
			static_cast<long long>(gguf_get_n_tensors(self.package)), self.layer,
			static_cast<unsigned long long>(self.weights[weight_table].bytes));

	for (FILE *file : self.files)
		if (file)
			fclose(file);
	gguf_free(self.package);

	return rc;
}

/** @brief Exports a PLE weight package from the exact ordered shards. */

SP_PROGRAM int main(int argc, char **argv)
{
	sp_init();
	if (argc < 3 || argc > max_shards + 2) {
		fprintf(stderr, "usage: snr-ple-export OUTPUT SHARD1 [SHARD2 ...]\n");
		return 1;
	}
	if (ple_export(argv[1], argv + 2, argc - 2) < 0) {
		fprintf(stderr, "SNR: %s\n", sp_err_format());
		return 1;
	}

	return 0;
}
