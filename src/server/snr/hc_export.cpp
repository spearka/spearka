/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Export the hyper-connection weights of one block as the package read by client/snr/hc.cpp. */

#include <common/sp_core.h>
#include <common/sp_app.h>
#include <client/snr/hc.h>

#include <ggml.h>
#include <gguf.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string>

/* The client refuses a larger package. */

constexpr uint64_t max_package = 64 * 1024 * 1024;

/* Two modules of at most five weights. */

constexpr size_t max_weights = 10;

constexpr const char *key_arch = "general.architecture";
constexpr const char *key_blocks = "qwen4exp.block_count";
constexpr const char *key_nextn = "qwen4exp.nextn_predict_layers";
constexpr const char *key_hidden = "qwen4exp.embedding_length";
constexpr const char *key_streams = "qwen4exp.hyper_connection.count";
constexpr const char *key_rank = "qwen4exp.hyper_connection.low_rank";
constexpr const char *key_eps = "qwen4exp.attention.layer_norm_rms_epsilon";

static const char *const hc_modules[] = {"attn", "ffn"};
static const char *const hc_parts[] = {"norm", "up", "down_inject", "down", "inject"};

/** @brief Read-only file mapping of one selected tensor. */

struct WeightMapping {
	void *base;
	size_t size;
};

/** @brief The package being built. Its tensor data stays in the mappings. */

struct HcExport {
	gguf_context *package;
	uint32_t layer;
	char prefix[GGML_MAX_NAME];
	uint32_t blocks;
	uint32_t nextn;
	int64_t hidden;
	int64_t streams;
	int64_t rank;
	int64_t declared;
	int64_t total;
	uint64_t bytes;
	size_t count;
	WeightMapping weights[max_weights];
};

/** @brief Reads a uint32 field. @exception ValueError if it is missing or mistyped. */

static int hc_export_u32(const gguf_context *meta, const char *key, uint32_t *value)
{
	int64_t id;

	id = gguf_find_key(meta, key);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped HC metadata: %s", key);

	*value = gguf_get_val_u32(meta, id);

	return 0;
}

/** @brief Copies a bounded, non-zero dimension. @exception ValueError if it is invalid. */

static int hc_export_dimension(gguf_context *package, const gguf_context *meta, const char *key,
			       int64_t maximum, int64_t *value)
{
	uint32_t read;

	if (hc_export_u32(meta, key, &read) < 0)
		return -1;
	if (!read || read > maximum)
		return SP_RAISE_INT(&ValueError, "unsupported HC dimension: %s", key);

	*value = read;
	gguf_set_val_u32(package, key, read);

	return 0;
}

/**
 * @brief Checks that the requested layer is one of the model's main blocks.
 *
 * As in the reference, the block count includes the final MTP blocks, whose
 * number is optional. They are not part of the main graph.
 *
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a count is invalid or the layer is out of range.
 */

static int hc_export_layer(HcExport *self, const gguf_context *meta)
{
	if (hc_export_u32(meta, key_blocks, &self->blocks) < 0)
		return -1;
	if (gguf_find_key(meta, key_nextn) >= 0 &&
	    hc_export_u32(meta, key_nextn, &self->nextn) < 0)
		return -1;
	if (self->nextn >= self->blocks)
		return SP_RAISE_INT(&ValueError, "invalid block count: %u, with %u MTP blocks",
				    self->blocks, self->nextn);
	if (self->layer >= self->blocks - self->nextn)
		return SP_RAISE_INT(&ValueError, "layer %u is out of range: the model has %u blocks",
				    self->layer, self->blocks - self->nextn);

	return 0;
}

/**
 * @brief Checks the metadata of the first shard and copies what the client needs.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a field is missing, mistyped or out of range.
 */

static int hc_export_metadata(HcExport *self, const gguf_context *meta)
{
	int64_t id;
	float eps;

	id = gguf_find_key(meta, key_arch);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_STRING ||
	    strcmp(gguf_get_val_str(meta, id), "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "expected qwen4exp");
	gguf_set_val_str(self->package, key_arch, "qwen4exp");

	if (hc_export_layer(self, meta) < 0)
		return -1;
	if (hc_export_dimension(self->package, meta, key_hidden, snr::hc::max_hidden,
				&self->hidden) < 0 ||
	    hc_export_dimension(self->package, meta, key_streams, snr::hc::max_streams,
				&self->streams) < 0 ||
	    hc_export_dimension(self->package, meta, key_rank, snr::hc::max_rank,
				&self->rank) < 0)
		return -1;
	if (self->streams < 2)
		return SP_RAISE_INT(&ValueError, "hyper-connections need at least two streams");

	id = gguf_find_key(meta, key_eps);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_FLOAT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped HC metadata: %s", key_eps);
	eps = gguf_get_val_f32(meta, id);
	if (!std::isfinite(eps) || eps <= 0)
		return SP_RAISE_INT(&ValueError, "invalid RMSNorm epsilon");
	gguf_set_val_f32(self->package, key_eps, eps);

	/* Block 0 keeps version 1, which existing clients read. */

	gguf_set_val_u32(self->package, "snr.hc_package.version", self->layer ? 2 : 1);
	if (self->layer)
		gguf_set_val_u32(self->package, "snr.hc_package.layer", self->layer);

	return 0;
}

/**
 * @brief Checks that a later shard does not contradict the metadata of the first one.
 *
 * A split model normally has it only in its first shard.
 *
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a field is repeated with another type or value.
 */

static int hc_export_same_metadata(const HcExport *self, const gguf_context *meta)
{
	const char *const keys[] = {key_arch, key_hidden, key_streams, key_rank, key_eps};
	uint32_t blocks = self->blocks, nextn = self->nextn;
	int64_t id, own;
	bool same;

	/* These two counts are not copied to the package. */

	if ((gguf_find_key(meta, key_blocks) >= 0 && hc_export_u32(meta, key_blocks, &blocks) < 0) ||
	    (gguf_find_key(meta, key_nextn) >= 0 && hc_export_u32(meta, key_nextn, &nextn) < 0))
		return -1;
	if (blocks != self->blocks || nextn != self->nextn)
		return SP_RAISE_INT(&ValueError, "conflicting metadata between shards: block count");

	for (const char *key : keys) {
		id = gguf_find_key(meta, key);
		if (id < 0)
			continue;

		own = gguf_find_key(self->package, key);
		same = gguf_get_kv_type(meta, id) == gguf_get_kv_type(self->package, own);
		if (same && gguf_get_kv_type(meta, id) == GGUF_TYPE_STRING)
			same = !strcmp(gguf_get_val_str(meta, id),
				       gguf_get_val_str(self->package, own));
		else if (same)
			same = !memcmp(gguf_get_val_data(meta, id),
				       gguf_get_val_data(self->package, own), sizeof(uint32_t));
		if (!same)
			return SP_RAISE_INT(&ValueError, "conflicting metadata between shards: %s",
					    key);
	}

	return 0;
}

/**
 * @brief Checks the position of a shard in the split. A single file may be unsplit.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the shards are incomplete, reordered or inconsistent.
 */

static int hc_export_split(HcExport *self, const gguf_context *meta, int index, int count)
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

/** @brief Gives the part of an HC weight of the block, or NULL if the client does not know it. */

static const char *hc_export_part(const HcExport *self, const char *name)
{
	char known[GGML_MAX_NAME];

	for (const char *module : hc_modules) {
		for (const char *part : hc_parts) {
			snprintf(known, sizeof(known), "blk.%u.hc_%s_%s.weight", self->layer, module,
				 part);
			if (!strcmp(name, known))
				return part;
		}
	}

	return NULL;
}

/** @brief Tells whether a weight has the type and dimensions the client accepts. */

static bool hc_export_matches(const HcExport *self, const char *part, const ggml_tensor *tensor)
{
	const int64_t flat = self->hidden * self->streams;
	int64_t input = flat, output;

	/* The converter writes the norm flat; the reference loader reshapes it. */

	if (!strcmp(part, "norm"))
		return tensor->type == GGML_TYPE_F32 && ggml_nelements(tensor) == flat &&
		       (tensor->ne[0] == flat ||
			(tensor->ne[0] == self->hidden && tensor->ne[1] == self->streams));

	if (!strcmp(part, "up")) {
		input = self->rank;
		output = flat;
	} else if (!strcmp(part, "down_inject")) {
		output = self->rank + self->streams;
	} else if (!strcmp(part, "down")) {
		output = self->rank;
	} else {
		output = self->streams;
	}

	return (tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_BF16 ||
		tensor->type == GGML_TYPE_Q8_0) &&
	       tensor->ne[0] == input && tensor->ne[1] == output &&
	       ggml_nelements(tensor) == input * output;
}

/**
 * @brief Checks one weight, maps its bytes and adds it to the package unchanged.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the weight is unknown, duplicate, incompatible or truncated.
 * @exception OSError if the mapping fails.
 */

static int hc_export_weight(HcExport *self, FILE *file, uint64_t file_size,
			    const gguf_context *meta, int64_t id, const ggml_tensor *tensor)
{
	const char *name = gguf_get_tensor_name(meta, id);
	const char *part;
	const uint8_t *values;
	WeightMapping *mapping;
	uint64_t data, offset, bytes, start, delta, page;

	part = hc_export_part(self, name);
	if (!part)
		return SP_RAISE_INT(&ValueError, "unknown HC tensor: %s", name);
	if (gguf_find_tensor(self->package, name) >= 0)
		return SP_RAISE_INT(&ValueError, "duplicate HC tensor: %s", name);
	if (!tensor || !hc_export_matches(self, part, tensor))
		return SP_RAISE_INT(&ValueError, "HC weight shape/type mismatch: %s", name);

	data = gguf_get_data_offset(meta);
	offset = gguf_get_tensor_offset(meta, id);
	bytes = ggml_nbytes(tensor);
	if (bytes != gguf_get_tensor_size(meta, id) || data > file_size ||
	    offset > file_size - data || bytes > file_size - data - offset)
		return SP_RAISE_INT(&ValueError, "truncated HC tensor: %s", name);

	start = data + offset;
	page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
	if (!page || page > 1024 * 1024)
		return SP_RAISE_INT(&OSError, "invalid mapping page size");

	/* Names are unique and known, so there are never more than max_weights. */

	delta = start % page;
	mapping = &self->weights[self->count];
	mapping->size = static_cast<size_t>(delta + bytes);
	mapping->base = mmap(NULL, mapping->size, PROT_READ, MAP_PRIVATE, fileno(file),
			     static_cast<off_t>(start - delta));
	if (mapping->base == MAP_FAILED) {
		mapping->base = NULL;
		return SP_RAISE_INT(&OSError, "cannot map HC tensor: %s", name);
	}
	self->count++;

	values = static_cast<const uint8_t *>(mapping->base) + delta;
	if (!ggml_validate_row_data(tensor->type, values, bytes))
		return SP_RAISE_INT(&ValueError, "invalid values in %s", name);

	gguf_add_tensor(self->package, tensor);
	gguf_set_tensor_data(self->package, name, values);
	self->bytes += GGML_PAD(bytes, gguf_get_alignment(self->package));

	return 0;
}

/**
 * @brief Checks one opened shard and adds its HC weights of the block to the package.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the shard does not belong to a compatible model.
 * @exception OSError if a weight cannot be mapped.
 */

static int hc_export_tensors(HcExport *self, FILE *file, uint64_t file_size,
			     const gguf_context *meta, ggml_context *ctx, int index, int count)
{
	const char *name;
	int64_t id;

	if (gguf_get_version(meta) != 3)
		return SP_RAISE_INT(&ValueError, "expected GGUF v3");
	if (hc_export_split(self, meta, index, count) < 0)
		return -1;
	if ((index ? hc_export_same_metadata(self, meta) : hc_export_metadata(self, meta)) < 0)
		return -1;

	for (id = 0; id < gguf_get_n_tensors(meta); id++) {
		name = gguf_get_tensor_name(meta, id);
		if (strncmp(name, self->prefix, strlen(self->prefix)))
			continue;
		if (hc_export_weight(self, file, file_size, meta, id,
				     ggml_get_tensor(ctx, name)) < 0)
			return -1;
	}
	self->total += gguf_get_n_tensors(meta);

	return 0;
}

/**
 * @brief Opens one shard, without reading its weights, and processes it.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the file is not a GGUF shard of a compatible model.
 * @exception OSError if the file cannot be opened.
 */

static int hc_export_shard(HcExport *self, const char *path, int index, int count)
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
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode)) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "model shard is not a regular file: %s", path);
	}

	meta = gguf_init_from_file_ptr(file, params);
	if (meta && ctx)
		rc = hc_export_tensors(self, file, static_cast<uint64_t>(st.st_size), meta, ctx,
				       index, count);
	else
		rc = SP_RAISE_INT(&ValueError, "invalid GGUF shard: %s", path);

	if (meta)
		gguf_free(meta);
	if (ctx)
		ggml_free(ctx);
	fclose(file);

	return rc;
}

/** @brief Tells whether the package holds a part of a module. */

static bool hc_export_has(const HcExport *self, const char *module, const char *part)
{
	char name[GGML_MAX_NAME];

	snprintf(name, sizeof(name), "blk.%u.hc_%s_%s.weight", self->layer, module, part);

	return gguf_find_tensor(self->package, name) >= 0;
}

/**
 * @brief Checks that each module is complete, with merged or separate weights, not both.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a shard tensor or a weight is missing, or the package is too large.
 */

static int hc_export_complete(const HcExport *self)
{
	bool down, inject;

	if (self->total != self->declared)
		return SP_RAISE_INT(&ValueError, "incomplete GGUF split");

	for (const char *module : hc_modules) {
		if (!hc_export_has(self, module, "norm") || !hc_export_has(self, module, "up"))
			return SP_RAISE_INT(&ValueError, "missing HC weight: %s norm or up", module);

		down = hc_export_has(self, module, "down");
		inject = hc_export_has(self, module, "inject");
		if (hc_export_has(self, module, "down_inject")) {
			if (down || inject)
				return SP_RAISE_INT(&ValueError,
						    "both merged and separate HC weights: %s",
						    module);
		} else if (!down || !inject) {
			return SP_RAISE_INT(&ValueError, "missing HC weight: %s down or inject",
					    module);
		}
	}

	if (gguf_get_meta_size(self->package) + self->bytes > max_package)
		return SP_RAISE_INT(&ValueError, "HC package exceeds 64 MiB");

	return 0;
}

/**
 * @brief Writes a private file atomically without overwriting an existing package.
 * @return 0 on success, -1 with pending OSError on failure.
 */

static int hc_export_write(const gguf_context *package, const char *path)
{
	std::string tmp = std::string(path) + ".tmp.XXXXXX";
	int fd, rc = -1;
	FILE *file;

	fd = mkstemp(tmp.data());
	if (fd < 0)
		return SP_RAISE_INT(&OSError, "cannot create HC package");

	file = fdopen(fd, "wb");
	if (!file) {
		close(fd);
		unlink(tmp.c_str());
		return SP_RAISE_INT(&OSError, "cannot open temporary package");
	}
	if (gguf_write_to_file_ptr(package, file, false) && !fflush(file) && !fsync(fd))
		rc = 0;

	if (fclose(file))
		rc = -1;
	if (!rc && link(tmp.c_str(), path))
		rc = -1;

	unlink(tmp.c_str());
	if (rc < 0)
		return SP_RAISE_INT(&OSError, "HC package write failed (destination must not exist)");

	return 0;
}

/**
 * @brief Exports the HC weights of one block of the ordered shards.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError for an incompatible or incomplete model, or a layer it does not have.
 * @exception OSError for unreadable shards or an unwritable destination.
 */

static int hc_export(uint32_t layer, const char *output, char **shards, int count)
{
	HcExport self = {};
	size_t w;
	int i, rc = 0;

	self.layer = layer;
	snprintf(self.prefix, sizeof(self.prefix), "blk.%u.hc_", layer);

	self.package = gguf_init_empty();
	if (!self.package)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate GGUF package");

	for (i = 0; !rc && i < count; i++)
		rc = hc_export_shard(&self, shards[i], i, count);
	if (!rc)
		rc = hc_export_complete(&self);
	if (!rc)
		rc = hc_export_write(self.package, output);
	if (!rc)
		fprintf(stderr, "exported %zu block-%u HC tensors\n", self.count, layer);

	for (w = 0; w < self.count; w++)
		munmap(self.weights[w].base, self.weights[w].size);
	gguf_free(self.package);

	return rc;
}

/** @brief Reads a complete decimal number. A sign, a space or an overflow is refused. */

static bool hc_export_number(const char *text, uint32_t *value)
{
	const char *end = text + strlen(text);
	const std::from_chars_result result = std::from_chars(text, end, *value);

	return result.ec == std::errc() && result.ptr == end;
}

/** @brief Exports an HC weight package from the exact ordered shards. */

SP_PROGRAM int main(int argc, char **argv)
{
	uint32_t layer = 0;
	bool valid = true;

	sp_init();
	if (argc > 2 && !strcmp(argv[1], "--layer")) {
		valid = hc_export_number(argv[2], &layer);
		argc -= 2;
		argv += 2;
	}
	if (!valid || argc < 3 || argc > 34) {
		fprintf(stderr, "usage: snr-hc-export [--layer N] OUTPUT SHARD1 [SHARD2 ...]\n");
		return 1;
	}
	if (hc_export(layer, argv[1], argv + 2, argc - 2) < 0) {
		fprintf(stderr, "SNR: %s\n", sp_err_format());
		return 1;
	}

	return 0;
}
