/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Load only the Q8_0 shared-expert matrices, without loading the model. */

#include <server/snr/gguf_ffn.h>
#include <common/snr/ffn.h>

#include <ggml.h>
#include <gguf.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>

namespace snr::ffn {

/**
 * @brief Reads a non-negative integer metadata field without coercing its type.
 *
 * @return 0 on success, -1 on failure.
 * @exception ValueError if the field is absent or has the wrong type.
 */

static int gguf_ffn_integer(const gguf_context *ctx, const char *key, uint64_t *value)
{
	int64_t id;
	int32_t signed_value;

	id = gguf_find_key(ctx, key);
	if (id < 0)
		return SP_RAISE_INT(&ValueError, "missing GGUF metadata: %s", key);

	switch (gguf_get_kv_type(ctx, id)) {

	case GGUF_TYPE_UINT16:
		*value = gguf_get_val_u16(ctx, id);
		return 0;

	case GGUF_TYPE_UINT32:
		*value = gguf_get_val_u32(ctx, id);
		return 0;

	case GGUF_TYPE_INT32:
		signed_value = gguf_get_val_i32(ctx, id);
		if (signed_value >= 0) {
			*value = signed_value;
			return 0;
		}
		break;

	default:
		break;
	}

	return SP_RAISE_INT(&ValueError, "invalid GGUF integer: %s", key);
}

/**
 * @brief Loads one matrix if this shard contains it.
 *
 * Offset checks precede allocation and pread, including overflow checks on
 * each addition. The same matrix cannot occur in two shards.
 *
 * @return 0 on success (including absent), -1 on error.
 * @exception ValueError if a selected tensor is duplicate, malformed or truncated.
 * @exception OSError if the matrix cannot be read.
 */

static int gguf_ffn_read_weight(FILE *file, const gguf_context *ctx,
				ggml_context *metadata, Weight *weight, uint64_t file_size)
{
	int64_t id;
	const ggml_tensor *tensor;
	size_t bytes, got;
	uint64_t data, offset;
	ssize_t rc;

	id = gguf_find_tensor(ctx, weight->name);
	if (id < 0)
		return 0;

	if (!weight->bytes.empty())
		return SP_RAISE_INT(&ValueError, "duplicate selected tensor: %s", weight->name);

	tensor = ggml_get_tensor(metadata, weight->name);
	if (!tensor || tensor->type != GGML_TYPE_Q8_0 || ggml_n_dims(tensor) != 2 ||
	    tensor->ne[0] != weight->input || tensor->ne[1] != weight->output)
		return SP_RAISE_INT(&ValueError, "selected tensor shape/type mismatch: %s",
				    weight->name);

	bytes = ggml_nbytes(tensor);
	if (bytes != gguf_get_tensor_size(ctx, id) || bytes > 4 * 1024 * 1024)
		return SP_RAISE_INT(&ValueError, "selected tensor size mismatch: %s", weight->name);

	data = gguf_get_data_offset(ctx);
	offset = gguf_get_tensor_offset(ctx, id);
	if (data > file_size || offset > file_size - data || bytes > file_size - data - offset)
		return SP_RAISE_INT(&ValueError, "truncated selected tensor: %s", weight->name);

	weight->bytes.resize(bytes);
	got = 0;
	while (got < bytes) {
		rc = pread(fileno(file), weight->bytes.data() + got, bytes - got,
			   static_cast<off_t>(data + offset + got));
		if (rc < 0 && errno == EINTR)
			continue;
		if (rc <= 0)
			return SP_RAISE_INT(&OSError, "could not read GGUF tensor: %s",
					    weight->name);

		got += static_cast<size_t>(rc);
	}

	fprintf(stderr, "loaded %s Q8_0 %lldx%lld bytes=%zu\n", weight->name,
		static_cast<long long>(weight->input),
		static_cast<long long>(weight->output), bytes);

	return 0;
}

/**
 * @brief Checks one shard's identity and reads its selected tensors.
 *
 * @return 0 on success, -1 on error.
 * @exception ValueError if architecture, shard ordering or tensor table is invalid.
 * @exception OSError if a selected matrix cannot be read.
 */

static int gguf_ffn_read_shard(FILE *file, const gguf_context *ctx, ggml_context *metadata,
			       size_t index, size_t count, uint64_t file_size,
			       uint64_t *declared, uint64_t *total, Weights *weights)
{
	int64_t arch, n;
	uint64_t value;

	if (!ctx || gguf_get_version(ctx) != 3)
		return SP_RAISE_INT(&ValueError, "expected GGUF v3");

	if (!index) {
		arch = gguf_find_key(ctx, "general.architecture");
		if (arch < 0 || gguf_get_kv_type(ctx, arch) != GGUF_TYPE_STRING ||
		    strcmp(gguf_get_val_str(ctx, arch), "qwen4exp"))
			return SP_RAISE_INT(&ValueError, "expected qwen4exp");

		if (gguf_ffn_integer(ctx, "qwen4exp.embedding_length", &value) < 0)
			return -1;
		if (value != hidden)
			return SP_RAISE_INT(&ValueError, "expected Qwen4 hidden size 2048");
	}

	if (count > 1 || gguf_find_key(ctx, "split.count") >= 0) {
		if (gguf_ffn_integer(ctx, "split.count", &value) < 0)
			return -1;
		if (value != count)
			return SP_RAISE_INT(&ValueError, "GGUF split count mismatch");

		if (gguf_ffn_integer(ctx, "split.no", &value) < 0)
			return -1;
		if (value != index)
			return SP_RAISE_INT(&ValueError, "GGUF split order mismatch");

		if (gguf_ffn_integer(ctx, "split.tensors.count", &value) < 0)
			return -1;
		if (!index)
			*declared = value;
		if (*declared != value)
			return SP_RAISE_INT(&ValueError, "GGUF split tensor count mismatch");
	}

	n = gguf_get_n_tensors(ctx);
	if (n < 0 || n > 100000 || (n && !metadata))
		return SP_RAISE_INT(&ValueError, "invalid GGUF tensor table");

	*total += static_cast<uint64_t>(n);
	if (n && (gguf_ffn_read_weight(file, ctx, metadata, &weights->gate, file_size) < 0 ||
		  gguf_ffn_read_weight(file, ctx, metadata, &weights->up, file_size) < 0 ||
		  gguf_ffn_read_weight(file, ctx, metadata, &weights->down, file_size) < 0))
		return -1;

	return 0;
}

/**
 * @brief Loads the shared expert from the complete ordered set of shards.
 *
 * GGML and FILE handles are external allocations: release them on each path,
 * while the weight buffers themselves remain owned by the caller.
 *
 * @return 0 on success, -1 with a pending error on failure.
 * @exception ValueError for an incompatible or incomplete GGUF model.
 * @exception OSError when a shard cannot be accessed.
 */

int GgufFfn::load(const std::vector<std::string> &paths, Weights *weights)
{
	FILE *file;
	struct stat st;
	ggml_context *metadata;
	gguf_context *ctx;
	gguf_init_params params;
	uint64_t total = 0, declared = 0;
	size_t i;
	int rc;

	if (!weights || paths.empty() || paths.size() > 32)
		return SP_RAISE_INT(&ValueError, "provide ordered GGUF shards");

	*weights = {
		{"blk.0.ffn_gate_shexp.weight", hidden, inner, {}},
		{"blk.0.ffn_up_shexp.weight", hidden, inner, {}},
		{"blk.0.ffn_down_shexp.weight", inner, hidden, {}}
	};

	for (i = 0; i < paths.size(); i++) {
		file = fopen(paths[i].c_str(), "rb");
		if (!file)
			return SP_RAISE_INT(&OSError, "cannot open GGUF shard: %s",
					    paths[i].c_str());

		if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size < 24) {
			fclose(file);
			return SP_RAISE_INT(&ValueError, "invalid GGUF regular file");
		}

		metadata = NULL;
		params = {true, &metadata};
		ctx = gguf_init_from_file_ptr(file, params);
		rc = gguf_ffn_read_shard(file, ctx, metadata, i, paths.size(), st.st_size,
					 &declared, &total, weights);
		if (ctx)
			gguf_free(ctx);
		if (metadata)
			ggml_free(metadata);
		fclose(file);

		if (rc < 0)
			return -1;
	}

	if ((declared && total != declared) || weights->gate.bytes.empty() ||
	    weights->up.bytes.empty() || weights->down.bytes.empty())
		return SP_RAISE_INT(&ValueError, "missing weights or incomplete GGUF split");

	return 0;
}

}
