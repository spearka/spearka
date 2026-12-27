/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Export a client-only GGUF containing the exact vocabulary and token embedding. */

#include <common/sp_core.h>
#include <common/sp_app.h>

#include <ggml.h>
#include <gguf.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#include <cstdlib>

/** @brief Selected tensor descriptor and its read-only file mapping. */

struct EmbeddingMapping {
	void *base;
	size_t mapped_size;
	const void *data;
};

/**
 * @brief Maps the token embedding only after checking its actual GGUF shape and bounds.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError for a malformed or incompatible tensor.
 * @exception OSError when mapping fails.
 */

static int client_model_map(FILE *file, const gguf_context *meta, ggml_tensor *tensor,
			    EmbeddingMapping *mapping)
{
	struct stat st;
	int64_t id;
	uint64_t data, offset, bytes, size, start, delta, page;

	if (!tensor || ggml_n_dims(tensor) != 2 || tensor->type != GGML_TYPE_Q8_0 ||
	    tensor->ne[0] != 2048 || tensor->ne[1] != 248320)
		return SP_RAISE_INT(&ValueError, "unexpected Qwen4 token embedding shape/type");

	id = gguf_find_tensor(meta, tensor->name);
	if (id < 0 || fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size < 0)
		return SP_RAISE_INT(&ValueError, "invalid embedding shard");

	size = static_cast<uint64_t>(st.st_size);
	data = gguf_get_data_offset(meta);
	offset = gguf_get_tensor_offset(meta, id);
	bytes = ggml_nbytes(tensor);
	if (bytes != gguf_get_tensor_size(meta, id) || data > size || offset > size - data ||
	    bytes > size - data - offset)
		return SP_RAISE_INT(&ValueError, "truncated token embedding");

	start = data + offset;
	page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
	if (!page || page > 1024 * 1024)
		return SP_RAISE_INT(&OSError, "invalid mapping page size");

	delta = start % page;
	mapping->mapped_size = static_cast<size_t>(delta + bytes);
	mapping->base = mmap(NULL, mapping->mapped_size, PROT_READ, MAP_PRIVATE,
			     fileno(file), static_cast<off_t>(start - delta));
	if (mapping->base == MAP_FAILED) {
		mapping->base = NULL;
		return SP_RAISE_INT(&OSError, "cannot map token embedding");
	}
	mapping->data = static_cast<const uint8_t *>(mapping->base) + delta;

	return 0;
}

/**
 * @brief Writes a private file atomically without overwriting an existing package.
 * @return 0 on success, -1 with pending OSError on failure.
 */

static int client_model_write(gguf_context *package, const char *path)
{
	std::string tmp = std::string(path) + ".tmp.XXXXXX";
	int fd, rc = -1;
	FILE *file;

	fd = mkstemp(tmp.data());
	if (fd < 0)
		return SP_RAISE_INT(&OSError, "cannot create client package");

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
		return SP_RAISE_INT(&OSError, "client package write failed (destination must not exist)");

	return 0;
}

/**
 * @brief Copies the tokenizer metadata and one embedding tensor, never the other weights.
 *
 * The original architecture name is retained. A tokenizer that does not know
 * qwen4exp must refuse the package rather than guess a different vocabulary.
 *
 * @return 0 on success, -1 on failure.
 * @exception ValueError for a non-matching source or duplicate embedding.
 * @exception OSError for unreadable shards or an unwritable destination.
 */

static int client_model_export(int argc, char **argv)
{
	gguf_context *package = NULL, *meta;
	ggml_context *ctx;
	ggml_tensor *tensor;
	gguf_init_params params;
	EmbeddingMapping mapping = {};
	FILE *file;
	int i, rc = -1;
	int64_t arch, field;
	uint64_t declared = 0, total = 0;
	bool found = false;

	package = gguf_init_empty();
	if (!package)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate GGUF package");

	for (i = 2; i < argc; i++) {
		file = fopen(argv[i], "rb");
		if (!file) {
			sp_raise(&OSError, "cannot open model shard");
			goto done;
		}
		ctx = NULL;
		params = {true, &ctx};
		meta = gguf_init_from_file_ptr(file, params);
		if (!meta || gguf_get_version(meta) != 3) {
			sp_raise(&ValueError, "expected GGUF v3");
			goto shard_done;
		}
		field = gguf_find_key(meta, "split.count");
		if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_UINT16 ||
		    gguf_get_val_u16(meta, field) != argc - 2) {
			sp_raise(&ValueError, "incorrect split count");
			goto shard_done;
		}
		field = gguf_find_key(meta, "split.no");
		if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_UINT16 ||
		    gguf_get_val_u16(meta, field) != i - 2) {
			sp_raise(&ValueError, "incorrect split order");
			goto shard_done;
		}
		field = gguf_find_key(meta, "split.tensors.count");
		if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_INT32 ||
		    gguf_get_val_i32(meta, field) <= 0) {
			sp_raise(&ValueError, "invalid split tensor count");
			goto shard_done;
		}
		if (i == 2)
			declared = static_cast<uint64_t>(gguf_get_val_i32(meta, field));

		if (declared != static_cast<uint64_t>(gguf_get_val_i32(meta, field))) {
			sp_raise(&ValueError, "inconsistent split tensor count");
			goto shard_done;
		}
		total += static_cast<uint64_t>(gguf_get_n_tensors(meta));

		if (i == 2) {
			arch = gguf_find_key(meta, "general.architecture");
			if (arch < 0 || gguf_get_kv_type(meta, arch) != GGUF_TYPE_STRING ||
			    strcmp(gguf_get_val_str(meta, arch), "qwen4exp")) {
				sp_raise(&ValueError, "expected qwen4exp");
				goto shard_done;
			}
			gguf_set_kv(package, meta);
			gguf_remove_key(package, "split.no");
			gguf_remove_key(package, "split.count");
			gguf_remove_key(package, "split.tensors.count");
			gguf_set_val_u32(package, "snr.client_package.version", 1);
		}
		if (gguf_find_tensor(meta, "token_embd.weight") >= 0) {
			if (found || !ctx) {
				sp_raise(&ValueError, "duplicate or invalid token embedding");
				goto shard_done;
			}
			tensor = ggml_get_tensor(ctx, "token_embd.weight");
			if (client_model_map(file, meta, tensor, &mapping) < 0)
				goto shard_done;

			gguf_add_tensor(package, tensor);
			gguf_set_tensor_data(package, "token_embd.weight", mapping.data);
			found = true;
		}

shard_done:
		if (meta)
			gguf_free(meta);
		if (ctx)
			ggml_free(ctx);
		fclose(file);
		if (sp_err_type())
			goto done;
	}
	if (!found || declared != total || gguf_get_n_tensors(package) != 1) {
		sp_raise(&ValueError, "incomplete client package");
		goto done;
	}
	rc = client_model_write(package, argv[1]);

done:
	if (mapping.base)
		munmap(mapping.base, mapping.mapped_size);
	gguf_free(package);

	return rc;
}

/** @brief Exports a client-only package from the exact ordered shards. */

SP_PROGRAM int main(int argc, char **argv)
{
	sp_init();
	if (argc < 4 || argc > 34) {
		fprintf(stderr, "usage: snr-client-model-export OUTPUT SHARD1 SHARD2 ...\n");
		return 1;
	}
	if (client_model_export(argc, argv) < 0) {
		fprintf(stderr, "SNR: %s\n", sp_err_format());
		return 1;
	}

	return 0;
}
