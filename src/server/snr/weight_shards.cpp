/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Strict access to selected weights of an ordered set of GGUF shards. */

#include <server/snr/weight_shards.h>

#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>

namespace snr {

constexpr size_t max_shards = 32;

/** @brief Opens one shard and reads its header. */

int WeightShards::add(const char *path)
{
	Shard shard = {};
	gguf_init_params params = {true, &shard.ctx};
	struct stat st;
	int rc = 0;

	shard.file = fopen(path, "rb");
	if (!shard.file)
		return SP_RAISE_INT(&OSError, "cannot open model shard: %s", path);

	if (fstat(fileno(shard.file), &st) || !S_ISREG(st.st_mode)) {
		rc = SP_RAISE_INT(&ValueError, "model shard is not a regular file: %s", path);
	} else {
		shard.size = static_cast<uint64_t>(st.st_size);
		shard.meta = gguf_init_from_file_ptr(shard.file, params);
		if (!shard.meta || !shard.ctx)
			rc = SP_RAISE_INT(&ValueError, "invalid GGUF shard: %s", path);
		else if (gguf_get_version(shard.meta) != 3)
			rc = SP_RAISE_INT(&ValueError, "expected GGUF v3");
	}

	/* close() releases it, valid or not. */

	shards.push_back(shard);

	return rc;
}

/** @brief Checks the order, the count and the total number of tensors of the shards. */

int WeightShards::check_split(void) const
{
	const size_t count = shards.size();
	int64_t field, declared = 0, total = 0;
	size_t i;

	if (count == 1 && gguf_find_key(shards[0].meta, "split.count") < 0)
		return 0;

	for (i = 0; i < count; i++) {
		const gguf_context *meta = shards[i].meta;

		field = gguf_find_key(meta, "split.count");
		if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_UINT16 ||
		    gguf_get_val_u16(meta, field) != count)
			return SP_RAISE_INT(&ValueError, "incorrect split count");

		field = gguf_find_key(meta, "split.no");
		if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_UINT16 ||
		    gguf_get_val_u16(meta, field) != i)
			return SP_RAISE_INT(&ValueError, "incorrect split order");

		field = gguf_find_key(meta, "split.tensors.count");
		if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_INT32)
			return SP_RAISE_INT(&ValueError, "invalid split tensor count");
		if (!i)
			declared = gguf_get_val_i32(meta, field);
		if (declared <= 0 || gguf_get_val_i32(meta, field) != declared)
			return SP_RAISE_INT(&ValueError, "inconsistent split tensor count");

		total += gguf_get_n_tensors(meta);
	}
	if (total != declared)
		return SP_RAISE_INT(&ValueError, "incomplete GGUF split");

	return 0;
}

int WeightShards::open(WeightShards *self, const std::vector<std::string> &paths)
{
	if (paths.empty() || paths.size() > max_shards)
		return SP_RAISE_INT(&ValueError, "provide the ordered GGUF shards");

	for (const std::string &path : paths)
		if (self->add(path.c_str()) < 0)
			return -1;

	return self->check_split();
}

void WeightShards::close(void)
{
	for (Shard &shard : shards) {
		if (shard.meta)
			gguf_free(shard.meta);
		if (shard.ctx)
			ggml_free(shard.ctx);
		fclose(shard.file);
	}
	shards.clear();
}

const gguf_context *WeightShards::metadata(void) const
{
	return shards[0].meta;
}

bool WeightShards::holds(const std::string &name) const
{
	for (const Shard &shard : shards)
		if (gguf_find_tensor(shard.meta, name.c_str()) >= 0)
			return true;

	return false;
}

const ggml_tensor *WeightShards::find(const std::string &name) const
{
	const ggml_tensor *tensor;

	for (const Shard &shard : shards) {
		tensor = ggml_get_tensor(shard.ctx, name.c_str());
		if (tensor)
			return tensor;
	}

	return NULL;
}

uint64_t WeightShards::bytes(const std::string &prefix) const
{
	uint64_t sum = 0;
	int64_t id;

	for (const Shard &shard : shards)
		for (id = 0; id < gguf_get_n_tensors(shard.meta); id++)
			if (!strncmp(gguf_get_tensor_name(shard.meta, id), prefix.c_str(), prefix.size()) &&
			    __builtin_add_overflow(sum, gguf_get_tensor_size(shard.meta, id), &sum))
				return UINT64_MAX;

	return sum;
}

/** @brief Finds the only occurrence of a weight and checks it. */

int WeightShards::locate(const WeightSpec &spec, Place *place) const
{
	const char *name = spec.name.c_str();
	uint64_t data, offset, bytes;
	int64_t index;

	*place = {};
	for (const Shard &shard : shards) {
		const ggml_tensor *tensor;

		index = gguf_find_tensor(shard.meta, name);
		if (index < 0)
			continue;
		if (place->shard)
			return SP_RAISE_INT(&ValueError, "duplicate tensor: %s", name);

		tensor = ggml_get_tensor(shard.ctx, name);
		if (!tensor || tensor->ne[0] != spec.input || tensor->ne[1] != spec.output ||
		    tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
		    (tensor->type != GGML_TYPE_F32 &&
		     (!spec.matrix || (tensor->type != GGML_TYPE_BF16 &&
				       tensor->type != GGML_TYPE_Q8_0))))
			return SP_RAISE_INT(&ValueError, "tensor shape/type mismatch: %s", name);

		data = gguf_get_data_offset(shard.meta);
		offset = gguf_get_tensor_offset(shard.meta, index);
		bytes = ggml_nbytes(tensor);
		if (bytes != gguf_get_tensor_size(shard.meta, index) || data > shard.size ||
		    offset > shard.size - data || bytes > shard.size - data - offset)
			return SP_RAISE_INT(&ValueError, "truncated tensor: %s", name);

		place->shard = &shard;
		place->offset = data + offset;
		place->type = tensor->type;
	}
	if (!place->shard)
		return SP_RAISE_INT(&ValueError, "missing weight: %s", name);

	return 0;
}

/** @brief Reads the bytes of one weight, checks its values and gives them to the backend. */

int WeightShards::read(const Place &place, ggml_tensor *tensor)
{
	std::vector<uint8_t> bytes(ggml_nbytes(tensor));
	size_t got = 0;
	ssize_t rc;

	while (got < bytes.size()) {
		rc = pread(fileno(place.shard->file), bytes.data() + got, bytes.size() - got,
			   static_cast<off_t>(place.offset + got));
		if (rc < 0 && errno == EINTR)
			continue;
		if (rc <= 0)
			return SP_RAISE_INT(&OSError, "cannot read tensor: %s", tensor->name);

		got += static_cast<size_t>(rc);
	}
	if (!ggml_validate_row_data(tensor->type, bytes.data(), bytes.size()))
		return SP_RAISE_INT(&ValueError, "invalid values in %s", tensor->name);

	ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
	fprintf(stderr, "loaded %s %s %lldx%lld bytes=%zu\n", tensor->name,
		ggml_type_name(tensor->type), static_cast<long long>(tensor->ne[0]),
		static_cast<long long>(tensor->ne[1]), bytes.size());

	return 0;
}

int WeightShards::load(const std::vector<WeightSpec> &specs, ggml_backend_t backend,
		       ggml_context **ctx, ggml_backend_buffer_t *buffer,
		       ggml_tensor **tensors) const
{
	ggml_init_params params = {specs.size() * ggml_tensor_overhead(), NULL, true};
	std::vector<Place> places(specs.size());
	size_t i;

	/* All the headers are checked before any allocation. */

	for (i = 0; i < specs.size(); i++)
		if (locate(specs[i], &places[i]) < 0)
			return -1;

	*ctx = ggml_init(params);
	if (!*ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the weight context");
	for (i = 0; i < specs.size(); i++) {
		tensors[i] = ggml_new_tensor_2d(*ctx, places[i].type, specs[i].input,
						specs[i].output);
		ggml_set_name(tensors[i], specs[i].name.c_str());
	}

	*buffer = ggml_backend_alloc_ctx_tensors(*ctx, backend);
	if (!*buffer)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the weights");
	for (i = 0; i < specs.size(); i++)
		if (read(places[i], tensors[i]) < 0)
			return -1;

	return 0;
}

}
