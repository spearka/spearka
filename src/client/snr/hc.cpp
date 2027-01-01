/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Hyper-connection stages, following build_hc_mix() and build_hc_combine() of qwen4exp.cpp. */

#include <client/snr/hc.h>

#include <ggml-cpu.h>
#include <ggml-alloc.h>

#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cmath>
#include <initializer_list>
#include <string>

namespace snr::hc {

constexpr off_t max_package = 64 * 1024 * 1024;
constexpr int threads = 4;

/** @brief Reads a bounded, non-zero dimension. @exception ValueError if it is invalid. */

static int hc_dimension(const gguf_context *meta, const char *key, int64_t maximum, int64_t *value)
{
	int64_t id;

	id = gguf_find_key(meta, key);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped HC metadata: %s", key);

	*value = gguf_get_val_u32(meta, id);
	if (!*value || *value > maximum)
		return SP_RAISE_INT(&ValueError, "unsupported HC dimension: %s", key);

	return 0;
}

/**
 * @brief Checks that the package holds the requested block, and only this one.
 *
 * Version 1 has no layer field and always holds block 0. Version 2 names its block.
 *
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the version, the layer or a tensor name is different.
 */

static int hc_check_identity(const gguf_context *meta, uint32_t layer)
{
	char prefix[GGML_MAX_NAME];
	uint32_t version, owner = 0;
	int64_t field, id;

	field = gguf_find_key(meta, "snr.hc_package.version");
	if (gguf_get_version(meta) != 3 || field < 0 ||
	    gguf_get_kv_type(meta, field) != GGUF_TYPE_UINT32)
		return SP_RAISE_INT(&ValueError, "not an SNR HC weight package");
	version = gguf_get_val_u32(meta, field);
	if (version != 1 && version != 2)
		return SP_RAISE_INT(&ValueError, "unsupported HC package version: %u", version);

	field = gguf_find_key(meta, "snr.hc_package.layer");
	if (version == 1) {
		if (field >= 0)
			return SP_RAISE_INT(&ValueError, "unexpected layer in an HC package of version 1");
	} else {
		if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_UINT32)
			return SP_RAISE_INT(&ValueError, "missing or mistyped HC package layer");
		owner = gguf_get_val_u32(meta, field);
	}
	if (owner != layer)
		return SP_RAISE_INT(&ValueError, "the HC package holds block %u, not %u", owner, layer);

	snprintf(prefix, sizeof(prefix), "blk.%u.hc_", layer);
	for (id = 0; id < gguf_get_n_tensors(meta); id++)
		if (strncmp(gguf_get_tensor_name(meta, id), prefix, strlen(prefix)))
			return SP_RAISE_INT(&ValueError, "unexpected tensor in the HC package: %s",
					    gguf_get_tensor_name(meta, id));

	return 0;
}

/**
 * @brief Finds one weight of a block and checks its data.
 * @return 0 on success, with a NULL tensor if it is absent; -1 with pending error.
 * @exception ValueError if the tensor holds invalid values.
 */

static int hc_find(ggml_context *weights, uint32_t layer, const char *module, const char *part,
		   ggml_tensor **tensor)
{
	char name[GGML_MAX_NAME];

	snprintf(name, sizeof(name), "blk.%u.hc_%s_%s.weight", layer, module, part);
	*tensor = ggml_get_tensor(weights, name);
	if (*tensor && !ggml_validate_row_data((*tensor)->type, (*tensor)->data,
					       ggml_nbytes(*tensor)))
		return SP_RAISE_INT(&ValueError, "invalid values in %s", name);

	return 0;
}

/**
 * @brief Checks an F32, BF16 or Q8_0 matrix.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if it is missing or different.
 */

static int hc_check_matrix(const ggml_tensor *tensor, const char *part, int64_t input,
			   int64_t output)
{
	if (!tensor)
		return SP_RAISE_INT(&ValueError, "missing HC weight: %s", part);
	if ((tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_BF16 &&
	     tensor->type != GGML_TYPE_Q8_0) ||
	    tensor->ne[0] != input || tensor->ne[1] != output ||
	    ggml_nelements(tensor) != input * output)
		return SP_RAISE_INT(&ValueError, "HC weight shape/type mismatch: %s", part);

	return 0;
}

/**
 * @brief Reads the bytes of one weight.
 * @return 0 on success, -1 with pending error.
 * @exception OSError if they cannot be read.
 */

static int hc_pread(FILE *file, uint64_t offset, ggml_tensor *tensor)
{
	const size_t size = ggml_nbytes(tensor);
	size_t got = 0;
	ssize_t rc;

	while (got < size) {
		rc = pread(fileno(file), static_cast<uint8_t *>(tensor->data) + got, size - got,
			   static_cast<off_t>(offset + got));
		if (rc < 0 && errno == EINTR)
			continue;
		if (rc <= 0)
			return SP_RAISE_INT(&OSError, "cannot read HC weight: %s", tensor->name);

		got += static_cast<size_t>(rc);
	}

	return 0;
}

/**
 * @brief Loads the weights of one module, and no other part of the package.
 *
 * A client holds the packages of up to 40 blocks, and opens each of them twice.
 *
 * @param headers  Tensors of the package, without data.
 * @param weights  Receives a new context, which the caller releases even on failure.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a weight goes past the end of the file.
 * @exception OSError if a weight cannot be read.
 * @exception RuntimeError if GGML cannot allocate the weights.
 */

static int hc_read(FILE *file, uint64_t file_size, const gguf_context *meta, ggml_context *headers,
		   const std::string &prefix, ggml_context **weights)
{
	const uint64_t data = gguf_get_data_offset(meta);
	ggml_init_params params = {0, NULL, false};
	std::vector<int64_t> selected;
	uint64_t offset, bytes;
	int64_t id;

	for (id = 0; id < gguf_get_n_tensors(meta); id++) {
		const char *name = gguf_get_tensor_name(meta, id);

		if (strncmp(name, prefix.c_str(), prefix.size()))
			continue;

		offset = gguf_get_tensor_offset(meta, id);
		bytes = gguf_get_tensor_size(meta, id);
		if (data > file_size || offset > file_size - data || bytes > file_size - data - offset)
			return SP_RAISE_INT(&ValueError, "truncated HC weight: %s", name);

		selected.push_back(id);
		params.mem_size += ggml_tensor_overhead() + GGML_PAD(bytes, GGML_MEM_ALIGN);
	}

	*weights = ggml_init(params);
	if (!*weights)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the HC weights");

	for (int64_t index : selected) {
		const char *name = gguf_get_tensor_name(meta, index);
		ggml_tensor *tensor = ggml_dup_tensor(*weights, ggml_get_tensor(headers, name));

		ggml_set_name(tensor, name);
		if (hc_pread(file, data + gguf_get_tensor_offset(meta, index), tensor) < 0)
			return -1;
	}

	return 0;
}

/** @brief Checks the package dimensions, then the loaded weights. */

int HyperConnection::load(const char *module, uint32_t layer)
{
	int64_t field;

	field = gguf_find_key(meta, "general.architecture");
	if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_STRING ||
	    strcmp(gguf_get_val_str(meta, field), "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "expected qwen4exp HC weights");

	if (hc_dimension(meta, "qwen4exp.embedding_length", max_hidden, &hidden) < 0 ||
	    hc_dimension(meta, "qwen4exp.hyper_connection.count", max_streams, &streams) < 0 ||
	    hc_dimension(meta, "qwen4exp.hyper_connection.low_rank", max_rank, &rank) < 0)
		return -1;
	if (streams < 2)
		return SP_RAISE_INT(&ValueError, "hyper-connections need at least two streams");

	field = gguf_find_key(meta, "qwen4exp.attention.layer_norm_rms_epsilon");
	if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_FLOAT32)
		return SP_RAISE_INT(&ValueError, "missing RMSNorm epsilon");
	eps = gguf_get_val_f32(meta, field);
	if (!std::isfinite(eps) || eps <= 0)
		return SP_RAISE_INT(&ValueError, "invalid RMSNorm epsilon");

	if (hc_find(weights, layer, module, "norm", &gamma) < 0 ||
	    hc_find(weights, layer, module, "down", &down) < 0 ||
	    hc_find(weights, layer, module, "up", &up) < 0 ||
	    hc_find(weights, layer, module, "inject", &inject) < 0 ||
	    hc_find(weights, layer, module, "down_inject", &down_inject) < 0)
		return -1;

	/* The converter writes gamma flat; the reference loader reshapes it. */

	if (!gamma || gamma->type != GGML_TYPE_F32 || ggml_nelements(gamma) != hidden * streams ||
	    (gamma->ne[0] != hidden * streams && gamma->ne[0] != hidden))
		return SP_RAISE_INT(&ValueError, "missing HC gamma or shape/type mismatch");

	if (hc_check_matrix(up, "up", rank, hidden * streams) < 0)
		return -1;

	if (!down_inject)
		return hc_check_matrix(down, "down", hidden * streams, rank) < 0 ||
		       hc_check_matrix(inject, "inject", hidden * streams, streams) < 0 ? -1 : 0;

	if (down || inject)
		return SP_RAISE_INT(&ValueError, "both merged and separate HC weights");

	return hc_check_matrix(down_inject, "down_inject", hidden * streams, rank + streams);
}

int HyperConnection::create(HyperConnection *self, const char *path, const char *module,
			    uint32_t layer)
{
	const std::string prefix = "blk." + std::to_string(layer) + ".hc_" + module + "_";
	FILE *file;
	struct stat st;
	ggml_context *headers = NULL;
	gguf_init_params params = {true, &headers};
	int rc;

	if (strcmp(module, "attn") && strcmp(module, "ffn"))
		return SP_RAISE_INT(&ValueError, "the HC module is attn or ffn");

	file = fopen(path, "rb");
	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open HC weight package");
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size > max_package) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "HC weight package is not a bounded regular file");
	}

	self->meta = gguf_init_from_file_ptr(file, params);
	if (!self->meta || !headers)
		rc = SP_RAISE_INT(&ValueError, "invalid or truncated HC weight package");
	else
		rc = hc_check_identity(self->meta, layer);
	if (!rc)
		rc = hc_read(file, static_cast<uint64_t>(st.st_size), self->meta, headers, prefix,
			     &self->weights);

	if (headers)
		ggml_free(headers);
	fclose(file);

	return rc < 0 ? -1 : self->load(module, layer);
}

void HyperConnection::unplace(void)
{
	if (device_buffer)
		ggml_backend_buffer_free(device_buffer);
	if (device_ctx)
		ggml_free(device_ctx);
	device_buffer = NULL;
	device_ctx = NULL;
	device = NULL;
	device_input = NULL;
	device_mixed = NULL;
	device_scatter = NULL;
	device_graph = NULL;
	for (ggml_tensor *&weight : device_weights)
		weight = NULL;
}

void HyperConnection::close(void)
{
	unplace();
	if (meta)
		gguf_free(meta);
	if (weights)
		ggml_free(weights);

	meta = NULL;
	weights = NULL;
}

int HyperConnection::place(ggml_backend_t backend, size_t *remaining)
{
	ggml_init_params params = {64 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true};
	ggml_tensor **parts[] = {&gamma, &down, &up, &inject, &down_inject};
	std::vector<ggml_tensor *> host, copies;
	device_ctx = ggml_init(params);
	if (!device_ctx)
		return SP_RAISE_INT(&MemoryError, "cannot allocate the HC device graph context");
	for (ggml_tensor **part : parts) {
		host.push_back(*part);
		*part = *part ? ggml_dup_tensor(device_ctx, *part) : NULL;
		copies.push_back(*part);
		device_weights[copies.size() - 1] = *part;
	}
	device_input = ggml_new_tensor_3d(device_ctx, GGML_TYPE_F32, hidden, streams, 1);
	Mix mix = build_mix(device_ctx, device_input);
	device_mixed = mix.mixed;
	device_scatter = ggml_cont(device_ctx, mix.inject);
	for (size_t i = 0; i < host.size(); i++)
		*parts[i] = host[i];
	device_graph = ggml_new_graph(device_ctx);
	ggml_build_forward_expand(device_graph, device_mixed);
	ggml_build_forward_expand(device_graph, device_scatter);
	for (int i = 0; i < ggml_graph_n_nodes(device_graph); i++)
		if (!ggml_backend_supports_op(backend, ggml_graph_node(device_graph, i)))
			return SP_RAISE_INT(&RuntimeError, "HC device cannot compute %s", ggml_op_desc(ggml_graph_node(device_graph, i)));
	const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(device_ctx, ggml_backend_get_default_buffer_type(backend));
	if (!bytes || bytes > *remaining)
		return SP_RAISE_INT(&MemoryError, "HC device memory budget exceeded");
	device_buffer = ggml_backend_alloc_ctx_tensors(device_ctx, backend);
	if (!device_buffer)
		return SP_RAISE_INT(&MemoryError, "cannot allocate HC device buffer");
	for (size_t i = 0; i < host.size(); i++)
		if (host[i])
			ggml_backend_tensor_set(copies[i], host[i]->data, 0, ggml_nbytes(host[i]));
	*remaining -= bytes;
	device = backend;
	return 0;
}

ggml_tensor *HyperConnection::build_init(ggml_context *ctx, ggml_tensor *rows) const
{
	return ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, rows, hidden, 1, rows->ne[1]),
			      hidden, streams, rows->ne[1], 1);
}

ggml_tensor *HyperConnection::build_norm(ggml_context *ctx, ggml_tensor *x) const
{
	/* The converter already folded gamma to 1 + w. */

	return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps),
			ggml_reshape_2d(ctx, gamma, hidden, streams));
}

Mix HyperConnection::build_mix(ggml_context *ctx, ggml_tensor *x) const
{
	const float mean = 1.0f / static_cast<float>(streams);
	const int64_t tokens = x->ne[2];
	ggml_tensor *normalized, *flat, *low, *gate, *both;
	Mix mix;

	normalized = build_norm(ctx, x);
	flat = ggml_reshape_2d(ctx, normalized, hidden * streams, tokens);
	if (down_inject) {
		both = ggml_scale(ctx, ggml_mul_mat(ctx, down_inject, flat), mean);
		low = ggml_view_2d(ctx, both, rank, tokens, both->nb[1], 0);
		mix.inject = ggml_view_2d(ctx, both, streams, tokens, both->nb[1],
					  ggml_row_size(both->type, rank));
	} else {
		low = ggml_scale(ctx, ggml_mul_mat(ctx, down, flat), mean);
		mix.inject = ggml_scale(ctx, ggml_mul_mat(ctx, inject, flat), mean);
	}

	gate = ggml_mul_mat(ctx, up, ggml_silu(ctx, low));
	mix.mixed = ggml_dsv4_hc_pre_gated(ctx, normalized,
					   ggml_reshape_3d(ctx, gate, hidden, streams, tokens),
					   mean);

	return mix;
}

ggml_tensor *HyperConnection::build_combine(ggml_context *ctx, ggml_tensor *residual,
					    ggml_tensor *block, ggml_tensor *inject) const
{
	/* A zero injection gives a weight of 1: a plain residual addition. */

	return ggml_dsv4_hc_post(ctx, block, residual,
				 ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f), NULL);
}

/**
 * @brief Checks an input vector and gets its number of tokens.
 * @return The number of tokens, or -1 with pending error.
 * @exception ValueError if the size or a value is invalid.
 */

static int64_t hc_tokens(const std::vector<float> &values, int64_t width)
{
	const int64_t size = static_cast<int64_t>(values.size());

	if (!size || size % width || size / width > max_tokens)
		return SP_RAISE_INT(&ValueError, "HC input must hold 1 to %d complete tokens",
				    static_cast<int>(max_tokens));

	for (float value : values)
		if (!std::isfinite(value))
			return SP_RAISE_INT(&ValueError, "non-finite HC input");

	return size / width;
}

/**
 * @brief Allocates the memory of one stage, intermediate tensors included.
 * @return The context, or NULL with pending RuntimeError.
 */

static ggml_context *hc_context(const HyperConnection *hc, int64_t tokens)
{
	ggml_init_params params;
	ggml_context *ctx;

	/* build_mix() is the largest stage: four tensors of streams, five of low-rank rows. */

	params.mem_size = 8 * sizeof(float) * static_cast<size_t>(tokens) *
			  static_cast<size_t>(hc->hidden * hc->streams + hc->rank + hc->streams) +
			  64 * ggml_tensor_overhead() + ggml_graph_overhead();
	params.mem_buffer = NULL;
	params.no_alloc = false;
	ctx = ggml_init(params);
	if (!ctx)
		sp_raise(&RuntimeError, "cannot allocate the HC graph");

	return ctx;
}

/** @brief Copies native FP32 values into a new input tensor. */

static ggml_tensor *hc_input(ggml_context *ctx, const std::vector<float> &values,
			     int64_t ne0, int64_t ne1, int64_t ne2)
{
	ggml_tensor *tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);

	memcpy(tensor->data, values.data(), ggml_nbytes(tensor));

	return tensor;
}

/** @brief Computes the outputs on the CPU. @exception RuntimeError if GGML fails. */

static int hc_compute(ggml_context *ctx, std::initializer_list<ggml_tensor *> outputs)
{
	ggml_cgraph *graph = ggml_new_graph(ctx);
	ggml_cplan plan;
	std::vector<uint8_t> work;

	for (ggml_tensor *output : outputs)
		ggml_build_forward_expand(graph, output);

	plan = ggml_graph_plan(graph, threads, NULL);
	work.resize(plan.work_size);
	plan.work_data = work.data();
	if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "HC graph computation failed");

	return 0;
}

/** @brief Copies a contiguous result. @exception ValueError if a value is not finite. */

static int hc_output(const ggml_tensor *tensor, std::vector<float> *values)
{
	const float *data = static_cast<const float *>(tensor->data);

	values->assign(data, data + ggml_nelements(tensor));
	for (float value : *values)
		if (!std::isfinite(value))
			return SP_RAISE_INT(&ValueError, "non-finite HC result");

	return 0;
}

int HyperConnection::init(const std::vector<float> &rows, std::vector<float> *out) const
{
	int64_t tokens;
	ggml_context *ctx;
	ggml_tensor *result;
	int rc;

	tokens = hc_tokens(rows, hidden);
	if (tokens < 0)
		return -1;

	ctx = hc_context(this, tokens);
	if (!ctx)
		return -1;

	result = build_init(ctx, hc_input(ctx, rows, hidden, tokens, 1));
	rc = hc_compute(ctx, {result});
	if (!rc)
		rc = hc_output(result, out);

	ggml_free(ctx);

	return rc;
}

int HyperConnection::norm(const std::vector<float> &x, std::vector<float> *out) const
{
	int64_t tokens;
	ggml_context *ctx;
	ggml_tensor *result;
	int rc;

	tokens = hc_tokens(x, hidden * streams);
	if (tokens < 0)
		return -1;

	ctx = hc_context(this, tokens);
	if (!ctx)
		return -1;

	result = build_norm(ctx, hc_input(ctx, x, hidden, streams, tokens));
	rc = hc_compute(ctx, {result});
	if (!rc)
		rc = hc_output(result, out);

	ggml_free(ctx);

	return rc;
}

/** @brief Build with the resident weights, borrowing their tensor handles. */
Mix HyperConnection::build_device_mix(ggml_context *ctx, ggml_tensor *x) const
{
	HyperConnection placed = *this;
	placed.gamma = device_weights[0];
	placed.down = device_weights[1];
	placed.up = device_weights[2];
	placed.inject = device_weights[3];
	placed.down_inject = device_weights[4];
	return placed.build_mix(ctx, x);
}

/** @brief Execute a whole ordered batch without re-uploading HC weights. */
int HyperConnection::pre_device_batch(const std::vector<float> &x, int64_t tokens,
				      std::vector<float> *mixed, std::vector<float> *inject) const
{
	ggml_init_params params = {64 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true};
	ggml_context *ctx = ggml_init(params);
	if (!ctx)
		return SP_RAISE_INT(&MemoryError, "cannot allocate batched HC graph context");
	ggml_tensor *input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, streams, tokens);
	Mix mix = build_device_mix(ctx, input);
	ggml_tensor *scatter = ggml_cont(ctx, mix.inject);
	ggml_cgraph *graph = ggml_new_graph(ctx);
	ggml_build_forward_expand(graph, mix.mixed);
	ggml_build_forward_expand(graph, scatter);
	int rc = 0;
	for (int i = 0; i < ggml_graph_n_nodes(graph); i++)
		if (!ggml_backend_supports_op(device, ggml_graph_node(graph, i))) {
			rc = SP_RAISE_INT(&RuntimeError, "unsupported batched HC device operation");
			break;
		}
	ggml_backend_buffer_t buffer = rc ? NULL : ggml_backend_alloc_ctx_tensors(ctx, device);
	if (!rc && !buffer)
		rc = SP_RAISE_INT(&MemoryError, "cannot allocate batched HC device graph");
	if (!rc) {
		ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
		if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS)
			rc = SP_RAISE_INT(&RuntimeError, "batched HC device graph failed");
		else {
			mixed->resize(static_cast<size_t>(ggml_nelements(mix.mixed)));
			inject->resize(static_cast<size_t>(ggml_nelements(scatter)));
			ggml_backend_tensor_get(mix.mixed, mixed->data(), 0, ggml_nbytes(mix.mixed));
			ggml_backend_tensor_get(scatter, inject->data(), 0, ggml_nbytes(scatter));
			if (hc_tokens(*mixed, hidden) < 0 || hc_tokens(*inject, streams) < 0)
				rc = -1;
		}
	}
	if (buffer)
		ggml_backend_buffer_free(buffer);
	ggml_free(ctx);
	return rc;
}

int HyperConnection::pre(const std::vector<float> &x, std::vector<float> *mixed,
			 std::vector<float> *inject) const
{
	int64_t tokens;
	ggml_context *ctx;
	ggml_tensor *scatter;
	Mix mix;
	int rc;

	tokens = hc_tokens(x, hidden * streams);
	if (tokens < 0)
		return -1;

	if (device) {
		if (tokens != 1)
			return pre_device_batch(x, tokens, mixed, inject);
		ggml_backend_tensor_set(device_input, x.data(), 0, ggml_nbytes(device_input));
		if (ggml_backend_graph_compute(device, device_graph) != GGML_STATUS_SUCCESS)
			return SP_RAISE_INT(&RuntimeError, "HC device graph failed");
		mixed->resize(static_cast<size_t>(ggml_nelements(device_mixed)));
		inject->resize(static_cast<size_t>(ggml_nelements(device_scatter)));
		ggml_backend_tensor_get(device_mixed, mixed->data(), 0, ggml_nbytes(device_mixed));
		ggml_backend_tensor_get(device_scatter, inject->data(), 0, ggml_nbytes(device_scatter));
		for (const auto *values : {mixed, inject})
			for (float value : *values)
				if (!std::isfinite(value))
					return SP_RAISE_INT(&ValueError, "non-finite HC device result");
		return 0;
	}

	ctx = hc_context(this, tokens);
	if (!ctx)
		return -1;

	/* With merged weights, inject is a strided view: make it contiguous to copy it. */

	mix = build_mix(ctx, hc_input(ctx, x, hidden, streams, tokens));
	scatter = ggml_cont(ctx, mix.inject);
	rc = hc_compute(ctx, {mix.mixed, scatter});
	if (!rc)
		rc = hc_output(mix.mixed, mixed);
	if (!rc)
		rc = hc_output(scatter, inject);

	ggml_free(ctx);

	return rc;
}

int HyperConnection::post(const std::vector<float> &residual, const std::vector<float> &block,
			  const std::vector<float> &inject, std::vector<float> *out) const
{
	int64_t tokens, block_tokens, inject_tokens;
	ggml_context *ctx;
	ggml_tensor *result;
	int rc;

	tokens = hc_tokens(residual, hidden * streams);
	if (tokens < 0)
		return -1;
	block_tokens = hc_tokens(block, hidden);
	if (block_tokens < 0)
		return -1;
	inject_tokens = hc_tokens(inject, streams);
	if (inject_tokens < 0)
		return -1;
	if (block_tokens != tokens || inject_tokens != tokens)
		return SP_RAISE_INT(&ValueError, "HC inputs hold different token counts");

	/* CUDA pre-mixers return raw scatter weights. Keep the same FP32 sigmoid
	 * and multiply/add order as GGML's ungated CPU post, without allocating
	 * and executing a second host graph for every residual stream. */
	if (device && out != &block && out != &inject) {
		out->resize(residual.size());
		for (size_t j = 0; j < inject.size(); j++) {
			const float weight = 2.0f * (1.0f / (1.0f + std::exp(-inject[j])));
			const size_t offset = j * static_cast<size_t>(hidden);
			const size_t source = j / static_cast<size_t>(streams) * static_cast<size_t>(hidden);
			for (size_t i = 0; i < static_cast<size_t>(hidden); i++)
				(*out)[offset + i] = block[source + i] * weight + residual[offset + i];
		}
		return hc_tokens(*out, hidden * streams) < 0 ? -1 : 0;
	}

	ctx = hc_context(this, tokens);
	if (!ctx)
		return -1;

	result = build_combine(ctx, hc_input(ctx, residual, hidden, streams, tokens),
			       hc_input(ctx, block, hidden, tokens, 1),
			       hc_input(ctx, inject, streams, tokens, 1));
	rc = hc_compute(ctx, {result});
	if (!rc)
		rc = hc_output(result, out);

	ggml_free(ctx);

	return rc;
}

}
