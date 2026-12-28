/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Hyper-connection stages, following build_hc_mix() and build_hc_combine() of qwen4exp.cpp. */

#include <client/snr/hc.h>

#include <ggml-cpu.h>

#include <sys/stat.h>
#include <cmath>
#include <initializer_list>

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

/** @brief Checks the package identity and dimensions, then its opened tensors. */

int HyperConnection::load(const char *module, uint32_t layer)
{
	int64_t field;

	if (hc_check_identity(meta, layer) < 0)
		return -1;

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
	FILE *file;
	struct stat st;
	gguf_init_params params;

	if (strcmp(module, "attn") && strcmp(module, "ffn"))
		return SP_RAISE_INT(&ValueError, "the HC module is attn or ffn");

	file = fopen(path, "rb");
	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open HC weight package");
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size > max_package) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "HC weight package is not a bounded regular file");
	}

	params = {false, &self->weights};
	self->meta = gguf_init_from_file_ptr(file, params);
	fclose(file);
	if (!self->meta || !self->weights)
		return SP_RAISE_INT(&ValueError, "invalid or truncated HC weight package");

	return self->load(module, layer);
}

void HyperConnection::close(void)
{
	if (meta)
		gguf_free(meta);
	if (weights)
		ggml_free(weights);

	meta = NULL;
	weights = NULL;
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
