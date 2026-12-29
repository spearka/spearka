/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* N-gram hash embedding, following set_input(), build_inp_ple() and build_ple() of qwen4exp.cpp. */

#include <client/snr/ple.h>

#include <ggml-cpu.h>

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>

namespace snr::ple {

constexpr int threads = 4;

/* The data must suit the FP32 kernels of GGML, which read it in place. */

constexpr size_t min_alignment = 32;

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

/** @brief Gives the complete name of a weight. */

static void ple_name(char *name, size_t size, int id, uint32_t layer)
{
	if (id < weight_table)
		snprintf(name, size, "blk.%u.%s", layer, weight_names[id]);
	else
		snprintf(name, size, "%s", weight_names[id]);
}

/** @brief Reads a bounded uint32 field. @exception ValueError if it is invalid. */

static int ple_dimension(const gguf_context *meta, const char *key, int64_t minimum,
			 int64_t maximum, int64_t *value)
{
	int64_t id;

	id = gguf_find_key(meta, key);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped PLE metadata: %s", key);

	*value = gguf_get_val_u32(meta, id);
	if (*value < minimum || *value > maximum)
		return SP_RAISE_INT(&ValueError, "unsupported PLE value: %s", key);

	return 0;
}

/** @brief Copies a uint64 array of a known length. @exception ValueError if it is invalid. */

static int ple_array(const gguf_context *meta, const char *key, int64_t count, uint64_t *values)
{
	int64_t id;

	id = gguf_find_key(meta, key);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_ARRAY ||
	    gguf_get_arr_type(meta, id) != GGUF_TYPE_UINT64)
		return SP_RAISE_INT(&ValueError, "missing or mistyped PLE array: %s", key);
	if (gguf_get_arr_n(meta, id) != static_cast<size_t>(count))
		return SP_RAISE_INT(&ValueError, "wrong length of the PLE array: %s", key);

	memcpy(values, gguf_get_arr_data(meta, id), static_cast<size_t>(count) * sizeof(*values));

	return 0;
}

/**
 * @brief Checks that the package holds the requested block, and that it is the PLE one.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the identity is different.
 */

static int ple_identity(const gguf_context *meta, uint32_t layer)
{
	const char *const layers = "qwen4exp.ple.layers";
	int64_t id, version, owner;
	gguf_type type;
	uint32_t listed;

	if (gguf_get_version(meta) != 3 || gguf_get_alignment(meta) < min_alignment)
		return SP_RAISE_INT(&ValueError, "expected an aligned GGUF v3 PLE package");

	if (ple_dimension(meta, "snr.ple_package.version", 1, 1, &version) < 0 ||
	    ple_dimension(meta, "snr.ple_package.layer", 0, INT32_MAX, &owner) < 0)
		return -1;
	if (owner != layer)
		return SP_RAISE_INT(&ValueError, "the PLE package holds block %u, not %u",
				    static_cast<uint32_t>(owner), layer);

	id = gguf_find_key(meta, "general.architecture");
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_STRING ||
	    strcmp(gguf_get_val_str(meta, id), "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "expected qwen4exp PLE weights");

	/* The reference accepts both integer types here, and a single PLE block. */

	id = gguf_find_key(meta, layers);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_ARRAY)
		return SP_RAISE_INT(&ValueError, "missing or mistyped PLE array: %s", layers);
	type = gguf_get_arr_type(meta, id);
	if (type != GGUF_TYPE_UINT32 && type != GGUF_TYPE_INT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped PLE array: %s", layers);
	if (gguf_get_arr_n(meta, id) != 1)
		return SP_RAISE_INT(&ValueError, "wrong length of the PLE array: %s", layers);
	memcpy(&listed, gguf_get_arr_data(meta, id), sizeof(listed));
	if (listed != layer)
		return SP_RAISE_INT(&ValueError, "block %u is not the PLE block of the model", layer);

	return 0;
}

/** @brief Reads the constants of the hash. @exception ValueError if one is invalid. */

int PleStage::load_hash(void)
{
	const char *const image_key = "qwen4exp.ple.image_token_id";
	uint64_t starts[max_heads], sizes[max_heads];
	int64_t per_gram, id, h;

	if (ple_dimension(meta, "qwen4exp.ple.ngram_size", 2, max_ngram, &ngram) < 0 ||
	    ple_dimension(meta, "qwen4exp.ple.heads_per_ngram", 1, max_heads, &per_gram) < 0 ||
	    ple_dimension(meta, "qwen4exp.ple.eos_token_id", 0, INT32_MAX, &id) < 0)
		return -1;
	eos = static_cast<int32_t>(id);

	heads = (ngram - 1) * per_gram;
	if (heads > max_heads)
		return SP_RAISE_INT(&ValueError, "too many PLE heads");

	/* Without an image token, or with a null one, the reference hashes EOS. */

	image = eos;
	if (gguf_find_key(meta, image_key) >= 0) {
		if (ple_dimension(meta, image_key, 0, INT32_MAX, &id) < 0)
			return -1;
		if (id)
			image = static_cast<int32_t>(id);
	}

	if (ple_array(meta, "qwen4exp.ple.layer_multipliers", ngram, multipliers) < 0 ||
	    ple_array(meta, "qwen4exp.ple.head_offsets", heads, starts) < 0 ||
	    ple_array(meta, "qwen4exp.ple.head_vocab_sizes", heads, sizes) < 0)
		return -1;

	for (h = 0; h < heads; h++) {
		if (!sizes[h] || sizes[h] > INT32_MAX || starts[h] > INT32_MAX ||
		    starts[h] + sizes[h] > INT32_MAX)
			return SP_RAISE_INT(&ValueError, "PLE head %d has an invalid row range",
					    static_cast<int>(h));
		offsets[h] = static_cast<uint32_t>(starts[h]);
		vocab_sizes[h] = static_cast<uint32_t>(sizes[h]);
	}

	return 0;
}

/** @brief Reads all the metadata. @exception ValueError if a field is invalid. */

int PleStage::load_metadata(void)
{
	int64_t id;

	if (ple_identity(meta, layer) < 0 || load_hash() < 0)
		return -1;

	if (ple_dimension(meta, "qwen4exp.embedding_length", 1, max_hidden, &hidden) < 0 ||
	    ple_dimension(meta, "qwen4exp.hyper_connection.count", 2, max_streams, &streams) < 0 ||
	    ple_dimension(meta, "qwen4exp.embedding_length_per_layer_input", 1, max_hidden,
			  &head_dim) < 0 ||
	    ple_dimension(meta, "qwen4exp.ple.conv_kernel", 2, max_kernel, &kernel) < 0)
		return -1;
	if (head_dim * heads != hidden)
		return SP_RAISE_INT(&ValueError, "the PLE heads do not fill one embedding");

	id = gguf_find_key(meta, "qwen4exp.attention.layer_norm_rms_epsilon");
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_FLOAT32)
		return SP_RAISE_INT(&ValueError, "missing RMSNorm epsilon");
	eps = gguf_get_val_f32(meta, id);
	if (!std::isfinite(eps) || eps <= 0)
		return SP_RAISE_INT(&ValueError, "invalid RMSNorm epsilon");

	return 0;
}

/** @brief Tells whether a weight has the dimensions and a type the graph accepts. */

static bool ple_matches(const PleStage *self, int id, const ggml_tensor *tensor)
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
 * @brief Points each weight to its bytes in the mapping, after checking its span.
 *
 * The values of the table are not checked here, because that would read all of it.
 *
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a weight is missing, unexpected, incompatible or truncated.
 */

int PleStage::bind(uint64_t file_size)
{
	const uint64_t data = gguf_get_data_offset(meta);
	char expected[GGML_MAX_NAME];
	const char *name;
	uint64_t offset, bytes;
	int64_t index, last = 0, h;
	ggml_tensor *tensor;
	int id;

	for (index = 0; index < gguf_get_n_tensors(meta); index++) {
		name = gguf_get_tensor_name(meta, index);
		for (id = 0; id < weight_count; id++) {
			ple_name(expected, sizeof(expected), id, layer);
			if (!strcmp(name, expected))
				break;
		}
		if (id == weight_count)
			return SP_RAISE_INT(&ValueError, "unexpected tensor in the PLE package: %s", name);

		tensor = ggml_get_tensor(descriptors, name);
		if (!tensor || !ple_matches(this, id, tensor))
			return SP_RAISE_INT(&ValueError, "PLE weight shape/type mismatch: %s", name);

		offset = gguf_get_tensor_offset(meta, index);
		bytes = ggml_nbytes(tensor);
		if (bytes != gguf_get_tensor_size(meta, index) || data > file_size ||
		    offset > file_size - data || bytes > file_size - data - offset)
			return SP_RAISE_INT(&ValueError, "truncated PLE weight: %s", name);

		tensor->data = static_cast<uint8_t *>(mapping) + data + offset;
		if (id != weight_table && !ggml_validate_row_data(tensor->type, tensor->data, bytes))
			return SP_RAISE_INT(&ValueError, "invalid values in %s", name);
		weights[id] = tensor;
	}

	for (id = 0; id < weight_scale; id++) {
		if (!weights[id]) {
			ple_name(expected, sizeof(expected), id, layer);
			return SP_RAISE_INT(&ValueError, "missing PLE weight: %s", expected);
		}
	}

	for (h = 0; h < heads; h++)
		last = std::max(last, static_cast<int64_t>(offsets[h]) + vocab_sizes[h]);
	if (weights[weight_table]->ne[1] < last)
		return SP_RAISE_INT(&ValueError, "the PLE table is shorter than its head ranges");

	scale = weights[weight_scale] ? *static_cast<const float *>(weights[weight_scale]->data) : 1.0f;

	return 0;
}

/** @brief Asks the kernel not to read around the selected rows. It is only advice. */

static void ple_advise(const ggml_tensor *table)
{
	const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
	const uintptr_t data = reinterpret_cast<uintptr_t>(table->data);
	const uintptr_t start = data - data % page;

	madvise(reinterpret_cast<void *>(start), data - start + ggml_nbytes(table), MADV_RANDOM);
}

int PleStage::create(PleStage *self, const char *path, uint32_t layer)
{
	FILE *file;
	struct stat st;
	gguf_init_params params;
	void *mapping;

	self->layer = layer;

	file = fopen(path, "rb");
	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open PLE weight package");
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "PLE weight package is not a regular file");
	}

	/* Without allocation, GGML reads the descriptors and no weight. */

	params = {true, &self->descriptors};
	self->meta = gguf_init_from_file_ptr(file, params);
	if (!self->meta || !self->descriptors) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "invalid PLE weight package");
	}

	mapping = mmap(NULL, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fileno(file), 0);
	fclose(file);
	if (mapping == MAP_FAILED)
		return SP_RAISE_INT(&OSError, "cannot map PLE weight package");
	self->mapping = mapping;
	self->mapping_size = static_cast<size_t>(st.st_size);

	if (self->load_metadata() < 0 || self->bind(static_cast<uint64_t>(st.st_size)) < 0)
		return -1;

	ple_advise(self->weights[weight_table]);

	return 0;
}

void PleStage::close(void)
{
	int id;

	if (meta)
		gguf_free(meta);
	if (descriptors)
		ggml_free(descriptors);
	if (mapping)
		munmap(mapping, mapping_size);

	meta = NULL;
	descriptors = NULL;
	mapping = NULL;
	for (id = 0; id < weight_count; id++)
		weights[id] = NULL;
}

int64_t PleStage::history(void) const
{
	return (kernel - 1) * ngram;
}

int32_t PleStage::eos_token(void) const
{
	return eos;
}

void PleStage::reset(SequenceState *state) const
{
	state->previous.assign(static_cast<size_t>(ngram - 1), -1);
	state->history.assign(static_cast<size_t>(history() * hidden * streams), 0.0f);
	state->position = 0;
	state->layer = layer;
}

/** @brief Tells whether all the values are finite. */

static bool ple_finite(const std::vector<float> &values)
{
	for (float value : values)
		if (!std::isfinite(value))
			return false;

	return true;
}

/** @brief Checks the tokens and the state of a run. @exception ValueError if one is invalid. */

int PleStage::check(const std::vector<int32_t> &tokens, const SequenceState &state) const
{
	if (!weights[weight_table])
		return SP_RAISE_INT(&ValueError, "the PLE weights are not loaded");
	if (tokens.empty() || tokens.size() > static_cast<size_t>(max_tokens))
		return SP_RAISE_INT(&ValueError, "PLE input must hold 1 to %d tokens",
				    static_cast<int>(max_tokens));
	for (int32_t token : tokens)
		if (token < 0 && token != placeholder)
			return SP_RAISE_INT(&ValueError, "invalid PLE token");

	if (state.previous.size() != static_cast<size_t>(ngram - 1) ||
	    state.history.size() != static_cast<size_t>(history() * hidden * streams))
		return SP_RAISE_INT(&ValueError, "PLE sequence state does not match the model");
	if (state.layer != layer)
		return SP_RAISE_INT(&ValueError, "PLE sequence state belongs to block %u, not %u",
				    state.layer, layer);
	if (state.position < 0 ||
	    state.position > INT32_MAX - static_cast<int64_t>(tokens.size()))
		return SP_RAISE_INT(&ValueError, "PLE position out of range");

	return 0;
}

int PleStage::rows(const std::vector<int32_t> &tokens, const SequenceState &state,
		   std::vector<int32_t> *selected) const
{
	const int64_t count = static_cast<int64_t>(tokens.size());
	const int64_t per_gram = heads / (ngram - 1);
	int64_t i, s, n, h, token;
	uint64_t mixed;
	bool cut;

	if (check(tokens, state) < 0)
		return -1;

	selected->resize(static_cast<size_t>(heads * count));
	for (i = 0; i < count; i++) {
		token = tokens[static_cast<size_t>(i)];
		mixed = static_cast<uint64_t>(token == placeholder ? image : token) * multipliers[0];

		/* An EOS hides itself and what precedes it, except when it is the current token.
		 * The mix of n + 1 tokens extends the mix of n: the products wrap modulo 2^64.
		 */

		cut = false;
		for (s = 1; s < ngram; s++) {
			if (s > i) {
				token = state.previous[static_cast<size_t>(s - i - 1)];
			} else {
				token = tokens[static_cast<size_t>(i - s)];
				if (token == placeholder)
					token = image;
			}
			cut = cut || token < 0 || token == eos;
			mixed ^= static_cast<uint64_t>(cut ? eos : token) * multipliers[s];

			for (n = 0; n < per_gram; n++) {
				h = (s - 1) * per_gram + n;
				(*selected)[static_cast<size_t>(i * heads + h)] =
					static_cast<int32_t>(mixed % vocab_sizes[h] + offsets[h]);
			}
		}
	}

	return 0;
}

/** @brief Checks the table rows of one run. @exception ValueError if one is invalid. */

int PleStage::check_rows(const std::vector<int32_t> &selected) const
{
	const ggml_tensor *table = weights[weight_table];
	const uint8_t *data = static_cast<const uint8_t *>(table->data);

	for (int32_t row : selected)
		if (!ggml_validate_row_data(table->type, data + static_cast<size_t>(row) * table->nb[1],
					    table->nb[1]))
			return SP_RAISE_INT(&ValueError, "invalid values in a PLE table row");

	return 0;
}

/** @brief Adds the RMSNorm of each stream, scaled by a [hidden, streams] weight. */

ggml_tensor *PleStage::build_norm(ggml_context *ctx, ggml_tensor *x, WeightId weight) const
{
	ggml_tensor *grouped;

	grouped = ggml_reshape_3d(ctx, x, hidden, streams, ggml_nelements(x) / (hidden * streams));

	return ggml_mul(ctx, ggml_rms_norm(ctx, grouped, eps),
			ggml_reshape_2d(ctx, weights[weight], hidden, streams));
}

/** @brief Adds the row gathering and the gated value of each stream. */

ggml_tensor *PleStage::build_gated(ggml_context *ctx, ggml_tensor *rows, ggml_tensor *x) const
{
	const int64_t tokens = x->ne[2];
	ggml_tensor *embedding, *key, *query, *value, *dot, *magnitude, *gate;

	/* GGML dequantizes only the gathered rows. The heads of a token are consecutive. */

	embedding = ggml_get_rows(ctx, weights[weight_table], rows);
	if (weights[weight_scale])
		embedding = ggml_scale(ctx, embedding, scale);
	embedding = ggml_reshape_2d(ctx, embedding, hidden, tokens);

	key = build_norm(ctx, ggml_mul_mat(ctx, weights[weight_key], embedding), weight_norm_key);
	query = build_norm(ctx, x, weight_norm_query);
	value = ggml_mul_mat(ctx, weights[weight_value], embedding);

	dot = ggml_sum_rows(ctx, ggml_mul(ctx, key, query));
	dot = ggml_scale(ctx, dot, 1.0f / sqrtf(static_cast<float>(hidden)));
	magnitude = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, dot), 1e-6f, INFINITY));
	gate = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, dot), magnitude));

	value = ggml_reshape_3d(ctx, value, hidden, 1, tokens);

	return ggml_mul(ctx, ggml_repeat_4d(ctx, value, hidden, streams, tokens, 1), gate);
}

PleTensors PleStage::build(ggml_context *ctx, ggml_tensor *rows, ggml_tensor *x,
			   ggml_tensor *history) const
{
	const int64_t width = hidden * streams;
	const int64_t tokens = x->ne[2];
	ggml_tensor *gated, *normalized, *window, *shape, *columns, *conv;
	PleTensors out;

	gated = build_gated(ctx, rows, x);
	normalized = ggml_reshape_2d(ctx, build_norm(ctx, gated, weight_norm_conv), width, tokens);

	/* Time is the first dimension of the window: [history + tokens, width]. */

	window = ggml_concat(ctx, history, ggml_transpose(ctx, normalized), 0);
	out.history = ggml_cont(ctx, ggml_view_2d(ctx, window, history->ne[0], width, window->nb[1],
						  ggml_row_size(window->type, tokens)));

	/* Depthwise causal convolution, dilated by the n-gram size. As in the reference, im2col
	 * reads only the shape of its kernel, and each channel is a batch of the product.
	 */

	shape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kernel, 1);
	columns = ggml_im2col(ctx, shape, ggml_reshape_3d(ctx, window, window->ne[0], 1, width),
			      1, 0, 0, 0, static_cast<int>(ngram), 0, false, GGML_TYPE_F32);
	columns = ggml_reshape_3d(ctx, columns, kernel, tokens, width);
	conv = ggml_mul_mat(ctx, ggml_reshape_3d(ctx, weights[weight_conv], kernel, 1, width), columns);
	conv = ggml_cont(ctx, ggml_permute(ctx, conv, 2, 1, 0, 3));
	conv = ggml_silu(ctx, ggml_reshape_3d(ctx, conv, hidden, streams, tokens));

	out.output = ggml_add(ctx, x, ggml_add(ctx, gated, conv));

	return out;
}

/** @brief Copies a contiguous result. @exception ValueError if a value is not finite. */

static int ple_output(const ggml_tensor *tensor, std::vector<float> *values)
{
	const float *data = static_cast<const float *>(tensor->data);

	values->assign(data, data + ggml_nelements(tensor));
	if (!ple_finite(*values))
		return SP_RAISE_INT(&ValueError, "non-finite PLE result");

	return 0;
}

/**
 * @brief Computes one run, then advances the sequence.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a result is not finite.
 * @exception RuntimeError if GGML fails.
 */

int PleStage::compute(ggml_context *ctx, const std::vector<int32_t> &selected,
		      const std::vector<float> &x, SequenceState *state,
		      std::vector<float> *out) const
{
	const int64_t tokens = static_cast<int64_t>(selected.size()) / heads;
	ggml_tensor *indices, *input, *past;
	ggml_cgraph *graph;
	ggml_cplan plan;
	PleTensors result;
	std::vector<uint8_t> work;
	std::vector<float> values, next;

	indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, heads * tokens);
	input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, streams, tokens);
	past = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, history(), hidden * streams);
	memcpy(indices->data, selected.data(), ggml_nbytes(indices));
	memcpy(input->data, x.data(), ggml_nbytes(input));
	memcpy(past->data, state->history.data(), ggml_nbytes(past));

	result = build(ctx, indices, input, past);
	graph = ggml_new_graph(ctx);
	ggml_build_forward_expand(graph, result.output);
	ggml_build_forward_expand(graph, result.history);

	plan = ggml_graph_plan(graph, threads, NULL);
	work.resize(plan.work_size);
	plan.work_data = work.data();
	if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "PLE graph computation failed");

	if (ple_output(result.output, &values) < 0 || ple_output(result.history, &next) < 0)
		return -1;

	/* Only a complete run changes the output and the sequence. */

	out->swap(values);
	state->history.swap(next);

	return 0;
}

int PleStage::run(const std::vector<int32_t> &tokens, int64_t position,
		  const std::vector<float> &x, SequenceState *state, std::vector<float> *out) const
{
	const size_t count = tokens.size();
	ggml_init_params params;
	ggml_context *ctx;
	std::vector<int32_t> selected, previous;
	size_t width, s;
	int32_t token;
	int rc;

	if (rows(tokens, *state, &selected) < 0)
		return -1;

	width = static_cast<size_t>(hidden * streams);
	if (position != state->position)
		return SP_RAISE_INT(&ValueError, "PLE tokens do not follow the sequence");
	if (x.size() != count * width)
		return SP_RAISE_INT(&ValueError, "PLE tokens and residual streams do not match");
	if (!ple_finite(x) || !ple_finite(state->history))
		return SP_RAISE_INT(&ValueError, "non-finite PLE input or sequence state");
	if (check_rows(selected) < 0)
		return -1;

	/* The nearest token comes first, and the past ones shift. */

	for (s = 0; s < state->previous.size(); s++) {
		token = s < count ? tokens[count - 1 - s] : state->previous[s - count];
		previous.push_back(s < count && token == placeholder ? image : token);
	}

	/* Upper bounds: 17 results of width values plus the columns, 3 of hidden values and 8 of
	 * streams values per token, and the history in the input, the window and the output.
	 */

	params.mem_size = sizeof(float) * count *
			  (static_cast<size_t>(20 + kernel) * width +
			   static_cast<size_t>(4 * hidden + 10 * streams + heads)) +
			  4 * sizeof(float) * state->history.size() +
			  96 * ggml_tensor_overhead() + ggml_graph_overhead();
	params.mem_buffer = NULL;
	params.no_alloc = false;
	ctx = ggml_init(params);
	if (!ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the PLE graph");

	rc = compute(ctx, selected, x, state, out);
	ggml_free(ctx);
	if (rc < 0)
		return -1;

	state->previous.swap(previous);
	state->position += static_cast<int64_t>(count);

	return 0;
}

}
