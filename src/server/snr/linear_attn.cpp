/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Linear attention of one block, following build_layer_attn_linear() of qwen4exp.cpp. */

#include <server/snr/block_roster.h>
#include <server/snr/linear_attn.h>

#include <ggml-alloc.h>

#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cmath>

namespace snr::linear {

/* The order of WeightId, without the block prefix. ssm_a has no suffix and ssm_dt is a bias. */

static const char *const weight_suffixes[weight_count] = {
	"attn_qkv_gate.weight",
	"attn_qkv.weight",
	"attn_gate.weight",
	"ssm_beta_alpha.weight",
	"ssm_beta.weight",
	"ssm_alpha.weight",
	"ssm_conv1d.weight",
	"ssm_dt.bias",
	"ssm_a",
	"ssm_norm.weight",
	"ssm_out.weight"
};

/** @brief One weight read from a shard, empty until it is found. */

struct HostWeight {
	ggml_type type;
	int64_t input;
	int64_t output;
	std::vector<uint8_t> bytes;
};

/** @brief Progress of the loading across the shards, and the weight names of the block. */

struct Loader {
	std::string names[weight_count];
	HostWeight weights[weight_count];
	int64_t declared;
	int64_t total;
};

/** @brief Reads a bounded, non-zero dimension. @exception ValueError if it is invalid. */

static int linear_dimension(const gguf_context *meta, const char *key, int64_t maximum,
			    int64_t *value)
{
	int64_t id;

	id = gguf_find_key(meta, key);
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped metadata: %s", key);

	*value = gguf_get_val_u32(meta, id);
	if (!*value || *value > maximum)
		return SP_RAISE_INT(&ValueError, "unsupported dimension: %s", key);

	return 0;
}

/**
 * @brief Checks that the metadata lists the block as a linear-attention one.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the block is out of range, or not listed as recurrent.
 */

static int linear_block(const InputStage *self, const gguf_context *meta)
{
	BlockRoster roster;
	bool linear;

	if (BlockRoster::create(&roster, meta, self->layer) < 0 ||
	    roster.attention(meta, &linear) < 0)
		return -1;
	if (!linear)
		return SP_RAISE_INT(&ValueError, "block %u is a full-attention block, not a linear one",
				    self->layer);

	return 0;
}

/**
 * @brief Checks the model identity and gets the dimensions from the first shard.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a field is missing or not supported.
 */

static int linear_metadata(InputStage *self, const gguf_context *meta)
{
	const char *const epsilon = "qwen4exp.attention.layer_norm_rms_epsilon";
	int64_t id, inner;

	id = gguf_find_key(meta, "general.architecture");
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_STRING ||
	    strcmp(gguf_get_val_str(meta, id), "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "expected qwen4exp");

	if (linear_dimension(meta, "qwen4exp.embedding_length", max_hidden, &self->hidden) < 0 ||
	    linear_dimension(meta, "qwen4exp.ssm.state_size", max_head_dim, &self->head_dim) < 0 ||
	    linear_dimension(meta, "qwen4exp.ssm.group_count", max_key_heads,
			     &self->key_heads) < 0 ||
	    linear_dimension(meta, "qwen4exp.ssm.time_step_rank", max_value_heads,
			     &self->value_heads) < 0 ||
	    linear_dimension(meta, "qwen4exp.ssm.conv_kernel", max_kernel, &self->kernel) < 0 ||
	    linear_dimension(meta, "qwen4exp.ssm.inner_size", max_head_dim * max_value_heads,
			     &inner) < 0)
		return -1;

	/* The recurrent attention broadcasts each key head to its value heads. */

	if (self->kernel < 2 || inner != self->value_dim() || self->value_heads % self->key_heads)
		return SP_RAISE_INT(&ValueError, "inconsistent linear-attention dimensions");

	if (linear_block(self, meta) < 0)
		return -1;

	/* Only the recurrent stage needs the epsilon, and checks that it is there. */

	id = gguf_find_key(meta, epsilon);
	if (id < 0)
		return 0;
	if (gguf_get_kv_type(meta, id) != GGUF_TYPE_FLOAT32)
		return SP_RAISE_INT(&ValueError, "mistyped metadata: %s", epsilon);
	self->eps = gguf_get_val_f32(meta, id);
	if (!std::isfinite(self->eps) || self->eps <= 0.0f)
		return SP_RAISE_INT(&ValueError, "unsupported value: %s", epsilon);

	return 0;
}

/**
 * @brief Checks the position of a shard in the split. A single file may be unsplit.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the shards are incomplete, reordered or inconsistent.
 */

static int linear_split(Loader *loader, const gguf_context *meta, size_t index, size_t count)
{
	int64_t field, declared;

	field = gguf_find_key(meta, "split.count");
	if (field < 0 && count == 1) {
		loader->declared = gguf_get_n_tensors(meta);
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
		loader->declared = declared;
	if (declared <= 0 || declared != loader->declared)
		return SP_RAISE_INT(&ValueError, "inconsistent split tensor count");

	return 0;
}

/** @brief Tells whether a weight has the dimensions and a type the graph accepts. */

static bool linear_matches(const InputStage *self, int id, const ggml_tensor *tensor)
{
	const int64_t heads = self->value_heads;
	int64_t input = self->hidden, output = 1;
	bool matrix = true;

	switch (id) {

	case weight_qkvz:
		output = self->channels() + self->value_dim();
		break;

	case weight_qkv:
		output = self->channels();
		break;

	case weight_z:
		output = self->value_dim();
		break;

	case weight_beta_alpha:
		output = 2 * heads;
		break;

	case weight_beta:
	case weight_alpha:
		output = heads;
		break;

	case weight_conv:
		input = self->kernel;
		output = self->channels();
		matrix = false;
		break;

	case weight_norm:
		input = self->head_dim;
		matrix = false;
		break;

	case weight_out:
		input = self->value_dim();
		output = self->hidden;
		break;

	default:
		input = heads;
		matrix = false;
		break;
	}

	if (tensor->ne[0] != input || tensor->ne[1] != output ||
	    ggml_nelements(tensor) != input * output)
		return false;

	/* The convolution kernel of GGML reads its weights as FP32 without a check. */

	return tensor->type == GGML_TYPE_F32 ||
	       (matrix && (tensor->type == GGML_TYPE_BF16 || tensor->type == GGML_TYPE_Q8_0));
}

/**
 * @brief Checks one selected weight, then reads its bytes.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the weight is duplicate, incompatible or truncated.
 * @exception OSError if it cannot be read.
 */

static int linear_read(const InputStage *self, Loader *loader, int id, FILE *file,
		       uint64_t file_size, const gguf_context *meta, int64_t index,
		       const ggml_tensor *tensor)
{
	const char *name = loader->names[id].c_str();
	HostWeight *weight = &loader->weights[id];
	uint64_t data, offset, bytes, got = 0;
	ssize_t rc;

	if (!weight->bytes.empty())
		return SP_RAISE_INT(&ValueError, "duplicate tensor: %s", name);
	if (!tensor || !linear_matches(self, id, tensor))
		return SP_RAISE_INT(&ValueError, "tensor shape/type mismatch: %s", name);

	data = gguf_get_data_offset(meta);
	offset = gguf_get_tensor_offset(meta, index);
	bytes = ggml_nbytes(tensor);
	if (bytes != gguf_get_tensor_size(meta, index) || data > file_size ||
	    offset > file_size - data || bytes > file_size - data - offset)
		return SP_RAISE_INT(&ValueError, "truncated tensor: %s", name);

	weight->type = tensor->type;
	weight->input = tensor->ne[0];
	weight->output = tensor->ne[1];
	weight->bytes.resize(bytes);
	while (got < bytes) {
		rc = pread(fileno(file), weight->bytes.data() + got, bytes - got,
			   static_cast<off_t>(data + offset + got));
		if (rc < 0 && errno == EINTR)
			continue;
		if (rc <= 0)
			return SP_RAISE_INT(&OSError, "cannot read tensor: %s", name);

		got += static_cast<uint64_t>(rc);
	}
	if (!ggml_validate_row_data(weight->type, weight->bytes.data(), bytes))
		return SP_RAISE_INT(&ValueError, "invalid values in %s", name);

	fprintf(stderr, "loaded %s %s %lldx%lld bytes=%llu\n", name, ggml_type_name(weight->type),
		static_cast<long long>(weight->input), static_cast<long long>(weight->output),
		static_cast<unsigned long long>(bytes));

	return 0;
}

/**
 * @brief Checks one opened shard and reads the selected weights it holds.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the shard does not belong to a compatible model.
 * @exception OSError if a weight cannot be read.
 */

static int linear_tensors(InputStage *self, Loader *loader, FILE *file, uint64_t file_size,
			  const gguf_context *meta, ggml_context *ctx, size_t index, size_t count)
{
	int64_t tensor;
	int id;

	if (gguf_get_version(meta) != 3)
		return SP_RAISE_INT(&ValueError, "expected GGUF v3");
	if (linear_split(loader, meta, index, count) < 0)
		return -1;
	if (!index && linear_metadata(self, meta) < 0)
		return -1;

	/* Only a full-attention block has this weight: the metadata would be wrong. */

	if (BlockRoster::holds(meta, self->layer, "attn_output.weight"))
		return SP_RAISE_INT(&ValueError, "block %u holds full-attention weights", self->layer);

	for (id = 0; id < weight_count; id++) {
		const char *name = loader->names[id].c_str();

		tensor = gguf_find_tensor(meta, name);
		if (tensor < 0)
			continue;
		if (linear_read(self, loader, id, file, file_size, meta, tensor,
				ggml_get_tensor(ctx, name)) < 0)
			return -1;
	}
	loader->total += gguf_get_n_tensors(meta);

	return 0;
}

/**
 * @brief Opens one shard, without reading its other weights, and processes it.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the file is not a GGUF shard of a compatible model.
 * @exception OSError if the file cannot be read.
 */

static int linear_shard(InputStage *self, Loader *loader, const char *path, size_t index,
			size_t count)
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
		rc = linear_tensors(self, loader, file, static_cast<uint64_t>(st.st_size), meta,
				    ctx, index, count);
	else
		rc = SP_RAISE_INT(&ValueError, "invalid GGUF shard: %s", path);

	if (meta)
		gguf_free(meta);
	if (ctx)
		ggml_free(ctx);
	fclose(file);

	return rc;
}

/**
 * @brief Checks that one projection pair is merged or separate, complete and not both.
 * @return 0 on success, -1 with pending ValueError.
 */

static int linear_pair(const Loader *loader, int merged, int first, int second)
{
	const bool has_merged = !loader->weights[merged].bytes.empty();
	const bool has_first = !loader->weights[first].bytes.empty();
	const bool has_second = !loader->weights[second].bytes.empty();

	if (has_merged && (has_first || has_second))
		return SP_RAISE_INT(&ValueError, "both merged and separate weights: %s",
				    loader->names[merged].c_str());
	if (!has_merged && (!has_first || !has_second))
		return SP_RAISE_INT(&ValueError, "missing weight: %s, or %s and %s",
				    loader->names[merged].c_str(), loader->names[first].c_str(),
				    loader->names[second].c_str());

	return 0;
}

int64_t InputStage::channels(void) const
{
	return head_dim * (2 * key_heads + value_heads);
}

int64_t InputStage::value_dim(void) const
{
	return head_dim * value_heads;
}

int InputStage::create(InputStage *self, ggml_backend_t backend,
		       const std::vector<std::string> &paths, uint32_t layer)
{
	Loader loader = {};
	ggml_init_params params = {weight_count * ggml_tensor_overhead(), NULL, true};
	size_t i;
	int id;

	if (!backend || paths.empty() || paths.size() > 32)
		return SP_RAISE_INT(&ValueError, "provide a backend and the ordered GGUF shards");

	self->layer = layer;
	for (id = 0; id < weight_count; id++)
		loader.names[id] = BlockRoster::name(layer, weight_suffixes[id]);

	for (i = 0; i < paths.size(); i++)
		if (linear_shard(self, &loader, paths[i].c_str(), i, paths.size()) < 0)
			return -1;

	if (loader.total != loader.declared)
		return SP_RAISE_INT(&ValueError, "incomplete GGUF split");
	if (linear_pair(&loader, weight_qkvz, weight_qkv, weight_z) < 0 ||
	    linear_pair(&loader, weight_beta_alpha, weight_beta, weight_alpha) < 0)
		return -1;
	for (id = weight_conv; id <= weight_a; id++)
		if (loader.weights[id].bytes.empty())
			return SP_RAISE_INT(&ValueError, "missing weight: %s", loader.names[id].c_str());

	self->backend = backend;
	self->ctx = ggml_init(params);
	if (!self->ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the weight context");

	for (id = 0; id < weight_count; id++) {
		const HostWeight &weight = loader.weights[id];

		if (weight.bytes.empty())
			continue;
		self->weights[id] = ggml_new_tensor_2d(self->ctx, weight.type, weight.input,
						       weight.output);
		ggml_set_name(self->weights[id], loader.names[id].c_str());
	}

	self->buffer = ggml_backend_alloc_ctx_tensors(self->ctx, backend);
	if (!self->buffer)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the weights");
	for (id = 0; id < weight_count; id++)
		if (self->weights[id])
			ggml_backend_tensor_set(self->weights[id], loader.weights[id].bytes.data(),
						0, loader.weights[id].bytes.size());

	return 0;
}

void InputStage::close(void)
{
	if (buffer)
		ggml_backend_buffer_free(buffer);
	if (ctx)
		ggml_free(ctx);

	buffer = NULL;
	ctx = NULL;
}

void InputStage::reset(SequenceState *state) const
{
	state->history.assign(static_cast<size_t>((kernel - 1) * channels()), 0.0f);
	state->tokens = 0;
	state->layer = layer;
}

/**
 * @brief Adds a pair of projections that read the same input.
 *
 * The halves of a merged product are strided views: they are made contiguous
 * because the caller reads them back or gives them to unary operations.
 */

static void linear_project(ggml_context *run, ggml_tensor *input, ggml_tensor *merged,
			   ggml_tensor *separate_first, ggml_tensor *separate_second,
			   int64_t first_rows, ggml_tensor **first, ggml_tensor **second)
{
	ggml_tensor *both;

	if (!merged) {
		*first = ggml_mul_mat(run, separate_first, input);
		*second = ggml_mul_mat(run, separate_second, input);
		return;
	}

	both = ggml_mul_mat(run, merged, input);
	*first = ggml_cont(run, ggml_view_2d(run, both, first_rows, both->ne[1], both->nb[1], 0));
	*second = ggml_cont(run, ggml_view_2d(run, both, both->ne[0] - first_rows, both->ne[1],
					      both->nb[1], ggml_row_size(both->type, first_rows)));
}

InputTensors InputStage::build(ggml_context *run, ggml_tensor *input, ggml_tensor *history) const
{
	ggml_tensor *qkv, *beta, *alpha, *window;
	InputTensors out;

	linear_project(run, input, weights[weight_qkvz], weights[weight_qkv], weights[weight_z],
		       channels(), &qkv, &out.z);
	linear_project(run, input, weights[weight_beta_alpha], weights[weight_beta],
		       weights[weight_alpha], value_heads, &beta, &alpha);

	out.beta = ggml_sigmoid(run, beta);

	/* The converter already stores ssm_a as -exp(A_log). */

	out.gate = ggml_mul(run, ggml_softplus(run, ggml_add(run, alpha, weights[weight_dt])),
			    weights[weight_a]);

	/* Time is the first dimension of the window: [kernel - 1 + tokens, channels]. */

	window = ggml_concat(run, history, ggml_cont(run, ggml_transpose(run, qkv)), 0);
	out.qkv = ggml_silu(run, ggml_ssm_conv(run, window, weights[weight_conv]));
	out.history = ggml_cont(run, ggml_view_2d(run, window, kernel - 1, channels(),
						  window->nb[1],
						  ggml_row_size(window->type, input->ne[1])));

	return out;
}

/** @brief Tells whether all the values are finite. */

static bool linear_finite(const std::vector<float> &values)
{
	for (float value : values)
		if (!std::isfinite(value))
			return false;

	return true;
}

/** @brief Copies a contiguous result. @exception ValueError if a value is not finite. */

static int linear_output(const ggml_tensor *tensor, std::vector<float> *values)
{
	values->resize(static_cast<size_t>(ggml_nelements(tensor)));
	ggml_backend_tensor_get(tensor, values->data(), 0, ggml_nbytes(tensor));
	if (!linear_finite(*values))
		return SP_RAISE_INT(&ValueError, "non-finite linear-attention result");

	return 0;
}

/** @brief An input tensor of a graph and its values. */

struct GraphInput {
	ggml_tensor *tensor;
	const std::vector<float> *values;
};

/**
 * @brief Checks the operations of an allocated graph, sets its inputs and computes it.
 * @return 0 on success, -1 with pending RuntimeError.
 */

static int linear_execute(ggml_backend_t backend, ggml_cgraph *graph,
			  const std::vector<GraphInput> &inputs)
{
	int i;

	for (i = 0; i < ggml_graph_n_nodes(graph); i++)
		if (!ggml_backend_supports_op(backend, ggml_graph_node(graph, i)))
			return SP_RAISE_INT(&RuntimeError, "operation not supported by the backend: %s",
					    ggml_op_desc(ggml_graph_node(graph, i)));

	for (const GraphInput &input : inputs)
		ggml_backend_tensor_set(input.tensor, input.values->data(), 0,
					ggml_nbytes(input.tensor));

	if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "linear-attention graph failed");

	return 0;
}

/**
 * @brief Allocates, checks and executes the graph of one run.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a result is not finite.
 * @exception RuntimeError if the backend lacks an operation or fails.
 */

int InputStage::compute(ggml_context *run, const std::vector<float> &input, SequenceState *state,
			InputResult *out) const
{
	const int64_t tokens = static_cast<int64_t>(input.size()) / hidden;
	ggml_tensor *rows, *history;
	ggml_backend_buffer_t memory;
	ggml_cgraph *graph;
	InputTensors result;
	std::vector<float> next;
	int rc;

	rows = ggml_new_tensor_2d(run, GGML_TYPE_F32, hidden, tokens);
	history = ggml_new_tensor_2d(run, GGML_TYPE_F32, kernel - 1, channels());
	result = build(run, rows, history);

	graph = ggml_new_graph(run);
	for (ggml_tensor *tensor : {result.qkv, result.z, result.beta, result.gate, result.history})
		ggml_build_forward_expand(graph, tensor);

	memory = ggml_backend_alloc_ctx_tensors(run, backend);
	if (!memory)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the linear-attention graph");

	rc = linear_execute(backend, graph, {{rows, &input}, {history, &state->history}});
	if (!rc && (linear_output(result.qkv, &out->qkv) < 0 ||
		    linear_output(result.z, &out->z) < 0 ||
		    linear_output(result.beta, &out->beta) < 0 ||
		    linear_output(result.gate, &out->gate) < 0 ||
		    linear_output(result.history, &next) < 0))
		rc = -1;

	/* Only a complete run advances the sequence. */

	if (!rc) {
		state->history.swap(next);
		state->tokens += tokens;
	}

	ggml_backend_buffer_free(memory);

	return rc;
}

/** @brief Checks the input and the state of a run. @exception ValueError if one is invalid. */

int InputStage::check(const std::vector<float> &input, const SequenceState &state) const
{
	const size_t width = static_cast<size_t>(hidden);

	if (!buffer)
		return SP_RAISE_INT(&ValueError, "the linear-attention weights are not loaded");
	if (input.empty() || input.size() % width ||
	    input.size() / width > static_cast<size_t>(max_tokens))
		return SP_RAISE_INT(&ValueError, "input must hold 1 to %d complete tokens",
				    static_cast<int>(max_tokens));
	if (state.history.size() != static_cast<size_t>((kernel - 1) * channels()))
		return SP_RAISE_INT(&ValueError, "sequence state does not match the model");

	/* The states of all the blocks have the same size, so the size cannot tell them apart. */

	if (state.layer != layer)
		return SP_RAISE_INT(&ValueError, "sequence state belongs to block %u, not %u",
				    state.layer, layer);
	if (!linear_finite(input) || !linear_finite(state.history))
		return SP_RAISE_INT(&ValueError, "non-finite input or sequence state");

	return 0;
}

int InputStage::run(const std::vector<float> &input, SequenceState *state, InputResult *out) const
{
	ggml_init_params params = {32 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true};
	ggml_context *run_ctx;
	int rc;

	if (check(input, *state) < 0)
		return -1;

	run_ctx = ggml_init(params);
	if (!run_ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the graph context");

	rc = compute(run_ctx, input, state, out);
	ggml_free(run_ctx);

	return rc;
}

const InputStage &RecurrentStage::stage(void) const
{
	return input;
}

int RecurrentStage::create(RecurrentStage *self, ggml_backend_t backend,
			   const std::vector<std::string> &paths, uint32_t layer)
{
	int id;

	if (InputStage::create(&self->input, backend, paths, layer) < 0)
		return -1;

	for (id = weight_norm; id <= weight_out; id++)
		if (!self->input.weights[id])
			return SP_RAISE_INT(&ValueError, "missing weight: %s",
					    BlockRoster::name(layer, weight_suffixes[id]).c_str());
	if (self->input.eps <= 0.0f)
		return SP_RAISE_INT(&ValueError, "missing metadata: RMS norm epsilon");

	return 0;
}

void RecurrentStage::close(void)
{
	if (device_buffer)
		ggml_backend_buffer_free(device_buffer);
	if (device_ctx)
		ggml_free(device_ctx);
	device_buffer = NULL;
	device_ctx = NULL;
	mix_input = mix_scatter = nullptr;
	trial_history = trial_delta = nullptr;

	if (resident_buffer)
		ggml_backend_buffer_free(resident_buffer);
	if (resident_ctx)
		ggml_free(resident_ctx);
	resident_buffer = NULL;
	resident_ctx = NULL;
	resident_history = NULL;
	resident_delta = NULL;
	input.close();
}

int RecurrentStage::enable_device_state(void)
{
	ggml_init_params params = {2 * ggml_tensor_overhead(), NULL, true};
	resident_ctx = ggml_init(params);
	if (!resident_ctx)
		return SP_RAISE_INT(&MemoryError, "cannot allocate recurrent state context");
	resident_history = ggml_new_tensor_2d(resident_ctx, GGML_TYPE_F32, input.kernel - 1, input.channels());
	resident_delta = ggml_new_tensor_3d(resident_ctx, GGML_TYPE_F32, input.head_dim, input.head_dim,
					   input.value_heads);
	resident_buffer = ggml_backend_alloc_ctx_tensors(resident_ctx, input.backend);
	if (!resident_buffer)
		return SP_RAISE_INT(&MemoryError, "cannot allocate recurrent device state");
	return 0;
}

void DeviceState::close(void)
{
	if (buffer)
		ggml_backend_buffer_free(buffer);
	if (ctx)
		ggml_free(ctx);
	*this = {};
}

int RecurrentStage::open_slot(DeviceState *slot) const
{
	if (!resident_buffer)
		return 0;
	ggml_init_params params = {2 * ggml_tensor_overhead(), NULL, true};
	slot->ctx = ggml_init(params);
	if (!slot->ctx)
		return SP_RAISE_INT(&MemoryError, "cannot allocate private recurrent context");
	slot->history = ggml_dup_tensor(slot->ctx, resident_history);
	slot->delta = ggml_dup_tensor(slot->ctx, resident_delta);
	slot->buffer = ggml_backend_alloc_ctx_tensors(slot->ctx, input.backend);
	if (!slot->buffer) {
		slot->close();
		return SP_RAISE_INT(&MemoryError, "cannot allocate private recurrent state");
	}
	ggml_backend_buffer_clear(slot->buffer, 0);
	return 0;
}

void RecurrentStage::copy_slot(DeviceState *slot, bool restore) const
{
	if (!resident_buffer)
		return;
	if (restore) {
		ggml_backend_tensor_copy(slot->history, resident_history);
		ggml_backend_tensor_copy(slot->delta, resident_delta);
	} else {
		ggml_backend_tensor_copy(resident_history, slot->history);
		ggml_backend_tensor_copy(resident_delta, slot->delta);
	}
}

int RecurrentStage::enable_device_graph(size_t *remaining, ggml_tensor *residual,
					ggml_tensor *mixed, ggml_tensor *scatter, bool speculative)
{
	ggml_init_params params = {80 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true};
	device_ctx = ggml_init(params);
	if (!device_ctx)
		return SP_RAISE_INT(&MemoryError, "cannot allocate the recurrent device graph context");
	if ((residual || mixed || scatter) && (!residual || !mixed || !scatter ||
	    ggml_nelements(mixed) != input.hidden || ggml_nelements(residual) != input.hidden * ggml_nelements(scatter)))
		return SP_RAISE_INT(&ValueError, "invalid recurrent HC inputs");
	if (speculative) {
		if (!resident_buffer)
			return SP_RAISE_INT(&ValueError, "trial buffer needs resident state");
		trial_history = ggml_dup_tensor(device_ctx, resident_history);
		trial_delta = ggml_dup_tensor(device_ctx, resident_delta);
	}
	mix_input = residual;
	mix_scatter = scatter;
	device_source = mixed ? mixed : ggml_new_tensor_2d(device_ctx, GGML_TYPE_F32, input.hidden, 1);
	device_result = build(device_ctx, device_source, resident_history, resident_delta);
	device_graph = ggml_new_graph(device_ctx);
	for (ggml_tensor *tensor : {device_result.output, device_result.history, device_result.delta})
		ggml_build_forward_expand(device_graph, tensor);
	device_history_check = ggml_sum(device_ctx, ggml_abs(device_ctx, device_result.history));
	device_delta_check = ggml_sum(device_ctx, ggml_abs(device_ctx, device_result.delta));
	ggml_build_forward_expand(device_graph, device_history_check);
	ggml_build_forward_expand(device_graph, device_delta_check);
	if (mix_scatter)
		ggml_build_forward_expand(device_graph, mix_scatter);
	for (int i = 0; i < ggml_graph_n_nodes(device_graph); i++)
		if (!ggml_backend_supports_op(input.backend, ggml_graph_node(device_graph, i)))
			return SP_RAISE_INT(&RuntimeError, "recurrent device cannot compute %s", ggml_op_desc(ggml_graph_node(device_graph, i)));
	const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(device_ctx, ggml_backend_get_default_buffer_type(input.backend));
	if (!bytes || bytes > *remaining)
		return SP_RAISE_INT(&MemoryError, "recurrent device graph memory budget exceeded");
	device_buffer = ggml_backend_alloc_ctx_tensors(device_ctx, input.backend);
	if (!device_buffer)
		return SP_RAISE_INT(&MemoryError, "cannot allocate the recurrent device graph");
	*remaining -= bytes;
	return 0;
}

int RecurrentStage::copy_trial(bool restore) const
{
	if (!device_buffer || !trial_history || !trial_delta)
		return SP_RAISE_INT(&RuntimeError, "missing recurrent trial slot");
	if (restore) {
		ggml_backend_tensor_copy(trial_history, resident_history);
		ggml_backend_tensor_copy(trial_delta, resident_delta);
	} else {
		ggml_backend_tensor_copy(resident_history, trial_history);
		ggml_backend_tensor_copy(resident_delta, trial_delta);
	}
	return 0;
}

int RecurrentStage::save(const RecurrentState &state, RecurrentState *snapshot) const
{
	*snapshot = state;
	if (resident_buffer && (linear_output(resident_history, &snapshot->input.history) < 0 ||
		linear_output(resident_delta, &snapshot->delta) < 0))
		return -1;
	return 0;
}

void RecurrentStage::restore(const RecurrentState &snapshot, RecurrentState *state) const
{
	*state = snapshot;
	if (resident_buffer) {
		ggml_backend_tensor_set(resident_history, state->input.history.data(), 0, ggml_nbytes(resident_history));
		ggml_backend_tensor_set(resident_delta, state->delta.data(), 0, ggml_nbytes(resident_delta));
	}
}

void RecurrentStage::init_state(RecurrentState *state) const
{
	input.reset(&state->input);
	state->delta.assign(static_cast<size_t>(input.head_dim * input.value_dim()), 0.0f);
}

void RecurrentStage::reset(RecurrentState *state) const
{
	init_state(state);
	if (resident_buffer) {
		ggml_backend_tensor_set(resident_history, state->input.history.data(), 0, ggml_nbytes(resident_history));
		ggml_backend_tensor_set(resident_delta, state->delta.data(), 0, ggml_nbytes(resident_delta));
	}
}

/** @brief Adds the L2 norm of the rows, as build_gdn_l2_norm() of the reference. */

static ggml_tensor *linear_l2_norm(ggml_context *run, ggml_tensor *rows, float eps)
{
	const float width = static_cast<float>(rows->ne[0]);

	return ggml_scale(run, ggml_rms_norm(run, rows, eps / width), 1.0f / sqrtf(width));
}

/** @brief Gives a view of some heads of each row, [head_dim, heads, tokens]. */

static ggml_tensor *linear_heads(ggml_context *run, ggml_tensor *rows, int64_t head_dim,
				 int64_t heads, int64_t first)
{
	return ggml_view_3d(run, rows, head_dim, heads, rows->ne[1],
			    ggml_row_size(rows->type, head_dim), rows->nb[1],
			    ggml_row_size(rows->type, first * head_dim));
}

RecurrentTensors RecurrentStage::build(ggml_context *run, ggml_tensor *rows, ggml_tensor *history,
				       ggml_tensor *delta) const
{
	const int64_t dim = input.head_dim, keys = input.key_heads, values = input.value_heads;
	const int64_t tokens = rows->ne[1];
	const InputTensors in = input.build(run, rows, history);
	ggml_tensor *q, *k, *v, *beta, *gate, *result, *core, *norm, *z;
	RecurrentTensors out;

	q = linear_l2_norm(run, linear_heads(run, in.qkv, dim, keys, 0), input.eps);
	k = linear_l2_norm(run, linear_heads(run, in.qkv, dim, keys, keys), input.eps);
	v = linear_heads(run, in.qkv, dim, values, 2 * keys);
	beta = ggml_reshape_3d(run, in.beta, 1, values, tokens);
	gate = ggml_reshape_3d(run, in.gate, 1, values, tokens);

	/* The result packs the rows of all the tokens, then the final state. */

	result = ggml_gated_delta_net_ext(run, q, k, v, gate, beta, delta, NULL, NULL, NULL, NULL,
					  false);
	core = ggml_view_3d(run, result, dim, values, tokens, ggml_row_size(result->type, dim),
			    ggml_row_size(result->type, dim * values), 0);
	out.delta = ggml_view_3d(run, result, dim, dim, values, ggml_row_size(result->type, dim),
				 ggml_row_size(result->type, dim * dim),
				 ggml_row_size(result->type, dim * values * tokens));

	/* Qwen4exp gates the norm with a sigmoid, where Qwen3.5 uses SiLU. */

	norm = ggml_mul(run, ggml_rms_norm(run, core, input.eps), input.weights[weight_norm]);
	z = ggml_sigmoid(run, linear_heads(run, in.z, dim, values, 0));
	norm = ggml_reshape_2d(run, ggml_mul(run, norm, z), dim * values, tokens);

	out.output = ggml_mul_mat(run, input.weights[weight_out], norm);
	out.history = in.history;

	return out;
}

/**
 * @brief Allocates and executes the graph of one run, then advances the sequence.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a result is not finite.
 * @exception RuntimeError if the backend lacks an operation or fails.
 */

int RecurrentStage::compute(ggml_context *run, const std::vector<float> &rows,
			    RecurrentState *state, std::vector<float> *out) const
{
	const int64_t tokens = static_cast<int64_t>(rows.size()) / input.hidden;
	ggml_tensor *source, *history, *delta;
	ggml_backend_buffer_t memory;
	ggml_cgraph *graph;
	RecurrentTensors result;
	std::vector<float> next_history, next_delta;
	int rc;

	source = ggml_new_tensor_2d(run, GGML_TYPE_F32, input.hidden, tokens);
	history = resident_buffer ? resident_history :
		ggml_new_tensor_2d(run, GGML_TYPE_F32, input.kernel - 1, input.channels());
	delta = resident_buffer ? resident_delta :
		ggml_new_tensor_3d(run, GGML_TYPE_F32, input.head_dim, input.head_dim, input.value_heads);
	result = build(run, source, history, delta);

	graph = ggml_new_graph(run);
	for (ggml_tensor *tensor : {result.output, result.history, result.delta})
		ggml_build_forward_expand(graph, tensor);
	/* Reductions validate the live device state without downloading its tensors. */
	ggml_tensor *history_check = NULL, *delta_check = NULL;
	if (resident_buffer) {
		history_check = ggml_sum(run, ggml_abs(run, result.history));
		delta_check = ggml_sum(run, ggml_abs(run, result.delta));
		ggml_build_forward_expand(graph, history_check);
		ggml_build_forward_expand(graph, delta_check);
	}

	memory = ggml_backend_alloc_ctx_tensors(run, input.backend);
	if (!memory)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the linear-attention graph");

	std::vector<GraphInput> inputs = {{source, &rows}};
	if (!resident_buffer) {
		inputs.push_back({history, &state->input.history});
		inputs.push_back({delta, &state->delta});
	}
	rc = linear_execute(input.backend, graph, inputs);
	if (!rc && linear_output(result.output, out) < 0)
		rc = -1;
	if (!rc && resident_buffer) {
		std::vector<float> checked;
		if (linear_output(history_check, &checked) < 0 || linear_output(delta_check, &checked) < 0)
			rc = -1;
	} else if (!rc && (linear_output(result.history, &next_history) < 0 ||
		   linear_output(result.delta, &next_delta) < 0))
		rc = -1;

	/* Advance both states together, preserving the exact FP32 bytes. */
	if (!rc) {
		if (resident_buffer) {
			ggml_backend_tensor_copy(result.history, resident_history);
			ggml_backend_tensor_copy(result.delta, resident_delta);
		} else {
			state->input.history.swap(next_history);
			state->delta.swap(next_delta);
		}
		state->input.tokens += tokens;
	}

	ggml_backend_buffer_free(memory);

	return rc;
}

int RecurrentStage::run_mixed(const std::vector<float> &residual, RecurrentState *state,
			      std::vector<float> *scatter, std::vector<float> *out) const
{
	if (!mix_input || !device_buffer || residual.size() * sizeof(float) != ggml_nbytes(mix_input) ||
	    !linear_finite(residual) || state->input.layer != input.layer ||
	    state->delta.size() != static_cast<size_t>(input.head_dim * input.value_dim()) ||
	    state->input.history.size() != static_cast<size_t>((input.kernel - 1) * input.channels()))
		return SP_RAISE_INT(&ValueError, "invalid fused HC recurrent input");
	ggml_backend_tensor_set(mix_input, residual.data(), 0, ggml_nbytes(mix_input));
	if (ggml_backend_graph_compute(input.backend, device_graph) != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "fused HC recurrent device graph failed");
	if (linear_output(mix_scatter, scatter) < 0)
		return -1;
	return finish_device(state, out);
}

int RecurrentStage::run_device(const std::vector<float> &rows, RecurrentState *state,
			       std::vector<float> *out) const
{
	if (mix_input)
		return SP_RAISE_INT(&ValueError, "fused graph needs HC residuals");
	ggml_backend_tensor_set(device_source, rows.data(), 0, ggml_nbytes(device_source));
	if (ggml_backend_graph_compute(input.backend, device_graph) != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "recurrent device graph failed");
	return finish_device(state, out);
}

int RecurrentStage::finish_device(RecurrentState *state, std::vector<float> *out) const
{
	std::vector<float> checked;
	if (linear_output(device_result.output, out) < 0 ||
	    linear_output(device_history_check, &checked) < 0 ||
	    linear_output(device_delta_check, &checked) < 0)
		return -1;
	ggml_backend_tensor_copy(device_result.history, resident_history);
	ggml_backend_tensor_copy(device_result.delta, resident_delta);
	state->input.tokens++;
	return 0;
}

int RecurrentStage::run(const std::vector<float> &rows, RecurrentState *state,
			std::vector<float> *out) const
{
	ggml_init_params params = {80 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true};
	ggml_context *run_ctx;
	int rc;

	if (input.check(rows, state->input) < 0)
		return -1;
	if (state->delta.size() != static_cast<size_t>(input.head_dim * input.value_dim()))
		return SP_RAISE_INT(&ValueError, "delta state does not match the model");
	if (!resident_buffer && !linear_finite(state->delta))
		return SP_RAISE_INT(&ValueError, "non-finite delta state");

	if (device_buffer && rows.size() == static_cast<size_t>(input.hidden))
		return run_device(rows, state, out);

	run_ctx = ggml_init(params);
	if (!run_ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the graph context");

	rc = compute(run_ctx, rows, state, out);
	ggml_free(run_ctx);

	return rc;
}

}
