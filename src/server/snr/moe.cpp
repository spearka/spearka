/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Mixture of experts of one block, following build_layer_ffn() of qwen4exp.cpp and
 * build_moe_ffn() of llama-graph.cpp, llama.cpp revision 489b7443.
 */

#include <server/snr/block_roster.h>
#include <server/snr/moe.h>

#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace snr::moe {

/* The order of WeightId, without the block prefix. */

static const char *const weight_suffixes[weight_count] = {
	"ffn_gate_inp.weight",
	"ffn_gate_exps.weight",
	"ffn_up_exps.weight",
	"ffn_down_exps.weight",
	"ffn_gate_inp_shexp.weight",
	"ffn_gate_shexp.weight",
	"ffn_up_shexp.weight",
	"ffn_down_shexp.weight"
};

/** @brief Position of a weight in the shards. The file is NULL until it is found. */

struct Source {
	FILE *file;
	uint64_t offset;
	ggml_type type;
	int64_t ne[3];
};

/** @brief Progress of the loading. The shards stay open until the weights are read. */

struct Loader {
	std::vector<FILE *> files;
	std::string names[weight_count];
	Source sources[weight_count];
	int64_t declared;
	int64_t total;
};

/**
 * @brief Reads the entry of a block in an array that has one integer per block.
 *
 * The reference sizes the weights and selects the experts of every block with the
 * first entry, but sums them with the entry of the block. Two different entries
 * have no consistent meaning, so they are refused.
 *
 * @return 0 on success, -1 with pending ValueError.
 */

static int moe_entry(const BlockRoster &roster, const gguf_context *meta, int64_t id,
		     int64_t *value)
{
	const void *data;
	int64_t first;

	if (roster.check_array(meta, id) < 0)
		return -1;

	data = gguf_get_arr_data(meta, id);
	if (gguf_get_arr_type(meta, id) == GGUF_TYPE_UINT32) {
		first = static_cast<const uint32_t *>(data)[0];
		*value = static_cast<const uint32_t *>(data)[roster.layer];
	} else {
		first = static_cast<const int32_t *>(data)[0];
		*value = static_cast<const int32_t *>(data)[roster.layer];
	}
	if (*value != first)
		return SP_RAISE_INT(&ValueError, "%s differs between block 0 and block %u",
				    gguf_get_key(meta, id), roster.layer);

	return 0;
}

/**
 * @brief Reads a bounded integer, common to the model or given for each block.
 * @param value  Receives 0 if the field is absent.
 * @return 0 on success, -1 with pending ValueError.
 */

static int moe_integer(const BlockRoster &roster, const gguf_context *meta, const char *key,
		       int64_t maximum, int64_t *value)
{
	const int64_t id = gguf_find_key(meta, key);
	gguf_type type;

	*value = 0;
	if (id < 0)
		return 0;

	type = gguf_get_kv_type(meta, id);
	if (type == GGUF_TYPE_UINT32) {
		*value = gguf_get_val_u32(meta, id);
	} else if (type == GGUF_TYPE_ARRAY && (gguf_get_arr_type(meta, id) == GGUF_TYPE_UINT32 ||
					       gguf_get_arr_type(meta, id) == GGUF_TYPE_INT32)) {
		if (moe_entry(roster, meta, id, value) < 0)
			return -1;
	} else {
		return SP_RAISE_INT(&ValueError, "mistyped metadata: %s", key);
	}

	if (*value < 0 || *value > maximum)
		return SP_RAISE_INT(&ValueError, "unsupported value: %s", key);

	return 0;
}

/**
 * @brief Checks the model identity and gets the dimensions from the first shard.
 *
 * The reference fixes the softmax gate and the weight normalization in its code,
 * and does not read a weight scale or a SwiGLU limit for this architecture. The
 * expert count is common to the model: its blocks are all routed or all dense.
 *
 * @return 0 on success, -1 with pending ValueError.
 */

static int moe_metadata(Stage *self, const gguf_context *meta)
{
	BlockRoster roster;
	int64_t id, groups, dense;

	id = gguf_find_key(meta, "general.architecture");
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_STRING ||
	    strcmp(gguf_get_val_str(meta, id), "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "expected qwen4exp");

	if (BlockRoster::create(&roster, meta, self->layer) < 0)
		return -1;
	if (moe_integer(roster, meta, "qwen4exp.embedding_length", max_hidden, &self->hidden) < 0 ||
	    moe_integer(roster, meta, "qwen4exp.expert_count", max_experts, &self->experts) < 0 ||
	    moe_integer(roster, meta, "qwen4exp.expert_used_count", max_used, &self->used) < 0 ||
	    moe_integer(roster, meta, "qwen4exp.expert_group_count", max_experts, &groups) < 0 ||
	    moe_integer(roster, meta, "qwen4exp.expert_feed_forward_length", max_width,
			&self->expert_width) < 0 ||
	    moe_integer(roster, meta, "qwen4exp.expert_shared_feed_forward_length", max_width,
			&self->shared_width) < 0)
		return -1;

	if (!self->experts)
		return SP_RAISE_INT(&ValueError, "block %u is dense: the model has no experts",
				    self->layer);
	if (!self->hidden || !self->used || self->used > self->experts)
		return SP_RAISE_INT(&ValueError, "missing or inconsistent expert dimensions");
	if (groups > 1)
		return SP_RAISE_INT(&ValueError, "expert groups are not supported");

	/* The reference derives an absent width from the dense one. */

	if (!self->expert_width || !self->shared_width) {
		if (moe_integer(roster, meta, "qwen4exp.feed_forward_length", max_width * max_used,
				&dense) < 0)
			return -1;
		if (!self->expert_width)
			self->expert_width = dense / self->used;
		if (!self->shared_width)
			self->shared_width = dense;
	}
	if (!self->expert_width || self->expert_width > max_width || !self->shared_width ||
	    self->shared_width > max_width)
		return SP_RAISE_INT(&ValueError, "missing or unsupported expert width");

	return 0;
}

/**
 * @brief Checks the position of a shard in the split. A single file may be unsplit.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the shards are incomplete, reordered or inconsistent.
 */

static int moe_split(Loader *loader, const gguf_context *meta, size_t index, size_t count)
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

static bool moe_matches(const Stage *self, int id, const ggml_tensor *tensor)
{
	int64_t input = self->hidden, output = 1, count = 1;
	bool router = false;

	switch (id) {

	case weight_router:
		output = self->experts;
		router = true;
		break;

	case weight_gate:
	case weight_up:
		output = self->expert_width;
		count = self->experts;
		break;

	case weight_down:
		input = self->expert_width;
		output = self->hidden;
		count = self->experts;
		break;

	case weight_shared_router:
		router = true;
		break;

	case weight_shared_gate:
	case weight_shared_up:
		output = self->shared_width;
		break;

	default:
		input = self->shared_width;
		output = self->hidden;
		break;
	}

	if (tensor->ne[0] != input || tensor->ne[1] != output || tensor->ne[2] != count ||
	    tensor->ne[3] != 1)
		return false;

	return tensor->type == GGML_TYPE_F32 ||
	       (!router && (tensor->type == GGML_TYPE_BF16 || tensor->type == GGML_TYPE_Q8_0));
}

/**
 * @brief Checks one opened shard and locates the selected weights it holds.
 * @return 0 on success, -1 with pending ValueError.
 */

static int moe_locate(Stage *self, Loader *loader, FILE *file, uint64_t file_size,
		      const gguf_context *meta, ggml_context *ctx, size_t index, size_t count)
{
	const uint64_t data = gguf_get_data_offset(meta);
	uint64_t offset, bytes;
	int64_t position;
	int id;

	if (gguf_get_version(meta) != 3)
		return SP_RAISE_INT(&ValueError, "expected GGUF v3");
	if (moe_split(loader, meta, index, count) < 0)
		return -1;
	if (!index && moe_metadata(self, meta) < 0)
		return -1;

	/* The reference would prefer this merged form to the separate weights. */

	if (BlockRoster::holds(meta, self->layer, "ffn_gate_up_exps.weight"))
		return SP_RAISE_INT(&ValueError, "merged gate and up experts are not supported");

	/* Only a dense block has this weight: the metadata would be wrong. */

	if (BlockRoster::holds(meta, self->layer, "ffn_gate.weight"))
		return SP_RAISE_INT(&ValueError, "block %u holds dense feed-forward weights",
				    self->layer);

	for (id = 0; id < weight_count; id++) {
		const char *name = loader->names[id].c_str();
		const ggml_tensor *tensor = ggml_get_tensor(ctx, name);
		Source *source = &loader->sources[id];

		position = gguf_find_tensor(meta, name);
		if (position < 0)
			continue;
		if (source->file)
			return SP_RAISE_INT(&ValueError, "duplicate tensor: %s", name);
		if (!tensor || !moe_matches(self, id, tensor))
			return SP_RAISE_INT(&ValueError, "tensor shape/type mismatch: %s", name);

		offset = gguf_get_tensor_offset(meta, position);
		bytes = ggml_nbytes(tensor);
		if (bytes != gguf_get_tensor_size(meta, position) || data > file_size ||
		    offset > file_size - data || bytes > file_size - data - offset)
			return SP_RAISE_INT(&ValueError, "truncated tensor: %s", name);

		source->file = file;
		source->offset = data + offset;
		source->type = tensor->type;
		source->ne[0] = tensor->ne[0];
		source->ne[1] = tensor->ne[1];
		source->ne[2] = tensor->ne[2];
	}
	loader->total += gguf_get_n_tensors(meta);

	return 0;
}

/**
 * @brief Opens one shard and processes its header. The loader closes the file.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the file is not a GGUF shard of a compatible model.
 * @exception OSError if the file cannot be opened.
 */

static int moe_shard(Stage *self, Loader *loader, const char *path, size_t index, size_t count)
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
	loader->files.push_back(file);
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode))
		return SP_RAISE_INT(&ValueError, "model shard is not a regular file: %s", path);

	meta = gguf_init_from_file_ptr(file, params);
	if (meta && ctx)
		rc = moe_locate(self, loader, file, static_cast<uint64_t>(st.st_size), meta, ctx,
				index, count);
	else
		rc = SP_RAISE_INT(&ValueError, "invalid GGUF shard: %s", path);

	if (meta)
		gguf_free(meta);
	if (ctx)
		ggml_free(ctx);

	return rc;
}

/** @brief Reads a whole range of a file. @exception OSError if it cannot be read. */

static int moe_pread(FILE *file, uint64_t offset, std::vector<uint8_t> *bytes, const char *name)
{
	size_t got = 0;
	ssize_t rc;

	while (got < bytes->size()) {
		rc = pread(fileno(file), bytes->data() + got, bytes->size() - got,
			   static_cast<off_t>(offset + got));
		if (rc < 0 && errno == EINTR)
			continue;
		if (rc <= 0)
			return SP_RAISE_INT(&OSError, "cannot read tensor: %s", name);

		got += static_cast<size_t>(rc);
	}

	return 0;
}

/** @brief Gives the largest sum of magnitudes among the rows of an FP32 matrix. */

static double moe_row_norm(const std::vector<uint8_t> &bytes, size_t width)
{
	double sum = 0, largest = 0;
	float value;
	size_t i;

	for (i = 0; i < bytes.size() / sizeof(value); i++) {
		if (!(i % width))
			sum = 0;
		memcpy(&value, bytes.data() + i * sizeof(value), sizeof(value));
		sum += std::fabs(static_cast<double>(value));
		largest = std::fmax(largest, sum);
	}

	return largest;
}

/**
 * @brief Copies one weight to the backend, one matrix at a time.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if a value is not finite.
 * @exception OSError if the weight cannot be read.
 */

int Stage::read(const Loader &loader, int id)
{
	const Source &source = loader.sources[id];
	const char *name = loader.names[id].c_str();
	const size_t slice = weights[id]->nb[2];
	std::vector<uint8_t> bytes(slice);
	size_t i;

	for (i = 0; i < static_cast<size_t>(source.ne[2]); i++) {
		if (moe_pread(source.file, source.offset + i * slice, &bytes, name) < 0)
			return -1;
		if (!ggml_validate_row_data(source.type, bytes.data(), slice))
			return SP_RAISE_INT(&ValueError, "invalid values in %s", name);

		ggml_backend_tensor_set(weights[id], bytes.data(), i * slice, slice);
	}

	if (id == weight_router)
		router_norm = moe_row_norm(bytes, static_cast<size_t>(hidden));

	fprintf(stderr, "loaded %s %s %lldx%lldx%lld bytes=%zu\n", name,
		ggml_type_name(source.type), static_cast<long long>(source.ne[0]),
		static_cast<long long>(source.ne[1]), static_cast<long long>(source.ne[2]),
		ggml_nbytes(weights[id]));

	return 0;
}

/** @brief Checks all the headers, then allocates and reads the weights. See create(). */

int Stage::load(Loader *loader, const std::vector<std::string> &paths)
{
	ggml_init_params params = {weight_count * ggml_tensor_overhead(), NULL, true};
	size_t i;
	int id;

	for (i = 0; i < paths.size(); i++)
		if (moe_shard(this, loader, paths[i].c_str(), i, paths.size()) < 0)
			return -1;

	if (loader->total != loader->declared)
		return SP_RAISE_INT(&ValueError, "incomplete GGUF split");
	for (id = 0; id < weight_count; id++)
		if (!loader->sources[id].file)
			return SP_RAISE_INT(&ValueError, "missing weight: %s",
					    loader->names[id].c_str());

	ctx = ggml_init(params);
	if (!ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the weight context");
	for (id = 0; id < weight_count; id++) {
		const Source &source = loader->sources[id];

		weights[id] = ggml_new_tensor_3d(ctx, source.type, source.ne[0], source.ne[1],
						 source.ne[2]);
		ggml_set_name(weights[id], loader->names[id].c_str());
	}

	buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
	if (!buffer)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the weights");
	for (id = 0; id < weight_count; id++)
		if (read(*loader, id) < 0)
			return -1;

	return 0;
}

int Stage::create(Stage *self, ggml_backend_t backend, const std::vector<std::string> &paths,
		  uint32_t layer)
{
	Loader loader = {};
	int id, rc;

	if (!backend || paths.empty() || paths.size() > 32)
		return SP_RAISE_INT(&ValueError, "provide a backend and the ordered GGUF shards");

	self->backend = backend;
	self->layer = layer;
	for (id = 0; id < weight_count; id++)
		loader.names[id] = BlockRoster::name(layer, weight_suffixes[id]);

	rc = self->load(&loader, paths);
	for (FILE *file : loader.files)
		fclose(file);

	/* A partly loaded stage must not run. */

	if (rc < 0)
		self->close();

	return rc;
}

void Stage::close(void)
{
	for (DeviceGraph &device : device_graphs) {
		if (device.buffer)
			ggml_backend_buffer_free(device.buffer);
		if (device.ctx)
			ggml_free(device.ctx);
		device = {};
	}

	if (buffer)
		ggml_backend_buffer_free(buffer);
	if (ctx)
		ggml_free(ctx);

	buffer = NULL;
	ctx = NULL;
}

/** @brief Sums the expert rows of each token, [hidden, used, tokens], in route order. */

static ggml_tensor *moe_sum(ggml_context *run, ggml_tensor *rows)
{
	ggml_tensor *sum = NULL, *row;
	int64_t i;

	for (i = 0; i < rows->ne[1]; i++) {
		row = ggml_view_2d(run, rows, rows->ne[0], rows->ne[2], rows->nb[2],
				   static_cast<size_t>(i) * rows->nb[1]);
		sum = sum ? ggml_add(run, sum, row) : row;
	}

	/* A single view would not be contiguous. */

	return rows->ne[1] == 1 ? ggml_cont(run, sum) : sum;
}

Tensors Stage::build(ggml_context *run, ggml_tensor *input) const
{
	const int64_t tokens = input->ne[1];
	ggml_tensor *probs, *selected, *sum, *rows, *gate, *up, *routed, *shared, *shared_gate;
	Tensors out;

	probs = ggml_soft_max(run, ggml_mul_mat(run, weights[weight_router], input));
	out.routes = ggml_argsort_top_k(run, probs, static_cast<int>(used));

	selected = ggml_get_rows(run, ggml_reshape_3d(run, probs, 1, experts, tokens), out.routes);
	selected = ggml_reshape_2d(run, selected, used, tokens);

	/* The lower limit of the reference: the smallest normal FP16 number. */

	sum = ggml_clamp(run, ggml_sum_rows(run, selected), 6.103515625e-5f, INFINITY);
	out.weights = ggml_div(run, selected, sum);

	rows = ggml_reshape_3d(run, input, hidden, 1, tokens);
	up = ggml_mul_mat_id(run, weights[weight_up], rows, out.routes);
	gate = ggml_mul_mat_id(run, weights[weight_gate], rows, out.routes);
	routed = ggml_mul_mat_id(run, weights[weight_down], ggml_swiglu_split(run, gate, up),
				 out.routes);
	routed = ggml_mul(run, routed, ggml_reshape_3d(run, out.weights, 1, used, tokens));
	out.routed = moe_sum(run, routed);

	up = ggml_mul_mat(run, weights[weight_shared_up], input);
	gate = ggml_mul_mat(run, weights[weight_shared_gate], input);
	shared = ggml_mul_mat(run, weights[weight_shared_down], ggml_swiglu_split(run, gate, up));

	/* One gate value per token. */

	shared_gate = ggml_sigmoid(run, ggml_mul_mat(run, weights[weight_shared_router], input));
	out.shared = ggml_mul(run, shared, shared_gate);

	out.output = ggml_add(run, out.routed, out.shared);

	return out;
}

/** @brief Copies a contiguous result. @exception ValueError if a value is not finite. */

static int moe_output(const ggml_tensor *tensor, std::vector<float> *values)
{
	values->resize(static_cast<size_t>(ggml_nelements(tensor)));
	ggml_backend_tensor_get(tensor, values->data(), 0, ggml_nbytes(tensor));
	for (float value : *values)
		if (!std::isfinite(value))
			return SP_RAISE_INT(&ValueError, "non-finite mixture-of-experts result");

	return 0;
}

/** @brief Copies the routes, whose rows are strided. */

static void moe_routes(const ggml_tensor *tensor, std::vector<int32_t> *routes)
{
	const size_t used = static_cast<size_t>(tensor->ne[0]);
	const size_t tokens = static_cast<size_t>(tensor->ne[1]);
	size_t t;

	routes->resize(used * tokens);
	for (t = 0; t < tokens; t++)
		ggml_backend_tensor_get(tensor, routes->data() + t * used, t * tensor->nb[1],
					used * sizeof(int32_t));
}

/** @brief Checks the operations of an allocated graph and computes it. @exception RuntimeError */

static int moe_execute(ggml_backend_t backend, ggml_cgraph *graph)
{
	int i;

	for (i = 0; i < ggml_graph_n_nodes(graph); i++)
		if (!ggml_backend_supports_op(backend, ggml_graph_node(graph, i)))
			return SP_RAISE_INT(&RuntimeError, "operation not supported by the backend: %s",
					    ggml_op_desc(ggml_graph_node(graph, i)));

	if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "mixture-of-experts graph failed");

	return 0;
}

/** @brief Allocates and executes the graph of one run. See run(). */

int Stage::compute(ggml_context *run, const std::vector<float> &input, Result *out) const
{
	const int64_t tokens = static_cast<int64_t>(input.size()) / hidden;
	ggml_tensor *rows;
	ggml_backend_buffer_t memory;
	ggml_cgraph *graph;
	Tensors result;
	int rc;

	rows = ggml_new_tensor_2d(run, GGML_TYPE_F32, hidden, tokens);
	result = build(run, rows);

	/* As in the reference, the router comes first so that a backend can fuse it. */

	graph = ggml_new_graph(run);
	for (ggml_tensor *tensor : {result.weights, result.routed, result.shared, result.output})
		ggml_build_forward_expand(graph, tensor);

	memory = ggml_backend_alloc_ctx_tensors(run, backend);
	if (!memory)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the mixture-of-experts graph");

	ggml_backend_tensor_set(rows, input.data(), 0, ggml_nbytes(rows));
	rc = moe_execute(backend, graph);
	if (!rc) {
		moe_routes(result.routes, &out->routes);
		if (moe_output(result.weights, &out->weights) < 0 ||
		    moe_output(result.routed, &out->routed) < 0 ||
		    moe_output(result.shared, &out->shared) < 0 ||
		    moe_output(result.output, &out->output) < 0)
			rc = -1;
	}

	ggml_backend_buffer_free(memory);

	return rc;
}

/** @brief Checks the input of a run. @exception ValueError if it is invalid. */

int Stage::check(const std::vector<float> &input) const
{
	const size_t width = static_cast<size_t>(hidden);
	double largest = 0;

	if (!buffer)
		return SP_RAISE_INT(&ValueError, "the mixture-of-experts weights are not loaded");
	if (input.empty() || input.size() % width ||
	    input.size() / width > static_cast<size_t>(max_tokens))
		return SP_RAISE_INT(&ValueError, "input must hold 1 to %d complete tokens",
				    static_cast<int>(max_tokens));

	for (float value : input) {
		if (!std::isfinite(value))
			return SP_RAISE_INT(&ValueError, "non-finite input");
		largest = std::fmax(largest, std::fabs(static_cast<double>(value)));
	}

	/* An overflow would give NaN probabilities, which have no order to sort. */

	if (largest * router_norm >= FLT_MAX)
		return SP_RAISE_INT(&ValueError, "input too large for the router");

	return 0;
}

int Stage::enable_device_graph(size_t *remaining, unsigned rows)
{
	if (!rows || rows > device_graphs.size() || device_graphs[rows - 1].ctx)
		return SP_RAISE_INT(&ValueError, "invalid reusable MoE graph size");
	DeviceGraph &device = device_graphs[rows - 1];
	ggml_init_params params = {rows * 128 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true};
	device.ctx = ggml_init(params);
	if (!device.ctx)
		return SP_RAISE_INT(&MemoryError, "cannot allocate the reusable MoE graph context");
	device.graph = ggml_new_graph(device.ctx);
	/* Separate one-row matmuls deliberately preserve the scalar Q8 kernels.
	 * A multi-row matmul can change quantization/accumulation and diverge. */
	for (unsigned row = 0; row < rows; row++) {
		device.input[row] = ggml_new_tensor_2d(device.ctx, GGML_TYPE_F32, hidden, 1);
		device.result[row] = build(device.ctx, device.input[row]);
		const Tensors &result = device.result[row];
		for (ggml_tensor *tensor : {result.weights, result.routed, result.shared, result.output})
			ggml_build_forward_expand(device.graph, tensor);
	}
	for (int i = 0; i < ggml_graph_n_nodes(device.graph); i++)
		if (!ggml_backend_supports_op(backend, ggml_graph_node(device.graph, i)))
			return SP_RAISE_INT(&RuntimeError, "MoE device cannot compute %s", ggml_op_desc(ggml_graph_node(device.graph, i)));
	const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(device.ctx, ggml_backend_get_default_buffer_type(backend));
	if (!bytes || bytes > *remaining)
		return SP_RAISE_INT(&MemoryError, "MoE device graph memory budget exceeded");
	device.buffer = ggml_backend_alloc_ctx_tensors(device.ctx, backend);
	if (!device.buffer)
		return SP_RAISE_INT(&MemoryError, "cannot allocate the reusable MoE graph");
	*remaining -= bytes;
	return 0;
}

int Stage::run_independent(const std::vector<float> &input, std::vector<float> *out) const
{
	const size_t rows = hidden > 0 && input.size() % hidden == 0 ? input.size() / hidden : 0;
	const DeviceGraph *device = rows && rows <= device_graphs.size() ? &device_graphs[rows - 1] : nullptr;
	if (!device || !device->buffer) {
		if (rows != 1)
			return SP_RAISE_INT(&ValueError, "independent expert graph not allocated");
		Result result;
		if (run(input, &result) < 0)
			return -1;
		out->swap(result.output);
		return 0;
	}
	if (check(input) < 0)
		return -1;
	if (rows == 1) {
		ggml_backend_tensor_set(device->input[0], input.data(), 0, ggml_nbytes(device->input[0]));
		if (ggml_backend_graph_compute(backend, device->graph) != GGML_STATUS_SUCCESS)
			return SP_RAISE_INT(&RuntimeError, "MoE device graph failed");
		return moe_output(device->result[0].output, out);
	}
	/* Do not synchronize between independent transfers. The host output is
	 * allocated before submitting work and stays alive until synchronization. */
	out->resize(input.size());
	for (size_t row = 0; row < rows; row++)
		ggml_backend_tensor_set_async(backend, device->input[row], input.data() + row * hidden, 0,
			ggml_nbytes(device->input[row]));
	const auto status = ggml_backend_graph_compute_async(backend, device->graph);
	if (status == GGML_STATUS_SUCCESS)
		for (size_t row = 0; row < rows; row++)
			ggml_backend_tensor_get_async(backend, device->result[row].output, out->data() + row * hidden,
				0, ggml_nbytes(device->result[row].output));
	ggml_backend_synchronize(backend);
	if (status != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "MoE independent device graph failed");
	for (float value : *out)
		if (!std::isfinite(value))
			return SP_RAISE_INT(&ValueError, "non-finite independent MoE result");
	return 0;
}

int Stage::run_output(const std::vector<float> &input, std::vector<float> *out) const
{
	if (input.size() == static_cast<size_t>(hidden))
		return run_independent(input, out);
	Result result;
	if (run(input, &result) < 0)
		return -1;
	out->swap(result.output);
	return 0;
}

int Stage::run(const std::vector<float> &input, Result *out) const
{
	ggml_init_params params = {128 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true};
	ggml_context *run_ctx;
	int rc;

	if (check(input) < 0)
		return -1;

	run_ctx = ggml_init(params);
	if (!run_ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the graph context");

	rc = compute(run_ctx, input, out);
	ggml_free(run_ctx);

	return rc;
}

}
