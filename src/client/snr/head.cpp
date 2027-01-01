/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Output head, following build_hc_mix() without a layer and the end of the qwen4exp.cpp graph. */

#include <client/snr/head.h>

#include <common/sp_hash.h>

#include <ggml-cpu.h>

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cmath>

namespace snr::head {

/* The data must suit the FP32 kernels of GGML, which read it in place. */

constexpr size_t min_alignment = 32;

constexpr const char *norm_name = "output_hc_norm.weight";
constexpr const char *down_name = "output_hc_down.weight";
constexpr const char *up_name = "output_hc_up.weight";
constexpr const char *output_name = "output.weight";
constexpr const char *embedding_name = "token_embd.weight";

/** @brief Reads a bounded uint32 field. @exception ValueError if it is invalid. */

static int head_dimension(const gguf_context *meta, const char *key, int64_t minimum,
			  int64_t maximum, int64_t *value)
{
	const int64_t id = gguf_find_key(meta, key);

	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped head metadata: %s", key);

	*value = gguf_get_val_u32(meta, id);
	if (*value < minimum || *value > maximum)
		return SP_RAISE_INT(&ValueError, "unsupported head value: %s", key);

	return 0;
}

/**
 * @brief Maps a GGUF v3 package of a kind and checks its architecture.
 * @param version_key  Field that identifies the kind; its value must be 1.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if it is another file.
 * @exception OSError if it cannot be opened or mapped.
 */

static int package_open(Package *self, const char *path, const char *version_key)
{
	const gguf_init_params params = {true, &self->descriptors};
	FILE *file;
	struct stat st;
	void *mapping;
	int64_t id, version;

	file = fopen(path, "rb");
	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open the package: %s", path);
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "the package is not a regular file: %s", path);
	}

	/* Without allocation, GGML reads the descriptors and no weight. */

	self->meta = gguf_init_from_file_ptr(file, params);
	if (!self->meta || !self->descriptors) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "invalid package: %s", path);
	}

	mapping = mmap(NULL, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fileno(file), 0);
	fclose(file);
	if (mapping == MAP_FAILED)
		return SP_RAISE_INT(&OSError, "cannot map the package: %s", path);
	self->mapping = mapping;
	self->size = static_cast<size_t>(st.st_size);

	if (gguf_get_version(self->meta) != 3 || gguf_get_alignment(self->meta) < min_alignment)
		return SP_RAISE_INT(&ValueError, "expected an aligned GGUF v3 package: %s", path);
	if (head_dimension(self->meta, version_key, 1, 1, &version) < 0)
		return -1;

	id = gguf_find_key(self->meta, "general.architecture");
	if (id < 0 || gguf_get_kv_type(self->meta, id) != GGUF_TYPE_STRING ||
	    strcmp(gguf_get_val_str(self->meta, id), "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "expected qwen4exp weights: %s", path);

	return 0;
}

static void package_close(Package *self)
{
	if (self->meta)
		gguf_free(self->meta);
	if (self->descriptors)
		ggml_free(self->descriptors);
	if (self->mapping)
		munmap(self->mapping, self->size);

	*self = {};
}

/**
 * @brief Points a tensor to its bytes in the mapping, after checking its span and values.
 * @return The tensor, or NULL with pending error.
 * @exception ValueError if it is missing, truncated or holds invalid values.
 */

static ggml_tensor *package_tensor(const Package *self, const char *name)
{
	const int64_t id = gguf_find_tensor(self->meta, name);
	ggml_tensor *tensor = ggml_get_tensor(self->descriptors, name);
	uint64_t data, offset, bytes;

	if (id < 0 || !tensor) {
		sp_raise(&ValueError, "missing head weight: %s", name);
		return NULL;
	}

	data = gguf_get_data_offset(self->meta);
	offset = gguf_get_tensor_offset(self->meta, id);
	bytes = ggml_nbytes(tensor);
	if (bytes != gguf_get_tensor_size(self->meta, id) || data > self->size ||
	    offset > self->size - data || bytes > self->size - data - offset) {
		sp_raise(&ValueError, "truncated head weight: %s", name);
		return NULL;
	}

	tensor->data = static_cast<uint8_t *>(self->mapping) + data + offset;
	if (!ggml_validate_row_data(tensor->type, tensor->data, bytes)) {
		sp_raise(&ValueError, "invalid values in %s", name);
		return NULL;
	}

	return tensor;
}

/** @brief Checks an F32, BF16 or Q8_0 matrix. @exception ValueError if it is different. */

static int head_check_matrix(const ggml_tensor *tensor, int64_t input, int64_t output)
{
	if ((tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_BF16 &&
	     tensor->type != GGML_TYPE_Q8_0) ||
	    tensor->ne[0] != input || tensor->ne[1] != output ||
	    ggml_nelements(tensor) != input * output)
		return SP_RAISE_INT(&ValueError, "head weight shape/type mismatch: %s", tensor->name);

	return 0;
}

/** @brief Reads the metadata of the head package. @exception ValueError if it is invalid. */

int OutputHead::load_metadata(void)
{
	const gguf_context *meta = package.meta;
	int64_t id;

	if (head_dimension(meta, "qwen4exp.embedding_length", 1, max_hidden, &hidden) < 0 ||
	    head_dimension(meta, "qwen4exp.hyper_connection.count", 2, max_streams, &streams) < 0 ||
	    head_dimension(meta, "qwen4exp.hyper_connection.low_rank", 1, max_rank, &rank) < 0 ||
	    head_dimension(meta, "snr.head_package.vocabulary", 1, max_vocabulary, &vocabulary) < 0)
		return -1;

	id = gguf_find_key(meta, "qwen4exp.attention.layer_norm_rms_epsilon");
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_FLOAT32)
		return SP_RAISE_INT(&ValueError, "missing RMSNorm epsilon");
	eps = gguf_get_val_f32(meta, id);
	if (!std::isfinite(eps) || eps <= 0)
		return SP_RAISE_INT(&ValueError, "invalid RMSNorm epsilon");

	id = gguf_find_key(meta, "snr.head_package.tied");
	if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_BOOL)
		return SP_RAISE_INT(&ValueError, "missing or mistyped head metadata: snr.head_package.tied");
	tied = gguf_get_val_bool(meta, id);

	return 0;
}

/** @brief Binds the weights of the head package, and refuses any other tensor in it. */

int OutputHead::bind(void)
{
	/* With known names, the count excludes any other tensor: GGUF refuses a duplicate name. */

	if (gguf_get_n_tensors(package.meta) != (tied ? 3 : 4))
		return SP_RAISE_INT(&ValueError, "unexpected number of tensors in the head package");

	gamma = package_tensor(&package, norm_name);
	if (!gamma)
		return -1;
	down = package_tensor(&package, down_name);
	if (!down)
		return -1;
	up = package_tensor(&package, up_name);
	if (!up)
		return -1;

	/* The converter writes gamma flat; the reference loader reshapes it. */

	if (gamma->type != GGML_TYPE_F32 || ggml_nelements(gamma) != hidden * streams ||
	    (gamma->ne[0] != hidden * streams && gamma->ne[0] != hidden))
		return SP_RAISE_INT(&ValueError, "head weight shape/type mismatch: %s", norm_name);
	if (head_check_matrix(down, hidden * streams, rank) < 0 ||
	    head_check_matrix(up, rank, hidden * streams) < 0)
		return -1;
	if (tied)
		return 0;

	projection = package_tensor(&package, output_name);
	if (!projection)
		return -1;

	return head_check_matrix(projection, hidden, vocabulary);
}

/**
 * @brief Binds the token embedding of the client package as the projection.
 *
 * The digest in the head package shows that both files come from the same model.
 *
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if this is not the embedding that the exporter saw.
 * @exception OSError if the package cannot be opened or mapped.
 */

int OutputHead::bind_embedding(const char *path)
{
	const char *const key = "snr.head_package.embedding_sha256";
	const int64_t id = gguf_find_key(package.meta, key);

	if (id < 0 || gguf_get_kv_type(package.meta, id) != GGUF_TYPE_STRING)
		return SP_RAISE_INT(&ValueError, "missing or mistyped head metadata: %s", key);
	if (package_open(&embedding, path, "snr.client_package.version") < 0)
		return -1;

	projection = package_tensor(&embedding, embedding_name);
	if (!projection || head_check_matrix(projection, hidden, vocabulary) < 0)
		return -1;
	if (strcmp(sp_sha256_hex_bytes(projection->data, ggml_nbytes(projection)),
		   gguf_get_val_str(package.meta, id)))
		return SP_RAISE_INT(&ValueError, "the client package holds the embedding of another model");

	return 0;
}

int OutputHead::create(OutputHead *self, const char *path, const char *embedding)
{
	if (package_open(&self->package, path, "snr.head_package.version") < 0 ||
	    self->load_metadata() < 0)
		return -1;
	if (self->tied && !embedding)
		return SP_RAISE_INT(&ValueError, "the output is tied: the client package is required");
	if (!self->tied && embedding)
		return SP_RAISE_INT(&ValueError, "the output is not tied: a client package is not used");
	if (self->bind() < 0)
		return -1;

	return self->tied ? self->bind_embedding(embedding) : 0;
}

int OutputHead::place(const Placement &placement)
{
	return placement.cuda ? CudaProjection::create(&device, projection, placement) : 0;
}

void OutputHead::unplace(void)
{
	device.close();
}

size_t OutputHead::device_bytes(void) const
{
	return device.bytes();
}

void OutputHead::close(void)
{
	device.close();
	package_close(&package);
	package_close(&embedding);

	gamma = NULL;
	down = NULL;
	up = NULL;
	projection = NULL;
}

ggml_type OutputHead::projection_type(void) const
{
	return projection->type;
}

HeadTensors OutputHead::build(ggml_context *ctx, ggml_tensor *x) const
{
	const float mean = 1.0f / static_cast<float>(streams);
	const int64_t tokens = x->ne[2];
	ggml_tensor *flat, *low, *gate, *gated, *mixed;
	size_t row;
	int64_t s;
	HeadTensors out;

	/* The converter already folded gamma to 1 + w. */

	flat = ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), ggml_reshape_2d(ctx, gamma, hidden, streams));
	flat = ggml_reshape_2d(ctx, flat, hidden * streams, tokens);
	low = ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, down, flat), mean));
	gate = ggml_mul_mat(ctx, up, low);

	/*
	 * The reference uses the fused operation of the blocks only inside a layer. Its head adds
	 * the streams one by one, which can round differently.
	 */

	gated = ggml_reshape_3d(ctx, ggml_mul(ctx, flat, ggml_sigmoid(ctx, gate)), hidden, streams,
				tokens);
	row = ggml_row_size(gated->type, hidden);
	mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, hidden, tokens,
					    row * static_cast<size_t>(streams), 0));
	for (s = 1; s < streams; s++)
		mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, gated, hidden, tokens,
							  row * static_cast<size_t>(streams),
							  row * static_cast<size_t>(s)));

	out.mixed = ggml_scale(ctx, mixed, mean);
	out.logits = ggml_mul_mat(ctx, projection, out.mixed);

	return out;
}

static bool head_finite(const std::vector<float> &values)
{
	for (float value : values)
		if (!std::isfinite(value))
			return false;

	return true;
}

/**
 * @brief Computes the graph of one row. The context holds every tensor.
 * @param device  The projection if it is on a device. The graph then ends with the mean stream.
 */

static int head_compute(const OutputHead *self, const CudaProjection &device, ggml_context *ctx,
			const std::vector<float> &x, int threads, std::vector<float> *mixed,
			std::vector<float> *logits)
{
	ggml_tensor *input;
	ggml_cgraph *graph;
	ggml_cplan plan;
	HeadTensors out;
	std::vector<uint8_t> work;
	std::vector<float> mean, values;
	const float *data;

	input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, self->hidden, self->streams, 1);
	memcpy(input->data, x.data(), ggml_nbytes(input));

	out = self->build(ctx, input);
	graph = ggml_new_graph(ctx);
	ggml_build_forward_expand(graph, device.active() ? out.mixed : out.logits);

	plan = ggml_graph_plan(graph, threads, NULL);
	work.resize(plan.work_size);
	plan.work_data = work.data();
	if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "head graph computation failed");

	data = static_cast<const float *>(out.mixed->data);
	mean.assign(data, data + ggml_nelements(out.mixed));

	if (device.active()) {
		/* The device kernels are built for finite values: they may hide a NaN. */

		if (!head_finite(mean))
			return SP_RAISE_INT(&ValueError, "non-finite mean stream");
		if (device.run(mean, &values) < 0)
			return -1;
	} else {
		data = static_cast<const float *>(out.logits->data);
		values.assign(data, data + ggml_nelements(out.logits));
	}
	if (!head_finite(values))
		return SP_RAISE_INT(&ValueError, "non-finite logits");

	if (mixed)
		mixed->swap(mean);
	logits->swap(values);

	return 0;
}

int OutputHead::run(const std::vector<float> &x, int threads, std::vector<float> *mixed,
		    std::vector<float> *logits) const
{
	const size_t width = static_cast<size_t>(hidden * streams);
	ggml_init_params params;
	ggml_context *ctx;
	int rc;

	if (x.size() != width)
		return SP_RAISE_INT(&ValueError, "the head takes the streams of one token");
	if (threads < 1 || threads > max_threads)
		return SP_RAISE_INT(&ValueError, "the head takes 1 to %d threads", max_threads);
	if (!head_finite(x))
		return SP_RAISE_INT(&ValueError, "non-finite head input");

	/* Six results of all the streams, three low-rank ones, the partial means and the logits. */

	params.mem_size = sizeof(float) * (8 * width + 4 * static_cast<size_t>(rank) +
					   static_cast<size_t>((streams + 2) * hidden + vocabulary)) +
			  64 * ggml_tensor_overhead() + ggml_graph_overhead();
	params.mem_buffer = NULL;
	params.no_alloc = false;
	ctx = ggml_init(params);
	if (!ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the head graph");

	rc = head_compute(this, device, ctx, x, threads, mixed, logits);
	ggml_free(ctx);

	return rc;
}

}
