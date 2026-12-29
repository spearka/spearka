/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* The output projection of the head on a local CUDA device, through the GGML backend interface. */

#include <client/snr/projection.h>

#include <common/snr/ffn.h>

#include <ggml-alloc.h>
#ifdef SNR_HEAD_CUDA
#include <ggml-cuda.h>
#endif

namespace snr::head {

constexpr size_t mib = 1024 * 1024;

/* The backend takes memory of its own for its kernels, which GGML does not count in the buffer. */

constexpr size_t backend_reserve = 256 * mib;

/* The matrix, the vector, their product, and some margin. */

constexpr size_t max_tensors = 8;

int Placement::parse(const char *backend, const char *device_text, const char *limit_text)
{
	if (backend && strcmp(backend, "cpu") && strcmp(backend, "cuda"))
		return SP_RAISE_INT(&ValueError, "the head backend is cpu or cuda");

	cuda = backend && !strcmp(backend, "cuda");
	if (!cuda && (device_text || limit_text))
		return SP_RAISE_INT(&ValueError, "a head device or memory limit needs the cuda head backend");
	if (device_text && ffn::FfnProtocol::number(device_text, 0, max_device, &device) < 0)
		return -1;
	if (limit_text && ffn::FfnProtocol::number(limit_text, 1, max_memory_mib, &memory_limit) < 0)
		return -1;

	return 0;
}

/** @brief Opens a CUDA device. @return The backend, or NULL with pending RuntimeError. */

static ggml_backend_t open_device(unsigned device)
{
#ifdef SNR_HEAD_CUDA
	const int count = ggml_backend_cuda_get_device_count();
	ggml_backend_t backend;

	if (count <= 0 || device >= static_cast<unsigned>(count)) {
		sp_raise(&RuntimeError, "no CUDA device %u for the head: %d found", device, count);
		return NULL;
	}

	backend = ggml_backend_cuda_init(static_cast<int>(device));
	if (!backend)
		sp_raise(&RuntimeError, "cannot open the CUDA device %u for the head", device);

	return backend;
#else
	sp_raise(&RuntimeError, "this program was built without CUDA for the head (device %u)", device);

	return NULL;
#endif
}

/** @brief Describes the tensors and the graph, without their memory. */

int CudaProjection::build(const ggml_tensor *source, ggml_tensor **weights)
{
	const ggml_init_params params = {
		max_tensors * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true
	};

	ctx = ggml_init(params);
	if (!ctx)
		return SP_RAISE_INT(&RuntimeError, "cannot allocate the graph of the head projection");

	*weights = ggml_new_tensor_2d(ctx, source->type, source->ne[0], source->ne[1]);
	input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, source->ne[0]);
	output = ggml_mul_mat(ctx, *weights, input);
	graph = ggml_new_graph(ctx);
	ggml_build_forward_expand(graph, output);

	if (!ggml_backend_supports_op(backend, output))
		return SP_RAISE_INT(&RuntimeError, "the CUDA device cannot multiply %s weights",
				    ggml_type_name(source->type));

	return 0;
}

/**
 * @brief Allocates all the tensors, if the limit and the free memory allow it.
 *
 * Another process may take the free memory after the check: the allocation then fails.
 */

int CudaProjection::allocate(const Placement &placement)
{
	const size_t limit = placement.memory_limit * mib;
	size_t needed, available = 0, total = 0;

	needed = ggml_backend_alloc_ctx_tensors_from_buft_size(
		ctx, ggml_backend_get_default_buffer_type(backend));
	if (!needed)
		return SP_RAISE_INT(&RuntimeError, "cannot size the device memory of the head");
	needed += backend_reserve;

	if (limit && needed > limit)
		return SP_RAISE_INT(&MemoryError, "the head needs %zu MiB on the device, the limit is %u MiB",
				    (needed + mib - 1) / mib, placement.memory_limit);

	ggml_backend_dev_memory(ggml_backend_get_device(backend), &available, &total);
	if (needed > available)
		return SP_RAISE_INT(&MemoryError, "the head needs %zu MiB on the device, %zu MiB are free",
				    (needed + mib - 1) / mib, available / mib);

	buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
	if (!buffer)
		return SP_RAISE_INT(&MemoryError, "cannot allocate %zu MiB on the device for the head",
				    needed / mib);

	return 0;
}

int CudaProjection::create(CudaProjection *self, const ggml_tensor *source, const Placement &placement)
{
	ggml_tensor *weights = NULL;

	self->backend = open_device(placement.device);
	if (!self->backend || self->build(source, &weights) < 0 || self->allocate(placement) < 0)
		return -1;

	ggml_backend_tensor_set(weights, source->data, 0, ggml_nbytes(source));

	return 0;
}

void CudaProjection::close(void)
{
	if (buffer)
		ggml_backend_buffer_free(buffer);
	if (backend)
		ggml_backend_free(backend);
	if (ctx)
		ggml_free(ctx);

	*this = {};
}

bool CudaProjection::active(void) const
{
	return buffer != NULL;
}

size_t CudaProjection::bytes(void) const
{
	return buffer ? ggml_backend_buffer_get_size(buffer) : 0;
}

int CudaProjection::run(const std::vector<float> &x, std::vector<float> *result) const
{
	if (x.size() != static_cast<size_t>(input->ne[0]))
		return SP_RAISE_INT(&ValueError, "wrong size of the head projection input");

	ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
	if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "head projection failed on the CUDA device");

	result->resize(static_cast<size_t>(ggml_nelements(output)));
	ggml_backend_tensor_get(output, result->data(), 0, ggml_nbytes(output));

	return 0;
}

}
