/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* The output projection of the head on a local CUDA device. The rest of the head stays on the CPU. */

#ifndef SNR_PROJECTION_H
#define SNR_PROJECTION_H

#include <common/sp_core.h>

#include <ggml-backend.h>
#include <ggml.h>

#include <vector>

namespace snr::head {

constexpr unsigned max_device = 63;
constexpr unsigned max_memory_mib = 1024 * 1024;

/** @brief Where the projection runs. The default is the CPU, which has no other setting. */

struct Placement {
	bool cuda = false;
	unsigned device = 0;
	unsigned memory_limit = 0;	/* In MiB, 0 for no limit but the free memory. */

	/**
	 * @brief Reads the values of the options, NULL for one that was not given.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a value is invalid, or if a device or a limit comes without cuda.
	 */

	int parse(const char *backend, const char *device_text, const char *limit_text);
};

/**
 * @brief One matrix on a device, with the graph that multiplies it by a vector.
 *
 * The weights are copied once. The input, the output and the graph are allocated with them and
 * serve every row, so the memory does not grow with the rows.
 *
 * GGML ends the process on an error of the CUDA runtime: it gives no status to report.
 */

class CudaProjection
{
	ggml_context *ctx;
	ggml_backend_t backend;
	ggml_backend_buffer_t buffer;
	ggml_tensor *input;
	ggml_tensor *output;
	ggml_cgraph *graph;

	int build(const ggml_tensor *source, ggml_tensor **weights);
	int allocate(const Placement &placement);

public:
	/**
	 * @brief Opens the device and copies the weights to it. There is no other device to fall back on.
	 *
	 * @param self       Zeroed object; call close() even on failure.
	 * @param source     Matrix in host memory. It is not needed afterwards.
	 * @param placement  Device and memory limit.
	 * @return 0, or -1 with pending error.
	 * @exception RuntimeError if the program has no CUDA support, or if the device does not exist
	 *            or cannot run the product.
	 * @exception MemoryError if the limit or the free memory is too small.
	 */

	static int create(CudaProjection *self, const ggml_tensor *source, const Placement &placement);

	/** @brief Releases the device memory and the device. */

	void close(void);

	/** @brief Tells whether the weights are on a device. */

	bool active(void) const;

	/** @brief Gives the size of the device buffer, without the reserve of the backend. */

	size_t bytes(void) const;

	/**
	 * @brief Multiplies the matrix by a vector of finite values.
	 *
	 * @param x       One value for each column of the matrix.
	 * @param result  Receives one value for each row. The values are not checked.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the size of the vector is wrong.
	 * @exception RuntimeError if GGML reports a failure.
	 */

	int run(const std::vector<float> &x, std::vector<float> *result) const;
};

}

#endif
