/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Client-side Qwen4exp hyper-connections of one block, on the GGML CPU or CUDA kernels. */

#ifndef SNR_HC_H
#define SNR_HC_H

#include <common/sp_core.h>

#include <ggml.h>
#include <ggml-backend.h>
#include <gguf.h>

#include <vector>

namespace snr::hc {

/* The dimensions of the reference model. A smaller package is only a fixture. */

constexpr int64_t max_hidden = 2048;
constexpr int64_t max_streams = 4;
constexpr int64_t max_rank = 256;
constexpr int64_t max_tokens = 512;

/** @brief Device graph nodes borrowed until the HC is unplaced. */
struct DeviceMix {
	ggml_tensor *input;
	ggml_tensor *mixed;
	ggml_tensor *scatter;
};

/** @brief Result of the pre-mixer: the block input and the raw scatter weights. */

struct Mix {
	ggml_tensor *mixed;
	ggml_tensor *inject;
};

/**
 * @brief One hyper-connection module (before the token mixer, or before the MoE).
 *
 * The build functions add the reference operations to a caller's graph. The
 * others run one stage on native FP32 values. Dimensions are listed fastest
 * first: rows are [hidden, tokens], streams are [hidden, streams, tokens].
 */

class HyperConnection
{
	gguf_context *meta;
	ggml_context *weights;
	ggml_tensor *gamma;
	ggml_tensor *down;
	ggml_tensor *up;
	ggml_tensor *inject;
	ggml_tensor *down_inject;
	float eps;
	ggml_backend_t device = NULL;
	ggml_context *device_ctx = NULL;
	ggml_backend_buffer_t device_buffer = NULL;
	ggml_tensor *device_input = NULL;
	ggml_tensor *device_mixed = NULL;
	ggml_tensor *device_scatter = NULL;
	ggml_cgraph *device_graph = NULL;
	ggml_tensor *device_weights[5] = {};

	Mix build_device_mix(ggml_context *ctx, ggml_tensor *x) const;
	int pre_device_batch(const std::vector<float> &x, int64_t tokens,
			     std::vector<float> *mixed, std::vector<float> *inject) const;

	int load(const char *module, uint32_t layer);

public:
	int64_t hidden;
	int64_t streams;
	int64_t rank;

	/**
	 * @brief Loads the weights of one module from an HC weight package.
	 *
	 * @param self    Zeroed object; call close() even on failure.
	 * @param path    GGUF package. Only the weights of the module are read into memory.
	 * @param module  "attn" or "ffn".
	 * @param layer   Block that the package must hold, from 0.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if the package holds another block, or if the metadata,
	 *                       a shape or a type is not supported.
	 * @exception OSError if the package cannot be opened or read.
	 * @exception RuntimeError if GGML cannot allocate the weights.
	 */

	static int create(HyperConnection *self, const char *path, const char *module,
			  uint32_t layer = 0);

	/** @brief Releases the memory owned by GGML. */

	void close(void);

	/** @brief Uploads weights and builds a reusable, one-token CUDA pre-mixer graph. */
	int place(ggml_backend_t backend, size_t *remaining);

	/** @brief Releases the device copy but keeps the CPU weights. */
	void unplace(void);

	DeviceMix device_mix() const { return {device_input, device_mixed, device_scatter}; }

	/** @brief Adds hc_init: identical copies of rows [hidden, tokens]. */

	ggml_tensor *build_init(ggml_context *ctx, ggml_tensor *rows) const;

	/** @brief Adds the RMSNorm of each stream, scaled by the [hidden, streams] gamma. */

	ggml_tensor *build_norm(ggml_context *ctx, ggml_tensor *x) const;

	/** @brief Adds the normalization, the low-rank gate and the mean over the streams. */

	Mix build_mix(ggml_context *ctx, ggml_tensor *x) const;

	/** @brief Adds the block output to each residual stream, weighted by 2*sigmoid(inject). */

	ggml_tensor *build_combine(ggml_context *ctx, ggml_tensor *residual,
				   ggml_tensor *block, ggml_tensor *inject) const;

	/**
	 * @brief Runs hc_init on rows.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a size or a value is invalid.
	 * @exception RuntimeError if GGML fails.
	 */

	int init(const std::vector<float> &rows, std::vector<float> *out) const;

	/**
	 * @brief Runs only the grouped RMSNorm on streams.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a size or a value is invalid.
	 * @exception RuntimeError if GGML fails.
	 */

	int norm(const std::vector<float> &x, std::vector<float> *out) const;

	/**
	 * @brief Runs the complete pre-mixer on streams.
	 *
	 * @param x       Residual streams.
	 * @param mixed   Receives the block input, [hidden, tokens].
	 * @param inject  Receives the scatter weights before the sigmoid, [streams, tokens].
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a size or a value is invalid.
	 * @exception RuntimeError if GGML fails.
	 */

	int pre(const std::vector<float> &x, std::vector<float> *mixed,
		std::vector<float> *inject) const;

	/**
	 * @brief Runs the residual combination that follows the block.
	 *
	 * @param residual  The streams given to pre().
	 * @param block     Output of the token mixer or of the MoE, [hidden, tokens].
	 * @param inject    Scatter weights returned by pre().
	 * @param out       Receives the new streams.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a size or a value is invalid.
	 * @exception RuntimeError if GGML fails.
	 */

	int post(const std::vector<float> &residual, const std::vector<float> &block,
		 const std::vector<float> &inject, std::vector<float> *out) const;
};

}

#endif
