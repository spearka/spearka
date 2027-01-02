/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Qwen4exp mixture of experts of one block: the routed experts and the gated shared expert. */

#ifndef SNR_MOE_H
#define SNR_MOE_H

#include <common/sp_core.h>

#include <ggml.h>
#include <ggml-backend.h>
#include <gguf.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace snr::moe {

/* The dimensions of the reference model. A smaller model is only a fixture. */

constexpr int64_t max_hidden = 2048;
constexpr int64_t max_experts = 256;
constexpr int64_t max_used = 8;
constexpr int64_t max_width = 512;
constexpr int64_t max_tokens = 512;

/** @brief The weights of the stage, all required. */

enum WeightId {
	weight_router,
	weight_gate,
	weight_up,
	weight_down,
	weight_shared_router,
	weight_shared_gate,
	weight_shared_up,
	weight_shared_down,
	weight_count
};

/**
 * @brief The graph tensors of the stage.
 *
 * The routes are a strided view: a row of used values starts every nb[1] bytes.
 */

struct Tensors {
	ggml_tensor *routes;
	ggml_tensor *weights;
	ggml_tensor *routed;
	ggml_tensor *shared;
	ggml_tensor *output;
};

/**
 * @brief The values of the stage, one row per token.
 *
 * The routes and their normalized weights go from the most to the least
 * probable expert. The output is the sum of routed and shared, where shared
 * already includes its sigmoid gate.
 */

struct Result {
	std::vector<int32_t> routes;
	std::vector<float> weights;
	std::vector<float> routed;
	std::vector<float> shared;
	std::vector<float> output;
};

struct Loader;

/** @brief The feed-forward part of one block. It keeps no state between the tokens. */

class Stage
{
	ggml_backend_t backend;
	ggml_context *ctx;
	ggml_backend_buffer_t buffer;
	ggml_tensor *weights[weight_count];

	/* Largest sum of the magnitudes in a router row, to bound the logits. */

	double router_norm;
	struct DeviceGraph {
		ggml_context *ctx = NULL;
		ggml_backend_buffer_t buffer = NULL;
		ggml_cgraph *graph = NULL;
		std::array<ggml_tensor *, 3> input = {};
		std::array<Tensors, 3> result = {};
	};
	/* Independently routed rows; no causal state belongs to this stage. */
	std::array<DeviceGraph, 3> device_graphs = {};

	int load(Loader *loader, const std::vector<std::string> &paths);
	int read(const Loader &loader, int id);
	int check(const std::vector<float> &input) const;
	int compute(ggml_context *run, const std::vector<float> &input, Result *out) const;

public:
	uint32_t layer;
	int64_t hidden;
	int64_t experts;
	int64_t used;
	int64_t expert_width;
	int64_t shared_width;

	/**
	 * @brief Loads only the weights of this stage from the ordered GGUF shards.
	 *
	 * The expert matrices go to the backend one at a time, so the host never
	 * holds a whole expert tensor in addition to the backend.
	 *
	 * @param self     Zeroed object; call close() even on failure.
	 * @param backend  Backend that holds the weights; it must outlive the object.
	 * @param paths    All the shards, in order.
	 * @param layer    Main block to load, from 0, whatever its kind of attention.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if the model has no such routed block, or if the metadata,
	 *                       a shape, a type or a value is not supported.
	 * @exception OSError if a shard cannot be read.
	 * @exception RuntimeError if GGML cannot allocate the weights.
	 */

	static int create(Stage *self, ggml_backend_t backend, const std::vector<std::string> &paths,
			  uint32_t layer = 0);

	/** @brief Releases the memory owned by GGML, not the backend. */

	void close(void);

	/**
	 * @brief Adds the stage to a caller's graph.
	 *
	 * @param run    Context of the graph.
	 * @param input  Normalized FFN input, contiguous FP32 [hidden, tokens].
	 */

	Tensors build(ggml_context *run, ggml_tensor *input) const;

	/**
	 * @brief Runs the stage on 1 to max_tokens rows.
	 *
	 * @param input  Normalized FFN input, native FP32 rows of hidden values.
	 * @param out    Receives the values; do not use it on failure.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a size or a value is invalid, or a result is not finite.
	 * @exception RuntimeError if the backend lacks an operation or fails.
	 */

	int run(const std::vector<float> &input, Result *out) const;

	/** @brief Allocates a reusable worker graph for one to three independent rows. */
	int enable_device_graph(size_t *remaining, unsigned rows = 1);

	/** @brief Runs only the inference output, not the diagnostic expert results. */
	int run_output(const std::vector<float> &input, std::vector<float> *out) const;
	/** @brief Executes independent scalar rows in one reusable graph. */
	int run_independent(const std::vector<float> &input, std::vector<float> *out) const;
};

}

#endif
