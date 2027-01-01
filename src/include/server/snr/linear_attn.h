/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Qwen4exp linear attention of one block: the input stage, then the recurrent delta net. */

#ifndef SNR_LINEAR_ATTN_H
#define SNR_LINEAR_ATTN_H

#include <common/sp_core.h>

#include <ggml.h>
#include <ggml-backend.h>
#include <gguf.h>

#include <string>
#include <vector>

namespace snr::linear {

/* The dimensions of the reference model. A smaller model is only a fixture. */

constexpr int64_t max_hidden = 2048;
constexpr int64_t max_head_dim = 128;
constexpr int64_t max_key_heads = 16;
constexpr int64_t max_value_heads = 32;
constexpr int64_t max_kernel = 4;
constexpr int64_t max_tokens = 512;

/** @brief The selected weights. The merged and the separate forms exclude each other. */

enum WeightId {
	weight_qkvz,
	weight_qkv,
	weight_z,
	weight_beta_alpha,
	weight_beta,
	weight_alpha,
	weight_conv,
	weight_dt,
	weight_a,

	/* Used by RecurrentStage only; InputStage loads them when they are present. */

	weight_norm,
	weight_out,
	weight_count
};

/**
 * @brief Convolution state of one sequence in one block, owned by the caller.
 *
 * The history holds the last kernel - 1 projected QKV rows, before the
 * convolution, as [kernel - 1, channels] with the oldest token first. The layer
 * is that of the stage that reset the state: the other stages refuse it.
 */

struct SequenceState {
	std::vector<float> history;
	int64_t tokens;
	uint32_t layer;
};

/** @brief The graph tensors of the stage. */

struct InputTensors {
	ggml_tensor *qkv;
	ggml_tensor *z;
	ggml_tensor *beta;
	ggml_tensor *gate;
	ggml_tensor *history;
};

/**
 * @brief The values of the stage, one row per token.
 *
 * A qkv row holds Q, K (head_dim * key_heads each), then V (head_dim *
 * value_heads), after the convolution and SiLU, before the L2 norm of Q and K.
 */

struct InputResult {
	std::vector<float> qkv;
	std::vector<float> z;
	std::vector<float> beta;
	std::vector<float> gate;
};

/** @brief Projections and causal convolution that feed the recurrent attention. */

class InputStage
{
	ggml_backend_t backend;
	ggml_context *ctx;
	ggml_backend_buffer_t buffer;
	ggml_tensor *weights[weight_count];

	friend class RecurrentStage;

	int check(const std::vector<float> &input, const SequenceState &state) const;
	int compute(ggml_context *run, const std::vector<float> &input, SequenceState *state,
		    InputResult *out) const;

public:
	uint32_t layer;
	int64_t hidden;
	int64_t head_dim;
	int64_t key_heads;
	int64_t value_heads;
	int64_t kernel;

	/** @brief RMS norm epsilon, or 0 if the model does not give it. */

	float eps;

	/** @brief Gives the width of a qkv row. */

	int64_t channels(void) const;

	/** @brief Gives the width of a z row. */

	int64_t value_dim(void) const;

	/**
	 * @brief Loads only the weights of this stage from the ordered GGUF shards.
	 *
	 * @param self     Zeroed object; call close() even on failure.
	 * @param backend  Backend that holds the weights; it must outlive the object.
	 * @param paths    All the shards, in order.
	 * @param layer    Main block to load, from 0. It must be a linear-attention block.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if the model has no such linear-attention block, or if the
	 *                       metadata, a shape or a type is not supported.
	 * @exception OSError if a shard cannot be read.
	 * @exception RuntimeError if GGML cannot allocate the weights.
	 */

	static int create(InputStage *self, ggml_backend_t backend,
			  const std::vector<std::string> &paths, uint32_t layer = 0);

	/** @brief Releases the memory owned by GGML, not the backend. */

	void close(void);

	/** @brief Starts a sequence: the convolution sees zeros before the first token. */

	void reset(SequenceState *state) const;

	/**
	 * @brief Adds the stage to a caller's graph, for one sequence.
	 *
	 * @param run      Context of the graph.
	 * @param input    Mixed block input, [hidden, tokens].
	 * @param history  Previous rows, [kernel - 1, channels].
	 */

	InputTensors build(ggml_context *run, ggml_tensor *input, ggml_tensor *history) const;

	/**
	 * @brief Runs the stage on consecutive tokens and advances the sequence.
	 *
	 * @param input  Mixed block input, native FP32 rows of hidden values.
	 * @param state  State from reset() or from the previous call; unchanged on failure.
	 * @param out    Receives the values; do not use it on failure.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a size or a value is invalid.
	 * @exception RuntimeError if the backend lacks an operation or fails.
	 */

	int run(const std::vector<float> &input, SequenceState *state, InputResult *out) const;
};

/**
 * @brief Whole state of one sequence in one block, owned by the caller.
 *
 * The delta state is [head_dim, head_dim, value_heads], in the layout of
 * ggml_gated_delta_net_ext(): the key index is contiguous, then the value index.
 */

struct RecurrentState {
	SequenceState input;
	std::vector<float> delta;
};

/** @brief Private device copy of a connection's recurrent tensors. */
struct DeviceState {
	ggml_context *ctx = NULL;
	ggml_backend_buffer_t buffer = NULL;
	ggml_tensor *history = NULL;
	ggml_tensor *delta = NULL;

	void close(void);
};

/** @brief The graph tensors of the recurrent stage. */

struct RecurrentTensors {
	ggml_tensor *output;
	ggml_tensor *history;
	ggml_tensor *delta;
};

/** @brief The token mixer of a block: input stage, gated delta net, gated norm and projection. */

class RecurrentStage
{
	InputStage input;
	ggml_context *resident_ctx = NULL;
	ggml_backend_buffer_t resident_buffer = NULL;
	ggml_tensor *resident_history = NULL;
	ggml_tensor *resident_delta = NULL;
	ggml_context *device_ctx = NULL;
	ggml_backend_buffer_t device_buffer = NULL;
	ggml_cgraph *device_graph = NULL;
	ggml_tensor *device_source = NULL;
	ggml_tensor *trial_history = NULL;
	ggml_tensor *trial_delta = NULL;
	ggml_tensor *mix_input = NULL;
	ggml_tensor *mix_scatter = NULL;
	int finish_device(RecurrentState *state, std::vector<float> *out) const;
	ggml_tensor *device_history_check = NULL;
	ggml_tensor *device_delta_check = NULL;
	RecurrentTensors device_result = {};

	int run_device(const std::vector<float> &rows, RecurrentState *state,
		       std::vector<float> *out) const;

	int compute(ggml_context *run, const std::vector<float> &rows, RecurrentState *state,
		    std::vector<float> *out) const;

public:
	/** @brief Gives the input stage, for the dimensions of the model. */

	const InputStage &stage(void) const;

	/**
	 * @brief Loads the weights of the token mixer from the ordered GGUF shards.
	 *
	 * The parameters and the errors are those of InputStage::create(). The norm,
	 * the output projection and the RMS epsilon are also required.
	 */

	static int create(RecurrentStage *self, ggml_backend_t backend,
			  const std::vector<std::string> &paths, uint32_t layer = 0);

	/** @brief Releases the memory owned by GGML, not the backend. */

	void close(void);

	/** @brief Starts a sequence, with a zero history and a zero delta state. */

	void reset(RecurrentState *state) const;

	/** @brief Initialize only the private host state without touching the active device. */
	void init_state(RecurrentState *state) const;

	/** @brief Keeps the live state on the selected device. */
	int enable_device_state(void);

	/** @brief Allocate a private slot on the same device; CPU needs no copy. */
	int open_slot(DeviceState *slot) const;

	/** @brief Switch exact recurrent tensors between the graph and a private slot. */
	void copy_slot(DeviceState *slot, bool restore) const;

	/** @brief Allocates a reusable one-token graph, with the same resident state. */
	int enable_device_graph(size_t *remaining, ggml_tensor *residual = nullptr,
				ggml_tensor *mixed = nullptr, ggml_tensor *scatter = nullptr,
				bool speculative = false);

	/** @brief Copy the resident tensors to or from the temporary verification slot. */
	int copy_trial(bool restore) const;

	/** @brief Run the borrowed HC pre-mixer and recurrent stage in one GPU graph. */
	int run_mixed(const std::vector<float> &residual, RecurrentState *state,
		      std::vector<float> *scatter, std::vector<float> *out) const;

	/** @brief Copies the live state to a host checkpoint. */
	int save(const RecurrentState &state, RecurrentState *snapshot) const;

	/** @brief Restores an exact checkpoint, including device tensors. */
	void restore(const RecurrentState &snapshot, RecurrentState *state) const;

	/**
	 * @brief Adds the token mixer to a caller's graph, for one sequence.
	 *
	 * @param run      Context of the graph.
	 * @param rows     Mixed block input, [hidden, tokens].
	 * @param history  Previous rows, [kernel - 1, channels].
	 * @param delta    Previous delta state, [head_dim, head_dim, value_heads].
	 */

	RecurrentTensors build(ggml_context *run, ggml_tensor *rows, ggml_tensor *history,
			       ggml_tensor *delta) const;

	/**
	 * @brief Runs the token mixer on consecutive tokens and advances the sequence.
	 *
	 * @param rows   Mixed block input, native FP32 rows of hidden values.
	 * @param state  State from reset() or from the previous call; unchanged on failure.
	 * @param out    Receives one row of hidden values per token; do not use it on failure.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a size or a value is invalid.
	 * @exception RuntimeError if the backend lacks an operation or fails.
	 */

	int run(const std::vector<float> &rows, RecurrentState *state, std::vector<float> *out) const;
};

}

#endif
