/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Client-side Qwen4exp n-gram hash embedding (PLE) of one block, on the GGML CPU kernels. */

#ifndef SNR_PLE_H
#define SNR_PLE_H

#include <common/sp_core.h>

#include <ggml.h>
#include <gguf.h>

#include <vector>

namespace snr::ple {

/* The dimensions of the reference model. A smaller package is only a fixture. */

constexpr int64_t max_hidden = 2048;
constexpr int64_t max_streams = 4;
constexpr int64_t max_tokens = 512;

/* The limits of the reference loader, except for the kernel, which has none there. */

constexpr int64_t max_ngram = 8;
constexpr int64_t max_heads = 64;
constexpr int64_t max_kernel = 16;

/* Stands for a position that has an embedding and no token, such as a part of an image. */

constexpr int32_t placeholder = -1;

/** @brief The weights of a package. Only the scale is optional. */

enum WeightId {
	weight_key,
	weight_value,
	weight_norm_key,
	weight_norm_query,
	weight_norm_conv,
	weight_conv,
	weight_table,
	weight_scale,
	weight_count
};

/** @brief State of one sequence. Prepare it with PleStage::reset(). */

struct SequenceState {
	std::vector<int32_t> previous;	/* Hashed tokens, nearest first; -1 before the start. */
	std::vector<float> history;	/* Convolution inputs, [history, hidden * streams]. */
	int64_t position;		/* Position of the next token. */
	uint32_t layer;
};

/** @brief Output tensors of the graph. */

struct PleTensors {
	ggml_tensor *output;	/* [hidden, streams, tokens] */
	ggml_tensor *history;	/* [history, hidden * streams] */
};

/**
 * @brief The PLE module, applied to the residual streams before the block itself.
 *
 * The package stays mapped until close(): it must not be truncated or modified
 * meanwhile. Only the table rows that a run selects are read.
 */

class PleStage
{
	gguf_context *meta;
	ggml_context *descriptors;
	void *mapping;
	size_t mapping_size;
	ggml_tensor *weights[weight_count];
	uint64_t multipliers[max_ngram];
	uint32_t offsets[max_heads];
	uint32_t vocab_sizes[max_heads];
	int32_t eos;
	int32_t image;
	float eps;
	float scale;

	int load_hash(void);
	int load_metadata(void);
	int bind(uint64_t file_size);
	int check_rows(const std::vector<int32_t> &selected) const;
	int check(const std::vector<int32_t> &tokens, const SequenceState &state) const;
	int compute(ggml_context *ctx, const std::vector<int32_t> &selected,
		    const std::vector<float> &x, SequenceState *state,
		    std::vector<float> *out) const;
	ggml_tensor *build_norm(ggml_context *ctx, ggml_tensor *x, WeightId weight) const;
	ggml_tensor *build_gated(ggml_context *ctx, ggml_tensor *rows, ggml_tensor *x) const;

public:
	int64_t hidden;
	int64_t streams;
	int64_t ngram;
	int64_t heads;
	int64_t head_dim;
	int64_t kernel;
	uint32_t layer;

	/**
	 * @brief Maps a PLE weight package and checks it, except the values of the table.
	 *
	 * @param self   Zeroed object; call close() even on failure.
	 * @param path   GGUF package.
	 * @param layer  Block that the package must hold, from 0.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if the package is truncated or holds another block, or if
	 *                       the metadata, a shape or a type is not supported.
	 * @exception OSError if the package cannot be opened or mapped.
	 */

	static int create(PleStage *self, const char *path, uint32_t layer = 1);

	/** @brief Unmaps the package and releases the memory owned by GGML. */

	void close(void);

	/** @brief Gives the number of past positions that the convolution reads. */

	int64_t history(void) const;

	/** @brief Gives the token that hides the ones before it from the hash. */

	int32_t eos_token(void) const;

	/** @brief Starts a new sequence at position 0. */

	void reset(SequenceState *state) const;

	/**
	 * @brief Computes the table rows of tokens that follow a sequence, without reading them.
	 *
	 * @param tokens    Token ids, or placeholder.
	 * @param state     State before the first token. It is not modified.
	 * @param selected  Receives the row indices, [heads, tokens].
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a token or the state is invalid.
	 */

	int rows(const std::vector<int32_t> &tokens, const SequenceState &state,
		 std::vector<int32_t> *selected) const;

	/**
	 * @brief Adds the operations of the module to a caller's graph.
	 *
	 * @param rows     Row indices, I32 [heads * tokens].
	 * @param x        Residual streams, [hidden, streams, tokens].
	 * @param history  Convolution history, [history, hidden * streams].
	 */

	PleTensors build(ggml_context *ctx, ggml_tensor *rows, ggml_tensor *x,
			 ggml_tensor *history) const;

	/**
	 * @brief Runs the module on consecutive tokens of one sequence.
	 *
	 * The state and the output change only if the whole run succeeds.
	 *
	 * @param tokens    1 to max_tokens token ids, or placeholder.
	 * @param position  Position of the first token: the one that the state expects.
	 * @param x         Residual streams, [hidden, streams, tokens].
	 * @param state     State of the sequence.
	 * @param out       Receives the new streams, with the same dimensions.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if an input, the state, a selected row or a result is invalid.
	 * @exception RuntimeError if GGML fails.
	 */

	int run(const std::vector<int32_t> &tokens, int64_t position, const std::vector<float> &x,
		SequenceState *state, std::vector<float> *out) const;
};

}

#endif
