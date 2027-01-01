/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Qwen4exp full attention of one block, dense or restricted by the QSA indexer. */

#ifndef SNR_FULL_ATTN_H
#define SNR_FULL_ATTN_H

#include <common/sp_core.h>
#include <server/snr/weight_shards.h>

#include <ggml.h>
#include <ggml-backend.h>
#include <gguf.h>

#include <string>
#include <array>
#include <vector>

namespace snr::attention {

/* The dimensions of the reference model. A smaller model is only a fixture. */

constexpr int64_t max_hidden = 2048;
constexpr int64_t max_heads = 16;
constexpr int64_t max_head_dim = 256;
constexpr int64_t max_index_heads = 16;
constexpr int64_t max_index_dim = 128;
constexpr int64_t max_budget = 2048;
constexpr int64_t max_ratio = 16;

/* Limits of this implementation, not of the model. */

constexpr int64_t max_tokens = 512;
constexpr int64_t max_positions = 1048576;

/** @brief The weights of the block. The index ones are required even without QSA. */

enum WeightId {
	weight_q,
	weight_k,
	weight_v,
	weight_out,
	weight_q_norm,
	weight_k_norm,
	weight_index_q,
	weight_index_k,
	weight_index_q_norm,
	weight_index_k_norm,
	weight_count
};

/**
 * @brief Cache of one sequence in one block, owned by the caller.
 *
 * The rows are written in place, one per token, in the order of the positions 0, 1,
 * 2... Only the rows before tokens belong to the sequence, so a failed run leaves it
 * unchanged without a copy of the cache. The next rows are always zero.
 */

class Sequence
{
	ggml_context *ctx = NULL;
	ggml_backend_buffer_t buffer = NULL;

	/* The stage that opened the sequence: the others refuse it. */

	const class Stage *owner = NULL;

	/* FP16, as the default cache of the reference. The last two exist only with QSA. */

	ggml_tensor *keys = NULL;
	ggml_tensor *values = NULL;
	ggml_tensor *raw = NULL;
	ggml_tensor *pooled = NULL;

	friend class Stage;

public:
	/** @brief Tokens in the sequence, which is also the position of the next one. */

	int64_t tokens = 0;

	/** @brief Largest number of tokens. */

	int64_t capacity = 0;

	Sequence(void) = default;
	Sequence(const Sequence &) = delete;
	Sequence &operator=(const Sequence &) = delete;

	/** @brief Releases the cache. Stage::open() can then start another sequence. */

	void close(void);
};

/** @brief Exact FP16 rows of a full-attention sequence at a token boundary. */
struct Snapshot {
	int64_t tokens = 0;
	std::array<std::vector<uint8_t>, 4> rows;
};

/**
 * @brief What the QSA indexer computed in one run, for the validation tools only.
 *
 * It says which earlier tokens matter to each token: do not log it for private data.
 */

struct Selection {
	/** @brief Position of the first token of the run, and number of tokens. */

	int64_t first = 0;
	int64_t tokens = 0;

	/** @brief Cells and pools in a row, padding included. */

	int64_t cells = 0;
	int64_t slots = 0;

	/** @brief One row of slots scores per token. A pool that the token cannot see has -inf. */

	std::vector<float> scores;

	/** @brief One row of cells per token: 1 if the token attends to the cell, or 0. */

	std::vector<uint8_t> kept;
};

/** @brief The token mixer of a full-attention block. */

class Stage
{
	/** @brief The rows of one run in the cache, and the sizes of its graph. */

	struct Span {
		int64_t first;
		int64_t tokens;
		int64_t cells;
		int64_t old_pools;
		int64_t pools;
		int64_t slots;
	};

	/** @brief The input tensors of a graph. Those the graph does not need are NULL. */

	struct Inputs {
		ggml_tensor *rows;
		ggml_tensor *positions;
		ggml_tensor *mask;
		ggml_tensor *blocks;
		ggml_tensor *tail;
		ggml_tensor *pool_positions;
	};

	ggml_backend_t backend;
	ggml_context *ctx;
	ggml_backend_buffer_t buffer;
	ggml_tensor *weights[weight_count];

	int read_dimensions(const gguf_context *meta);
	int read_rope(const gguf_context *meta);
	int read_ratio(const gguf_context *meta);
	int read_metadata(const gguf_context *meta);
	int load(const WeightShards &shards);

	Span span(const Sequence &sequence, int64_t tokens) const;
	Inputs inputs(ggml_context *run, const Span &span) const;
	void set_inputs(const Inputs &in, const Span &span, const std::vector<float> &rows) const;
	ggml_tensor *rope(ggml_context *run, ggml_tensor *rows, ggml_tensor *positions) const;
	void pool(ggml_context *run, ggml_cgraph *graph, const Sequence &sequence, const Span &span,
		  const Inputs &in) const;
	ggml_tensor *select(ggml_context *run, ggml_cgraph *graph, const Sequence &sequence,
			    const Span &span, const Inputs &in, ggml_tensor **score) const;
	ggml_tensor *attend(ggml_context *run, ggml_cgraph *graph, const Sequence &sequence,
			    const Span &span, const Inputs &in, ggml_tensor *mask) const;
	int execute(ggml_cgraph *graph) const;
	int check(const std::vector<float> &rows, const Sequence &sequence) const;
	int check_cache(const Sequence &sequence, const Span &span) const;
	void wipe(const Sequence &sequence, const Span &span) const;
	int compute(ggml_context *run, const std::vector<float> &rows, const Sequence &sequence,
		    const Span &span, std::vector<float> *out, Selection *selection) const;

public:
	uint32_t layer;
	int64_t hidden;
	int64_t heads;
	int64_t kv_heads;
	int64_t head_dim;

	/** @brief Context length of the model, an upper limit of the positions. */

	int64_t context;

	/** @brief Leading dimensions of a head that the RoPE rotates. */

	int64_t rotary;
	int32_t sections[GGML_MROPE_SECTIONS];
	float freq_base;
	float eps;

	int64_t index_heads;
	int64_t index_dim;

	/** @brief Tokens that the indexer selects, besides the incomplete last pool. */

	int64_t budget;

	/** @brief Tokens in a pool, or 0 if the block has dense attention, without QSA. */

	int64_t ratio;

	/**
	 * @brief Loads the weights of the block from the ordered GGUF shards.
	 *
	 * @param self     Zeroed object; call close() even on failure. Do not move it while a
	 *                 sequence is open.
	 * @param backend  Backend that holds the weights and the caches; it must outlive them.
	 * @param paths    All the shards, in order.
	 * @param layer    Main block to load, from 0. It must be a full-attention block.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if the model has no such full-attention block, or if the
	 *                       metadata, a shape or a type is not supported.
	 * @exception OSError if a shard cannot be read.
	 * @exception RuntimeError if GGML cannot allocate the weights.
	 */

	static int create(Stage *self, ggml_backend_t backend, const std::vector<std::string> &paths,
			  uint32_t layer);

	/** @brief Releases the memory owned by GGML, not the backend. */

	void close(void);

	/**
	 * @brief Starts an empty sequence and allocates its whole cache.
	 *
	 * @param sequence  A new or closed sequence; call its close() even on failure.
	 * @param capacity  Largest number of tokens, at most max_positions and the context
	 *                  length of the model.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if the capacity is invalid or the sequence is already open.
	 * @exception RuntimeError if GGML cannot allocate the cache.
	 */

	int open(Sequence *sequence, int64_t capacity) const;

	/** @brief Grow a live cache without changing its valid rows. */
	int grow(Sequence *sequence, int64_t capacity) const;

	/** @brief Number of bytes needed to save the valid rows of an open sequence. */
	size_t snapshot_bytes(const Sequence &sequence) const;

	/** @brief Drop speculative rows without copying the accepted prefix. */
	int truncate(Sequence *sequence, int64_t position) const;
	/** @brief Copies only valid rows, including completed QSA pools. */
	int save(const Sequence &sequence, Snapshot *snapshot) const;
	/** @brief Restores exact rows and clears all padding and discarded suffix rows. */
	int restore(Sequence *sequence, const Snapshot &snapshot) const;

	/**
	 * @brief Runs the token mixer on the next text tokens and advances the sequence.
	 *
	 * @param rows       Mixed block input, native FP32 rows of hidden values.
	 * @param sequence   Sequence opened by this stage; unchanged on failure.
	 * @param out        Receives one row of hidden values per token; do not use it on failure.
	 * @param selection  Receives the QSA selection, or NULL. The graph is the same in both cases;
	 *                   do not use it on failure.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a size or a value is invalid, the sequence is full, or a
	 *                       selection is requested from a dense block.
	 * @exception RuntimeError if the backend lacks an operation or fails.
	 */

	int run(const std::vector<float> &rows, Sequence *sequence, std::vector<float> *out,
		Selection *selection = NULL) const;
};

}

#endif
