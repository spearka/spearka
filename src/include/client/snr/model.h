/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * The local half of the first Qwen4exp blocks: hyper-connections and PLE here, attention and MoE
 * on the worker of an SNBK connection.
 */

#ifndef SNR_MODEL_H
#define SNR_MODEL_H

#include <client/snr/hc.h>
#include <client/snr/ple.h>
#include <common/snr/block.h>
#include <server/snr/linear_attn.h>
#include <server/snr/moe.h>

#include <vector>

namespace snr::block {

constexpr size_t streams = 4;
constexpr size_t residual_values = hidden * streams;

/* The PLE belongs to block 1: it runs between blocks 0 and 1. */

constexpr uint32_t ple_layer = 1;

/*
 * The worker reads about 1 GB of weights per block before it answers the hello. If it
 * stops, the stream ends and the client does not wait.
 */

constexpr unsigned setup_seconds = 1800;

/** @brief The measured steps of a block. The two cuts include the network and the worker. */

enum Step {
	STEP_ATTN_PRE,
	STEP_ATTENTION,
	STEP_ATTN_POST,
	STEP_FFN_PRE,
	STEP_MOE,
	STEP_FFN_POST,
	STEP_COUNT
};

/** @brief The local packages, those of the blocks in block order. */

struct Packages {
	std::vector<const char *> hc;
	const char *ple = NULL;		/* Required from two blocks on. */
	const char *local_block = NULL; /* Optional local block 0 weights. */
	bool vectorized_prefill = false; /* Batched local stages when placed on CUDA. */
	bool grouped = false; /* Only block 0 has local HC in SNBK v8. */
	int hc_device = -1; /* Optional CUDA device for HC pre-mixers. */
};

/** @brief Gives a monotonic time in milliseconds. */

double now_ms(void);

/**
 * @brief Keeps the standard output for the frames: anything else goes to stderr.
 * @return The descriptor of the frames, or -1 with pending OSError.
 */

int claim_stdout(void);

/** @brief Gives the name of a worker backend. */

const char *backend_name(uint32_t backend);

/**
 * @brief Opens the exchange and checks that the worker runs on the expected backend.
 *
 * No activation is sent before this check.
 *
 * @param expected  "cpu", "cuda", or NULL for the CPU.
 * @param backend   Receives the backend that the worker announces.
 * @return 0, or -1 with pending error.
 * @exception ValueError if the name is invalid, or if the worker announces the other backend.
 * @exception OSError if the transport fails.
 */

int hello_backend(BlockClient *client, const char *expected, uint32_t *backend);

/** @brief The local half of one block, with the duration of each step. */

class BlockRunner
{
	hc::HyperConnection attn = {};
	hc::HyperConnection ffn = {};
	std::vector<double> timings[STEP_COUNT];
	double batch_elapsed[STEP_COUNT] = {};
	uint32_t layer = 0;

public:
	/**
	 * @brief Loads both hyper-connection modules. Call close() even on failure.
	 *
	 * @param index  Block that the package must hold, from 0.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the package does not match the protocol.
	 * @exception OSError if the package cannot be opened.
	 */

	int create(const char *package, uint32_t index);

	/** @brief Places the two pre-mixers on a shared device. */
	int place(ggml_backend_t backend, size_t *remaining);
	void unplace(void);

	/** @brief Releases the weights. */

	void close(void);

	/** @brief Makes the residual streams of an input row. @return 0, or -1 with pending error. */

	int init(const std::vector<float> &row, std::vector<float> *initial) const;

	/**
	 * @brief Runs one token through the block.
	 *
	 * @param client    Connection; its worker keeps the recurrent state.
	 * @param position  Position of the token, from 0.
	 * @param initial   Residual streams before the block.
	 * @param last      Receives those after the block, stream after stream.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a value or an answer is invalid.
	 * @exception RuntimeError if GGML fails.
	 * @exception OSError if the transport fails.
	 */

	int run(BlockClient *client, uint32_t position, const std::vector<float> &initial,
		std::vector<float> *last);

	/** @brief Runs consecutive residuals through one block over SNBK version 4. */

	int run_local(linear::RecurrentStage &mixer, linear::RecurrentState *state, moe::Stage &mixture,
		const std::vector<float> &initial, std::vector<float> *last);
	int run_local_batch(linear::RecurrentStage &mixer, linear::RecurrentState *state,
			    moe::Stage &mixture, const std::vector<std::vector<float>> &initial,
			    std::vector<std::vector<float>> *last);
	int run_batch(BlockClient *client, uint32_t position, const std::vector<std::vector<float>> &initial,
		      std::vector<std::vector<float>> *last);

	/** @brief Prints the durations of the steps, each name after a prefix. */

	void report(const char *prefix);

	/** @brief Accumulates timings for batches only, without any activation values. */

	void batch_totals(double totals[STEP_COUNT]) const;
};

/** @brief Local block and PLE state at a speculative rollback boundary. */
struct TrialState {
	linear::RecurrentState local;
	ple::SequenceState history;
};

/**
 * @brief The local work of one sequence: block 0, then the PLE and the next blocks.
 *
 * Only the PLE reads the tokens, here. The history of the sequence advances once a token has gone
 * through all the blocks. The worker has no such rollback: after an error, the connection and the
 * sequence cannot go on.
 */

class ModelRunner
{
	BlockRunner blocks[main_blocks];
	ggml_backend_t hc_backend = NULL;
	ggml_backend_t local_cpu = NULL;
	const char *local_path = NULL;
	bool vectorized_prefill = false;
	linear::RecurrentStage local_mixer = {};
	linear::RecurrentState local_state = {};
	moe::Stage local_mixture = {};
	uint32_t count = 0;
	uint32_t local_count = 0;
	ple::PleStage memory = {};
	ple::SequenceState history = {};
	std::vector<double> init_times;
	std::vector<double> ple_times;
	std::vector<double> row_times;
	std::vector<double> batch_times;
	size_t batch_positions = 0;
	double batch_init_ms = 0;
	double batch_ple_ms = 0;

public:
	/**
	 * @brief Loads the packages and starts the sequence. Call close() even on failure.
	 * @param packages  1 to main_blocks blocks, with a PLE package if there are two or more.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a package does not match the protocol or its place.
	 * @exception OSError if a package cannot be opened.
	 */

	int create(const Packages &packages);

	/** @brief Places HC pre-mixers after loading the CPU weights. */
	int place_hc(int device);
	int place_local();
	void unplace_local();
	int save_local(linear::RecurrentState *snapshot) const;

	/** @brief Drops all HC device copies without losing the CPU weights. */
	void unplace_hc(void);

	/** @brief Releases the weights. */

	void close(void);

	/** @brief Gives the token that cuts the n-grams, or -1 without a PLE. */

	int32_t ple_eos(void) const;

	/**
	 * @brief Runs the next token and appends the residual streams after the last block.
	 *
	 * @param position  Position of the token, from 0.
	 * @param token     Its id, for the PLE. It is not used with a single block, and never sent.
	 * @param row       Its embedding, hidden values.
	 * @param residual  Receives residual_values more values, stream after stream.
	 * @return 0, or -1 with pending error. The errors are those of BlockRunner::run().
	 */

	int run(BlockClient *client, uint32_t position, int32_t token, const std::vector<float> &row,
		std::vector<float> *residual);

	/** @brief Runs a bounded, consecutive batch. The PLE remains local and ordered. */

	int run_batch(BlockClient *client, uint32_t position, const std::vector<int32_t> &tokens,
		      const std::vector<std::vector<float>> &rows,
		      std::vector<std::vector<float>> *residuals, TrialState *trial = nullptr, bool all = true);

	/** @brief Local PLE history, kept entirely on the client. */
	const ple::SequenceState &sequence() const { return history; }
	/** @brief Restores a previously saved local PLE history, or the empty state. */
	void restore(const ple::SequenceState *state, const linear::RecurrentState *local = nullptr);

	/** @brief Prints the durations of the steps. */

	void report(void);
};

}

#endif
