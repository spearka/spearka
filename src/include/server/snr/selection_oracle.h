/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Scalar check of the QSA selection, for the validation tools and tests only. */

#ifndef SNR_SELECTION_ORACLE_H
#define SNR_SELECTION_ORACLE_H

#include <server/snr/full_attn.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace snr::attention {

/** @brief What the checks covered. Several checks add up in one report. */

struct SelectionReport {
	/** @brief Tokens checked, and those that reject at least one pool. */

	int64_t tokens = 0;
	int64_t pruned = 0;

	/**
	 * @brief Pruned tokens whose set of pools is the only possible one.
	 *
	 * For the others, the scores are equal or too close for the FP16 cache.
	 */

	int64_t decided = 0;

	/** @brief Pools selected and rejected, summed over the tokens. */

	int64_t selected = 0;
	int64_t rejected = 0;

	/** @brief Largest error of a score, and largest ratio to its bound, at most 1. */

	double worst_error = 0;
	double worst_ratio = 0;

	/** @brief Smallest scalar gap between a selected pool and a rejected one. */

	double margin = INFINITY;
};

/**
 * @brief Recomputes the index scores in double precision and checks a Selection.
 *
 * It shares the GGUF reader and the metadata with the stage, but no GGML operation. The
 * formulas come from the same reading of qwen4exp.cpp: it is not a run of the original model.
 */

class SelectionOracle
{
	int64_t hidden = 0;
	int64_t heads = 0;
	int64_t dim = 0;
	int64_t rotary = 0;
	int64_t ratio = 0;
	int64_t budget = 0;
	double eps = 0;
	double freq_base = 0;

	std::vector<float> weight_q;
	std::vector<float> weight_k;
	std::vector<float> weight_q_norm;
	std::vector<float> weight_k_norm;

	/* For each token: the raw key, and the normed and rotated query of each head. */

	std::vector<double> raw;
	std::vector<double> queries;

	/* For each complete pool: the pooled key, and a bound of the error of its FP16 cache. */

	std::vector<double> keys;
	std::vector<double> errors;

	int read(const std::vector<std::string> &paths, uint32_t layer);
	void rotate(double *row, int64_t position) const;
	void rotate_error(double *row, int64_t position) const;
	void add_query(const float *row);
	void add_pool(void);
	double score(int64_t token, int64_t pool, double *bound) const;
	int check_scores(const Selection &selection, int64_t row, std::vector<double> *scores,
			 std::vector<double> *bounds, SelectionReport *report) const;
	int check_cells(const Selection &selection, int64_t row, std::vector<bool> *chosen) const;
	int check_choice(const Selection &selection, int64_t row, SelectionReport *report) const;

public:
	/** @brief Tokens added so far. */

	int64_t tokens = 0;

	/**
	 * @brief Reads the four index weights of a block.
	 *
	 * @param self   New object.
	 * @param stage  Loaded stage with QSA, which gives the block and its metadata.
	 * @param paths  All the shards of the same model, in order.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if the block has no QSA, or a weight is refused or in Q8_0.
	 * @exception OSError if a shard cannot be read.
	 * @exception RuntimeError if GGML cannot allocate the weights.
	 */

	static int create(SelectionOracle *self, const Stage &stage,
			  const std::vector<std::string> &paths);

	/**
	 * @brief Adds the next input rows of the sequence.
	 *
	 * The values must be exact in BF16: GGML rounds the input of a BF16 product, which this
	 * code does not reproduce.
	 *
	 * @return 0 on success, -1 with pending ValueError.
	 */

	int add(const std::vector<float> &rows);

	/**
	 * @brief Checks the selection of one run on tokens already added.
	 *
	 * For each token: the scores are the scalar ones, within a bound that follows from the
	 * FP16 cache; the later pools are hidden; the mask holds exactly the allowed number of
	 * whole pools, then the incomplete one; no rejected pool has a better score than a
	 * selected one.
	 *
	 * @param report  Updated with the counts of this run.
	 * @return 0 if the selection is right, -1 with pending ValueError.
	 */

	int check(const Selection &selection, SelectionReport *report) const;
};

}

#endif
