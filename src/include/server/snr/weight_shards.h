/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Strict access to selected weights of an ordered set of GGUF shards. */

#ifndef SNR_WEIGHT_SHARDS_H
#define SNR_WEIGHT_SHARDS_H

#include <common/sp_core.h>

#include <ggml.h>
#include <ggml-backend.h>
#include <gguf.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace snr {

/** @brief A required weight: its full name and its exact dimensions. */

struct WeightSpec {
	std::string name;
	int64_t input;
	int64_t output;

	/** @brief A matrix is FP32, BF16 or Q8_0. Any other weight is FP32. */

	bool matrix;
};

/** @brief The opened shards of a model. Only their headers are read until load(). */

class WeightShards
{
	/** @brief One opened shard. */

	struct Shard {
		FILE *file;
		uint64_t size;
		gguf_context *meta;
		ggml_context *ctx;
	};

	/** @brief Position of a weight in the shards. */

	struct Place {
		const Shard *shard;
		uint64_t offset;
		ggml_type type;
	};

	std::vector<Shard> shards;

	int add(const char *path);
	int check_split(void) const;
	int locate(const WeightSpec &spec, Place *place) const;
	static int read(const Place &place, ggml_tensor *tensor);

public:
	/**
	 * @brief Opens all the shards and checks that they form one complete split.
	 *
	 * @param self   Zeroed object; call close() even on failure.
	 * @param paths  All the shards, in order. A single file may be unsplit.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a shard is invalid, missing, reordered or inconsistent.
	 * @exception OSError if a shard cannot be opened.
	 */

	static int open(WeightShards *self, const std::vector<std::string> &paths);

	/** @brief Closes the files. The loaded weights do not depend on them. */

	void close(void);

	/** @brief Gives the metadata of the first shard, which describes the model. */

	const gguf_context *metadata(void) const;

	/** @brief Tells whether any shard holds a tensor. */

	bool holds(const std::string &name) const;

	/** @brief Gives the type and dimensions of a tensor, without data, or NULL if it is absent. */

	const ggml_tensor *find(const std::string &name) const;

	/**
	 * @brief Sums the sizes of the tensors whose name starts with a prefix, without padding.
	 * @return The sum, or UINT64_MAX if it does not fit.
	 */

	uint64_t bytes(const std::string &prefix) const;

	/**
	 * @brief Checks all the weights, then allocates them and reads their bytes.
	 *
	 * The caller owns the context and the buffer, and releases them even on failure.
	 *
	 * @param specs    The weights to load.
	 * @param backend  Backend that holds the weights.
	 * @param ctx      Receives the context of the tensors.
	 * @param buffer   Receives their memory.
	 * @param tensors  Receives one tensor per weight, in the order of specs.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a weight is missing, duplicate, incompatible, truncated
	 *                       or not finite.
	 * @exception OSError if a weight cannot be read.
	 * @exception RuntimeError if GGML cannot allocate the weights.
	 */

	int load(const std::vector<WeightSpec> &specs, ggml_backend_t backend, ggml_context **ctx,
		 ggml_backend_buffer_t *buffer, ggml_tensor **tensors) const;
};

}

#endif
