/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Client-side Qwen4exp output head: residual streams of the last block to logits. */

#ifndef SNR_HEAD_H
#define SNR_HEAD_H

#include <client/snr/projection.h>
#include <common/sp_core.h>

#include <ggml.h>
#include <gguf.h>

#include <vector>

namespace snr::head {

/* The dimensions of the reference model. A smaller package is only a fixture. */

constexpr int64_t max_hidden = 2048;
constexpr int64_t max_streams = 4;
constexpr int64_t max_rank = 256;
constexpr int64_t max_vocabulary = 1024 * 1024;
constexpr int max_threads = 8;

/** @brief One GGUF file mapped read-only, with its descriptors. */

struct Package {
	gguf_context *meta;
	ggml_context *descriptors;
	void *mapping;
	size_t size;
};

/** @brief Results of the graph: the mean stream and its projection on the vocabulary. */

struct HeadTensors {
	ggml_tensor *mixed;
	ggml_tensor *logits;
};

/**
 * @brief Final hyper-connection mixer and output projection.
 *
 * The mixer is the output norm: the model has no other one. The projection is output.weight, or
 * the token embedding if the model ties them. The weights stay in the mapped files, and all the
 * operations run on the CPU, unless place() copies the projection to a device.
 */

class OutputHead
{
	Package package;
	Package embedding;
	ggml_tensor *gamma;
	ggml_tensor *down;
	ggml_tensor *up;
	ggml_tensor *projection;
	CudaProjection device;
	float eps;

	int load_metadata(void);
	int bind(void);
	int bind_embedding(const char *path);

public:
	int64_t hidden;
	int64_t streams;
	int64_t rank;
	int64_t vocabulary;
	bool tied;

	/**
	 * @brief Maps and checks the weights.
	 *
	 * All the weights are read once, the projection included.
	 *
	 * @param self       Zeroed object; call close() even on failure.
	 * @param path       Head package written by snr-hc-export --head.
	 * @param embedding  Client package of the same model, which holds the token embedding:
	 *                   required if the head package says that the output is tied, and refused
	 *                   otherwise. NULL for none.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a package is not the expected one, or a weight is not supported.
	 * @exception OSError if a file cannot be opened or mapped.
	 */

	static int create(OutputHead *self, const char *path, const char *embedding);

	/**
	 * @brief Selects where run() computes the projection. Call it once, after create().
	 *
	 * On a CUDA device, run() still computes the mean stream on the CPU, with the same operations.
	 * The logits then differ slightly from those of the CPU. An error never selects the CPU.
	 *
	 * @param placement  The CPU, which changes nothing, or a device.
	 * @return 0 on success, -1 with pending error.
	 * @exception RuntimeError, MemoryError as CudaProjection::create().
	 */

	int place(const Placement &placement);

	/** @brief Drops the device projection while keeping the CPU package. */
	void unplace(void);

	/** @brief Gives the size of the device buffer, 0 if the projection runs on the CPU. */

	size_t device_bytes(void) const;

	/** @brief Releases the device, the mappings and the memory owned by GGML. */

	void close(void);

	/** @brief Gives the type of the projection weights. */

	ggml_type projection_type(void) const;

	/** @brief Adds the reference operations for streams [hidden, streams, tokens]. */

	HeadTensors build(ggml_context *ctx, ggml_tensor *x) const;

	/**
	 * @brief Computes the logits of one row, alone as the reference decodes it.
	 *
	 * @param x        Residual streams of one token, hidden * streams values.
	 * @param threads  CPU threads, 1 to max_threads.
	 * @param mixed    Receives the hidden values given to the projection, or NULL.
	 * @param logits   Receives one value for each vocabulary entry.
	 * @return 0 on success, -1 with pending error; the results are then unchanged.
	 * @exception ValueError if an argument is invalid, or a value is not finite.
	 * @exception RuntimeError if GGML fails.
	 */

	int run(const std::vector<float> &x, int threads, std::vector<float> *mixed,
		std::vector<float> *logits) const;
};

}

#endif
