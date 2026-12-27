/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* The selected GGUF weights of the first Qwen4 shared expert. */

#ifndef SNR_GGUF_FFN_H
#define SNR_GGUF_FFN_H

#include <common/sp_core.h>

#include <string>
#include <vector>

namespace snr::ffn {

/** @brief One quantized matrix, owned by the calling stack frame. */

struct Weight {
	const char *name;
	int64_t input;
	int64_t output;
	std::vector<unsigned char> bytes;
};

/** @brief The three matrices of the shared expert. */

struct Weights {
	Weight gate;
	Weight up;
	Weight down;
};

/** @brief Reads only the selected first-block matrices from ordered GGUF shards. */

class GgufFfn
{
public:
	/**
	 * @brief Loads and checks the model identity, shard order and matrix bounds.
	 *
	 * @param paths  Ordered GGUF shards.
	 * @param weights  Destination on success; do not use it on failure.
	 * @return 0 on success, -1 on failure.
	 * @exception ValueError if the GGUF contract is not satisfied.
	 * @exception OSError if a shard cannot be opened or read.
	 */

	static int load(const std::vector<std::string> &paths, Weights *weights);
};

}

#endif
