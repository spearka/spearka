/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Synthetic token sequence of the PLE validation, compiled into both sides and never sent. */

#ifndef SNR_PLE_FIXTURE_H
#define SNR_PLE_FIXTURE_H

#include <cstddef>
#include <cstdint>

namespace snr::ple_fixture {

/* Both programs check it against qwen4exp.ple.eos_token_id, since it cuts the n-grams. */

constexpr int32_t eos = 248044;

/*
 * The first trigram comes twice: same table rows, but another convolution history.
 * Then an EOS cuts the window at each distance, alone and doubled. The convolution
 * reads 9 past tokens, so the positions from 9 on use its whole history.
 */

constexpr int32_t tokens[] = {
	1000, 248319, 17, 1000, 248319, 17, eos, 42,
	43, 44, eos, eos, 0, 99, 120000, 42
};

constexpr size_t count = sizeof(tokens) / sizeof(tokens[0]);

}

#endif
