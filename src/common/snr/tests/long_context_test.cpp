/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Control frames and position arithmetic without model weights. */

#include <common/sp_app.h>
#include <common/snr/block.h>
#include <cstdio>

using namespace snr::block;

static int failures;

static void check(bool ok, const char *what)
{
	if (!ok) {
		fprintf(stderr, "FAIL %s %s\n", what, sp_err_format());
		failures++;
	}
	sp_err_clear();
}

/** @brief Exercise the full address space and invalidate a discarded branch. */
SP_PROGRAM int main(void)
{
	sp_init();
	constexpr uint32_t v = local_first_version;
	constexpr uint32_t cap = max_persistent_context;
	constexpr uint32_t batch = 128;
	check(BlockProtocol::check_mode({v, main_blocks, cap}) == 0, "maximum context");
	check(BlockProtocol::check_mode({v, main_blocks, cap + 1}) < 0, "maximum plus one");
	check(BlockProtocol::check_mode({batch_version, main_blocks, 8193}) < 0, "legacy capacity");

	Session s({v, main_blocks, cap});
	uint64_t id = 1;
	check(!s.accept({hello_op, 0, id++, v}), "hello");
	for (uint32_t pos = 0; pos < cap; pos += batch) {
		if (pos == 4096)
			check(!s.accept({checkpoint_op, 0, id++, v, 4, pos}), "independent snapshot");
		if (pos == cap - batch)
			check(!s.accept({checkpoint_op, 0, id++, v, rolling_slot, pos}), "rolling snapshot");
		if (s.accept({grouped_op, batch * grouped_row_size, id++, v, 1, pos}) < 0) {
			check(false, "valid batch");
			return 1;
		}
	}
	Session full = s;
	check(full.accept({grouped_op, grouped_row_size, id, v, 1, cap}) < 0, "full cache");
	check(!s.accept({restore_op, 0, id++, v, rolling_slot, cap - batch}), "rolling restore");
	check(!s.accept({grouped_op, (batch - 1) * grouped_row_size, id++, v, 1, cap - batch}), "tail");
	Session over = s;
	check(over.accept({grouped_op, 2 * grouped_row_size, id, v, 1, cap - 1}) < 0, "batch overflow");
	check(!s.accept({restore_op, 0, id++, v, 4, 4096}), "change branch");
	check(s.accept({restore_op, 0, id, v, rolling_slot, cap - batch}) < 0, "stale branch");
	fprintf(stderr, "SNR long context: %d failure(s)\n", failures);
	return failures ? 1 : 0;
}
