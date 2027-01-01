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

/** @brief Wide frames are negotiated without widening existing protocol versions. */
static void vector_capacity()
{
	constexpr uint32_t v = vector_prefill_version;
	constexpr uint32_t cap = max_persistent_context;
	constexpr uint32_t wide = max_vector_batch_rows;
	check(batch_capacity(v) == 512 && batch_capacity(local_first_version) == 128,
	      "wide frame is negotiated");
	check(BlockProtocol::check_mode({v, main_blocks, cap}) == 0, "v11 context");
	check(BlockProtocol::check_mode({v, main_blocks - 1, cap}) < 0, "v11 needs 40 blocks");
	Session s({v, main_blocks, cap});
	check(!s.accept({hello_op, 0, 1, v}), "v11 hello");
	check(!s.accept({prefill_op, wide * grouped_row_size, 2, v, 1, 0}), "v11 compact batch");
	Header reply = {prefill_op | response_bit, grouped_row_size, 2, v, 1, 0};
	uint8_t frame[chain_header_size];
	Header parsed;
	BlockProtocol::pack(reply, frame);
	check(!BlockProtocol::parse(frame, &parsed, v) && parsed.size == grouped_row_size,
	      "one residual row in compact response");
	reply.size *= 2;
	BlockProtocol::pack(reply, frame);
	check(BlockProtocol::parse(frame, &parsed, v) < 0, "reject excess response rows");
	check(BlockProtocol::body_size(prefill_op, local_first_version) < 0,
	      "v9 refuses compact request");
	check(!s.accept({checkpoint_op, 0, 3, v, 1, wide}), "v11 checkpoint");
	check(!s.accept({grouped_op, wide * grouped_row_size, 4, v, 1, wide}), "v11 continuation");
	check(!s.accept({restore_op, 0, 5, v, 1, wide}), "v11 restore");
	check(!s.accept({prefill_op, wide * grouped_row_size, 6, v, 1, wide}), "v11 resume");
	check(s.accept({grouped_op, (wide + 1) * grouped_row_size, 7, v, 1, wide * 2}) < 0,
	      "v11 rejects larger frame");
	Session old({local_first_version, main_blocks, cap});
	check(!old.accept({hello_op, 0, 1, local_first_version}), "v9 hello");
	check(old.accept({grouped_op, wide * grouped_row_size, 2, local_first_version, 1, 0}) < 0,
	      "v9 rejects v11 frame");
}

/** @brief Exercise the full address space and invalidate a discarded branch. */
SP_PROGRAM int main(void)
{
	sp_init();
	vector_capacity();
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
