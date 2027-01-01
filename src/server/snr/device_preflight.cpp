/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* What a CUDA block worker checks before it allocates anything. It needs no CUDA itself. */

#include <server/snr/device_preflight.h>

#include <cstdio>
#include <cstring>

namespace snr::block {

/** @brief Refuses unbounded or unified-memory execution before probing the device. */

int DevicePreflight::check_options(const Mode &mode, uint64_t limit, const char *unified)
{
	if (!limit)
		return SP_RAISE_INT(&ValueError, "the cuda backend needs an explicit --memory-limit");
	/* SNBK v5 uses the full model plan and bounded checkpoint slots. */
	const uint32_t maximum = checkpointed_version(mode.version) ? main_blocks : device_max_blocks;

	if (mode.blocks > maximum)
		return SP_RAISE_INT(&ValueError, "the cuda backend runs at most %u blocks for this protocol, not %u",
				    maximum, mode.blocks);

	/*
	 * Managed memory can move to the host, and GGML then reports the free memory of the host.
	 * GGML parses the variable with atoi(): this refuses every value that enables it, and more.
	 */

	if (unified && *unified && strcmp(unified, "0"))
		return SP_RAISE_INT(&ValueError, "unset GGML_CUDA_ENABLE_UNIFIED_MEMORY: the worker needs "
				    "device memory only");

	return 0;
}

/** @brief Accumulates the explicitly accounted allocations before enforcing the limit. */

int DevicePreflight::check_plan(const BlockPlan &plan, uint64_t limit, uint64_t *needed)
{
	uint64_t sum = working_memory + device_pool + plan.full.size() * device_block_padding;

	if (BlockPlan::add(&sum, plan.weights) < 0 || BlockPlan::add(&sum, plan.states) < 0)
		return -1;
	*needed = sum;

	if (BlockPlan::round_up(sum) > limit)
		return SP_RAISE_INT(&MemoryError, "the blocks need %llu MiB on the device, over the limit "
				    "of %llu MiB", static_cast<unsigned long long>(BlockPlan::round_up(sum)),
				    static_cast<unsigned long long>(limit));

	return 0;
}

/** @brief Checks dedicated memory and leaves the configured margin for other processes. */

int DevicePreflight::check_device(DeviceProbe *probe, unsigned device, uint64_t needed)
{
	const unsigned count = probe->count();
	uint64_t available = 0, total = 0;

	if (device >= count)
		return SP_RAISE_INT(&RuntimeError, "no CUDA device %u: %u found", device, count);
	if (!probe->dedicated(device))
		return SP_RAISE_INT(&RuntimeError, "the CUDA device %u has no memory of its own", device);

	probe->memory(device, &available, &total);
	if (!total || available > total)
		return SP_RAISE_INT(&RuntimeError, "cannot read the memory of the CUDA device %u", device);

	fprintf(stderr, "SNBK device=%u needed_bytes=%llu margin_bytes=%llu free_bytes=%llu "
		"device_bytes=%llu\n", device, static_cast<unsigned long long>(needed),
		static_cast<unsigned long long>(device_margin),
		static_cast<unsigned long long>(available), static_cast<unsigned long long>(total));

	if (available < device_margin || needed > available - device_margin)
		return SP_RAISE_INT(&MemoryError, "the blocks need %llu MiB and a margin of %llu MiB, but the "
				    "CUDA device %u has %llu MiB free",
				    static_cast<unsigned long long>(BlockPlan::round_up(needed)),
				    static_cast<unsigned long long>(device_margin / mebibyte), device,
				    static_cast<unsigned long long>(available / mebibyte));

	return 0;
}

}
