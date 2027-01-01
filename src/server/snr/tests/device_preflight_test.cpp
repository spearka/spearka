/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Checks the preflight of a CUDA worker with fixed device answers: no GPU, no CUDA, no model. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <server/snr/device_preflight.h>

#include <cstdio>

using snr::block::BlockPlan;
using snr::block::DevicePreflight;
using snr::block::DeviceProbe;
using snr::block::Mode;

using snr::block::chain_version;
using snr::block::device_block_padding;
using snr::block::device_margin;
using snr::block::device_max_blocks;
using snr::block::device_pool;
using snr::block::main_blocks;
using snr::block::mebibyte;
using snr::block::prefix_version;
using snr::block::working_memory;

/* Sizes of the 40 blocks of the REDS model, and free memory once measured on its device. */

constexpr uint64_t model_weights = 35840709120;
constexpr uint64_t model_states = 73400320;
constexpr uint64_t measured_free = 7683 * mebibyte;
constexpr uint64_t device_size = 96 * 1024 * mebibyte;

static int failures;

/** @brief Counts and prints a failed condition. */

static void check(bool ok, const char *what)
{
	if (!ok) {
		failures++;
		fprintf(stderr, "FAIL %s%s%s\n", what, sp_err() ? ": " : "", sp_err_format());
	}
	sp_err_clear();
}

/** @brief Checks that a call failed with the given pending error, then clears it. */

static void check_rejected(int rc, const struct sp_exc_type *type, const char *what)
{
	check(rc == -1 && sp_err_is(type), what);
}

/** @brief Devices with fixed answers. It counts the readings of the memory. */

class FakeProbe final : public DeviceProbe
{
public:
	unsigned devices = 1;
	bool own_memory = true;
	uint64_t available = measured_free;
	uint64_t total = device_size;
	unsigned readings = 0;

	unsigned count(void) override
	{
		return devices;
	}

	bool dedicated(unsigned) override
	{
		return own_memory;
	}

	void memory(unsigned, uint64_t *available_bytes, uint64_t *total_bytes) override
	{
		readings++;
		*available_bytes = available;
		*total_bytes = total;
	}
};

/** @brief Gives a plan of linear blocks. The kinds do not change the sums. */

static BlockPlan make_plan(uint32_t blocks, uint64_t weights, uint64_t states)
{
	BlockPlan plan;

	plan.full.assign(blocks, false);
	plan.weights = weights;
	plan.states = states;

	return plan;
}

/** @brief Checks the explicit limit, the number of blocks and the unified memory. */

static void test_options(void)
{
	uint32_t blocks;

	check(!DevicePreflight::check_options({}, 1, NULL), "version 1");
	for (blocks = 1; blocks <= device_max_blocks; blocks++) {
		check(!DevicePreflight::check_options({chain_version, blocks}, 1, NULL), "version 2");
		check(!DevicePreflight::check_options({prefix_version, blocks, 16}, 1, NULL), "version 3");
	}

	check_rejected(DevicePreflight::check_options({}, 0, NULL), &ValueError, "no limit");
	check_rejected(DevicePreflight::check_options({prefix_version, device_max_blocks + 1, 16}, 1, NULL),
		       &ValueError, "one block too many");
	check_rejected(DevicePreflight::check_options({prefix_version, main_blocks, 16}, 1, NULL),
		       &ValueError, "all the blocks");
	check(!DevicePreflight::check_options({snr::block::checkpoint_version, main_blocks, 8192}, 40000, NULL),
	      "SNBK v5 permits all 40 blocks with explicit memory limit");
	check_rejected(DevicePreflight::check_options({snr::block::checkpoint_version, main_blocks + 1, 8192}, 40000, NULL),
		       &ValueError, "SNBK v5 refuses blocks beyond the model");
	check_rejected(DevicePreflight::check_options({snr::block::checkpoint_version, main_blocks, 8192}, 0, NULL),
		       &ValueError, "SNBK v5 needs explicit memory limit");

	for (const char *value : {"", "0"})
		check(!DevicePreflight::check_options({}, 1, value), "unified memory off");
	for (const char *value : {"1", "-1", " 1", "2", "01", "on"})
		check_rejected(DevicePreflight::check_options({}, 1, value), &ValueError,
			       "unified memory on");
}

/** @brief Checks the sum, the limit at its exact value, and the overflows. */

static void test_plan(void)
{
	const uint64_t fixed = working_memory + device_pool + 2 * device_block_padding;
	uint64_t needed = 0, sum;

	check(!DevicePreflight::check_plan(make_plan(2, 3 * mebibyte, mebibyte), fixed / mebibyte + 4,
					   &needed), "a plan equal to the limit");
	check(needed == fixed + 4 * mebibyte, "the sum of the plan");
	check_rejected(DevicePreflight::check_plan(make_plan(2, 3 * mebibyte, mebibyte),
						   fixed / mebibyte + 3, &needed),
		       &MemoryError, "a plan 1 MiB over the limit");
	check_rejected(DevicePreflight::check_plan(make_plan(2, 3 * mebibyte + 1, mebibyte),
						   fixed / mebibyte + 4, &needed),
		       &MemoryError, "a plan 1 byte over the limit");

	check_rejected(DevicePreflight::check_plan(make_plan(1, UINT64_MAX, 0), UINT64_MAX, &needed),
		       &OverflowError, "an overflow of the weights");
	check_rejected(DevicePreflight::check_plan(make_plan(1, UINT64_MAX / 2, UINT64_MAX / 2 + 1),
						   UINT64_MAX, &needed),
		       &OverflowError, "an overflow of the states");

	sum = UINT64_MAX - 1;
	check(!BlockPlan::add(&sum, 1) && sum == UINT64_MAX, "the largest sum");
	check_rejected(BlockPlan::add(&sum, 1), &OverflowError, "a sum over 64 bits");
	check(BlockPlan::round_up(0) == 0 && BlockPlan::round_up(1) == 1 &&
	      BlockPlan::round_up(mebibyte) == 1 && BlockPlan::round_up(mebibyte + 1) == 2 &&
	      BlockPlan::round_up(UINT64_MAX) == UINT64_MAX / mebibyte + 1, "the rounding to MiB");
}

/** @brief Checks the devices that are refused before their memory is read, or because of it. */

static void test_device(void)
{
	const uint64_t needed = 100 * mebibyte;
	FakeProbe probe;

	probe.devices = 0;
	check_rejected(DevicePreflight::check_device(&probe, 0, needed), &RuntimeError, "no device");
	probe.devices = 2;
	check_rejected(DevicePreflight::check_device(&probe, 2, needed), &RuntimeError,
		       "a device out of range");
	probe.own_memory = false;
	check_rejected(DevicePreflight::check_device(&probe, 1, needed), &RuntimeError,
		       "a device on the memory of the host");
	check(!probe.readings, "the memory of a refused device was read");

	probe.own_memory = true;
	probe.available = 0;
	probe.total = 0;
	check_rejected(DevicePreflight::check_device(&probe, 1, needed), &RuntimeError,
		       "an unreadable memory");
	probe.available = 2;
	probe.total = 1;
	check_rejected(DevicePreflight::check_device(&probe, 1, needed), &RuntimeError,
		       "more free memory than memory");

	probe.total = device_size;
	probe.available = needed + device_margin;
	check(!DevicePreflight::check_device(&probe, 1, needed), "exactly enough memory");
	probe.available--;
	check_rejected(DevicePreflight::check_device(&probe, 1, needed), &MemoryError, "1 byte missing");
	probe.available = device_margin - 1;
	check_rejected(DevicePreflight::check_device(&probe, 1, 0), &MemoryError, "less than the margin");
	probe.available = device_size;
	check_rejected(DevicePreflight::check_device(&probe, 1, UINT64_MAX), &MemoryError,
		       "the largest need");
}

/** @brief Checks an average prefix of 4 blocks, then the 40 blocks, on the measured memory. */

static void test_measured(void)
{
	FakeProbe probe;
	uint64_t needed = 0;

	check(!DevicePreflight::check_plan(make_plan(4, model_weights / 10, model_states / 10), 4500,
					   &needed), "4 average blocks under 4500 MiB");
	check(!DevicePreflight::check_device(&probe, 0, needed), "4 average blocks on the device");

	check(!DevicePreflight::check_plan(make_plan(main_blocks, model_weights, model_states), 40000,
					   &needed), "40 blocks under 40000 MiB");
	check_rejected(DevicePreflight::check_device(&probe, 0, needed), &MemoryError,
		       "40 blocks on the device");
}

SP_PROGRAM int main(void)
{
	sp_init();

	test_options();
	test_plan();
	test_device();
	test_measured();

	fprintf(stderr, "SNR device preflight: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
