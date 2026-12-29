/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* What a CUDA block worker checks before it allocates anything. It needs no CUDA itself. */

#ifndef SNR_DEVICE_PREFLIGHT_H
#define SNR_DEVICE_PREFLIGHT_H

#include <server/snr/block_plan.h>

#include <cstdint>

namespace snr::block {

/* Provisional: the blocks of the first runs on a shared device. The CPU has no such bound. */

constexpr uint32_t device_max_blocks = 4;

/*
 * For each block: its three buffers, each rounded up by the driver, and the padding that the
 * CUDA backend adds to each of its tensors.
 */

constexpr uint64_t device_block_padding = 16 * mebibyte;

/* The scratch pool, the cuBLAS workspace and the code of the kernels: an estimate. */

constexpr uint64_t device_pool = 512 * mebibyte;

/* Free memory that the worker leaves to the other processes of the device: a choice. */

constexpr uint64_t device_margin = 1024 * mebibyte;

/** @brief What the preflight asks the driver. A test gives fixed answers instead. */

class DeviceProbe
{
protected:
	~DeviceProbe() = default;

public:
	/** @brief Gives the number of devices. */

	virtual unsigned count(void) = 0;

	/** @brief Tells whether a device has its own memory, not that of the host. */

	virtual bool dedicated(unsigned device) = 0;

	/** @brief Reads the memory of a device, in bytes. Both are 0 if it cannot be read. */

	virtual void memory(unsigned device, uint64_t *available, uint64_t *total) = 0;
};

/**
 * @brief The checks of a CUDA worker, in the order of their declaration.
 *
 * Only the last one uses the device. None of them reserves memory: another process can still
 * take it before or during the load.
 */

class DevicePreflight
{
public:
	/**
	 * @brief Checks the options and the environment.
	 *
	 * @param mode     Blocks to run.
	 * @param limit    Limit in MiB, or 0 if none was given.
	 * @param unified  Value of GGML_CUDA_ENABLE_UNIFIED_MEMORY, or NULL. It is not changed.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if there is no limit, if there are too many blocks, or if the
	 *                       variable is neither empty nor 0.
	 */

	static int check_options(const Mode &mode, uint64_t limit, const char *unified);

	/**
	 * @brief Computes the device memory of a plan and compares it with the limit.
	 *
	 * @param plan    The blocks to load.
	 * @param limit   Limit in MiB.
	 * @param needed  Receives the bytes, without device_margin.
	 * @return 0, or -1 with pending error.
	 * @exception OverflowError if the sum does not fit in 64 bits.
	 * @exception MemoryError if it is over the limit.
	 */

	static int check_plan(const BlockPlan &plan, uint64_t limit, uint64_t *needed);

	/**
	 * @brief Checks the device and that its free memory holds the plan and device_margin.
	 *
	 * @return 0, or -1 with pending error.
	 * @exception RuntimeError if the device is absent, shares the memory of the host, or does
	 *                         not give its memory.
	 * @exception MemoryError if the free memory is too small.
	 */

	static int check_device(DeviceProbe *probe, unsigned device, uint64_t needed);
};

}

#endif
