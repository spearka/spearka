/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* The local half of the first Qwen4exp blocks, one token at a time over an SNBK connection. */

#include <client/snr/model.h>

#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <string>
#include <utility>

namespace snr::block {

typedef std::vector<float> floats;

static const char *const step_names[STEP_COUNT] = {
	"hc_attn_pre", "attention_cut", "hc_attn_post", "hc_ffn_pre", "moe_cut", "hc_ffn_post"
};

double now_ms(void)
{
	const std::chrono::duration<double, std::milli> time =
		std::chrono::steady_clock::now().time_since_epoch();

	return time.count();
}

int claim_stdout(void)
{
	const int out = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);

	if (out < 0)
		return SP_RAISE_INT(&OSError, "cannot duplicate the standard output");
	if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
		close(out);
		return SP_RAISE_INT(&OSError, "cannot redirect the standard output");
	}

	return out;
}

const char *backend_name(uint32_t backend)
{
	return backend == backend_cuda ? "cuda" : "cpu";
}

int hello_backend(BlockClient *client, const char *expected, uint32_t *backend)
{
	if (!expected)
		expected = backend_name(backend_cpu);
	if (strcmp(expected, backend_name(backend_cpu)) && strcmp(expected, backend_name(backend_cuda)))
		return SP_RAISE_INT(&ValueError, "the worker backend is cpu or cuda");

	if (client->hello(setup_seconds, backend) < 0)
		return -1;
	if (strcmp(expected, backend_name(*backend)))
		return SP_RAISE_INT(&ValueError, "the worker runs on %s, but %s was requested",
				    backend_name(*backend), expected);

	return 0;
}

/** @brief Records the time since the mark and moves the mark. */

static void block_lap(std::vector<double> *timings, double *mark)
{
	const double now = now_ms();

	timings->push_back(now - *mark);
	*mark = now;
}

/** @brief Prints the median, the 95th percentile and the sum of a step, and sorts its values. */

static void block_report(const char *prefix, const char *name, std::vector<double> *values)
{
	const size_t count = values->size();
	double total = 0;

	if (!count)
		return;
	for (double value : *values)
		total += value;

	std::sort(values->begin(), values->end());
	fprintf(stderr, "SNBK step=%s%s p50_ms=%.6g p95_ms=%.6g total_ms=%.6g\n", prefix, name,
		(*values)[count / 2], (*values)[(95 * count + 99) / 100 - 1], total);
}

int BlockRunner::create(const char *package, uint32_t index)
{
	layer = index;
	if (hc::HyperConnection::create(&attn, package, "attn", layer) < 0 ||
	    hc::HyperConnection::create(&ffn, package, "ffn", layer) < 0)
		return -1;

	if (attn.hidden != static_cast<int64_t>(hidden) ||
	    attn.streams != static_cast<int64_t>(streams))
		return SP_RAISE_INT(&ValueError, "SNBK needs an HC package of 4 streams of %u values",
				    hidden);

	return 0;
}

void BlockRunner::close(void)
{
	attn.close();
	ffn.close();
}

int BlockRunner::init(const floats &row, floats *initial) const
{
	return attn.init(row, initial);
}

int BlockRunner::run(BlockClient *client, uint32_t position, const floats &initial, floats *last)
{
	floats middle, mixed, inject, result;
	double mark = now_ms();

	if (attn.pre(initial, &mixed, &inject) < 0)
		return -1;
	block_lap(&timings[STEP_ATTN_PRE], &mark);

	if (client->exchange(attention_op, layer, position, mixed, &result) < 0)
		return -1;
	block_lap(&timings[STEP_ATTENTION], &mark);

	if (attn.post(initial, result, inject, &middle) < 0)
		return -1;
	block_lap(&timings[STEP_ATTN_POST], &mark);

	if (ffn.pre(middle, &mixed, &inject) < 0)
		return -1;
	block_lap(&timings[STEP_FFN_PRE], &mark);

	if (client->exchange(moe_op, layer, position, mixed, &result) < 0)
		return -1;
	block_lap(&timings[STEP_MOE], &mark);

	if (ffn.post(middle, result, inject, last) < 0)
		return -1;
	block_lap(&timings[STEP_FFN_POST], &mark);

	return 0;
}

void BlockRunner::report(const char *prefix)
{
	size_t step;

	for (step = 0; step < STEP_COUNT; step++)
		block_report(prefix, step_names[step], &timings[step]);
}

int ModelRunner::create(const Packages &packages)
{
	uint32_t layer;

	if (packages.hc.empty() || packages.hc.size() > main_blocks ||
	    (packages.hc.size() > ple_layer) != (packages.ple != NULL))
		return SP_RAISE_INT(&ValueError, "SNBK needs 1 to %u HC packages, and a PLE package from "
				    "two on", main_blocks);

	count = static_cast<uint32_t>(packages.hc.size());
	for (layer = 0; layer < count; layer++)
		if (blocks[layer].create(packages.hc[layer], layer) < 0)
			return -1;
	if (count <= ple_layer)
		return 0;

	if (ple::PleStage::create(&memory, packages.ple, ple_layer) < 0)
		return -1;
	if (memory.hidden != static_cast<int64_t>(hidden) ||
	    memory.streams != static_cast<int64_t>(streams))
		return SP_RAISE_INT(&ValueError, "SNBK needs a PLE package of 4 streams of %u values",
				    hidden);

	memory.reset(&history);

	return 0;
}

void ModelRunner::close(void)
{
	for (BlockRunner &block : blocks)
		block.close();
	memory.close();
}

int32_t ModelRunner::ple_eos(void) const
{
	return count > ple_layer ? memory.eos_token() : -1;
}

int ModelRunner::run(BlockClient *client, uint32_t position, int32_t token, const floats &row,
		     floats *residual)
{
	ple::SequenceState advanced = history;
	floats current, next;
	double mark = now_ms();
	double start = mark;
	uint32_t layer;

	if (blocks[0].init(row, &current) < 0)
		return -1;
	block_lap(&init_times, &mark);

	for (layer = 0; layer < count; layer++) {
		if (layer == ple_layer) {
			mark = now_ms();
			if (memory.run({token}, position, current, &advanced, &next) < 0)
				return -1;
			block_lap(&ple_times, &mark);
			current.swap(next);
		}

		if (blocks[layer].run(client, position, current, &next) < 0)
			return -1;
		current.swap(next);
	}

	if (current.size() != residual_values)
		return SP_RAISE_INT(&ValueError, "unexpected residual size");

	history = std::move(advanced);
	residual->insert(residual->end(), current.begin(), current.end());
	block_lap(&row_times, &start);

	return 0;
}

void ModelRunner::report(void)
{
	uint32_t layer;

	block_report("", "hc_init", &init_times);
	blocks[0].report("");
	if (count > ple_layer)
		block_report("", "ple", &ple_times);
	for (layer = 1; layer < count; layer++)
		blocks[layer].report(("block" + std::to_string(layer) + "_").c_str());
	block_report("", "row_end_to_end", &row_times);
}

}
