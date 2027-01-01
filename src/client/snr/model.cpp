/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* The local half of the first Qwen4exp blocks, one token at a time over an SNBK connection. */

#include <client/snr/model.h>

#include <fcntl.h>
#include <ggml-cpu.h>
#include <cstdlib>
#ifdef SNR_HC_CUDA
#include <ggml-cuda.h>
#endif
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
	if (strcmp(expected, "auto") && strcmp(expected, backend_name(backend_cpu)) && strcmp(expected, backend_name(backend_cuda)))
		return SP_RAISE_INT(&ValueError, "the worker backend is cpu, cuda or auto");

	if (client->hello(setup_seconds, backend) < 0)
		return -1;
	if (strcmp(expected, "auto") && strcmp(expected, backend_name(*backend)))
		return SP_RAISE_INT(&ValueError, "the worker runs on %s, but %s was requested",
				    backend_name(*backend), expected);

	if (!strcmp(expected, "auto"))
		fprintf(stderr, "SNR worker auto selected %s\n", backend_name(*backend));
	return 0;
}

/** @brief Records the time since the mark and moves the mark. */

static void block_lap(std::vector<double> *timings, double *mark)
{
	const double now = now_ms();

	timings->push_back(now - *mark);
	*mark = now;
}

/** @brief Accumulates the duration since the preceding mark. */
static void batch_lap(double *elapsed, double *mark)
{
	const double now = now_ms();
	*elapsed += now - *mark;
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

int BlockRunner::place(ggml_backend_t backend, size_t *remaining)
{
	return attn.place(backend, remaining) < 0 || ffn.place(backend, remaining) < 0 ? -1 : 0;
}

void BlockRunner::unplace(void)
{
	attn.unplace();
	ffn.unplace();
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

int BlockRunner::run_batch(BlockClient *client, uint32_t position,
			   const std::vector<floats> &initial, std::vector<floats> *last)
{
	const size_t n = initial.size();
	std::vector<floats> middle(n), mixed(n), inject(n), result;
	double mark = now_ms();

	for (size_t i = 0; i < n; i++)
		if (attn.pre(initial[i], &mixed[i], &inject[i]) < 0)
			return -1;
	batch_lap(&batch_elapsed[STEP_ATTN_PRE], &mark);
	if (client->exchange_rows(attention_op, layer, position, mixed, &result) < 0)
		return -1;
	batch_lap(&batch_elapsed[STEP_ATTENTION], &mark);
	for (size_t i = 0; i < n; i++) {
		if (attn.post(initial[i], result[i], inject[i], &middle[i]) < 0)
			return -1;
		batch_lap(&batch_elapsed[STEP_ATTN_POST], &mark);
		if (ffn.pre(middle[i], &mixed[i], &inject[i]) < 0)
			return -1;
		batch_lap(&batch_elapsed[STEP_FFN_PRE], &mark);
	}
	if (client->exchange_rows(moe_op, layer, position, mixed, &result) < 0)
		return -1;
	batch_lap(&batch_elapsed[STEP_MOE], &mark);
	last->assign(n, {});
	for (size_t i = 0; i < n; i++)
		if (ffn.post(middle[i], result[i], inject[i], &(*last)[i]) < 0)
			return -1;
	batch_lap(&batch_elapsed[STEP_FFN_POST], &mark);

	return 0;
}

void BlockRunner::report(const char *prefix)
{
	size_t step;

	for (step = 0; step < STEP_COUNT; step++)
		block_report(prefix, step_names[step], &timings[step]);
}

void BlockRunner::batch_totals(double totals[STEP_COUNT]) const
{
	for (size_t i = 0; i < STEP_COUNT; i++)
		totals[i] += batch_elapsed[i];
}

int BlockRunner::run_local(linear::RecurrentStage &mixer, linear::RecurrentState *state,
			   moe::Stage &mixture, const floats &initial, floats *last)
{
	floats mixed, inject, result, middle;
	if (attn.pre(initial, &mixed, &inject) < 0 ||
	    mixer.run(mixed, state, &result) < 0 ||
	    attn.post(initial, result, inject, &middle) < 0 ||
	    ffn.pre(middle, &mixed, &inject) < 0 ||
	    mixture.run_output(mixed, &result) < 0 ||
	    ffn.post(middle, result, inject, last) < 0)
		return -1;
	return 0;
}

/** @brief Evaluate local block 0 in token order with batched device graphs. */
int BlockRunner::run_local_batch(linear::RecurrentStage &mixer, linear::RecurrentState *state,
				 moe::Stage &mixture, const std::vector<floats> &initial,
				 std::vector<floats> *last)
{
	floats residual, mixed, inject, result, middle, final;
	residual.reserve(initial.size() * residual_values);
	for (const auto &row : initial)
		residual.insert(residual.end(), row.begin(), row.end());
	if (attn.pre(residual, &mixed, &inject) < 0 ||
	    mixer.run(mixed, state, &result) < 0 ||
	    attn.post(residual, result, inject, &middle) < 0 ||
	    ffn.pre(middle, &mixed, &inject) < 0 ||
	    mixture.run_output(mixed, &result) < 0 ||
	    ffn.post(middle, result, inject, &final) < 0)
		return -1;
	if (final.size() != initial.size() * residual_values)
		return SP_RAISE_INT(&RuntimeError, "invalid local batched residual output");
	last->resize(initial.size());
	for (size_t i = 0; i < initial.size(); i++)
		(*last)[i].assign(final.begin() + i * residual_values, final.begin() + (i + 1) * residual_values);
	return 0;
}

int ModelRunner::create(const Packages &packages)
{
	uint32_t layer;

	if (packages.hc.empty() || packages.hc.size() > main_blocks ||
	    (packages.hc.size() > ple_layer) != (packages.ple != NULL))
		return SP_RAISE_INT(&ValueError, "SNBK needs 1 to %u HC packages, and a PLE package from "
				    "two on", main_blocks);

	count = static_cast<uint32_t>(packages.hc.size());
	if (packages.grouped && count != main_blocks)
		return SP_RAISE_INT(&ValueError, "grouped SNR needs all 40 blocks");
	local_count = packages.grouped ? 1 : count;
	local_path = packages.local_block;
	vectorized_prefill = packages.vectorized_prefill;
	for (layer = 0; layer < local_count; layer++)
		if (blocks[layer].create(packages.hc[layer], layer) < 0)
			return -1;
	if (packages.hc_device >= 0 && place_hc(packages.hc_device) < 0)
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

int ModelRunner::place_hc(int device)
{
#ifdef SNR_HC_CUDA
	const char *unified = std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
	if (unified && *unified && strcmp(unified, "0"))
		return SP_RAISE_INT(&RuntimeError, "unset GGML_CUDA_ENABLE_UNIFIED_MEMORY for HC");
	if (device >= ggml_backend_cuda_get_device_count())
		return SP_RAISE_INT(&RuntimeError, "invalid HC CUDA device");
	hc_backend = ggml_backend_cuda_init(device);
	if (!hc_backend)
		return SP_RAISE_INT(&RuntimeError, "cannot open HC CUDA device");
	constexpr size_t budget = size_t{1024} * 1024 * 1024;
	size_t remaining = budget, available = 0, total = 0;
	ggml_backend_dev_memory(ggml_backend_get_device(hc_backend), &available, &total);
	/* Keep another GiB free for the output head and device working space. */
	if (available < 2 * budget)
		return SP_RAISE_INT(&MemoryError, "HC CUDA needs at least two GiB free");
	for (uint32_t layer = 0; layer < local_count; layer++)
		if (blocks[layer].place(hc_backend, &remaining) < 0)
			return -1;
	fprintf(stderr, "SNR HC backend=cuda device_bytes=%zu modules=%u\n", budget - remaining, local_count * 2);
	return 0;
#else
	(void) device;
	return SP_RAISE_INT(&RuntimeError, "this program was built without CUDA for HC");
#endif
}

int ModelRunner::place_local()
{
	if (!local_path)
		return 0;
	ggml_backend_t backend = hc_backend;
	if (backend) {
		size_t available = 0, total = 0;
		ggml_backend_dev_memory(ggml_backend_get_device(backend), &available, &total);
		if (available < size_t{1536} * 1024 * 1024)
			return SP_RAISE_INT(&MemoryError, "local block 0 needs 1.5 GiB free");
	} else {
		local_cpu = ggml_backend_cpu_init();
		if (!local_cpu)
			return SP_RAISE_INT(&RuntimeError, "cannot open local block CPU");
		ggml_backend_cpu_set_n_threads(local_cpu, 8);
		backend = local_cpu;
	}
	const std::vector<std::string> paths = {local_path};
	if (linear::RecurrentStage::create(&local_mixer, backend, paths, 0) < 0 ||
	    moe::Stage::create(&local_mixture, backend, paths, 0) < 0)
		return -1;
	if (hc_backend) {
		size_t budget = size_t{64} * 1024 * 1024;
		if (local_mixer.enable_device_state() < 0 ||
		    local_mixer.enable_device_graph(&budget) < 0 ||
		    local_mixture.enable_device_graph(&budget) < 0)
			return -1;
	}
	local_mixer.reset(&local_state);
	fprintf(stderr, "SNR local block 0 backend=%s\n", hc_backend ? "cuda" : "cpu");
	return 0;
}

void ModelRunner::unplace_local()
{
	local_mixture.close();
	local_mixer.close();
	if (local_cpu)
		ggml_backend_free(local_cpu);
	local_cpu = NULL;
}

int ModelRunner::save_local(linear::RecurrentState *snapshot) const
{
	return local_path ? local_mixer.save(local_state, snapshot) : 0;
}

void ModelRunner::unplace_hc(void)
{
	unplace_local();
	for (BlockRunner &block : blocks)
		block.unplace();
	if (hc_backend)
		ggml_backend_free(hc_backend);
	hc_backend = NULL;
}

void ModelRunner::close(void)
{
	unplace_hc();
	for (BlockRunner &block : blocks)
		block.close();
	memory.close();
}

int32_t ModelRunner::ple_eos(void) const
{
	return count > ple_layer ? memory.eos_token() : -1;
}

void ModelRunner::restore(const ple::SequenceState *state, const linear::RecurrentState *local)
{
	if (local_path) {
		if (local)
			local_mixer.restore(*local, &local_state);
		else
			local_mixer.reset(&local_state);
	}
	if (state)
		history = *state;
	else
		memory.reset(&history);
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

		if (layer == ple_layer && client->grouped_mode()) {
			std::vector<floats> result;
			if (client->exchange_rows(grouped_op, layer, position, {current}, &result) < 0)
				return -1;
			current.swap(result[0]);
			break;
		}
		if ((layer == 0 && local_path ? blocks[0].run_local(local_mixer, &local_state, local_mixture, current, &next) : blocks[layer].run(client, position, current, &next)) < 0)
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

int ModelRunner::run_batch(BlockClient *client, uint32_t position, const std::vector<int32_t> &tokens,
			   const std::vector<floats> &rows, std::vector<floats> *residuals, TrialState *trial, bool all)
{
	const size_t n = rows.size();
	const bool compact = client->compact_prefill() && !all && !trial;
	ple::SequenceState advanced = history;
	std::vector<floats> current(n), next;
	double start = now_ms();
	double mark = start;

	if ((trial && (!local_path || n < 2 || n > max_trial_rows)) || !n || n > max_vector_batch_rows || tokens.size() != n || position >= max_persistent_context ||
	    n > max_persistent_context - position)
		return SP_RAISE_INT(&ValueError, "invalid SNR prefill batch");

	for (size_t i = 0; i < n; i++)
		if (blocks[0].init(rows[i], &current[i]) < 0)
			return -1;

	batch_lap(&batch_init_ms, &mark);
	for (uint32_t layer = 0; layer < count; layer++) {
		if (layer == ple_layer) {
			mark = now_ms();
			next.assign(n, {});
			if (vectorized_prefill && hc_backend && !trial) {
				floats residual, result;
				residual.reserve(n * residual_values);
				for (const auto &row : current)
					residual.insert(residual.end(), row.begin(), row.end());
				if (memory.run(tokens, position, residual, &advanced, &result) < 0)
					return -1;
				if (result.size() != n * residual_values)
					return SP_RAISE_INT(&RuntimeError, "invalid batched PLE output");
				for (size_t i = 0; i < n; i++)
					next[i].assign(result.begin() + i * residual_values, result.begin() + (i + 1) * residual_values);
			} else for (size_t i = 0; i < n; i++) {
				if (memory.run({tokens[i]}, position + static_cast<uint32_t>(i),
					       current[i], &advanced, &next[i]) < 0)
					return -1;
				if (!i && trial)
					trial->history = advanced;
			}
			current.swap(next);
			batch_lap(&batch_ple_ms, &mark);
		}
		if (layer == ple_layer && client->grouped_mode()) {
			if (client->exchange_rows(trial ? trial_op : compact ? prefill_op : grouped_op, layer, position, current, &next) < 0)
				return -1;
			current.swap(next);
			break;
		}
		if (!layer && local_path && vectorized_prefill && hc_backend && !trial) {
			if (blocks[0].run_local_batch(local_mixer, &local_state, local_mixture, current, &next) < 0)
				return -1;
		} else if (!layer && local_path) {
			next.assign(n, {});
			for (size_t i = 0; i < n; i++) {
				if (blocks[0].run_local(local_mixer, &local_state, local_mixture, current[i], &next[i]) < 0)
					return -1;
				if (!i && trial && save_local(&trial->local) < 0)
					return -1;
			}
		} else if (blocks[layer].run_batch(client, position, current, &next) < 0)
			return -1;
		current.swap(next);
	}

	for (size_t i = 0; i < current.size(); i++)
		if (current[i].size() != (compact && i + 1 < current.size() ? 0 : residual_values))
			return SP_RAISE_INT(&ValueError, "unexpected residual size");

	history = std::move(advanced);
	residuals->swap(current);
	batch_positions += n;
	block_lap(&batch_times, &start);

	return 0;
}

void ModelRunner::report(void)
{
	uint32_t layer;

	block_report("", "hc_init", &init_times);
	blocks[0].report("");
	if (count > ple_layer)
		block_report("", "ple", &ple_times);
	for (layer = 1; layer < local_count; layer++)
		blocks[layer].report(("block" + std::to_string(layer) + "_").c_str());
	block_report("", "row_end_to_end", &row_times);
	if (!batch_times.empty()) {
		fprintf(stderr, "SNBK prefill_batches=%zu prefill_batch_positions=%zu\n",
			batch_times.size(), batch_positions);
		double totals[STEP_COUNT] = {};
		for (uint32_t i = 0; i < local_count; i++)
			blocks[i].batch_totals(totals);
		fprintf(stderr, "SNBK batch_phase=hc_init total_ms=%.6g\n", batch_init_ms);
		fprintf(stderr, "SNBK batch_phase=ple total_ms=%.6g\n", batch_ple_ms);
		for (size_t i = 0; i < STEP_COUNT; i++)
			fprintf(stderr, "SNBK batch_phase=%s total_ms=%.6g\n", step_names[i], totals[i]);
		block_report("", "batch_end_to_end", &batch_times);
	}
}

}
