/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Scalar check of the QSA selection. Only the reading of the weights uses GGML. */

#include <server/snr/block_roster.h>
#include <server/snr/selection_oracle.h>

#include <ggml-cpu.h>

#include <algorithm>
#include <bit>

namespace snr::attention {

/* Largest relative error of a rounding to FP16, and half of its smallest step. */

constexpr double fp16_unit = 0x1p-11;
constexpr double fp16_tiny = 0x1p-25;

/*
 * The first-order bound covers the two FP16 roundings of a key. It is doubled for the FP32
 * arithmetic of GGML: products, norms and rotation angles, all well below one FP16 rounding.
 */

constexpr double bound_factor = 2.0;

/** @brief Copies an FP32 or BF16 weight. @exception ValueError if it has another type. */

static int oracle_decode(const ggml_tensor *tensor, std::vector<float> *values)
{
	std::vector<uint16_t> halves;

	values->resize(static_cast<size_t>(ggml_nelements(tensor)));
	if (tensor->type == GGML_TYPE_F32) {
		ggml_backend_tensor_get(tensor, values->data(), 0, ggml_nbytes(tensor));
		return 0;
	}
	if (tensor->type != GGML_TYPE_BF16)
		return SP_RAISE_INT(&ValueError, "the scalar check does not decode this type: %s",
				    tensor->name);

	/* A BF16 value is the upper half of an FP32 one. */

	halves.resize(values->size());
	ggml_backend_tensor_get(tensor, halves.data(), 0, ggml_nbytes(tensor));
	std::transform(halves.begin(), halves.end(), values->begin(), [](uint16_t half) {
		return std::bit_cast<float>(static_cast<uint32_t>(half) << 16);
	});

	return 0;
}

/** @brief Reads and decodes the four weights. See create(). */

int SelectionOracle::read(const std::vector<std::string> &paths, uint32_t layer)
{
	const std::vector<WeightSpec> specs = {
		{BlockRoster::name(layer, "indexer.q_proj.weight"), hidden, dim * heads, true},
		{BlockRoster::name(layer, "indexer.k_proj.weight"), hidden, dim, true},
		{BlockRoster::name(layer, "indexer.q_norm.weight"), dim, 1, false},
		{BlockRoster::name(layer, "indexer.k_norm.weight"), dim, 1, false}
	};
	std::vector<float> *const values[] = {&weight_q, &weight_k, &weight_q_norm, &weight_k_norm};
	ggml_tensor *tensors[4] = {};
	ggml_context *ctx = NULL;
	ggml_backend_buffer_t buffer = NULL;
	ggml_backend_t backend;
	WeightShards shards = {};
	size_t i;
	int rc;

	backend = ggml_backend_cpu_init();
	if (!backend)
		return SP_RAISE_INT(&RuntimeError, "cannot start the CPU backend");

	rc = WeightShards::open(&shards, paths);
	if (!rc)
		rc = shards.load(specs, backend, &ctx, &buffer, tensors);
	for (i = 0; !rc && i < specs.size(); i++)
		rc = oracle_decode(tensors[i], values[i]);

	shards.close();
	if (buffer)
		ggml_backend_buffer_free(buffer);
	if (ctx)
		ggml_free(ctx);
	ggml_backend_free(backend);

	return rc;
}

int SelectionOracle::create(SelectionOracle *self, const Stage &stage,
			    const std::vector<std::string> &paths)
{
	if (!stage.ratio)
		return SP_RAISE_INT(&ValueError, "a dense block has no QSA selection");

	self->hidden = stage.hidden;
	self->heads = stage.index_heads;
	self->dim = stage.index_dim;
	self->rotary = stage.rotary;
	self->ratio = stage.ratio;
	self->budget = stage.budget;
	self->eps = stage.eps;
	self->freq_base = stage.freq_base;

	return self->read(paths, stage.layer);
}

/** @brief Multiplies a row by some rows of a matrix. */

static void oracle_project(const float *matrix, const float *row, int64_t input, int64_t output,
			   double *out)
{
	int64_t r, i;

	for (r = 0; r < output; r++) {
		double sum = 0;

		for (i = 0; i < input; i++)
			sum += static_cast<double>(matrix[r * input + i]) * row[i];
		out[r] = sum;
	}
}

/** @brief Gives the divisor of the RMS norm. */

static double oracle_rms(const double *row, int64_t size, double eps)
{
	double square = 0;
	int64_t i;

	for (i = 0; i < size; i++)
		square += row[i] * row[i];

	return std::sqrt(square / static_cast<double>(size) + eps);
}

/** @brief Rotates the first dimensions: dimension i pairs with i + rotary / 2. */

void SelectionOracle::rotate(double *row, int64_t position) const
{
	const int64_t half = rotary / 2;
	int64_t i;

	for (i = 0; i < half; i++) {
		const double angle = static_cast<double>(position) *
				     std::pow(freq_base, -2.0 * static_cast<double>(i) /
							 static_cast<double>(rotary));
		const double a = row[i], b = row[i + half];

		row[i] = a * std::cos(angle) - b * std::sin(angle);
		row[i + half] = a * std::sin(angle) + b * std::cos(angle);
	}
}

/** @brief Gives the error bounds of a rotated row from those of the row. */

void SelectionOracle::rotate_error(double *row, int64_t position) const
{
	const int64_t half = rotary / 2;
	int64_t i;

	for (i = 0; i < half; i++) {
		const double angle = static_cast<double>(position) *
				     std::pow(freq_base, -2.0 * static_cast<double>(i) /
							 static_cast<double>(rotary));
		const double c = std::fabs(std::cos(angle)), s = std::fabs(std::sin(angle));
		const double a = row[i], b = row[i + half];

		row[i] = a * c + b * s;
		row[i + half] = a * s + b * c;
	}
}

/** @brief Adds the query of the next token. */

void SelectionOracle::add_query(const float *row)
{
	std::vector<double> query(static_cast<size_t>(dim));
	int64_t h, i;

	for (h = 0; h < heads; h++) {
		double scale;

		oracle_project(weight_q.data() + h * dim * hidden, row, hidden, dim, query.data());
		scale = oracle_rms(query.data(), dim, eps);
		for (i = 0; i < dim; i++)
			query[static_cast<size_t>(i)] *= weight_q_norm[static_cast<size_t>(i)] / scale;
		rotate(query.data(), tokens);
		queries.insert(queries.end(), query.begin(), query.end());
	}
}

/** @brief Adds the key of the next pool, whose tokens are all known, and its error bound. */

void SelectionOracle::add_pool(void)
{
	const int64_t first = static_cast<int64_t>(keys.size()) / dim * ratio;
	std::vector<double> key(static_cast<size_t>(dim)), error(static_cast<size_t>(dim));
	double scale, drift;
	int64_t t, i;

	for (t = first; t < first + ratio; t++) {
		for (i = 0; i < dim; i++) {
			const double value = raw[static_cast<size_t>(t * dim + i)];

			key[static_cast<size_t>(i)] += value / static_cast<double>(ratio);
			error[static_cast<size_t>(i)] += (std::fabs(value) * fp16_unit + fp16_tiny) /
							 static_cast<double>(ratio);
		}
	}

	/* The rounding of the raw keys also changes the divisor of the norm. */

	scale = oracle_rms(key.data(), dim, eps);
	drift = oracle_rms(error.data(), dim, 0) / scale;
	for (i = 0; i < dim; i++) {
		const double weight = weight_k_norm[static_cast<size_t>(i)] / scale;
		double &value = key[static_cast<size_t>(i)];

		value *= weight;
		error[static_cast<size_t>(i)] = error[static_cast<size_t>(i)] * std::fabs(weight) +
						std::fabs(value) * drift;
	}
	rotate(key.data(), first);
	rotate_error(error.data(), first);

	/* The pooled key is rounded again in its own cache. */

	for (i = 0; i < dim; i++)
		error[static_cast<size_t>(i)] += std::fabs(key[static_cast<size_t>(i)]) * fp16_unit +
						 fp16_tiny;

	keys.insert(keys.end(), key.begin(), key.end());
	errors.insert(errors.end(), error.begin(), error.end());
}

int SelectionOracle::add(const std::vector<float> &rows)
{
	const size_t width = static_cast<size_t>(hidden);
	std::vector<double> key(static_cast<size_t>(dim));
	size_t at;

	if (!width || rows.empty() || rows.size() % width)
		return SP_RAISE_INT(&ValueError, "the scalar check needs complete rows");
	for (float value : rows)
		if (!std::isfinite(value) || (std::bit_cast<uint32_t>(value) & 0xffff))
			return SP_RAISE_INT(&ValueError, "the scalar check needs rows exact in BF16");

	for (at = 0; at < rows.size(); at += width) {
		oracle_project(weight_k.data(), rows.data() + at, hidden, dim, key.data());
		raw.insert(raw.end(), key.begin(), key.end());
		add_query(rows.data() + at);
		tokens++;
		if (tokens % ratio == 0)
			add_pool();
	}

	return 0;
}

/** @brief Gives the score of a pool for a token, and the largest error that GGML may make. */

double SelectionOracle::score(int64_t token, int64_t pool, double *bound) const
{
	const double *query = queries.data() + token * heads * dim;
	const double *key = keys.data() + pool * dim, *error = errors.data() + pool * dim;
	const double scale = std::sqrt(static_cast<double>(dim));
	double sum = 0, slack = 0;
	int64_t h, i;

	for (h = 0; h < heads; h++, query += dim) {
		double dot = 0;

		for (i = 0; i < dim; i++) {
			dot += query[i] * key[i];
			slack += std::fabs(query[i]) * error[i];
		}
		sum += std::fmax(dot, 0.0);
	}
	*bound = bound_factor * slack / scale;

	return sum / scale;
}

/** @brief Compares the scores of one token. @exception ValueError if one is wrong. */

int SelectionOracle::check_scores(const Selection &selection, int64_t row,
				  std::vector<double> *scores, std::vector<double> *bounds,
				  SelectionReport *report) const
{
	const int64_t token = selection.first + row, pools = (token + 1) / ratio;
	const float *got = selection.scores.data() + row * selection.slots;
	int64_t p;

	for (p = 0; p < selection.slots; p++) {
		double want, bound, error;

		if (p >= pools) {
			if (got[p] != -INFINITY)
				return SP_RAISE_INT(&ValueError, "token %lld sees the later pool %lld",
						    static_cast<long long>(token),
						    static_cast<long long>(p));
			continue;
		}

		want = score(token, p, &bound);
		error = std::fabs(got[p] - want);

		/* The negated test also refuses a NaN. */

		if (!(error <= bound))
			return SP_RAISE_INT(&ValueError, "wrong score of pool %lld for token %lld",
					    static_cast<long long>(p), static_cast<long long>(token));

		scores->push_back(want);
		bounds->push_back(bound);
		report->worst_error = std::fmax(report->worst_error, error);
		if (error > 0)
			report->worst_ratio = std::fmax(report->worst_ratio, error / bound);
	}

	return 0;
}

/** @brief Reads the pools in the mask of one token. @exception ValueError if a cell is wrong. */

int SelectionOracle::check_cells(const Selection &selection, int64_t row,
				 std::vector<bool> *chosen) const
{
	const int64_t token = selection.first + row, pools = (token + 1) / ratio;
	const uint8_t *cells = selection.kept.data() + row * selection.cells;
	int64_t p, c;

	for (p = 0; p < pools; p++) {
		const int64_t kept = std::count(cells + p * ratio, cells + (p + 1) * ratio, 1);

		if (kept && kept != ratio)
			return SP_RAISE_INT(&ValueError, "token %lld keeps a part of pool %lld",
					    static_cast<long long>(token), static_cast<long long>(p));
		chosen->push_back(kept != 0);
	}
	for (c = pools * ratio; c < selection.cells; c++)
		if (cells[c] != (c <= token))
			return SP_RAISE_INT(&ValueError, "wrong mask of token %lld after its last pool",
					    static_cast<long long>(token));

	return 0;
}

/** @brief Checks one token completely and counts it. @exception ValueError if it is wrong. */

int SelectionOracle::check_choice(const Selection &selection, int64_t row,
				  SelectionReport *report) const
{
	const int64_t token = selection.first + row;
	const float *got = selection.scores.data() + row * selection.slots;
	double lowest = INFINITY, highest = -INFINITY;
	double lowest_sure = INFINITY, highest_sure = -INFINITY;
	float lowest_got = INFINITY, highest_got = -INFINITY;
	std::vector<double> scores, bounds;
	std::vector<bool> chosen;
	int64_t selected;
	size_t p;

	if (check_scores(selection, row, &scores, &bounds, report) < 0 ||
	    check_cells(selection, row, &chosen) < 0)
		return -1;

	selected = std::count(chosen.begin(), chosen.end(), true);
	if (selected != std::min(static_cast<int64_t>(chosen.size()), budget / ratio))
		return SP_RAISE_INT(&ValueError, "token %lld selects %lld pools",
				    static_cast<long long>(token), static_cast<long long>(selected));

	for (p = 0; p < chosen.size(); p++) {
		if (chosen[p]) {
			lowest_got = std::fmin(lowest_got, got[p]);
			lowest = std::fmin(lowest, scores[p]);
			lowest_sure = std::fmin(lowest_sure, scores[p] - bounds[p]);
		} else {
			highest_got = std::fmax(highest_got, got[p]);
			highest = std::fmax(highest, scores[p]);
			highest_sure = std::fmax(highest_sure, scores[p] + bounds[p]);
		}
	}

	/* Equal scores leave the choice open, as in the reference. */

	if (lowest_got < highest_got)
		return SP_RAISE_INT(&ValueError, "token %lld rejects a better pool",
				    static_cast<long long>(token));

	report->tokens++;
	report->selected += selected;
	report->rejected += static_cast<int64_t>(chosen.size()) - selected;
	if (selected < static_cast<int64_t>(chosen.size())) {
		report->pruned++;
		report->decided += lowest_sure > highest_sure;
		report->margin = std::fmin(report->margin, lowest - highest);
	}

	return 0;
}

int SelectionOracle::check(const Selection &selection, SelectionReport *report) const
{
	const int64_t end = selection.first + selection.tokens;
	int64_t row;

	if (selection.first < 0 || selection.tokens < 1 || end > tokens || selection.cells < end ||
	    selection.slots < end / ratio ||
	    selection.scores.size() != static_cast<size_t>(selection.tokens * selection.slots) ||
	    selection.kept.size() != static_cast<size_t>(selection.tokens * selection.cells))
		return SP_RAISE_INT(&ValueError, "inconsistent selection sizes");

	for (row = 0; row < selection.tokens; row++)
		if (check_choice(selection, row, report) < 0)
			return -1;

	return 0;
}

}
