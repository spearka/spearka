/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Compares the full-attention stage with scalar formulas that do not use GGML. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <server/snr/full_attn.h>

#include <ggml-cpu.h>

#include <stdlib.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <numeric>

using snr::attention::Sequence;
using snr::attention::Stage;

typedef std::vector<float> floats;
typedef std::vector<double> doubles;

/* All the dimensions differ, so that a swapped one changes a shape or a result. */

constexpr size_t H = 6;
constexpr size_t N = 4;
constexpr size_t NK = 2;
constexpr size_t D = 8;
constexpr size_t R = 4;
constexpr size_t NI = 3;
constexpr size_t DI = 10;

/* Pools of 3 tokens, of which the indexer selects 2. The last pool is incomplete. */

constexpr size_t RATIO = 3;
constexpr size_t BUDGET = 6;
constexpr size_t T = 17;

/* More cells and more pools than the padding of the graph. */

constexpr size_t T_LONG = 300;
constexpr size_t LARGE_BUDGET = 303;

constexpr uint32_t BLOCKS = 5;
constexpr uint32_t LAYER = 3;
constexpr uint32_t CONTEXT = 1000;

/* Large enough that a missing or misplaced epsilon changes the results. */

constexpr float EPS = 0.25f;
constexpr float BASE = 100.0f;

/*
 * Relative to the largest value. The caches are FP16, and GGML also rounds the query
 * to FP16 when it runs a few tokens.
 */

constexpr double TOLERANCE = 1e-2;

/* Smallest difference of score that the FP16 rounding of the pooled keys cannot hide. */

constexpr double MARGIN = 0.03;

static int failures;

/** @brief The weights of the block, rows stored one after the other. */

struct Weights {
	floats q;
	floats k;
	floats v;
	floats out;
	floats q_norm;
	floats k_norm;
	floats index_q;
	floats index_k;
	floats index_q_norm;
	floats index_k_norm;
};

/** @brief How a model differs from a valid one with the constants above. */

struct Fixture {
	size_t ratio = RATIO;
	size_t budget = BUDGET;
	const char *skip = NULL;	/* Weight left out, without the block prefix. */
	const char *extra = NULL;	/* Additional tensor, without the block prefix. */
	const char *transposed = NULL;	/* Weight whose dimensions are exchanged. */
	int missing = 0;		/* Tensors that the split declares but does not hold. */
	void (*edit)(gguf_context *meta) = NULL;
};

/** @brief The expected rows, and what the selection did. */

struct Reference {
	doubles output;
	double margin;	/* Smallest gap between a selected pool and a rejected one. */
	bool sparse;	/* Some token kept an old pool rather than a newer one. */
};

/** @brief Counts and prints a failed condition. */

static void check(bool ok, const char *what)
{
	if (ok)
		return;

	failures++;
	fprintf(stderr, "FAIL %s%s%s\n", what, sp_err() ? ": " : "", sp_err_format());
	sp_err_clear();
}

/** @brief Checks that a call failed with a ValueError, for the expected reason. */

static void check_rejected(int rc, const char *reason, const char *what)
{
	check(rc == -1 && sp_err_is(&ValueError) && strstr(sp_err_format(), reason), what);
	sp_err_clear();
}

/** @brief Compares a result with the reference, relatively to its largest value. */

static void check_values(const floats &got, const doubles &want, const char *what)
{
	double peak = 0, worst = 0;
	size_t i;

	if (got.size() != want.size()) {
		fprintf(stderr, "%s: got %zu values, expected %zu\n", what, got.size(), want.size());
		check(false, what);
		return;
	}

	for (double value : want)
		peak = std::fmax(peak, std::fabs(value));
	for (i = 0; i < want.size(); i++) {
		if (!std::isfinite(got[i])) {
			check(false, what);
			return;
		}
		worst = std::fmax(worst, std::fabs(got[i] - want[i]));
	}

	fprintf(stderr, "%s: max_abs=%.3g peak=%.3g\n", what, worst, peak);
	check(peak > 0 && worst <= TOLERANCE * peak, what);
}

/** @brief Gives reproducible values in [-1, 1], exact in FP32. */

static floats random_values(size_t size, uint64_t seed)
{
	uint64_t state = seed * 0x9e3779b97f4a7c15u + 1;
	floats values(size);

	for (float &value : values) {
		state = state * 6364136223846793005u + 1442695040888963407u;
		value = (static_cast<float>((state >> 40) % 257) - 128.0f) / 128.0f;
	}

	return values;
}

/** @brief Gives reproducible norm weights in [0.5, 1.5]. */

static floats random_norm(size_t size, uint64_t seed)
{
	floats values = random_values(size, seed);

	for (float &value : values)
		value = 1.0f + value / 2.0f;

	return values;
}

static Weights make_weights(uint64_t seed)
{
	Weights w;

	seed *= 100;
	w.q = random_values(H * 2 * D * N, seed + 1);
	w.k = random_values(H * D * NK, seed + 2);
	w.v = random_values(H * D * NK, seed + 3);
	w.out = random_values(D * N * H, seed + 4);
	w.q_norm = random_norm(D, seed + 5);
	w.k_norm = random_norm(D, seed + 6);
	w.index_q = random_values(H * DI * NI, seed + 7);
	w.index_k = random_values(H * DI, seed + 8);
	w.index_q_norm = random_norm(DI, seed + 9);
	w.index_k_norm = random_norm(DI, seed + 10);

	return w;
}

static floats concat(const floats &first, const floats &second)
{
	floats out = first;

	out.insert(out.end(), second.begin(), second.end());

	return out;
}

/** @brief Gives some consecutive rows of the input. */

static floats slice(const floats &x, size_t first, size_t tokens)
{
	return floats(x.data() + first * H, x.data() + (first + tokens) * H);
}

/** @brief Multiplies one input row by some rows of a matrix. */

static doubles scalar_project(const floats &matrix, const float *x, size_t first, size_t count)
{
	doubles out(count);
	size_t r, h;

	for (r = 0; r < count; r++)
		for (h = 0; h < H; h++)
			out[r] += static_cast<double>(matrix[(first + r) * H + h]) * x[h];

	return out;
}

static doubles scalar_norm(doubles row, const floats &weight)
{
	double square = 0;
	size_t i;

	for (double value : row)
		square += value * value;
	for (i = 0; i < row.size(); i++)
		row[i] *= weight[i] / std::sqrt(square / static_cast<double>(row.size()) + EPS);

	return row;
}

/** @brief Rotates the first R dimensions: dimension i pairs with i + R / 2. */

static doubles scalar_rope(doubles row, size_t position)
{
	size_t i;

	for (i = 0; i < R / 2; i++) {
		const double angle = static_cast<double>(position) *
				     std::pow(BASE, -2.0 * static_cast<double>(i) / R);
		const double a = row[i], b = row[i + R / 2];

		row[i] = a * std::cos(angle) - b * std::sin(angle);
		row[i + R / 2] = a * std::sin(angle) + b * std::cos(angle);
	}

	return row;
}

static double scalar_dot(const doubles &a, const doubles &b)
{
	return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

/**
 * @brief Lists the tokens that a token attends to, itself included or not.
 * @param ratio  Pool size, or 0 for all the tokens up to this one.
 */

static std::vector<size_t> scalar_select(const Weights &w, const floats &x, size_t t, size_t ratio,
					 size_t budget, Reference *reference)
{
	std::vector<size_t> tokens, order;
	doubles scores;
	size_t pools, best, p, h, i;

	if (!ratio) {
		tokens.resize(t + 1);
		std::iota(tokens.begin(), tokens.end(), size_t(0));
		return tokens;
	}

	/* Only the pools complete at this token, so a later one cannot change the result. */

	pools = (t + 1) / ratio;
	best = std::min(pools, budget / ratio);
	for (p = 0; p < pools; p++) {
		doubles mean(DI);
		double score = 0;

		for (i = 0; i < ratio * DI; i++)
			mean[i % DI] += scalar_project(w.index_k, x.data() + (p * ratio + i / DI) * H,
						       i % DI, 1)[0] / static_cast<double>(ratio);
		mean = scalar_rope(scalar_norm(mean, w.index_k_norm), p * ratio);
		for (h = 0; h < NI; h++) {
			const doubles q = scalar_project(w.index_q, x.data() + t * H, h * DI, DI);

			score += std::fmax(scalar_dot(scalar_rope(scalar_norm(q, w.index_q_norm), t),
						      mean), 0.0) / std::sqrt(static_cast<double>(DI));
		}
		scores.push_back(score);
		order.push_back(p);
	}

	std::stable_sort(order.begin(), order.end(),
			 [&](size_t a, size_t b) { return scores[a] > scores[b]; });
	if (pools > best)
		reference->margin = std::fmin(reference->margin,
					      scores[order[best - 1]] - scores[order[best]]);
	for (p = 0; p < best; p++) {
		reference->sparse = reference->sparse || order[p] < pools - best;
		for (i = 0; i < ratio; i++)
			tokens.push_back(order[p] * ratio + i);
	}
	for (i = pools * ratio; i <= t; i++)
		tokens.push_back(i);

	return tokens;
}

/** @brief Computes the token mixer for a whole sequence, one token after the other. */

static Reference scalar_attention(const Weights &w, const floats &x, size_t ratio, size_t budget)
{
	const size_t count = x.size() / H;
	std::vector<doubles> keys, values;
	Reference reference = {{}, INFINITY, false};
	size_t t, h, i, r;

	for (t = 0; t < count; t++) {
		for (h = 0; h < NK; h++) {
			const doubles key = scalar_project(w.k, x.data() + t * H, h * D, D);

			keys.push_back(scalar_rope(scalar_norm(key, w.k_norm), t));
			values.push_back(scalar_project(w.v, x.data() + t * H, h * D, D));
		}
	}

	for (t = 0; t < count; t++) {
		const std::vector<size_t> tokens = scalar_select(w, x, t, ratio, budget, &reference);
		doubles gated;

		for (h = 0; h < N; h++) {
			const doubles raw = scalar_project(w.q, x.data() + t * H, 2 * h * D, D);
			const doubles gate = scalar_project(w.q, x.data() + t * H, (2 * h + 1) * D, D);
			const doubles query = scalar_rope(scalar_norm(raw, w.q_norm), t);
			doubles sum(D);
			double total = 0;

			/* Consecutive query heads share a key head. */

			for (size_t token : tokens) {
				const size_t row = token * NK + h / (N / NK);
				const double weight = std::exp(scalar_dot(query, keys[row]) /
							       std::sqrt(static_cast<double>(D)));

				total += weight;
				for (i = 0; i < D; i++)
					sum[i] += weight * values[row][i];
			}
			for (i = 0; i < D; i++)
				gated.push_back(sum[i] / total / (1.0 + std::exp(-gate[i])));
		}

		for (r = 0; r < H; r++) {
			double sum = 0;

			for (i = 0; i < N * D; i++)
				sum += w.out[r * N * D + i] * gated[i];
			reference.output.push_back(sum);
		}
	}

	return reference;
}

/** @brief Sets the metadata of a model whose fourth block has full attention. */

static void set_metadata(gguf_context *meta, const Fixture &fixture)
{
	const int8_t recurrent[BLOCKS] = {1, 1, 1, 0, 0};
	const int32_t ratio = static_cast<int32_t>(fixture.ratio);
	const int32_t ratios[BLOCKS] = {0, 0, 0, ratio, ratio};
	const int32_t sections[4] = {1, 1, 0, 0};

	gguf_set_val_str(meta, "general.architecture", "qwen4exp");
	gguf_set_val_u32(meta, "qwen4exp.block_count", BLOCKS);
	gguf_set_val_u32(meta, "qwen4exp.nextn_predict_layers", 1);
	gguf_set_val_u32(meta, "qwen4exp.context_length", CONTEXT);
	gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
	gguf_set_val_u32(meta, "qwen4exp.attention.head_count", N);
	gguf_set_val_u32(meta, "qwen4exp.attention.head_count_kv", NK);
	gguf_set_val_u32(meta, "qwen4exp.attention.key_length", D);
	gguf_set_val_u32(meta, "qwen4exp.attention.value_length", D);
	gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", EPS);
	gguf_set_val_u32(meta, "qwen4exp.attention.indexer.head_count", NI);
	gguf_set_val_u32(meta, "qwen4exp.attention.indexer.key_length", DI);
	gguf_set_val_u32(meta, "qwen4exp.attention.indexer.top_k",
			 static_cast<uint32_t>(fixture.budget));
	gguf_set_arr_data(meta, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, ratios, BLOCKS);
	gguf_set_arr_data(meta, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, recurrent,
			  BLOCKS);
	gguf_set_val_u32(meta, "qwen4exp.rope.dimension_count", R);
	gguf_set_val_f32(meta, "qwen4exp.rope.freq_base", BASE);
	gguf_set_arr_data(meta, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);

	if (fixture.edit)
		fixture.edit(meta);
}

/** @brief A tensor to write, named without its block. */

struct Source {
	const char *suffix;
	const floats *values;
	size_t input;
};

/** @brief Writes a synthetic model, as one unsplit file or as several shards. */

static void write_model(const std::vector<std::string> &paths, const Weights &w,
			const Fixture &fixture)
{
	const floats one(1, 1.0f);
	std::vector<Source> sources = {
		{"attn_q.weight", &w.q, H},
		{"attn_k.weight", &w.k, H},
		{"attn_v.weight", &w.v, H},
		{"attn_output.weight", &w.out, D * N},
		{"attn_q_norm.weight", &w.q_norm, D},
		{"attn_k_norm.weight", &w.k_norm, D},
		{"indexer.q_proj.weight", &w.index_q, H},
		{"indexer.k_proj.weight", &w.index_k, H},
		{"indexer.q_norm.weight", &w.index_q_norm, DI},
		{"indexer.k_norm.weight", &w.index_k_norm, DI}
	};
	size_t shard, i;

	if (fixture.extra)
		sources.push_back({fixture.extra, &one, 1});
	if (fixture.skip)
		sources.erase(std::remove_if(sources.begin(), sources.end(), [&](const Source &source) {
			return !strcmp(source.suffix, fixture.skip);
		}), sources.end());

	for (shard = 0; shard < paths.size(); shard++) {
		ggml_init_params params = {1024 * 1024, NULL, false};
		ggml_context *ctx = ggml_init(params);
		gguf_context *meta = gguf_init_empty();

		if (!shard)
			set_metadata(meta, fixture);
		if (paths.size() > 1) {
			gguf_set_val_u16(meta, "split.count", static_cast<uint16_t>(paths.size()));
			gguf_set_val_u16(meta, "split.no", static_cast<uint16_t>(shard));
			gguf_set_val_i32(meta, "split.tensors.count",
					 static_cast<int32_t>(sources.size()) + fixture.missing);
		}

		for (i = shard; i < sources.size(); i += paths.size()) {
			const Source &source = sources[i];
			const std::string name = "blk." + std::to_string(LAYER) + "." + source.suffix;
			size_t input = source.input, output = source.values->size() / source.input;
			ggml_tensor *tensor;

			if (fixture.transposed && !strcmp(source.suffix, fixture.transposed))
				std::swap(input, output);
			tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, static_cast<int64_t>(input),
						    static_cast<int64_t>(output));
			ggml_set_name(tensor, name.c_str());
			memcpy(tensor->data, source.values->data(), ggml_nbytes(tensor));
			gguf_add_tensor(meta, tensor);
		}

		check(gguf_write_to_file(meta, paths[shard].c_str(), false), "write fixture");
		gguf_free(meta);
		ggml_free(ctx);
	}
}

/**
 * @brief Runs a sequence in chunks and compares the joined rows with the reference.
 *
 * Another sequence of the same stage runs between the chunks: it must not change this one.
 */

static void test_chunks(const Stage &stage, const floats &x, const std::vector<size_t> &chunks,
			const doubles &want, const char *what)
{
	const floats noise = random_values(H, 77);
	const size_t count = x.size() / H;
	Sequence sequence, other;
	floats part, all;
	size_t at = 0;

	if (stage.open(&sequence, static_cast<int64_t>(count)) < 0 ||
	    stage.open(&other, static_cast<int64_t>(count)) < 0)
		check(false, "open");
	for (size_t tokens : chunks) {
		if (stage.run(noise, &other, &part) < 0 ||
		    stage.run(slice(x, at, tokens), &sequence, &part) < 0) {
			check(false, what);
			break;
		}
		check(part.size() == tokens * H, "chunk shape");
		all = concat(all, part);
		at += tokens;
	}

	check(at == count && sequence.tokens == static_cast<int64_t>(count), "token count");
	check_values(all, want, what);
	sequence.close();
	other.close();
}

/** @brief Writes and loads a model, then runs one input in several ways. */

static void test_model(ggml_backend_t backend, const std::vector<std::string> &paths,
		       const Weights &w, const floats &x, const Fixture &fixture, const doubles &want,
		       const char *what)
{
	const size_t count = x.size() / H;
	Stage stage = {};

	fprintf(stderr, "%s\n", what);
	write_model(paths, w, fixture);
	if (Stage::create(&stage, backend, paths, LAYER) < 0) {
		check(false, "create");
		stage.close();
		return;
	}
	check(stage.layer == LAYER && stage.head_dim == static_cast<int64_t>(D) &&
	      stage.ratio == static_cast<int64_t>(fixture.ratio), "dimensions");

	test_chunks(stage, x, {count}, want, "one run");
	test_chunks(stage, x, std::vector<size_t>(count, 1), want, "token by token");

	/* The chunks begin and end inside a pool, and one completes several pools. */

	test_chunks(stage, x, {2, 2, 7, 1, count - 12}, want, "uneven chunks");

	/* Checkpoints are tested on each dense and sparse fixture, including an
	 * incomplete QSA pool and restoring after the cache was filled further. */
	Sequence seq, cold;
	snr::attention::Snapshot snapshot;
	floats part, warm, expected;
	check(!stage.open(&seq, count) && !stage.open(&cold, count), "checkpoint open");
	check(!stage.run(slice(x, 0, 3), &seq, &part), "checkpoint prefix");
	check(!stage.save(seq, &snapshot) && snapshot.tokens == 3, "checkpoint save");
	check(!stage.run(slice(x, 3, count - 3), &seq, &part), "checkpoint first branch");
	check(!stage.restore(&seq, snapshot) && seq.tokens == 3, "checkpoint restore");
	check(!stage.run(slice(x, 0, count - 3), &seq, &warm), "checkpoint second branch");
	check(!stage.run(slice(x, 0, 3), &cold, &part) &&
	      !stage.run(slice(x, 0, count - 3), &cold, &expected) && warm == expected,
	      "checkpoint exact restored branch");
	check(!stage.restore(&seq, {}) && !seq.tokens, "checkpoint reset");
	check(!stage.restore(&cold, {}) &&
	      !stage.run(x, &seq, &warm) && !stage.run(x, &cold, &expected) && warm == expected,
	      "checkpoint exact empty restore");
	snapshot.rows[0].pop_back();
	check_rejected(stage.restore(&seq, snapshot), "checkpoint cache size", "bad checkpoint rejected");
	/* A shared daemon grows each private cache independently. Preserve every
	 * FP16 row, including a partial QSA pool, across a physical reallocation. */
	Sequence growing;
	snr::attention::Snapshot before, after;
	check(!stage.open(&growing, 3) && !stage.run(slice(x, 0, 3), &growing, &part),
	      "shared cache initial allocation");
	check(!stage.save(growing, &before) && !stage.grow(&growing, count) &&
	      !stage.save(growing, &after) && before.tokens == after.tokens &&
	      before.rows == after.rows && growing.capacity == static_cast<int64_t>(count),
	      "shared cache grows with exact stored rows");
	check(!stage.restore(&cold, {}) && !stage.run(slice(x, 0, 3), &cold, &part) &&
	      !stage.run(slice(x, 3, count - 3), &cold, &expected) &&
	      !stage.run(slice(x, 3, count - 3), &growing, &warm) && warm == expected,
	      "shared cache growth preserves continuation");
	growing.close();
	seq.close();
	cold.close();
	stage.close();
}

/** @brief Checks the refused inputs and sequences, then that the sequence can go on. */

static void test_refusals(ggml_backend_t backend, const std::vector<std::string> &paths,
			  const Weights &w, const floats &x)
{
	const Stage unloaded = {};
	Stage stage = {}, second = {};
	Sequence sequence, clean, foreign, unopened;
	floats input = slice(x, 0, 2), out, want, part;

	fprintf(stderr, "refusals\n");
	write_model(paths, w, Fixture());
	if (Stage::create(&stage, backend, paths, LAYER) < 0 ||
	    Stage::create(&second, backend, paths, LAYER) < 0) {
		check(false, "create");
		stage.close();
		second.close();
		return;
	}

	check_rejected(unloaded.open(&sequence, 8), "not loaded", "open accepts a stage without weights");
	check_rejected(stage.open(&sequence, 0), "capacity", "open accepts an empty capacity");
	check_rejected(stage.open(&sequence, -1), "capacity", "open accepts a negative capacity");
	check_rejected(stage.open(&sequence, CONTEXT + 1), "capacity", "open exceeds the context");
	check(!stage.open(&sequence, 8) && !stage.open(&clean, 8) && !second.open(&foreign, 8), "open");
	check_rejected(stage.open(&sequence, 8), "already open", "open accepts an open sequence");

	check(!stage.run(slice(x, 0, 3), &sequence, &out), "first run");
	check(!stage.run(slice(x, 0, 3), &clean, &want) && out == want, "same first run");

	check_rejected(unloaded.run(input, &sequence, &out), "not loaded",
		       "run accepts a stage without weights");
	check_rejected(stage.run(input, &foreign, &out), "not opened",
		       "run accepts the sequence of another stage");
	check_rejected(stage.run(input, &unopened, &out), "not opened", "run accepts a closed sequence");
	check_rejected(stage.run(floats(), &sequence, &out), "complete tokens", "run accepts no token");
	input.pop_back();
	check_rejected(stage.run(input, &sequence, &out), "complete tokens",
		       "run accepts an incomplete token");
	input = floats((snr::attention::max_tokens + 1) * H);
	check_rejected(stage.run(input, &sequence, &out), "complete tokens",
		       "run accepts too many tokens");
	check_rejected(stage.run(slice(x, 3, 6), &sequence, &out), "full", "run exceeds the capacity");
	input = slice(x, 3, 1);
	input[1] = NAN;
	check_rejected(stage.run(input, &sequence, &out), "non-finite input", "run accepts a NaN");

	/* Finite, but its value rows overflow the FP16 cache during the computation. */

	input.assign(H, 1e6f);
	check_rejected(stage.run(input, &sequence, &out), "non-finite", "run caches an overflow");
	check(sequence.tokens == 3, "a refused run advances the sequence");

	/* The next rows are those of a sequence without any refusal, up to a full cache. */

	check(!stage.run(slice(x, 3, 5), &sequence, &out) && !stage.run(slice(x, 3, 5), &clean, &want) &&
	      out == want, "a refused run changes the sequence");
	check_rejected(stage.run(slice(x, 8, 1), &sequence, &out), "full", "run exceeds a full cache");

	/* A closed sequence can start again. */

	sequence.close();
	check(!stage.open(&sequence, 8) && !stage.run(slice(x, 0, 3), &sequence, &part) &&
	      !stage.run(slice(x, 3, 5), &sequence, &out) && out == want,
	      "a reopened sequence keeps old rows");

	sequence.close();
	clean.close();
	foreign.close();
	stage.close();
	second.close();
}

/** @brief Checks that a model is refused with a ValueError, for the expected reason. */

static void check_model(ggml_backend_t backend, const std::vector<std::string> &paths,
			const Weights &w, const Fixture &fixture, const char *reason,
			uint32_t layer = LAYER)
{
	const std::string what = std::string("create does not refuse: ") + reason;
	Stage stage = {};

	write_model(paths, w, fixture);
	check_rejected(Stage::create(&stage, backend, paths, layer), reason, what.c_str());
	stage.close();
}

/** @brief A change of the metadata, and the text of the expected error. */

struct Edit {
	void (*edit)(gguf_context *meta);
	const char *reason;
};

static void set_sections(gguf_context *meta, int32_t t, int32_t h, int32_t w, int32_t e)
{
	const int32_t sections[4] = {t, h, w, e};

	gguf_set_arr_data(meta, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);
}

static void set_ratios(gguf_context *meta, int32_t block, int32_t mtp, size_t count)
{
	const int32_t ratios[BLOCKS] = {0, 0, 0, block, mtp};

	gguf_set_arr_data(meta, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, ratios, count);
}

static const Edit edits[] = {
	{[](gguf_context *meta) { gguf_set_val_str(meta, "general.architecture", "qwen3"); },
	 "expected qwen4exp"},
	{[](gguf_context *meta) { gguf_set_val_str(meta, "qwen4exp.rope.scaling.type", "yarn"); },
	 "rope.scaling.type"},
	{[](gguf_context *meta) { gguf_set_val_f32(meta, "qwen4exp.attention.scale", 0.5f); },
	 "attention.scale"},
	{[](gguf_context *meta) { gguf_set_val_bool(meta, "qwen4exp.attention.causal", false); },
	 "attention.causal"},
	{[](gguf_context *meta) { gguf_remove_key(meta, "qwen4exp.context_length"); },
	 "context_length"},
	{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.attention.head_count_kv", 3); },
	 "inconsistent attention"},
	{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.attention.value_length", 4); },
	 "inconsistent attention"},
	{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.attention.key_length", 512); },
	 "key_length"},
	{[](gguf_context *meta) {
		gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", 0.0f);
	 }, "layer_norm_rms_epsilon"},
	{[](gguf_context *meta) { gguf_set_val_f32(meta, "qwen4exp.rope.freq_base", INFINITY); },
	 "freq_base"},
	{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.rope.dimension_count", 12); },
	 "inconsistent RoPE"},
	{[](gguf_context *meta) { set_sections(meta, 1, 0, 0, 0); }, "does not cover"},
	{[](gguf_context *meta) { set_sections(meta, 1, 0, 0, 1); }, "interleaved"},
	{[](gguf_context *meta) { set_sections(meta, 3, -1, 0, 0); }, "dimension_sections"},
	{[](gguf_context *meta) { set_ratios(meta, 1, 1, BLOCKS); }, "compress_ratios"},
	{[](gguf_context *meta) { set_ratios(meta, 3, 2, BLOCKS); }, "compress_ratios"},
	{[](gguf_context *meta) { set_ratios(meta, 4, 4, BLOCKS); }, "compress_ratios"},
	{[](gguf_context *meta) { set_ratios(meta, 3, 3, BLOCKS - 1); }, "4 entries for 5 blocks"},
	{[](gguf_context *meta) { gguf_remove_key(meta, "qwen4exp.attention.compress_ratios"); },
	 "compress_ratios"},
	{[](gguf_context *meta) { gguf_remove_key(meta, "qwen4exp.attention.recurrent_layers"); },
	 "recurrent_layers"}
};

static void test_bad_models(ggml_backend_t backend, const std::vector<std::string> &paths,
			    const Weights &w)
{
	Fixture fixture;
	Weights bad = w;

	fprintf(stderr, "refused models\n");
	check_model(backend, paths, w, fixture, "linear-attention block", 0);
	check_model(backend, paths, w, fixture, "out of range", LAYER + 1);
	check_model(backend, paths, w, fixture, "out of range", UINT32_MAX);

	for (const Edit &edit : edits) {
		fixture.edit = edit.edit;
		check_model(backend, paths, w, fixture, edit.reason);
	}

	fixture = Fixture();
	for (const char *extra : {"attn_qkv.weight", "attn_q.bias", "attn_output.bias", "ssm_out.weight"}) {
		fixture.extra = extra;
		check_model(backend, paths, w, fixture, extra);
	}

	fixture = Fixture();
	for (const char *skip : {"attn_v.weight", "attn_k_norm.weight", "indexer.k_proj.weight"}) {
		fixture.skip = skip;
		check_model(backend, paths, w, fixture, skip);
	}

	fixture = Fixture();
	fixture.transposed = "attn_output.weight";
	check_model(backend, paths, w, fixture, "mismatch: blk.3.attn_output.weight");

	bad.index_k[3] = NAN;
	check_model(backend, paths, bad, Fixture(), "invalid values in blk.3.indexer.k_proj.weight");
}

/** @brief Checks the refused splits. The valid one is run by test_model(). */

static void test_bad_splits(ggml_backend_t backend, const std::vector<std::string> &paths,
			    const Weights &w)
{
	Fixture fixture;
	Stage stage = {};

	fprintf(stderr, "refused splits\n");
	write_model(paths, w, fixture);
	check_rejected(Stage::create(&stage, backend, {paths[1], paths[0]}, LAYER), "split order",
		       "create accepts reordered shards");
	stage.close();
	check_rejected(Stage::create(&stage, backend, {paths[0]}, LAYER), "split count",
		       "create accepts a missing shard");
	stage.close();
	check_rejected(Stage::create(&stage, backend, {}, LAYER), "shards", "create accepts no shard");
	stage.close();

	fixture.missing = 1;
	check_model(backend, paths, w, fixture, "incomplete GGUF split");
}

/**
 * @brief Finds weights whose selection is not ambiguous and is not only the last pools.
 *
 * FP16 rounding may exchange two pools with close scores: that is not an error.
 */

static bool find_weights(const floats &x, Weights *w, Reference *reference)
{
	uint64_t seed;

	for (seed = 1; seed <= 2000; seed++) {
		*w = make_weights(seed);
		*reference = scalar_attention(*w, x, RATIO, BUDGET);
		if (reference->margin > MARGIN && reference->sparse)
			return true;
	}

	return false;
}

/** @brief Runs all the tests with two temporary files. */

static void run_tests(ggml_backend_t backend, const std::vector<std::string> &paths)
{
	const std::vector<std::string> single = {paths[0]};
	const floats x = random_values(T * H, 5), x_long = random_values(T_LONG * H, 6);
	Fixture sparse, dense, large;
	Reference reference;
	Weights w;

	if (!find_weights(x, &w, &reference)) {
		check(false, "no unambiguous fixture");
		return;
	}

	dense.ratio = 0;
	large.budget = LARGE_BUDGET;

	test_model(backend, single, w, x, sparse, reference.output, "QSA");
	test_model(backend, paths, w, x, sparse, reference.output, "QSA, two shards");
	test_model(backend, single, w, x, dense, scalar_attention(w, x, 0, 0).output, "dense");

	/* A budget for all the pools selects every token, so QSA is then dense. */

	test_model(backend, single, w, x_long, large, scalar_attention(w, x_long, 0, 0).output,
		   "QSA with a large budget");

	test_refusals(backend, single, w, x);
	test_bad_models(backend, single, w);
	test_bad_splits(backend, paths, w);
}

SP_PROGRAM int main(void)
{
	char first[] = "/tmp/snr-full-attn-XXXXXX", second[] = "/tmp/snr-full-attn-XXXXXX";
	ggml_backend_t backend;
	int fd_first, fd_second;

	sp_init();
	backend = ggml_backend_cpu_init();
	if (!backend) {
		fprintf(stderr, "cannot start the CPU backend\n");
		return 1;
	}
	ggml_backend_cpu_set_n_threads(backend, 2);

	fd_first = mkstemp(first);
	fd_second = mkstemp(second);
	if (fd_first < 0 || fd_second < 0) {
		check(false, "mkstemp");
	} else {
		run_tests(backend, {first, second});
	}

	if (fd_first >= 0) {
		::close(fd_first);
		unlink(first);
	}
	if (fd_second >= 0) {
		::close(fd_second);
		unlink(second);
	}
	ggml_backend_free(backend);
	fprintf(stderr, "SNR full attention: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
