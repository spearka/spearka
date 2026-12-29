/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Checks the QSA selection where it starts to reject pools, with the ratio, the budget, the
 * index and the head size of the reference model, and a smaller hidden size.
 */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <server/snr/full_attn.h>
#include <server/snr/selection_oracle.h>

#include <ggml-cpu.h>

#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <set>

using snr::attention::Selection;
using snr::attention::SelectionOracle;
using snr::attention::SelectionReport;
using snr::attention::Sequence;
using snr::attention::Stage;

typedef std::vector<float> floats;
typedef std::vector<double> doubles;

constexpr size_t H = 64;
constexpr size_t N = 4;
constexpr size_t NK = 2;
constexpr size_t D = 256;
constexpr size_t R = 64;
constexpr size_t NI = 4;
constexpr size_t DI = 128;
constexpr size_t RATIO = 4;
constexpr size_t BUDGET = 2048;
constexpr float EPS = 1e-6f;
constexpr float BASE = 1e7f;
constexpr uint32_t BLOCKS = 4;
constexpr uint32_t LAYER = 3;

/* The last token is the third of pool 515. Position 2051 is the first one to reject a pool. */

constexpr size_t T = 2063;
constexpr size_t START = BUDGET + RATIO - 1;
constexpr size_t FIRST_CHECKED = BUDGET - 1;

/*
 * Pools with a weak index score, weakest first, and the level that makes them weak. They are
 * in the middle, at the beginning and near the end: neither a sliding window nor the oldest
 * pools give this order.
 */

constexpr size_t WEAK[] = {300, 3, 511};
constexpr float LEVELS[] = {1.0f / 32, 1.0f / 8, 1.0f / 4};

/* Input columns with a role. The others are random. */

constexpr size_t COLUMN_LEVEL = 0;
constexpr size_t COLUMN_ONE = 1;
constexpr size_t COLUMN_WEAK = 2;
constexpr size_t COLUMNS = 3;

/*
 * Relative to the largest value of a row, because of the FP16 caches. A rejected pool must
 * change the row much more, or the test would not see it.
 */

constexpr double TOLERANCE = 1e-2;
constexpr double SEPARATION = 5e-2;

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

/** @brief Gives reproducible values in [-1, 1], exact in BF16. */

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

/** @brief Gives a random matrix that ignores the columns with a role. */

static floats random_matrix(size_t rows, uint64_t seed)
{
	floats matrix = random_values(rows * H, seed);
	size_t r;

	for (r = 0; r < rows; r++)
		std::fill_n(matrix.begin() + static_cast<ptrdiff_t>(r * H), COLUMNS, 0.0f);

	return matrix;
}

/** @brief A fixed direction, so that a query and a key that both hold it have a large product. */

static float direction(size_t i, float size)
{
	return i % 2 ? -size : size;
}

/**
 * @brief Makes the index key follow the level, and the attention prefer the weak pools.
 *
 * The dimensions that the RoPE does not rotate hold the level only: the score of a pool then
 * depends on it at any distance. The rotated ones are random.
 */

static Weights make_weights(void)
{
	Weights w;
	size_t h, i;

	w.q = random_matrix(2 * D * N, 1);
	w.k = random_matrix(D * NK, 2);
	w.v = random_matrix(D * NK, 3);
	w.out = random_values(D * N * H, 4);
	w.q_norm = random_norm(D, 5);
	w.k_norm = random_norm(D, 6);
	w.index_q = random_matrix(DI * NI, 7);
	w.index_k = random_matrix(DI, 8);
	w.index_q_norm = random_norm(DI, 9);
	w.index_k_norm = random_norm(DI, 10);

	for (i = R; i < DI; i++) {
		for (h = 0; h < NI; h++) {
			float *row = w.index_q.data() + (h * DI + i) * H;

			std::fill_n(row, H, 0.0f);
			row[COLUMN_ONE] = direction(i, 10.0f);
		}
		std::fill_n(w.index_k.begin() + static_cast<ptrdiff_t>(i * H), H, 0.0f);
		w.index_k[i * H + COLUMN_LEVEL] = direction(i, 10.0f);
	}
	for (i = R; i < D; i++) {
		for (h = 0; h < N; h++)
			w.q[(2 * h * D + i) * H + COLUMN_ONE] = direction(i, 1.25f);
		for (h = 0; h < NK; h++)
			w.k[(h * D + i) * H + COLUMN_WEAK] = direction(i, 1.25f);
	}

	return w;
}

/** @brief Makes the input rows, with the weak pools. */

static floats make_rows(void)
{
	floats x = random_values(T * H, 11);
	size_t t, i;

	for (t = 0; t < T; t++) {
		x[t * H + COLUMN_LEVEL] = 1.0f;
		x[t * H + COLUMN_ONE] = 1.0f;
		x[t * H + COLUMN_WEAK] = 0.0f;
	}
	for (i = 0; i < std::size(WEAK); i++) {
		for (t = WEAK[i] * RATIO; t < (WEAK[i] + 1) * RATIO; t++) {
			x[t * H + COLUMN_LEVEL] = LEVELS[i];
			x[t * H + COLUMN_WEAK] = 1.0f;
		}
	}

	return x;
}

/** @brief Gives the pools that a token must reject, by construction of the input. */

static std::set<size_t> expected_rejections(size_t token)
{
	const size_t pools = (token + 1) / RATIO, best = BUDGET / RATIO;
	const size_t count = pools > best ? pools - best : 0;

	return std::set<size_t>(WEAK, WEAK + count);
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

/** @brief Applies the RMS norm, then the rotation of the first R dimensions. */

static doubles scalar_rotate(doubles row, const floats &weight, size_t position)
{
	double square = 0;
	size_t i;

	for (double value : row)
		square += value * value;
	for (i = 0; i < row.size(); i++)
		row[i] *= weight[i] / std::sqrt(square / static_cast<double>(row.size()) + EPS);

	for (i = 0; i < R / 2; i++) {
		const double angle = static_cast<double>(position) *
				     std::pow(BASE, -2.0 * static_cast<double>(i) / R);
		const double a = row[i], b = row[i + R / 2];

		row[i] = a * std::cos(angle) - b * std::sin(angle);
		row[i + R / 2] = a * std::sin(angle) + b * std::cos(angle);
	}

	return row;
}

/** @brief The scalar keys and values of all the tokens, one row per token and key head. */

struct ScalarCache {
	std::vector<doubles> keys;
	std::vector<doubles> values;
};

static ScalarCache scalar_cache(const Weights &w, const floats &x)
{
	ScalarCache cache;
	size_t t, h;

	for (t = 0; t < T; t++) {
		for (h = 0; h < NK; h++) {
			cache.keys.push_back(scalar_rotate(scalar_project(w.k, x.data() + t * H, h * D, D),
							   w.k_norm, t));
			cache.values.push_back(scalar_project(w.v, x.data() + t * H, h * D, D));
		}
	}

	return cache;
}

/** @brief Computes the output row of a token that ignores the rejected pools. */

static doubles scalar_row(const Weights &w, const floats &x, const ScalarCache &cache, size_t t,
			  const std::set<size_t> &rejected)
{
	doubles gated, out(H);
	size_t h, c, i, r;

	for (h = 0; h < N; h++) {
		const doubles query = scalar_rotate(scalar_project(w.q, x.data() + t * H, 2 * h * D, D),
						    w.q_norm, t);
		const doubles gate = scalar_project(w.q, x.data() + t * H, (2 * h + 1) * D, D);
		doubles sum(D);
		double total = 0;

		for (c = 0; c <= t; c++) {
			const size_t row = c * NK + h / (N / NK);
			double dot = 0, weight;

			if (rejected.count(c / RATIO))
				continue;

			for (i = 0; i < D; i++)
				dot += query[i] * cache.keys[row][i];
			weight = std::exp(dot / std::sqrt(static_cast<double>(D)));
			total += weight;
			for (i = 0; i < D; i++)
				sum[i] += weight * cache.values[row][i];
		}
		for (i = 0; i < D; i++)
			gated.push_back(sum[i] / total / (1.0 + std::exp(-gate[i])));
	}
	for (r = 0; r < H; r++)
		for (i = 0; i < N * D; i++)
			out[r] += w.out[r * N * D + i] * gated[i];

	return out;
}

/** @brief Gives the largest difference between two rows. */

template <typename A, typename B> static double difference(const A *a, const B *b)
{
	double worst = 0;
	size_t i;

	for (i = 0; i < H; i++)
		worst = std::fmax(worst, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));

	return worst;
}

/** @brief Adds one weight to the model. The index matrices are in BF16, as in the real one. */

static void add_weight(gguf_context *meta, ggml_context *ctx, const char *suffix,
		       const floats &values, size_t input)
{
	const bool index = !strcmp(suffix, "indexer.q_proj.weight") ||
			   !strcmp(suffix, "indexer.k_proj.weight");
	const std::string name = "blk." + std::to_string(LAYER) + "." + suffix;
	ggml_tensor *tensor = ggml_new_tensor_2d(ctx, index ? GGML_TYPE_BF16 : GGML_TYPE_F32,
						 static_cast<int64_t>(input),
						 static_cast<int64_t>(values.size() / input));

	ggml_set_name(tensor, name.c_str());
	if (index)
		ggml_fp32_to_bf16_row(values.data(), static_cast<ggml_bf16_t *>(tensor->data),
				      static_cast<int64_t>(values.size()));
	else
		memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
	gguf_add_tensor(meta, tensor);
}

/** @brief Writes the synthetic model. */

static void write_model(const char *path, const Weights &w)
{
	const int8_t recurrent[BLOCKS] = {1, 1, 1, 0};
	const int32_t ratios[BLOCKS] = {0, 0, 0, RATIO};
	const int32_t sections[4] = {11, 11, 10, 0};
	ggml_init_params params = {8 * 1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();

	gguf_set_val_str(meta, "general.architecture", "qwen4exp");
	gguf_set_val_u32(meta, "qwen4exp.block_count", BLOCKS);
	gguf_set_val_u32(meta, "qwen4exp.context_length", 1048576);
	gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
	gguf_set_val_u32(meta, "qwen4exp.attention.head_count", N);
	gguf_set_val_u32(meta, "qwen4exp.attention.head_count_kv", NK);
	gguf_set_val_u32(meta, "qwen4exp.attention.key_length", D);
	gguf_set_val_u32(meta, "qwen4exp.attention.value_length", D);
	gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", EPS);
	gguf_set_val_u32(meta, "qwen4exp.attention.indexer.head_count", NI);
	gguf_set_val_u32(meta, "qwen4exp.attention.indexer.key_length", DI);
	gguf_set_val_u32(meta, "qwen4exp.attention.indexer.top_k", BUDGET);
	gguf_set_arr_data(meta, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, ratios, BLOCKS);
	gguf_set_arr_data(meta, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, recurrent,
			  BLOCKS);
	gguf_set_val_u32(meta, "qwen4exp.rope.dimension_count", R);
	gguf_set_val_f32(meta, "qwen4exp.rope.freq_base", BASE);
	gguf_set_arr_data(meta, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);

	add_weight(meta, ctx, "attn_q.weight", w.q, H);
	add_weight(meta, ctx, "attn_k.weight", w.k, H);
	add_weight(meta, ctx, "attn_v.weight", w.v, H);
	add_weight(meta, ctx, "attn_output.weight", w.out, D * N);
	add_weight(meta, ctx, "attn_q_norm.weight", w.q_norm, D);
	add_weight(meta, ctx, "attn_k_norm.weight", w.k_norm, D);
	add_weight(meta, ctx, "indexer.q_proj.weight", w.index_q, H);
	add_weight(meta, ctx, "indexer.k_proj.weight", w.index_k, H);
	add_weight(meta, ctx, "indexer.q_norm.weight", w.index_q_norm, DI);
	add_weight(meta, ctx, "indexer.k_norm.weight", w.index_k_norm, DI);

	check(gguf_write_to_file(meta, path, false), "write fixture");
	gguf_free(meta);
	ggml_free(ctx);
}

/** @brief The results of a whole sequence. The last selection is that of the last chunk. */

struct Trace {
	floats out;
	std::vector<std::set<size_t>> rejected;
	SelectionReport report;
	Selection last;
};

/** @brief Lists the pools that a token rejects. */

static std::set<size_t> observed_rejections(const Selection &selection, size_t row)
{
	const size_t token = static_cast<size_t>(selection.first) + row;
	const uint8_t *cells = selection.kept.data() + row * static_cast<size_t>(selection.cells);
	std::set<size_t> rejected;
	size_t c;

	for (c = 0; c <= token; c++)
		if (!cells[c])
			rejected.insert(c / RATIO);

	return rejected;
}

/** @brief Runs the rows in chunks. The oracle checks each selection; it is NULL if dense. */

static Trace run_chunks(const Stage &stage, const floats &x, const std::vector<size_t> &chunks,
			const SelectionOracle *oracle, const char *what)
{
	Sequence sequence;
	Trace trace;
	floats out;
	size_t at = 0, t;

	fprintf(stderr, "%s\n", what);
	check(!stage.open(&sequence, T), "open");
	for (size_t count : chunks) {
		if (stage.run(floats(x.data() + at * H, x.data() + (at + count) * H), &sequence, &out,
			      oracle ? &trace.last : NULL) < 0) {
			check(false, what);
			break;
		}
		trace.out.insert(trace.out.end(), out.begin(), out.end());
		at += count;
		if (!oracle)
			continue;

		check(!oracle->check(trace.last, &trace.report), what);
		for (t = 0; t < count; t++)
			trace.rejected.push_back(observed_rejections(trace.last, t));
	}
	check(at == T && sequence.tokens == static_cast<int64_t>(T) && trace.out.size() == T * H,
	      "token count");
	sequence.close();

	/* The callers read all the rows. */

	trace.out.resize(T * H);
	if (oracle)
		trace.rejected.resize(T);

	return trace;
}

/** @brief Checks the pools of every token, and the counts of the oracle. */

static void check_selection(const Trace &trace)
{
	const SelectionReport &report = trace.report;
	int64_t rejected = 0;
	size_t t;

	for (t = 0; t < T; t++) {
		if (trace.rejected[t] != expected_rejections(t)) {
			fprintf(stderr, "position %zu rejects %zu pools\n", t, trace.rejected[t].size());
			check(false, "rejected pools");
		}
		rejected += static_cast<int64_t>(expected_rejections(t).size());
	}

	fprintf(stderr, "scores: worst_error=%.3g worst_ratio=%.3g margin=%.3g pruned=%lld decided=%lld\n",
		report.worst_error, report.worst_ratio, report.margin,
		static_cast<long long>(report.pruned), static_cast<long long>(report.decided));
	check(report.tokens == static_cast<int64_t>(T) && report.rejected == rejected, "counts");
	check(report.pruned == static_cast<int64_t>(T - START) && report.decided == report.pruned,
	      "an ambiguous selection");
}

/** @brief Compares the rows around the boundary with the scalar ones. */

static void check_rows(const Trace &trace, const Weights &w, const floats &x,
		       const ScalarCache &cache, bool pruned)
{
	double worst = 0, separation = INFINITY;
	size_t t;

	for (t = FIRST_CHECKED; t < T; t++) {
		const std::set<size_t> rejected = expected_rejections(t);
		const doubles dense = scalar_row(w, x, cache, t, {});
		const doubles sparse = scalar_row(w, x, cache, t, rejected);
		const doubles zero(H);
		const double peak = difference(dense.data(), zero.data());

		worst = std::fmax(worst, difference(trace.out.data() + t * H,
						    pruned ? sparse.data() : dense.data()) / peak);
		if (!rejected.empty())
			separation = std::fmin(separation, difference(sparse.data(), dense.data()) / peak);
	}

	fprintf(stderr, "rows: worst=%.3g separation=%.3g, relative to the peak\n", worst, separation);
	check(separation >= SEPARATION, "the fixture does not separate pruned from dense");
	check(worst <= TOLERANCE, "rows at the boundary");
}

/** @brief Compares pruned and dense runs with the same chunks. */

static void check_dense(const Trace &pruned, const Trace &dense)
{
	size_t t;

	/* Before the boundary, the masks are equal, and so is every operation. */

	for (t = 0; t < START; t++)
		if (difference(pruned.out.data() + t * H, dense.out.data() + t * H) > 0) {
			fprintf(stderr, "position %zu\n", t);
			check(false, "a complete selection differs from dense attention");
			break;
		}
	for (t = START; t < T; t++)
		check(difference(pruned.out.data() + t * H, dense.out.data() + t * H) > 0,
		      "a rejected pool does not change the row");
}

/** @brief Checks that the oracle refuses wrong selections. */

static void test_oracle(const SelectionOracle &oracle, const Selection &right)
{
	const size_t row = static_cast<size_t>(right.tokens) - 1;
	const size_t cells = row * static_cast<size_t>(right.cells);
	const size_t scores = row * static_cast<size_t>(right.slots);
	SelectionReport report;
	Selection wrong = right;

	fprintf(stderr, "wrong selections\n");
	wrong.scores[scores + 10] += 1.0f;
	check_rejected(oracle.check(wrong, &report), "wrong score", "accepts a wrong score");

	wrong = right;
	wrong.scores[scores + T / RATIO] = 0.0f;
	check_rejected(oracle.check(wrong, &report), "later pool", "accepts the score of a later pool");

	wrong = right;
	wrong.kept[cells + 10 * RATIO] = 0;
	check_rejected(oracle.check(wrong, &report), "a part of pool", "accepts a partial pool");

	wrong = right;
	wrong.kept[cells + T] = 1;
	check_rejected(oracle.check(wrong, &report), "after its last pool", "accepts a later token");

	wrong = right;
	std::fill_n(wrong.kept.begin() + static_cast<ptrdiff_t>(cells + WEAK[0] * RATIO), RATIO, 1);
	check_rejected(oracle.check(wrong, &report), "selects 513 pools", "accepts too many pools");

	std::fill_n(wrong.kept.begin() + static_cast<ptrdiff_t>(cells + 10 * RATIO), RATIO, 0);
	check_rejected(oracle.check(wrong, &report), "better pool", "accepts a worse pool");
}

/** @brief Runs the program on the fixture. @return Its exit status, or -1. */

static int run_program(const char *program, const char *path, const char *tokens)
{
	const pid_t child = fork();
	int status;

	if (!child) {
		execl(program, program, "--shard", path, "--tokens", tokens, static_cast<char *>(NULL));
		_exit(127);
	}
	if (child < 0 || waitpid(child, &status, 0) != child || !WIFEXITED(status))
		return -1;

	return WEXITSTATUS(status);
}

/** @brief Runs all the tests with one temporary file. */

static void run_tests(ggml_backend_t backend, const char *path, const char *program)
{
	const std::vector<size_t> large = {512, 512, 512, 512, 15};

	/* The chunks end inside pools, and the first rejection comes in a chunk of one token. */

	const std::vector<size_t> uneven = {509, 512, 511, 510, 3, 1, 1, 1, 1, 1, 1, 1, 5, 1, 5};
	const Weights w = make_weights();
	const floats x = make_rows();
	const ScalarCache cache = scalar_cache(w, x);
	Stage sparse = {}, dense = {};
	SelectionOracle oracle;
	Sequence sequence;
	Selection selection;
	floats out;

	write_model(path, w);
	if (Stage::create(&sparse, backend, {path}, LAYER) < 0 ||
	    Stage::create(&dense, backend, {path}, LAYER) < 0 ||
	    SelectionOracle::create(&oracle, sparse, {path}) < 0 || oracle.add(x) < 0) {
		check(false, "create");
	} else {
		/* A ratio of 0 is the dense attention of the same weights. */

		dense.ratio = 0;

		const Trace pruned = run_chunks(sparse, x, large, &oracle, "pruned, large chunks");
		const Trace split = run_chunks(sparse, x, uneven, &oracle, "pruned, uneven chunks");
		const Trace full = run_chunks(dense, x, large, NULL, "dense, large chunks");
		const Trace full_split = run_chunks(dense, x, uneven, NULL, "dense, uneven chunks");

		check_selection(pruned);
		check_selection(split);
		check_rows(pruned, w, x, cache, true);
		check_rows(split, w, x, cache, true);
		check_rows(full, w, x, cache, false);
		check_dense(pruned, full);
		check_dense(split, full_split);
		test_oracle(oracle, pruned.last);

		check(!dense.open(&sequence, 1), "open");
		check_rejected(dense.run(floats(x.data(), x.data() + H), &sequence, &out, &selection),
			       "no QSA selection", "a dense block gives a selection");
		check(!sequence.tokens, "a refused run advances the sequence");
		sequence.close();
	}
	sparse.close();
	dense.close();

	check(!run_program(program, path, "2063"), "snr-qsa-check");
	check(run_program(program, path, "2051") == 1, "snr-qsa-check accepts a short sequence");
}

SP_PROGRAM int main(int argc, char **argv)
{
	char path[] = "/tmp/snr-qsa-XXXXXX";
	ggml_backend_t backend;
	int fd;

	sp_init();
	if (argc != 2) {
		fprintf(stderr, "usage: snr-qsa-boundary-test SNR_QSA_CHECK\n");
		return 2;
	}
	backend = ggml_backend_cpu_init();
	if (!backend) {
		fprintf(stderr, "cannot start the CPU backend\n");
		return 1;
	}
	ggml_backend_cpu_set_n_threads(backend, 2);

	fd = mkstemp(path);
	if (fd < 0) {
		check(false, "mkstemp");
	} else {
		run_tests(backend, path, argv[1]);
		::close(fd);
		unlink(path);
	}
	ggml_backend_free(backend);
	fprintf(stderr, "SNR QSA boundary: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
