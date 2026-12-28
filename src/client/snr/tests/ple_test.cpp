/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Compares the n-gram hash embedding with scalar formulas that do not use GGML. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <client/snr/ple.h>

#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <string>

using snr::ple::placeholder;
using snr::ple::PleStage;
using snr::ple::SequenceState;

typedef std::vector<float> floats;
typedef std::vector<double> doubles;
typedef std::vector<int32_t> ints;
typedef std::vector<uint8_t> bytes;

/* Quantized rows hold whole blocks of 32 values, so a head has at least 32. */

constexpr size_t D = 32;
constexpr size_t G = 3;
constexpr size_t P = 2;
constexpr size_t N = (G - 1) * P;
constexpr size_t H = D * N;
constexpr size_t S = 2;
constexpr size_t HS = H * S;
constexpr size_t K = 4;
constexpr size_t past = (K - 1) * G;
constexpr size_t table_rows = 40;

constexpr int32_t eos = 248044;
constexpr int32_t image = 248056;
constexpr uint64_t multipliers[G] = {23703573157769, 20109073645365, 8052911324071};
constexpr uint64_t vocab_sizes[N] = {7, 11, 13, 5};
constexpr uint64_t offsets[N] = {0, 7, 18, 31};

/* The rows above this one are padding: no head can select them. */

constexpr size_t used_rows = 36;

/* A large epsilon makes a misplaced one visible. */

constexpr float eps = 0.25f;
constexpr float table_scale = 0.5f;

constexpr double tolerance = 2e-5;

static int failures;

/** @brief A matrix as exact values, and the same values in its quantized type. */

struct Matrix {
	doubles values;
	bytes encoded;
};

struct Weights {
	Matrix table;
	Matrix key;
	Matrix value;
	Matrix conv;
	floats norm_key;
	floats norm_query;
	floats norm_conv;
};

/** @brief What a package holds, and how it differs from a valid one. */

struct Options {
	bool quantized;
	bool scaled;
	void (*edit)(gguf_context *meta);
	const char *skip;		/* Omits this tensor. */
	const char *extra;		/* Adds this tensor. */
	bool transposed;		/* Swaps the dimensions of the key matrix. */
	bool mistyped;			/* Stores a norm as FP16. */
	int bad_row;			/* Gives this table row an invalid scale, unless negative. */
};

constexpr Options valid_f32 = {false, false, NULL, NULL, NULL, false, false, -1};
constexpr Options valid_quantized = {true, true, NULL, NULL, NULL, false, false, -1};

/** @brief Expected streams, and the error that an uncertain BF16 rounding can add. */

struct Expected {
	doubles out;
	doubles slack;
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

/** @brief Checks that a call failed for a given reason, then clears the error. */

static void check_rejected(int rc, const char *reason, const char *what)
{
	check(rc == -1 && sp_err_is(&ValueError) && strstr(sp_err_format(), reason), what);
	sp_err_clear();
}

/** @brief Gives deterministic values in [-1.375, 1.375], exact in FP32 and in BF16. */

static floats pattern(size_t size, size_t seed)
{
	floats values(size);
	size_t i;

	for (i = 0; i < size; i++)
		values[i] = (static_cast<float>((i * 7 + i * i * 3 + seed * 5) % 23) - 11.0f) / 8.0f;

	return values;
}

/** @brief Appends a 16-bit little-endian field. */

static void put_u16(bytes *out, unsigned value)
{
	out->push_back(static_cast<uint8_t>(value & 0xff));
	out->push_back(static_cast<uint8_t>(value >> 8));
}

/** @brief Writes IQ4_NL blocks by hand: an FP16 scale, then the low and the high nibbles. */

static Matrix make_iq4_nl(size_t size, size_t seed)
{
	static const int levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
				       1, 13, 25, 38, 53, 69, 89, 113};
	Matrix matrix;
	size_t block, i;
	unsigned codes[32];

	for (block = 0; block < size / 32; block++) {
		const bool small = block % 3 == 1;

		/* 2^-9 or 2^-8. */

		put_u16(&matrix.encoded, small ? 0x1800 : 0x1c00);
		for (i = 0; i < 32; i++) {
			codes[i] = static_cast<unsigned>((i * 7 + i * i * 3 + block * 5 + seed) % 16);
			matrix.values.push_back(std::ldexp(levels[codes[i]], small ? -9 : -8));
		}
		for (i = 0; i < 16; i++)
			matrix.encoded.push_back(static_cast<uint8_t>(codes[i] | codes[i + 16] << 4));
	}

	return matrix;
}

/** @brief Writes Q8_0 blocks by hand: an FP16 scale of 2^-10, then 32 signed integers. */

static Matrix make_q8_0(size_t size, size_t seed)
{
	Matrix matrix;
	size_t i;
	int level;

	for (i = 0; i < size; i++) {
		if (i % 32 == 0)
			put_u16(&matrix.encoded, 0x1400);
		level = static_cast<int>((i * 37 + i * i * 11 + seed) % 255) - 127;
		matrix.encoded.push_back(static_cast<uint8_t>(level));
		matrix.values.push_back(std::ldexp(level, -10));
	}

	return matrix;
}

/** @brief Writes BF16 values by hand: the upper half of each FP32. */

static Matrix make_bf16(size_t size, size_t seed)
{
	Matrix matrix;
	uint32_t bits;

	for (float value : pattern(size, seed)) {
		memcpy(&bits, &value, sizeof(bits));
		put_u16(&matrix.encoded, bits >> 16);
		matrix.values.push_back(value);
	}

	return matrix;
}

static Weights make_weights(void)
{
	Weights w;

	w.table = make_iq4_nl(table_rows * D, 1);
	w.key = make_q8_0(H * HS, 2);
	w.value = make_q8_0(H * H, 3);
	w.conv = make_bf16(K * HS, 4);
	w.norm_key = pattern(HS, 5);
	w.norm_query = pattern(HS, 6);
	w.norm_conv = pattern(HS, 7);
	for (floats *norm : {&w.norm_key, &w.norm_query, &w.norm_conv})
		for (float &value : *norm)
			value = 1.0f + value / 4.0f;

	return w;
}

/** @brief Multiplies modulo 2^64 with 32-bit halves. */

static uint64_t multiply(uint64_t a, uint64_t b)
{
	const uint64_t low = 0xffffffff;
	const uint64_t middle = ((a >> 32) * (b & low) + (a & low) * (b >> 32)) & low;

	return (a & low) * (b & low) + (middle << 32);
}

/** @brief Computes the table row of one head for the last token of a complete sequence. */

static int32_t scalar_row(const ints &tokens, size_t at, size_t head, int32_t image_token)
{
	const size_t length = head / P + 2;
	uint64_t window[G], mixed = 0;
	size_t i, j;

	for (i = 0; i < length; i++) {
		if (i > at) {
			window[i] = eos;
			continue;
		}
		window[i] = static_cast<uint64_t>(tokens[at - i] == placeholder ? image_token : tokens[at - i]);
	}

	/* Everything before an EOS of the past is hidden. */

	for (i = 1; i < length; i++)
		if (window[i] == static_cast<uint64_t>(eos))
			for (j = i; j < length; j++)
				window[j] = eos;

	for (i = 0; i < length; i++)
		mixed ^= multiply(window[i], multipliers[i]);

	return static_cast<int32_t>(mixed % vocab_sizes[head] + offsets[head]);
}

static ints scalar_rows(const ints &tokens, int32_t image_token)
{
	ints rows;
	size_t t, head;

	for (t = 0; t < tokens.size(); t++)
		for (head = 0; head < N; head++)
			rows.push_back(scalar_row(tokens, t, head, image_token));

	return rows;
}

/** @brief Rounds to a number of significant bits, ties to even. */

static double round_bits(double value, int bits)
{
	int exponent;
	const double mantissa = std::frexp(value, &exponent);

	return std::ldexp(std::nearbyint(std::ldexp(mantissa, bits)), exponent - bits);
}

/** @brief Rounds each group of 32 values as GGML does before a product with Q8_0 weights. */

static doubles round_q8_0(const doubles &in)
{
	doubles out(in.size());
	size_t block, i;
	double top, step;

	for (block = 0; block < in.size(); block += 32) {
		top = 0;
		for (i = block; i < block + 32; i++)
			top = std::max(top, std::fabs(in[i]));
		step = round_bits(top / 127.0, 11);
		for (i = block; i < block + 32; i++)
			out[i] = top > 0 ? std::nearbyint(in[i] * 127.0 / top) * step : 0;
	}

	return out;
}

static doubles scalar_product(const doubles &matrix, const doubles &in)
{
	doubles out(matrix.size() / in.size());
	size_t row, i;

	for (row = 0; row < out.size(); row++)
		for (i = 0; i < in.size(); i++)
			out[row] += matrix[row * in.size() + i] * in[i];

	return out;
}

/** @brief Normalizes each stream of one token on its own, then applies its weight. */

static doubles scalar_norm(const doubles &x, const floats &weight)
{
	doubles out(HS);
	size_t s, h;
	double sum;

	for (s = 0; s < S; s++) {
		sum = 0;
		for (h = 0; h < H; h++)
			sum += x[s * H + h] * x[s * H + h];
		for (h = 0; h < H; h++)
			out[s * H + h] = x[s * H + h] / std::sqrt(sum / H + eps) * weight[s * H + h];
	}

	return out;
}

static double sigmoid(double x)
{
	return 1.0 / (1.0 + std::exp(-x));
}

/** @brief Computes the gated value of one token, [H, S]. */

static doubles scalar_gated(const Weights &w, const ints &rows, size_t t, const doubles &x,
			    const Options &options)
{
	doubles embedding, key, query, value, gated(HS);
	size_t head, s, h;
	double dot, gate;

	for (head = 0; head < N; head++)
		for (h = 0; h < D; h++)
			embedding.push_back(w.table.values[static_cast<size_t>(rows[t * N + head]) * D + h] *
					    (options.scaled ? table_scale : 1.0f));
	if (options.quantized)
		embedding = round_q8_0(embedding);

	key = scalar_norm(scalar_product(w.key.values, embedding), w.norm_key);
	query = scalar_norm(x, w.norm_query);
	value = scalar_product(w.value.values, embedding);

	for (s = 0; s < S; s++) {
		dot = 0;
		for (h = 0; h < H; h++)
			dot += key[s * H + h] * query[s * H + h];
		dot /= std::sqrt(static_cast<double>(H));
		gate = sigmoid(std::copysign(std::sqrt(std::max(std::fabs(dot), 1e-6)), dot));
		for (h = 0; h < H; h++)
			gated[s * H + h] = value[h] * gate;
	}

	return gated;
}

/** @brief Computes a complete sequence at once, from its start. */

static Expected scalar_run(const Weights &w, const ints &tokens, const floats &x,
			   const Options &options)
{
	const ints rows = scalar_rows(tokens, image);
	std::vector<doubles> gated, normalized;
	Expected expected;
	size_t t, c, k, back;
	double sum, slack, in, low, high;

	for (t = 0; t < tokens.size(); t++) {
		gated.push_back(scalar_gated(w, rows, t,
					     doubles(x.begin() + static_cast<ptrdiff_t>(t * HS),
						     x.begin() + static_cast<ptrdiff_t>((t + 1) * HS)),
					     options));
		normalized.push_back(scalar_norm(gated[t], w.norm_conv));

		for (c = 0; c < HS; c++) {
			sum = 0;
			slack = 0;
			for (k = 0; k < K; k++) {
				back = (K - 1 - k) * G;
				if (back > t)
					continue;
				in = normalized[t - back][c];
				if (options.quantized) {

					/* GGML rounds its own FP32 value, which may be on the other side. */

					low = round_bits(in * (1 - 4e-6), 8);
					high = round_bits(in * (1 + 4e-6), 8);
					slack += std::fabs(w.conv.values[c * K + k] * (high - low));
					in = round_bits(in, 8);
				}
				sum += w.conv.values[c * K + k] * in;
			}
			expected.out.push_back(x[t * HS + c] + gated[t][c] + sum * sigmoid(sum));

			/* The slope of SiLU never exceeds 1.1. */

			expected.slack.push_back(1.1 * slack);
		}
	}

	return expected;
}

/** @brief Compares the output of some tokens with the same ones of the scalar reference. */

static void check_values(const floats &got, const Expected &want, size_t first, size_t count,
			 const char *what)
{
	size_t i, at;

	if (got.size() != count * HS) {
		check(false, what);
		return;
	}

	for (i = 0; i < got.size(); i++) {
		at = first * HS + i;
		if (!(std::fabs(got[i] - want.out[at]) <=
		      tolerance * (1.0 + std::fabs(want.out[at])) + want.slack[at])) {
			fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g\n", what, at,
				static_cast<double>(got[i]), want.out[at]);
			check(false, what);
			return;
		}
	}
}

/** @brief Adds a tensor that holds the given bytes. */

static void add_bytes(gguf_context *meta, ggml_context *ctx, const Options &options,
		      const char *name, ggml_type type, size_t ne0, size_t ne1, const bytes &data)
{
	ggml_tensor *tensor;

	if (options.skip && !strcmp(options.skip, name))
		return;

	tensor = ggml_new_tensor_2d(ctx, type, static_cast<int64_t>(ne0), static_cast<int64_t>(ne1));
	ggml_set_name(tensor, name);
	if (ggml_nbytes(tensor) != data.size()) {
		check(false, "fixture tensor size");
		return;
	}
	memcpy(tensor->data, data.data(), data.size());
	gguf_add_tensor(meta, tensor);
}

/** @brief Adds an F32 tensor. */

static void add_floats(gguf_context *meta, ggml_context *ctx, const Options &options,
		       const char *name, size_t ne0, size_t ne1, const floats &values)
{
	bytes data(values.size() * sizeof(float));

	memcpy(data.data(), values.data(), data.size());
	add_bytes(meta, ctx, options, name, GGML_TYPE_F32, ne0, ne1, data);
}

/** @brief Adds a matrix, in its quantized type or in F32. */

static void add_matrix(gguf_context *meta, ggml_context *ctx, const Options &options,
		       const char *name, ggml_type type, size_t ne0, size_t ne1, const Matrix &matrix)
{
	if (options.quantized)
		add_bytes(meta, ctx, options, name, type, ne0, ne1, matrix.encoded);
	else
		add_floats(meta, ctx, options, name, ne0, ne1,
			   floats(matrix.values.begin(), matrix.values.end()));
}

/** @brief Writes a package. The table is its last tensor. */

static bool write_package(const char *path, const Weights &w, const Options &options)
{
	const ggml_init_params params = {4 * 1024 * 1024, NULL, false};
	const int32_t layer = 1;
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();
	Matrix table = w.table;
	bool ok;

	gguf_set_val_str(meta, "general.architecture", "qwen4exp");
	gguf_set_val_u32(meta, "snr.ple_package.version", 1);
	gguf_set_val_u32(meta, "snr.ple_package.layer", 1);
	gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
	gguf_set_val_u32(meta, "qwen4exp.embedding_length_per_layer_input", D);
	gguf_set_val_u32(meta, "qwen4exp.hyper_connection.count", S);
	gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", eps);
	gguf_set_arr_data(meta, "qwen4exp.ple.layers", GGUF_TYPE_INT32, &layer, 1);
	gguf_set_val_u32(meta, "qwen4exp.ple.ngram_size", G);
	gguf_set_val_u32(meta, "qwen4exp.ple.heads_per_ngram", P);
	gguf_set_val_u32(meta, "qwen4exp.ple.conv_kernel", K);
	gguf_set_val_u32(meta, "qwen4exp.ple.eos_token_id", eos);
	gguf_set_val_u32(meta, "qwen4exp.ple.image_token_id", image);
	gguf_set_arr_data(meta, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT64, multipliers, G);
	gguf_set_arr_data(meta, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, offsets, N);
	gguf_set_arr_data(meta, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT64, vocab_sizes, N);
	if (options.edit)
		options.edit(meta);

	/* An infinite FP16 scale, in the first block of the row. */

	if (options.bad_row >= 0) {
		const size_t at = static_cast<size_t>(options.bad_row) * table.encoded.size() / table_rows;

		table.encoded[at] = 0x00;
		table.encoded[at + 1] = 0x7c;
	}

	add_matrix(meta, ctx, options, "blk.1.ple_key.weight", GGML_TYPE_Q8_0,
		   options.transposed ? HS : H, options.transposed ? H : HS, w.key);
	add_matrix(meta, ctx, options, "blk.1.ple_value.weight", GGML_TYPE_Q8_0, H, H, w.value);

	/* A norm is accepted flat, as converted, and already reshaped. */

	if (options.mistyped)
		add_bytes(meta, ctx, options, "blk.1.ple_norm_key.weight", GGML_TYPE_F16, HS, 1,
			  bytes(HS * 2));
	else
		add_floats(meta, ctx, options, "blk.1.ple_norm_key.weight", HS, 1, w.norm_key);
	add_floats(meta, ctx, options, "blk.1.ple_norm_query.weight", H, S, w.norm_query);
	add_floats(meta, ctx, options, "blk.1.ple_norm_conv.weight", HS, 1, w.norm_conv);
	add_matrix(meta, ctx, options, "blk.1.ple_conv1d.weight", GGML_TYPE_BF16, K, HS, w.conv);
	if (options.scaled)
		add_floats(meta, ctx, options, "per_layer_token_embd.scale", 1, 1, {table_scale});
	if (options.extra)
		add_floats(meta, ctx, options, options.extra, 1, 1, {1.0f});
	add_matrix(meta, ctx, options, "per_layer_token_embd.weight", GGML_TYPE_IQ4_NL, D, table_rows,
		   table);

	ok = gguf_write_to_file(meta, path, false);
	gguf_free(meta);
	ggml_free(ctx);

	return ok;
}

/** @brief Gives a sequence with EOS, placeholders and ids whose products wrap. */

static ints make_tokens(void)
{
	return {5, 248319, 17, eos, 42, 43, placeholder, placeholder, 99, 1, 0, 248000, eos, eos, 7, 8};
}

/** @brief Checks the row indices, and what an EOS hides. */

static void test_rows(const PleStage &stage)
{
	const ints tokens = make_tokens();
	SequenceState state;
	ints rows, start;
	size_t head;

	stage.reset(&state);
	check(!stage.rows(tokens, state, &rows), "rows status");
	check(rows == scalar_rows(tokens, image), "rows");
	check(state.position == 0 && state.previous == ints({-1, -1}), "rows modifies the state");

	/* Before the start and after an EOS, the window is the same. */

	check(!stage.rows({42}, state, &start), "start rows status");
	check(!stage.rows({6, eos, 42}, state, &rows), "EOS rows status");
	for (head = 0; head < N; head++)
		check(rows[2 * N + head] == start[head], "an EOS does not hide the past");

	/* The past can also come from the state. */

	state.previous = {eos, 6};
	check(!stage.rows({42}, state, &rows), "state rows status");
	check(rows == start, "an EOS of the state does not hide the past");
	state.previous = {42, 5};
	check(!stage.rows({43}, state, &rows), "continued rows status");
	for (head = 0; head < N; head++)
		check(rows[head] == scalar_row({5, 42, 43}, 2, head, image), "continued rows");
}

/** @brief Runs a sequence in chunks and compares each one with the complete reference. */

static void test_chunks(const PleStage &stage, const ints &tokens, const floats &x,
			const Expected &want, const std::vector<size_t> &sizes, const char *what)
{
	SequenceState state;
	floats out;
	size_t first = 0;

	stage.reset(&state);
	for (size_t size : sizes) {
		const auto token = tokens.begin() + static_cast<ptrdiff_t>(first);
		const auto row = x.begin() + static_cast<ptrdiff_t>(first * HS);

		if (stage.run(ints(token, token + static_cast<ptrdiff_t>(size)),
			      static_cast<int64_t>(first),
			      floats(row, row + static_cast<ptrdiff_t>(size * HS)), &state, &out) < 0) {
			check(false, what);
			return;
		}
		check_values(out, want, first, size, what);
		first += size;
	}
	check(first == tokens.size() && state.position == static_cast<int64_t>(first), what);
	check(state.previous == ints({8, 7}), what);
}

/** @brief Checks that the refused runs change neither the state nor the output. */

static void test_refused_runs(const PleStage &stage)
{
	const floats x = pattern(2 * HS, 50);
	const floats kept = {1.0f, 2.0f};
	SequenceState state, before, other;
	floats out, bad;

	stage.reset(&state);
	check(!stage.run({placeholder, 3}, 0, x, &state, &out), "first run");
	check(state.previous == ints({3, image}), "the state does not hold the image token");
	before = state;
	out = kept;

	check_rejected(stage.run({4, 5}, 0, x, &state, &out), "do not follow", "run accepts a past position");
	check_rejected(stage.run({4, 5}, 3, x, &state, &out), "do not follow", "run accepts a gap");
	check_rejected(stage.run({}, 2, {}, &state, &out), "1 to 512", "run accepts no token");
	check_rejected(stage.run(ints(513, 1), 2, floats(513 * HS), &state, &out), "1 to 512",
		       "run accepts too many tokens");
	check_rejected(stage.run({4, -2}, 2, x, &state, &out), "invalid PLE token",
		       "run accepts a negative token");
	check_rejected(stage.run({4}, 2, x, &state, &out), "do not match", "run accepts extra streams");
	bad = x;
	bad[1] = NAN;
	check_rejected(stage.run({4, 5}, 2, bad, &state, &out), "non-finite",
		       "run accepts a non-finite value");

	/* A finite history that overflows in the convolution: the failure comes after the graph. */

	other = state;
	other.history.assign(other.history.size(), 3e38f);
	check_rejected(stage.run({4, 5}, 2, x, &other, &out), "non-finite PLE result",
		       "run accepts an overflow");
	check(other.position == 2 && other.previous == before.previous &&
	      other.history == floats(before.history.size(), 3e38f), "an overflow changes the state");

	check(state.position == before.position && state.previous == before.previous &&
	      state.history == before.history, "a refused run changes the state");
	check(out == kept, "a refused run changes the output");

	other = state;
	other.layer = 2;
	check_rejected(stage.run({4, 5}, 2, x, &other, &out), "belongs to block 2",
		       "run accepts the state of another block");
	other = state;
	other.history.pop_back();
	check_rejected(stage.run({4, 5}, 2, x, &other, &out), "does not match the model",
		       "run accepts a shorter history");
	other = state;
	other.previous.push_back(1);
	check_rejected(stage.run({4, 5}, 2, x, &other, &out), "does not match the model",
		       "run accepts a longer past");
	other = state;
	other.history[0] = INFINITY;
	check_rejected(stage.run({4, 5}, 2, x, &other, &out), "non-finite",
		       "run accepts a non-finite history");
	other = state;
	other.position = INT32_MAX - 1;
	check_rejected(stage.run({4, 5}, INT32_MAX - 1, x, &other, &out), "out of range",
		       "run accepts a position overflow");
}

/** @brief Compares one valid package with the scalar reference, in every chunking. */

static void test_package(const char *path, const Weights &w, const Options &options)
{
	const ints tokens = make_tokens();
	const floats x = pattern(tokens.size() * HS, 40);
	const Expected want = scalar_run(w, tokens, x, options);
	PleStage stage = {};

	fprintf(stderr, "%s package\n", options.quantized ? "IQ4_NL/Q8_0/BF16" : "F32");
	if (!write_package(path, w, options) || PleStage::create(&stage, path) < 0) {
		check(false, "create");
		stage.close();
		return;
	}
	check(stage.history() == static_cast<int64_t>(past), "history length");

	test_rows(stage);
	test_chunks(stage, tokens, x, want, {16}, "single run");
	test_chunks(stage, tokens, x, want, {5, 1, 10}, "chunks");
	test_chunks(stage, tokens, x, want, std::vector<size_t>(16, 1), "sequential");
	test_refused_runs(stage);

	stage.close();
}

/** @brief Without an image token, a placeholder must hash EOS. */

static void test_no_image(const char *path, const Weights &w)
{
	const ints tokens = {5, 6, placeholder, 7, 8};
	Options options = valid_quantized;
	PleStage stage = {};
	SequenceState state;
	ints rows;

	options.edit = [](gguf_context *meta) {
		gguf_remove_key(meta, "qwen4exp.ple.image_token_id");
	};
	if (!write_package(path, w, options) || PleStage::create(&stage, path) < 0) {
		check(false, "create without an image token");
	} else {
		stage.reset(&state);
		check(!stage.rows(tokens, state, &rows), "rows without an image token");
		check(rows == scalar_rows(tokens, eos), "a placeholder is not an EOS");
	}
	stage.close();
}

/** @brief Proves that only the selected rows are checked, then that a bad one is refused. */

static void test_bad_rows(const char *path, const Weights &w)
{
	const int32_t selected = scalar_row({42}, 0, 1, image);
	const floats x = pattern(HS, 50);
	Options options = valid_quantized;
	PleStage stage = {};
	SequenceState state;
	floats out;

	options.bad_row = used_rows;
	if (!write_package(path, w, options) || PleStage::create(&stage, path) < 0) {
		check(false, "create checks a row that is not selected");
	} else {
		stage.reset(&state);
		check(!stage.run({42}, 0, x, &state, &out), "run checks a row that is not selected");
	}
	stage.close();

	options.bad_row = selected;
	if (!write_package(path, w, options) || PleStage::create(&stage, path) < 0) {
		check(false, "create checks the table");
	} else {
		stage.reset(&state);
		check_rejected(stage.run({42}, 0, x, &state, &out), "table row", "run accepts a bad row");
		check(state.position == 0 && state.previous == ints({-1, -1}),
		      "a bad row changes the state");
	}
	stage.close();
}

/** @brief Checks that a file is refused for a reason, not only because of another defect. */

static void check_refused(const char *path, uint32_t layer, const char *reason, const char *what)
{
	PleStage stage = {};
	const int rc = PleStage::create(&stage, path, layer);

	check_rejected(rc, reason, what);
	stage.close();
}

/** @brief Changes one metadata field at a time. */

static void test_metadata(const char *path, const Weights &w)
{
	const struct {
		void (*edit)(gguf_context *meta);
		const char *reason;
		const char *what;
	} refused[] = {
		{[](gguf_context *meta) { gguf_set_val_str(meta, "general.architecture", "qwen3"); },
		 "expected qwen4exp", "create accepts another architecture"},
		{[](gguf_context *meta) { gguf_remove_key(meta, "snr.ple_package.version"); },
		 "ple_package.version", "create accepts a missing version"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "snr.ple_package.version", 2); },
		 "ple_package.version", "create accepts version 2"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "snr.ple_package.layer", 0); },
		 "holds block 0", "create accepts another block"},
		{[](gguf_context *meta) {
			const int32_t layer = 2;

			gguf_set_arr_data(meta, "qwen4exp.ple.layers", GGUF_TYPE_INT32, &layer, 1);
		 }, "not the PLE block", "create accepts a block without PLE"},
		{[](gguf_context *meta) {
			const int32_t layers[2] = {1, 2};

			gguf_set_arr_data(meta, "qwen4exp.ple.layers", GGUF_TYPE_INT32, layers, 2);
		 }, "wrong length", "create accepts two PLE blocks"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.ple.ngram_size", 1); },
		 "ngram_size", "create accepts unigrams"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.ple.ngram_size", 4); },
		 "layer_multipliers", "create accepts missing multipliers"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.ple.heads_per_ngram", 64); },
		 "too many PLE heads", "create accepts too many heads"},
		{[](gguf_context *meta) { gguf_set_val_i32(meta, "qwen4exp.ple.eos_token_id", eos); },
		 "eos_token_id", "create accepts a mistyped EOS"},
		{[](gguf_context *meta) { gguf_set_val_str(meta, "qwen4exp.ple.image_token_id", "x"); },
		 "image_token_id", "create accepts a mistyped image token"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.ple.conv_kernel", 0); },
		 "conv_kernel", "create accepts an empty kernel"},
		{[](gguf_context *meta) {
			gguf_set_val_u32(meta, "qwen4exp.embedding_length_per_layer_input", D / 2);
		 }, "do not fill", "create accepts narrow heads"},
		{[](gguf_context *meta) {
			gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", 0.0f);
		 }, "RMSNorm epsilon", "create accepts a null epsilon"},
		{[](gguf_context *meta) {
			const uint32_t narrow[G] = {1, 2, 3};

			gguf_set_arr_data(meta, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT32,
					  narrow, G);
		 }, "layer_multipliers", "create accepts 32-bit multipliers"},
		{[](gguf_context *meta) {
			const uint64_t sizes[N] = {7, 0, 13, 5};

			gguf_set_arr_data(meta, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT64, sizes, N);
		 }, "invalid row range", "create accepts an empty head"},
		{[](gguf_context *meta) {
			const uint64_t starts[N] = {0, 7, 18, UINT64_MAX};

			gguf_set_arr_data(meta, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, starts, N);
		 }, "invalid row range", "create accepts an offset that wraps"},
		{[](gguf_context *meta) {
			const uint64_t starts[N] = {0, 7, 18, table_rows - 4};

			gguf_set_arr_data(meta, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, starts, N);
		 }, "shorter than its head ranges", "create accepts rows after the table"},
	};
	Options options = valid_quantized;

	for (const auto &test : refused) {
		options.edit = test.edit;
		if (write_package(path, w, options))
			check_refused(path, 1, test.reason, test.what);
		else
			check(false, "write refused fixture");
	}
}

/** @brief Changes the tensors, then cuts the file. */

static void test_tensors(const char *path, const Weights &w)
{
	Options options = valid_quantized;
	struct stat st;

	for (const char *name : {"blk.1.ple_key.weight", "blk.1.ple_value.weight",
				 "blk.1.ple_norm_key.weight", "blk.1.ple_norm_query.weight",
				 "blk.1.ple_norm_conv.weight", "blk.1.ple_conv1d.weight",
				 "per_layer_token_embd.weight"}) {
		options.skip = name;
		check(write_package(path, w, options), "write incomplete fixture");
		check_refused(path, 1, name, "create accepts a missing weight");
	}

	options = valid_quantized;
	options.extra = "blk.2.ple_key.weight";
	check(write_package(path, w, options), "write fixture with a second block");
	check_refused(path, 1, "unexpected tensor", "create accepts a tensor of another block");

	options = valid_quantized;
	options.transposed = true;
	check(write_package(path, w, options), "write transposed fixture");
	check_refused(path, 1, "shape/type mismatch", "create accepts a transposed weight");

	options = valid_quantized;
	options.mistyped = true;
	check(write_package(path, w, options), "write mistyped fixture");
	check_refused(path, 1, "shape/type mismatch", "create accepts an F16 norm");

	check(write_package(path, w, valid_quantized), "write fixture");
	check_refused(path, 0, "holds block 1", "create reads block 1 as block 0");

	/* The table is last, with less than 32 bytes of padding: this cuts its last rows. */

	if (stat(path, &st) || truncate(path, st.st_size - 64)) {
		check(false, "truncate the table");
		return;
	}
	check_refused(path, 1, "truncated PLE weight: per_layer_token_embd.weight",
		      "create accepts a truncated table");
	if (truncate(path, 100)) {
		check(false, "truncate the metadata");
		return;
	}
	check_refused(path, 1, "invalid PLE weight package", "create accepts truncated metadata");
	if (truncate(path, 0)) {
		check(false, "empty the file");
		return;
	}
	check_refused(path, 1, "not a regular file", "create accepts an empty file");
}

SP_PROGRAM int main(void)
{
	char path[] = "/tmp/snr-ple-test-XXXXXX";
	const Weights w = make_weights();
	int fd;

	sp_init();
	fd = mkstemp(path);
	if (fd < 0) {
		perror("mkstemp");
		return 1;
	}
	::close(fd);

	test_package(path, w, valid_f32);
	test_package(path, w, valid_quantized);
	test_no_image(path, w);
	test_bad_rows(path, w);
	test_metadata(path, w);
	test_tensors(path, w);

	unlink(path);
	fprintf(stderr, "SNR PLE: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
