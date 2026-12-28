/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Compares the linear-attention input stage with scalar formulas that do not use GGML. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <server/snr/linear_attn.h>

#include <ggml-cpu.h>

#include <stdlib.h>
#include <unistd.h>
#include <cmath>

using snr::linear::InputResult;
using snr::linear::InputStage;
using snr::linear::SequenceState;

typedef std::vector<float> floats;
typedef std::vector<double> doubles;

/* All the dimensions differ, so that a swapped one changes a shape. */

constexpr size_t H = 6;
constexpr size_t D = 2;
constexpr size_t NK = 1;
constexpr size_t NV = 5;
constexpr size_t K = 4;
constexpr size_t T = 7;
constexpr size_t C = D * (2 * NK + NV);
constexpr size_t V = D * NV;

static int failures;

/** @brief The weights of the stage, rows stored one after the other. */

struct Weights {
	floats qkv;
	floats z;
	floats beta;
	floats alpha;
	floats conv;
	floats dt;
	floats a;
};

/** @brief How a fixture differs from a valid model with separate weights. */

struct Fixture {
	bool merged;
	bool both;
	bool full_attention;
	bool transposed;
	const char *skip;
};

/** @brief The expected values. The history has the layout of SequenceState. */

struct Reference {
	doubles qkv;
	doubles z;
	doubles beta;
	doubles gate;
	doubles history;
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

/** @brief Checks that a call failed with a pending ValueError, then clears it. */

static void check_rejected(int rc, const char *what)
{
	check(rc == -1 && sp_err_is(&ValueError), what);
	sp_err_clear();
}

/** @brief Compares the size and the values of a result with the scalar reference. */

static void check_values(const floats &got, const doubles &want, const char *what)
{
	size_t i;

	if (got.size() != want.size()) {
		fprintf(stderr, "%s: got %zu values, expected %zu\n", what, got.size(), want.size());
		check(false, what);
		return;
	}

	for (i = 0; i < want.size(); i++) {
		if (!(std::fabs(got[i] - want[i]) <= 1e-5 * (1.0 + std::fabs(want[i])))) {
			fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g\n", what, i,
				static_cast<double>(got[i]), want[i]);
			check(false, what);
			return;
		}
	}
}

/** @brief Gives deterministic values in [-1.375, 1.375], exact in FP32. */

static floats pattern(size_t size, size_t seed)
{
	floats values(size);
	size_t i;

	for (i = 0; i < size; i++)
		values[i] = (static_cast<float>((i * 7 + i * i * 3 + seed * 5) % 23) - 11.0f) / 8.0f;

	return values;
}

static Weights make_weights(void)
{
	Weights w;

	w.qkv = pattern(H * C, 1);
	w.z = pattern(H * V, 2);
	w.beta = pattern(H * NV, 3);
	w.alpha = pattern(H * NV, 4);
	w.conv = pattern(K * C, 5);
	w.dt = pattern(NV, 6);

	/* As converted: -exp(A_log), always negative. */

	w.a = pattern(NV, 7);
	for (float &value : w.a)
		value = -2.0f - value;

	return w;
}

/** @brief Multiplies each input row by a matrix. */

static doubles scalar_project(const floats &matrix, const floats &x)
{
	const size_t rows = matrix.size() / H;
	doubles out(x.size() / H * rows);
	size_t t, r, h;

	for (t = 0; t < x.size() / H; t++)
		for (r = 0; r < rows; r++)
			for (h = 0; h < H; h++)
				out[t * rows + r] += static_cast<double>(matrix[r * H + h]) * x[t * H + h];

	return out;
}

static double sigmoid(double x)
{
	return 1.0 / (1.0 + std::exp(-x));
}

/** @brief Computes a whole sequence from its first token, with zeros before it. */

static Reference scalar_stage(const Weights &w, const floats &x)
{
	const size_t tokens = x.size() / H;
	const doubles raw = scalar_project(w.qkv, x);
	const doubles alpha = scalar_project(w.alpha, x);
	Reference out;
	double sum;
	size_t t, c, k, i;

	out.z = scalar_project(w.z, x);
	out.beta = scalar_project(w.beta, x);
	for (double &value : out.beta)
		value = sigmoid(value);

	for (i = 0; i < alpha.size(); i++)
		out.gate.push_back(std::log1p(std::exp(alpha[i] + w.dt[i % NV])) * w.a[i % NV]);

	/* The last kernel value applies to the current token, the first to the oldest one. */

	for (t = 0; t < tokens; t++) {
		for (c = 0; c < C; c++) {
			sum = 0;
			for (k = 0; k < K; k++)
				if (t + k >= K - 1)
					sum += w.conv[c * K + k] * raw[(t + k - (K - 1)) * C + c];
			out.qkv.push_back(sum * sigmoid(sum));
		}
	}

	for (c = 0; c < C; c++)
		for (k = 0; k < K - 1; k++)
			out.history.push_back(tokens + k >= K - 1 ?
					      raw[(tokens + k - (K - 1)) * C + c] : 0.0);

	return out;
}

/** @brief Adds an FP32 tensor, unless the fixture leaves it out. */

static void add_tensor(gguf_context *meta, ggml_context *ctx, const Fixture &fixture,
		       const char *name, const floats &values, size_t input)
{
	ggml_tensor *tensor;

	if (fixture.skip && !strcmp(fixture.skip, name))
		return;

	tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, static_cast<int64_t>(input),
				    static_cast<int64_t>(values.size() / input));
	ggml_set_name(tensor, name);
	memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
	gguf_add_tensor(meta, tensor);
}

static floats concat(const floats &first, const floats &second)
{
	floats out = first;

	out.insert(out.end(), second.begin(), second.end());

	return out;
}

/** @brief Writes a synthetic model as one unsplit file. */

static void write_model(const char *path, const Weights &w, const Fixture &fixture)
{
	ggml_init_params params = {1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();
	const int8_t recurrent[2] = {static_cast<int8_t>(!fixture.full_attention), 1};

	gguf_set_val_str(meta, "general.architecture", "qwen4exp");
	gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
	gguf_set_val_u32(meta, "qwen4exp.ssm.state_size", D);
	gguf_set_val_u32(meta, "qwen4exp.ssm.group_count", NK);
	gguf_set_val_u32(meta, "qwen4exp.ssm.time_step_rank", NV);
	gguf_set_val_u32(meta, "qwen4exp.ssm.conv_kernel", K);
	gguf_set_val_u32(meta, "qwen4exp.ssm.inner_size", V);
	gguf_set_arr_data(meta, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, recurrent, 2);

	if (fixture.merged || fixture.both) {
		add_tensor(meta, ctx, fixture, "blk.0.attn_qkv_gate.weight", concat(w.qkv, w.z), H);
		add_tensor(meta, ctx, fixture, "blk.0.ssm_beta_alpha.weight", concat(w.beta, w.alpha), H);
	}
	if (!fixture.merged) {
		add_tensor(meta, ctx, fixture, "blk.0.attn_qkv.weight", w.qkv, H);
		add_tensor(meta, ctx, fixture, "blk.0.attn_gate.weight", w.z, H);
		add_tensor(meta, ctx, fixture, "blk.0.ssm_beta.weight", w.beta, H);
		add_tensor(meta, ctx, fixture, "blk.0.ssm_alpha.weight", w.alpha, H);
	}
	add_tensor(meta, ctx, fixture, "blk.0.ssm_conv1d.weight", w.conv, fixture.transposed ? C : K);
	add_tensor(meta, ctx, fixture, "blk.0.ssm_dt.bias", w.dt, NV);
	add_tensor(meta, ctx, fixture, "blk.0.ssm_a", w.a, NV);

	check(gguf_write_to_file(meta, path, false), "write fixture");
	gguf_free(meta);
	ggml_free(ctx);
}

/** @brief Runs a sequence in chunks and compares the joined rows and the final state. */

static void test_chunks(const InputStage &stage, const Weights &w, const std::vector<size_t> &chunks,
			const char *what)
{
	const floats x = pattern(T * H, 8);
	const Reference want = scalar_stage(w, x);
	SequenceState state = {};
	InputResult part, all;
	size_t at = 0;

	fprintf(stderr, "sequence: %s\n", what);
	stage.reset(&state);
	for (size_t tokens : chunks) {
		const floats input(x.data() + at * H, x.data() + (at + tokens) * H);

		if (stage.run(input, &state, &part) < 0) {
			check(false, "run");
			return;
		}
		check(part.qkv.size() == tokens * C && part.z.size() == tokens * V &&
		      part.beta.size() == tokens * NV && part.gate.size() == tokens * NV,
		      "chunk shapes");
		all.qkv = concat(all.qkv, part.qkv);
		all.z = concat(all.z, part.z);
		all.beta = concat(all.beta, part.beta);
		all.gate = concat(all.gate, part.gate);
		at += tokens;
	}

	check(at == T && state.tokens == static_cast<int64_t>(T), "token count");
	check_values(all.qkv, want.qkv, "qkv");
	check_values(all.z, want.z, "z");
	check_values(all.beta, want.beta, "beta");
	check_values(all.gate, want.gate, "gate");
	check_values(state.history, want.history, "history");
}

/** @brief Checks the refused inputs and states, and that they do not advance the sequence. */

static void test_refusals(const InputStage &stage)
{
	const InputStage unloaded = {};
	const floats x = pattern(2 * H, 8);
	SequenceState state = {}, before, bad;
	InputResult out;
	floats input;

	stage.reset(&state);
	check(!stage.run(x, &state, &out), "first run");
	before = state;

	check_rejected(stage.run(floats(), &state, &out), "run accepts an empty input");
	input = x;
	input.pop_back();
	check_rejected(stage.run(input, &state, &out), "run accepts an incomplete token");
	input = floats((snr::linear::max_tokens + 1) * H);
	check_rejected(stage.run(input, &state, &out), "run accepts too many tokens");
	input = x;
	input[1] = NAN;
	check_rejected(stage.run(input, &state, &out), "run accepts a NaN input");
	input[1] = INFINITY;
	check_rejected(stage.run(input, &state, &out), "run accepts an infinite input");
	check(state.history == before.history && state.tokens == before.tokens,
	      "a refused input changes the state");

	bad = before;
	bad.history.pop_back();
	check_rejected(stage.run(x, &bad, &out), "run accepts a state of the wrong size");
	bad = {};
	check_rejected(stage.run(x, &bad, &out), "run accepts a state without reset");
	bad = before;
	bad.history[0] = NAN;
	check_rejected(stage.run(x, &bad, &out), "run accepts a NaN state");
	check(bad.tokens == before.tokens, "a refused state advances");

	check_rejected(unloaded.run(x, &state, &out), "run accepts a stage without weights");
}

static void test_model(ggml_backend_t backend, const char *path, const Weights &w, bool merged)
{
	Fixture fixture = {};
	InputStage stage = {};

	fprintf(stderr, "%s weights\n", merged ? "merged" : "separate");
	fixture.merged = merged;
	write_model(path, w, fixture);
	if (InputStage::create(&stage, backend, {path}) < 0) {
		check(false, "create");
		stage.close();
		return;
	}

	check(stage.hidden == static_cast<int64_t>(H) && stage.kernel == static_cast<int64_t>(K) &&
	      stage.channels() == static_cast<int64_t>(C) &&
	      stage.value_dim() == static_cast<int64_t>(V), "dimensions");

	/* Chunks shorter and longer than the history of K - 1 tokens. */

	test_chunks(stage, w, {T}, "one run");
	test_chunks(stage, w, {1, 1, 1, 1, 1, 1, 1}, "token by token");
	test_chunks(stage, w, {2, 4, 1}, "uneven chunks");
	test_refusals(stage);

	stage.close();
}

/** @brief Checks that a finite model whose gate overflows fails without advancing. */

static void test_overflow(ggml_backend_t backend, const char *path, Weights w)
{
	const Fixture fixture = {};
	InputStage stage = {};
	SequenceState state = {};
	InputResult out;

	w.dt.assign(NV, 32.0f);
	w.a.assign(NV, -3e38f);
	write_model(path, w, fixture);
	if (InputStage::create(&stage, backend, {path}) < 0) {
		check(false, "create overflow model");
	} else {
		stage.reset(&state);
		check_rejected(stage.run(pattern(H, 8), &state, &out), "run accepts an infinite result");
		check(!state.tokens && state.history == floats((K - 1) * C),
		      "a failed run changes the state");
	}
	stage.close();
}

/** @brief Checks that a model is refused with a ValueError. */

static void check_model(ggml_backend_t backend, const char *path, const Weights &w,
			const Fixture &fixture, const char *what)
{
	InputStage stage = {};

	write_model(path, w, fixture);
	check_rejected(InputStage::create(&stage, backend, {path}), what);
	stage.close();
}

static void test_bad_models(ggml_backend_t backend, const char *path, const Weights &w)
{
	Weights bad = w;
	Fixture fixture = {};

	fixture.both = true;
	check_model(backend, path, w, fixture, "create accepts merged and separate weights");

	fixture = {};
	fixture.full_attention = true;
	check_model(backend, path, w, fixture, "create accepts a full-attention block");

	fixture = {};
	fixture.transposed = true;
	check_model(backend, path, w, fixture, "create accepts a transposed kernel");

	fixture = {};
	fixture.skip = "blk.0.ssm_alpha.weight";
	check_model(backend, path, w, fixture, "create accepts a missing projection");
	fixture.skip = "blk.0.ssm_a";
	check_model(backend, path, w, fixture, "create accepts a missing ssm_a");

	fixture = {};
	bad.conv[3] = NAN;
	check_model(backend, path, bad, fixture, "create accepts a NaN weight");
}

SP_PROGRAM int main(void)
{
	char path[] = "/tmp/snr-linear-attn-XXXXXX";
	const Weights w = make_weights();
	ggml_backend_t backend;
	int fd;

	sp_init();
	backend = ggml_backend_cpu_init();
	if (!backend) {
		fprintf(stderr, "cannot start the CPU backend\n");
		return 1;
	}
	ggml_backend_cpu_set_n_threads(backend, 2);

	fd = mkstemp(path);
	if (fd < 0) {
		perror("mkstemp");
		ggml_backend_free(backend);
		return 1;
	}
	::close(fd);

	test_model(backend, path, w, false);
	test_model(backend, path, w, true);
	test_overflow(backend, path, w);
	test_bad_models(backend, path, w);

	unlink(path);
	ggml_backend_free(backend);
	fprintf(stderr, "SNR linear attention: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
