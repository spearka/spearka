/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Compares the linear-attention stages with scalar formulas that do not use GGML. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <server/snr/linear_attn.h>

#include <ggml-cpu.h>

#include <stdlib.h>
#include <unistd.h>
#include <cmath>

using snr::linear::InputResult;
using snr::linear::InputStage;
using snr::linear::RecurrentStage;
using snr::linear::RecurrentState;
using snr::linear::SequenceState;

typedef std::vector<float> floats;
typedef std::vector<double> doubles;

/*
 * All the dimensions differ, so that a swapped one changes a shape. Several key
 * heads tell the tiled broadcast to the value heads from an interleaved one.
 */

constexpr size_t H = 5;
constexpr size_t D = 3;
constexpr size_t NK = 2;
constexpr size_t NV = 6;
constexpr size_t K = 4;
constexpr size_t T = 7;
constexpr size_t C = D * (2 * NK + NV);
constexpr size_t V = D * NV;

/* Large enough that a missing or misplaced epsilon changes the results. */

constexpr float EPS = 0.0078125f;

/* The recurrence and the norms accumulate more FP32 rounding than the input stage. */

constexpr double RECURRENT_TOLERANCE = 1e-4;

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
	floats norm;
	floats out;
};

/** @brief How a fixture differs from a valid model with separate weights. */

struct Fixture {
	bool merged;
	bool both;
	bool full_attention;
	bool transposed;
	bool no_eps;
	const char *skip;
};

/** @brief One linear-attention block of a model that has several. */

struct Block {
	uint32_t layer;
	Weights weights;
	Fixture fixture;
};

/** @brief Block fields of a model that has several blocks. */

struct Header {
	uint32_t blocks;	/* 0 omits the field. */
	int nextn;		/* MTP blocks included in blocks; -1 omits the field. */
	std::vector<int8_t> recurrent;
	const char *extra;	/* Name of an additional tensor, or NULL. */
};

/** @brief The expected values. The history has the layout of SequenceState. */

struct Reference {
	doubles qkv;
	doubles z;
	doubles beta;
	doubles gate;
	doubles history;
};

/** @brief The expected values of the token mixer. The delta has the layout of RecurrentState. */

struct RecurrentReference {
	doubles output;
	doubles delta;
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

static void check_values(const floats &got, const doubles &want, const char *what,
			 double tolerance = 1e-5)
{
	size_t i;

	if (got.size() != want.size()) {
		fprintf(stderr, "%s: got %zu values, expected %zu\n", what, got.size(), want.size());
		check(false, what);
		return;
	}

	for (i = 0; i < want.size(); i++) {
		if (!(std::fabs(got[i] - want[i]) <= tolerance * (1.0 + std::fabs(want[i])))) {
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

/** @brief Makes the weights of a block. Another seed gives other values. */

static Weights make_weights(size_t seed = 0)
{
	Weights w;

	w.qkv = pattern(H * C, seed + 1);
	w.z = pattern(H * V, seed + 2);
	w.beta = pattern(H * NV, seed + 3);
	w.alpha = pattern(H * NV, seed + 4);
	w.conv = pattern(K * C, seed + 5);
	w.dt = pattern(NV, seed + 6);

	/* As converted: -exp(A_log), always negative. */

	w.a = pattern(NV, seed + 7);
	for (float &value : w.a)
		value = -2.0f - value;

	w.norm = pattern(D, seed + 10);
	w.out = pattern(V * H, seed + 9);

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

/** @brief Divides a head by its L2 norm, with the epsilon under the square root. */

static doubles scalar_unit(const double *head)
{
	doubles out(head, head + D);
	double sum = EPS;

	for (double value : out)
		sum += value * value;
	for (double &value : out)
		value /= std::sqrt(sum);

	return out;
}

/**
 * @brief Computes the token mixer over a whole sequence, from a zero state.
 *
 * For each value head, S maps a key to a value:
 * S = exp(gate) S, then S += beta k (v - k S), then y = q S / sqrt(D).
 */

static RecurrentReference scalar_recurrent(const Weights &w, const floats &x)
{
	const Reference in = scalar_stage(w, x);
	double S[NV][D][D] = {};
	RecurrentReference out;
	size_t t, h, i, j, r;

	for (t = 0; t < x.size() / H; t++) {
		const double *row = in.qkv.data() + t * C;
		doubles core(V);

		for (h = 0; h < NV; h++) {
			const doubles q = scalar_unit(row + (h % NK) * D);
			const doubles k = scalar_unit(row + (NK + h % NK) * D);
			const double *v = row + (2 * NK + h) * D;
			const double decay = std::exp(in.gate[t * NV + h]);
			double y[D] = {}, square = 0;

			for (j = 0; j < D; j++) {
				double recalled = 0;

				for (i = 0; i < D; i++) {
					S[h][i][j] *= decay;
					recalled += k[i] * S[h][i][j];
				}
				for (i = 0; i < D; i++) {
					S[h][i][j] += in.beta[t * NV + h] * k[i] * (v[j] - recalled);
					y[j] += q[i] * S[h][i][j] / std::sqrt(static_cast<double>(D));
				}
				square += y[j] * y[j];
			}

			for (j = 0; j < D; j++)
				core[h * D + j] = y[j] / std::sqrt(square / D + EPS) * w.norm[j] *
						  sigmoid(in.z[t * V + h * D + j]);
		}

		for (r = 0; r < H; r++) {
			double sum = 0;

			for (i = 0; i < V; i++)
				sum += w.out[r * V + i] * core[i];
			out.output.push_back(sum);
		}
	}

	for (h = 0; h < NV; h++)
		for (j = 0; j < D; j++)
			for (i = 0; i < D; i++)
				out.delta.push_back(S[h][i][j]);

	return out;
}

/** @brief Adds an FP32 tensor of a block, unless the fixture leaves it out. */

static void add_tensor(gguf_context *meta, ggml_context *ctx, const Fixture &fixture,
		       uint32_t layer, const char *suffix, const floats &values, size_t input)
{
	const std::string name = "blk." + std::to_string(layer) + "." + suffix;
	ggml_tensor *tensor;

	if (fixture.skip && name == fixture.skip)
		return;

	tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, static_cast<int64_t>(input),
				    static_cast<int64_t>(values.size() / input));
	ggml_set_name(tensor, name.c_str());
	memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
	gguf_add_tensor(meta, tensor);
}

static floats concat(const floats &first, const floats &second)
{
	floats out = first;

	out.insert(out.end(), second.begin(), second.end());

	return out;
}

/** @brief Sets the fields that do not depend on the blocks, except the epsilon. */

static void set_dimensions(gguf_context *meta)
{
	gguf_set_val_str(meta, "general.architecture", "qwen4exp");
	gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
	gguf_set_val_u32(meta, "qwen4exp.ssm.state_size", D);
	gguf_set_val_u32(meta, "qwen4exp.ssm.group_count", NK);
	gguf_set_val_u32(meta, "qwen4exp.ssm.time_step_rank", NV);
	gguf_set_val_u32(meta, "qwen4exp.ssm.conv_kernel", K);
	gguf_set_val_u32(meta, "qwen4exp.ssm.inner_size", V);
}

/** @brief Adds the weights of one block. */

static void add_block(gguf_context *meta, ggml_context *ctx, const Fixture &fixture, uint32_t layer,
		      const Weights &w)
{
	if (fixture.merged || fixture.both) {
		add_tensor(meta, ctx, fixture, layer, "attn_qkv_gate.weight", concat(w.qkv, w.z), H);
		add_tensor(meta, ctx, fixture, layer, "ssm_beta_alpha.weight", concat(w.beta, w.alpha),
			   H);
	}
	if (!fixture.merged) {
		add_tensor(meta, ctx, fixture, layer, "attn_qkv.weight", w.qkv, H);
		add_tensor(meta, ctx, fixture, layer, "attn_gate.weight", w.z, H);
		add_tensor(meta, ctx, fixture, layer, "ssm_beta.weight", w.beta, H);
		add_tensor(meta, ctx, fixture, layer, "ssm_alpha.weight", w.alpha, H);
	}
	add_tensor(meta, ctx, fixture, layer, "ssm_conv1d.weight", w.conv, fixture.transposed ? C : K);
	add_tensor(meta, ctx, fixture, layer, "ssm_dt.bias", w.dt, NV);
	add_tensor(meta, ctx, fixture, layer, "ssm_a", w.a, NV);
	add_tensor(meta, ctx, fixture, layer, "ssm_norm.weight", w.norm, D);
	add_tensor(meta, ctx, fixture, layer, "ssm_out.weight", w.out, V);
}

/** @brief Writes a synthetic model with block 0 only, and no block count, as one unsplit file. */

static void write_model(const char *path, const Weights &w, const Fixture &fixture)
{
	ggml_init_params params = {1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();
	const int8_t recurrent[2] = {static_cast<int8_t>(!fixture.full_attention), 1};

	set_dimensions(meta);
	gguf_set_arr_data(meta, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, recurrent, 2);
	if (!fixture.no_eps)
		gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", EPS);
	add_block(meta, ctx, fixture, 0, w);

	check(gguf_write_to_file(meta, path, false), "write fixture");
	gguf_free(meta);
	ggml_free(ctx);
}

/** @brief Writes a synthetic model with several blocks as one unsplit file. */

static void write_blocks(const char *path, const std::vector<Block> &blocks, const Header &header)
{
	ggml_init_params params = {1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();
	ggml_tensor *extra;

	set_dimensions(meta);
	gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", EPS);
	gguf_set_arr_data(meta, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL,
			  header.recurrent.data(), header.recurrent.size());
	if (header.blocks)
		gguf_set_val_u32(meta, "qwen4exp.block_count", header.blocks);
	if (header.nextn >= 0)
		gguf_set_val_u32(meta, "qwen4exp.nextn_predict_layers",
				 static_cast<uint32_t>(header.nextn));

	for (const Block &block : blocks)
		add_block(meta, ctx, block.fixture, block.layer, block.weights);
	if (header.extra) {
		extra = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
		ggml_set_name(extra, header.extra);
		memset(extra->data, 0, ggml_nbytes(extra));
		gguf_add_tensor(meta, extra);
	}

	check(gguf_write_to_file(meta, path, false), "write blocks");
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

/**
 * @brief Runs the token mixer in chunks and compares the rows and the final states.
 *
 * Another sequence runs between the chunks: it must not change this one.
 */

static void test_recurrent_chunks(const RecurrentStage &stage, const Weights &w,
				  const std::vector<size_t> &chunks, const char *what,
				  RecurrentState *state, floats *all)
{
	const floats x = pattern(T * H, 8), noise = pattern(H, 11);
	const RecurrentReference want = scalar_recurrent(w, x);
	const Reference in = scalar_stage(w, x);
	RecurrentState other = {};
	floats part, ignored;
	size_t at = 0;

	fprintf(stderr, "recurrent sequence: %s\n", what);
	all->clear();
	stage.reset(state);
	stage.reset(&other);
	for (size_t tokens : chunks) {
		const floats rows(x.data() + at * H, x.data() + (at + tokens) * H);

		if (stage.run(noise, &other, &ignored) < 0 || stage.run(rows, state, &part) < 0) {
			check(false, "recurrent run");
			return;
		}
		check(part.size() == tokens * H, "recurrent chunk shape");
		*all = concat(*all, part);
		at += tokens;
	}

	check(at == T && state->input.tokens == static_cast<int64_t>(T), "recurrent token count");
	check_values(*all, want.output, "recurrent output", RECURRENT_TOLERANCE);
	check_values(state->delta, want.delta, "delta state", RECURRENT_TOLERANCE);
	check_values(state->input.history, in.history, "recurrent history");
}

/** @brief Tells whether two states are identical. */

static bool same_state(const RecurrentState &a, const RecurrentState &b)
{
	return a.input.history == b.input.history && a.input.tokens == b.input.tokens &&
	       a.input.layer == b.input.layer && a.delta == b.delta;
}

/** @brief Checks the refused inputs and states, and that they do not advance the sequence. */

static void test_recurrent_refusals(const RecurrentStage &stage)
{
	const RecurrentStage unloaded = {};
	const floats x = pattern(2 * H, 8);
	RecurrentState state = {}, before, bad;
	floats input = x, out;

	stage.reset(&state);
	check(!stage.run(x, &state, &out), "first recurrent run");
	before = state;

	input[1] = NAN;
	check_rejected(stage.run(input, &state, &out), "recurrent run accepts a NaN input");
	input.pop_back();
	check_rejected(stage.run(input, &state, &out), "recurrent run accepts an incomplete token");
	check(same_state(state, before), "a refused input changes the recurrent state");

	bad = before;
	bad.delta.pop_back();
	check_rejected(stage.run(x, &bad, &out), "recurrent run accepts a delta of the wrong size");
	bad = before;
	bad.delta[0] = NAN;
	check_rejected(stage.run(x, &bad, &out), "recurrent run accepts a NaN delta");
	check(bad.input.history == before.input.history && bad.input.tokens == before.input.tokens,
	      "a refused delta advances the sequence");
	bad = {};
	check_rejected(stage.run(x, &bad, &out), "recurrent run accepts a state without reset");
	check_rejected(unloaded.run(x, &state, &out), "recurrent run accepts a stage without weights");
}

static void test_recurrent(ggml_backend_t backend, const char *path, const Weights &w, bool merged)
{
	Fixture fixture = {};
	RecurrentStage stage = {};
	RecurrentState batch = {}, steps = {}, uneven = {};
	floats batch_out, steps_out, uneven_out;

	fprintf(stderr, "recurrent stage, %s weights\n", merged ? "merged" : "separate");
	fixture.merged = merged;
	write_model(path, w, fixture);
	if (RecurrentStage::create(&stage, backend, {path}) < 0) {
		check(false, "create recurrent stage");
		stage.close();
		return;
	}

	check(stage.stage().hidden == static_cast<int64_t>(H), "recurrent dimensions");
	test_recurrent_chunks(stage, w, {T}, "one run", &batch, &batch_out);
	test_recurrent_chunks(stage, w, {1, 1, 1, 1, 1, 1, 1}, "token by token", &steps, &steps_out);
	test_recurrent_chunks(stage, w, {2, 4, 1}, "uneven chunks", &uneven, &uneven_out);

	/* The chunks must not matter. The vector kernels may round differently per batch size. */

	check_values(steps_out, doubles(batch_out.begin(), batch_out.end()), "steps and batch output",
		     RECURRENT_TOLERANCE);
	check_values(uneven_out, doubles(batch_out.begin(), batch_out.end()),
		     "uneven and batch output", RECURRENT_TOLERANCE);
	check_values(steps.delta, doubles(batch.delta.begin(), batch.delta.end()),
		     "steps and batch delta", RECURRENT_TOLERANCE);
	check_values(uneven.delta, doubles(batch.delta.begin(), batch.delta.end()),
		     "uneven and batch delta", RECURRENT_TOLERANCE);
	test_recurrent_refusals(stage);

	/* The device-state path uses one sequence per worker. Test its exact checkpoint semantics
	 * on the portable GGML backend as well as the real CUDA qualification. */
	size_t budget = 16 * 1024 * 1024;
	if (!stage.enable_device_state() && !stage.enable_device_graph(&budget)) {
		RecurrentState current = {}, prefix = {}, final = {};
		const floats rows = pattern(T * H, 8);
		floats output, branch;
		stage.reset(&current);
		for (size_t i = 0; i < T; i++) {
			const floats row(rows.begin() + i * H, rows.begin() + (i + 1) * H);
			if (i == 3) {
				check(!stage.save(current, &prefix), "save resident prefix");
				stage.reset(&current);
				check(!stage.run(pattern(H, 11), &current, &branch), "resident unrelated branch");
				stage.restore(prefix, &current);
			}
			check(!stage.run(row, &current, &output), "resident token run");
			check(output == floats(steps_out.begin() + i * H, steps_out.begin() + (i + 1) * H),
			      "resident token matches previous path exactly");
		}
		check(!stage.save(current, &final), "save resident final");
		check(same_state(final, steps), "resident snapshot and host state are identical");
		/* Alternate two private device slots while executing the same graph. */
		snr::linear::DeviceState slots[2];
		RecurrentState users[2];
		const floats other = pattern(T * H, 23);
		std::vector<floats> other_out;
		stage.reset(&current);
		for (size_t i = 0; i < T; i++) {
			check(!stage.run(floats(other.begin() + i * H, other.begin() + (i + 1) * H),
					 &current, &output), "independent slot reference");
			other_out.push_back(output);
		}
		const bool opened = !stage.open_slot(&slots[0]) && !stage.open_slot(&slots[1]);
		check(opened, "allocate private device slots");
		if (opened) {
			for (auto &user : users)
				stage.init_state(&user);
			for (size_t i = 0; i < T; i++)
				for (size_t user = 0; user < 2; user++) {
					const auto &source = user ? other : rows;
					stage.copy_slot(&slots[user], true);
					check(!stage.run(floats(source.begin() + i * H, source.begin() + (i + 1) * H),
							 &users[user], &output), "switched slot run");
					const floats reference = user ? other_out[i] :
						floats(steps_out.begin() + i * H, steps_out.begin() + (i + 1) * H);
					check(output == reference, "switched slot matches its own reference exactly");
					stage.copy_slot(&slots[user], false);
				}
		}
		for (auto &slot : slots)
			slot.close();
	} else {
		check(false, "enable resident recurrent graph");
	}

	stage.close();
}

/** @brief Checks that an overflow after the recurrence leaves both states unchanged. */

static void test_recurrent_overflow(ggml_backend_t backend, const char *path, Weights w)
{
	const Fixture fixture = {};
	RecurrentStage stage = {};
	RecurrentState state = {}, before;
	floats out;

	w.norm.assign(D, 1e3f);
	w.out.assign(V * H, 3e38f);
	write_model(path, w, fixture);
	if (RecurrentStage::create(&stage, backend, {path}) < 0) {
		check(false, "create recurrent overflow model");
	} else {
		stage.reset(&state);
		before = state;
		check_rejected(stage.run(pattern(H, 8), &state, &out),
			       "recurrent run accepts an infinite result");
		check(same_state(state, before), "a failed run changes the recurrent state");
	}
	stage.close();
}

/** @brief Checks that the recurrent stage refuses a model without its own weights. */

static void test_recurrent_models(ggml_backend_t backend, const char *path, const Weights &w)
{
	const char *const skipped[] = {"blk.0.ssm_norm.weight", "blk.0.ssm_out.weight", NULL};

	for (const char *skip : skipped) {
		Fixture fixture = {};
		RecurrentStage stage = {};

		fixture.skip = skip;
		fixture.no_eps = !skip;
		write_model(path, w, fixture);
		check_rejected(RecurrentStage::create(&stage, backend, {path}),
			       skip ? skip : "recurrent create accepts a missing epsilon");
		stage.close();
	}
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

/*
 * Blocks 0, 1, 3, 10 and 12 of 13, with different weights. As in the REDS model,
 * every fourth block has full attention. Block 12 is an MTP block. Blocks 3 and 12
 * hold linear weights, so that only the metadata can refuse them. "blk.1" also
 * starts "blk.10".
 */

static std::vector<Block> make_blocks(void)
{
	std::vector<Block> blocks;

	for (uint32_t layer : {0, 1, 3, 10, 12}) {
		Fixture fixture = {};

		fixture.merged = layer % 2;
		blocks.push_back({layer, make_weights(layer), fixture});
	}

	return blocks;
}

/** @brief A valid header for make_blocks(). The MTP block is listed as recurrent on purpose. */

static Header make_header(void)
{
	return {13, 1, {1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1}, NULL};
}

/** @brief Loads one block, compares its results, and gives those of the whole sequence. */

static void test_block(ggml_backend_t backend, const char *path, const Block &block, floats *out)
{
	RecurrentStage stage = {};
	RecurrentState state = {};

	fprintf(stderr, "block %u\n", block.layer);
	if (RecurrentStage::create(&stage, backend, {path}, block.layer) < 0) {
		check(false, "create block");
	} else {
		check(stage.stage().layer == block.layer, "stage layer");
		test_chunks(stage.stage(), block.weights, {2, 4, 1}, "input stage of the block");
		test_recurrent_chunks(stage, block.weights, {2, 4, 1}, "uneven chunks", &state, out);
		check(state.input.layer == block.layer, "state layer");
	}
	stage.close();
}

/** @brief Checks that create() without a layer loads block 0 of a model with several blocks. */

static void test_default_block(ggml_backend_t backend, const char *path, const Block &block,
			       const floats &want)
{
	RecurrentStage stage = {};
	RecurrentState state = {};
	floats out;

	if (RecurrentStage::create(&stage, backend, {path}) < 0) {
		check(false, "create without a layer");
	} else {
		test_recurrent_chunks(stage, block.weights, {2, 4, 1}, "default block", &state, &out);
		check(!stage.stage().layer && out == want, "the default block is not block 0");
	}
	stage.close();
}

/** @brief Runs two loaded blocks in turn, each with its state, then exchanges the states. */

static void test_block_states(const RecurrentStage &first, const Block &a,
			      const RecurrentStage &second, const Block &b)
{
	const floats x = pattern(T * H, 8), y = pattern(T * H, 12);
	const RecurrentReference want_a = scalar_recurrent(a.weights, x);
	const RecurrentReference want_b = scalar_recurrent(b.weights, y);
	RecurrentState state_a = {}, state_b = {}, before_a, before_b;
	floats part, all_a, all_b;
	size_t t;

	first.reset(&state_a);
	second.reset(&state_b);
	for (t = 0; t < T; t++) {
		const floats row_a(x.data() + t * H, x.data() + (t + 1) * H);
		const floats row_b(y.data() + t * H, y.data() + (t + 1) * H);

		check(!first.run(row_a, &state_a, &part), "run the first block");
		all_a = concat(all_a, part);
		check(!second.run(row_b, &state_b, &part), "run the second block");
		all_b = concat(all_b, part);
	}
	check_values(all_a, want_a.output, "first block output", RECURRENT_TOLERANCE);
	check_values(all_b, want_b.output, "second block output", RECURRENT_TOLERANCE);
	check_values(state_a.delta, want_a.delta, "first block delta", RECURRENT_TOLERANCE);
	check_values(state_b.delta, want_b.delta, "second block delta", RECURRENT_TOLERANCE);

	before_a = state_a;
	before_b = state_b;
	check_rejected(first.run(x, &state_b, &part), "run accepts the state of another block");
	check_rejected(second.run(x, &state_a, &part), "run accepts the state of another block");
	check(same_state(state_a, before_a) && same_state(state_b, before_b),
	      "a refused state of another block changes");
}

/** @brief Loads several blocks of one model, alone then together. */

static void test_blocks(ggml_backend_t backend, const char *path)
{
	const std::vector<Block> blocks = make_blocks();
	const Block &zero = blocks[0], &one = blocks[1], &ten = blocks[3];
	RecurrentStage first = {}, second = {};
	floats out_zero, out_one, out_ten;

	write_blocks(path, blocks, make_header());
	test_block(backend, path, zero, &out_zero);
	test_block(backend, path, one, &out_one);
	test_block(backend, path, ten, &out_ten);
	check(out_zero != out_one && out_one != out_ten && out_zero != out_ten,
	      "different blocks give the same output");
	test_default_block(backend, path, zero, out_zero);

	if (RecurrentStage::create(&first, backend, {path}, one.layer) < 0 ||
	    RecurrentStage::create(&second, backend, {path}, ten.layer) < 0)
		check(false, "create two blocks");
	else
		test_block_states(first, one, second, ten);
	first.close();
	second.close();
}

/** @brief Checks that a block is refused with a ValueError, for the expected reason. */

static void check_block(ggml_backend_t backend, const char *path, uint32_t layer, const char *reason,
			const char *what)
{
	RecurrentStage stage = {};
	const int rc = RecurrentStage::create(&stage, backend, {path}, layer);

	check(rc == -1 && sp_err_is(&ValueError) && strstr(sp_err_format(), reason), what);
	sp_err_clear();
	stage.close();
}

static void test_bad_blocks(ggml_backend_t backend, const char *path)
{
	const std::vector<Block> valid = make_blocks();
	std::vector<Block> blocks = valid;
	Header header = make_header();

	fprintf(stderr, "refused blocks\n");
	write_blocks(path, valid, header);
	check_block(backend, path, 3, "full-attention block", "create accepts a full-attention block");
	check_block(backend, path, 2, "missing weight: blk.2.",
		    "create accepts a block without weights");
	check_block(backend, path, 12, "out of range", "create accepts an MTP block");
	check_block(backend, path, 13, "out of range", "create accepts a block after the last one");
	check_block(backend, path, UINT32_MAX, "out of range", "create accepts the largest index");

	header.nextn = 13;
	write_blocks(path, valid, header);
	check_block(backend, path, 1, "invalid block count", "create accepts MTP blocks only");
	header = make_header();
	header.blocks = 0;
	write_blocks(path, valid, header);
	check_block(backend, path, 1, "qwen4exp.block_count", "create accepts a missing block count");
	header = make_header();
	header.recurrent.pop_back();
	write_blocks(path, valid, header);
	check_block(backend, path, 1, "12 entries for 13 blocks", "create accepts a short layer list");
	header = make_header();
	header.extra = "blk.1.attn_output.weight";
	write_blocks(path, valid, header);
	check_block(backend, path, 1, "holds full-attention weights",
		    "create accepts full-attention weights in a linear block");

	/* The same weights are valid in the other blocks. */

	for (const char *skip : {"blk.10.ssm_conv1d.weight", "blk.10.ssm_norm.weight"}) {
		blocks = valid;
		blocks[3].fixture.skip = skip;
		write_blocks(path, blocks, make_header());
		check_block(backend, path, 10, skip, "create accepts a missing weight in block 10");
	}
	blocks = valid;
	blocks[3].fixture.transposed = true;
	write_blocks(path, blocks, make_header());
	check_block(backend, path, 10, "mismatch: blk.10.ssm_conv1d.weight",
		    "create accepts a transposed kernel in block 10");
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
	test_recurrent(backend, path, w, false);
	test_recurrent(backend, path, w, true);
	test_recurrent_overflow(backend, path, w);
	test_recurrent_models(backend, path, w);
	test_blocks(backend, path);
	test_bad_blocks(backend, path);

	unlink(path);
	ggml_backend_free(backend);
	fprintf(stderr, "SNR linear attention: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
