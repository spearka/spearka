/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Compares the mixture-of-experts stage with scalar formulas that do not use GGML. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <server/snr/moe.h>

#include <ggml-cpu.h>

#include <stdlib.h>
#include <unistd.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>

using snr::moe::Result;
using snr::moe::Stage;

typedef std::vector<float> floats;
typedef std::vector<double> doubles;

/*
 * All the dimensions differ, so that a swapped one changes a shape. The row
 * widths are multiples of 32, the block size of Q8_0. EW is SW / K, so that the
 * widths can also be derived from the dense one.
 */

constexpr size_t H = 64;
constexpr size_t E = 6;
constexpr size_t K = 3;
constexpr size_t EW = 32;
constexpr size_t SW = 96;
constexpr size_t T = 5;

/* The most probable experts of each token, derived by hand from make_input(). */

static const int32_t expected_routes[T * K] = {
	5, 4, 3,
	2, 3, 4,
	3, 2, 1,
	4, 5, 0,
	1, 0, 5
};

/* In the order of snr::moe::WeightId, without the block prefix. */

static const char *const suffixes[snr::moe::weight_count] = {
	"ffn_gate_inp.weight",
	"ffn_gate_exps.weight",
	"ffn_up_exps.weight",
	"ffn_down_exps.weight",
	"ffn_gate_inp_shexp.weight",
	"ffn_gate_shexp.weight",
	"ffn_up_shexp.weight",
	"ffn_down_shexp.weight"
};

static int failures;

/** @brief The weights in the order of WeightId, rows stored one after the other. */

struct Weights {
	floats values[snr::moe::weight_count];
};

/** @brief How a fixture differs from a valid model. The types are F32 (0) by default. */

struct Fixture {
	ggml_type type;
	ggml_type router_type;
	uint32_t used;
	uint32_t groups;
	bool transposed;
	bool merged;
	bool dense_only;
	std::string skip;
};

/** @brief One block of a model that has several. */

struct Block {
	uint32_t layer;
	Weights weights;
	Fixture fixture;
};

/** @brief Block fields of a model that has several blocks. */

struct Header {
	uint32_t blocks;		/* 0 omits the field. */
	int nextn;			/* MTP blocks included in blocks; -1 omits the field. */
	uint32_t experts;
	std::vector<uint32_t> used;	/* One entry per block. */
	const char *extra;		/* Name of an additional tensor, or NULL. */
};

/** @brief The expected values, in the layout of snr::moe::Result. */

struct Reference {
	std::vector<int32_t> routes;
	doubles weights;
	doubles routed;
	doubles shared;
	doubles output;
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

/**
 * @brief Compares the size and the values of a result with the expected ones.
 * @param tolerance  Largest difference, relative to the largest expected magnitude.
 */

static void check_values(const floats &got, const doubles &want, const char *what, double tolerance)
{
	double peak = 0;
	size_t i;

	if (got.size() != want.size()) {
		fprintf(stderr, "%s: got %zu values, expected %zu\n", what, got.size(), want.size());
		check(false, what);
		return;
	}

	for (double value : want)
		peak = std::fmax(peak, std::fabs(value));
	for (i = 0; i < want.size(); i++) {
		if (!(std::fabs(got[i] - want[i]) <= tolerance * peak)) {
			fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g, peak %.9g\n", what, i,
				static_cast<double>(got[i]), want[i], peak);
			check(false, what);
			return;
		}
	}
}

/** @brief Gives deterministic values in [-1.375, 1.375] * scale, exact in FP32 and BF16. */

static floats pattern(size_t size, uint32_t seed, float scale = 1.0f)
{
	floats values(size);

	for (float &value : values) {
		seed = seed * 1103515245u + 12345u;
		value = (static_cast<float>((seed >> 16) % 23) - 11.0f) / 8.0f * scale;
	}

	return values;
}

/**
 * @brief Makes the weights of a block. Another seed gives other values.
 *
 * The logit of expert e is x[e] plus at most 0.43 in magnitude. With the integer
 * steps of make_input(), the order of the experts never depends on rounding.
 */

static Weights make_weights(uint32_t seed = 0)
{
	Weights w;
	size_t e, h;

	w.values[snr::moe::weight_router] = pattern(H * E, seed + 1, 1.0f / 256);
	for (e = 0; e < E; e++)
		for (h = 0; h < E; h++)
			w.values[snr::moe::weight_router][e * H + h] = e == h ? 1.0f : 0.0f;

	w.values[snr::moe::weight_gate] = pattern(H * EW * E, seed + 2);
	w.values[snr::moe::weight_up] = pattern(H * EW * E, seed + 3);
	w.values[snr::moe::weight_down] = pattern(EW * H * E, seed + 4);
	w.values[snr::moe::weight_shared_router] = pattern(H, seed + 5, 1.0f / 8);
	w.values[snr::moe::weight_shared_gate] = pattern(H * SW, seed + 6);
	w.values[snr::moe::weight_shared_up] = pattern(H * SW, seed + 7);
	w.values[snr::moe::weight_shared_down] = pattern(SW * H, seed + 8);

	return w;
}

/** @brief Makes T rows whose first E values are a different permutation of 0..E-1, centered. */

static floats make_input(void)
{
	floats x = pattern(T * H, 9);
	size_t t, e;

	for (t = 0; t < T; t++)
		for (e = 0; e < E; e++)
			x[t * H + e] = static_cast<float>((e * (t % 2 ? 5 : 1) + t) % E) - 2.5f;

	return x;
}

static double sigmoid(double x)
{
	return 1.0 / (1.0 + std::exp(-x));
}

/** @brief Multiplies a vector by a matrix of the given number of rows. */

template <typename V>
static doubles scalar_project(const float *matrix, size_t rows, const V *x, size_t width)
{
	doubles out(rows);
	size_t r, i;

	for (r = 0; r < rows; r++)
		for (i = 0; i < width; i++)
			out[r] += static_cast<double>(matrix[r * width + i]) * x[i];

	return out;
}

/** @brief Computes down(silu(gate(x)) * up(x)). */

static doubles scalar_expert(const float *gate, const float *up, const float *down, size_t width,
			     const float *x)
{
	const doubles g = scalar_project(gate, width, x, H);
	doubles hidden = scalar_project(up, width, x, H);
	size_t i;

	for (i = 0; i < width; i++)
		hidden[i] *= g[i] * sigmoid(g[i]);

	return scalar_project(down, H, hidden.data(), width);
}

/** @brief Computes the whole stage for each row, with the given number of routed experts. */

static Reference scalar_stage(const Weights &w, const floats &x, size_t used)
{
	Reference out;
	size_t t, i, h;

	for (t = 0; t < x.size() / H; t++) {
		const float *row = x.data() + t * H;
		doubles probs = scalar_project(w.values[snr::moe::weight_router].data(), E, row, H);
		std::vector<int32_t> order;
		doubles routed(H), shared;
		double total = 0, selected = 0, gate;

		for (double &value : probs) {
			value = std::exp(value);
			total += value;
		}
		for (i = 0; i < E; i++) {
			probs[i] /= total;
			order.push_back(static_cast<int32_t>(i));
		}
		std::sort(order.begin(), order.end(), [&probs](int32_t a, int32_t b) {
			return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)];
		});

		for (i = 0; i < used; i++)
			selected += probs[static_cast<size_t>(order[i])];
		for (i = 0; i < used; i++) {
			const size_t e = static_cast<size_t>(order[i]);
			const double weight = probs[e] / selected;
			const doubles expert = scalar_expert(
				w.values[snr::moe::weight_gate].data() + e * H * EW,
				w.values[snr::moe::weight_up].data() + e * H * EW,
				w.values[snr::moe::weight_down].data() + e * H * EW, EW, row);

			out.routes.push_back(order[i]);
			out.weights.push_back(weight);
			for (h = 0; h < H; h++)
				routed[h] += weight * expert[h];
		}

		gate = sigmoid(scalar_project(w.values[snr::moe::weight_shared_router].data(), 1, row,
					      H)[0]);
		shared = scalar_expert(w.values[snr::moe::weight_shared_gate].data(),
				       w.values[snr::moe::weight_shared_up].data(),
				       w.values[snr::moe::weight_shared_down].data(), SW, row);
		for (h = 0; h < H; h++) {
			out.routed.push_back(routed[h]);
			out.shared.push_back(gate * shared[h]);
			out.output.push_back(routed[h] + gate * shared[h]);
		}
	}

	return out;
}

/** @brief Adds a tensor to a fixture, converted to the given type. */

static void add_tensor(gguf_context *meta, ggml_context *ctx, const char *name, ggml_type type,
		       const floats &values, size_t width, size_t rows)
{
	const size_t count = values.size() / (width * rows);
	ggml_tensor *tensor;

	tensor = ggml_new_tensor_3d(ctx, type, static_cast<int64_t>(width),
				    static_cast<int64_t>(rows), static_cast<int64_t>(count));
	ggml_set_name(tensor, name);
	ggml_quantize_chunk(type, values.data(), tensor->data, 0, static_cast<int64_t>(rows * count),
			    static_cast<int64_t>(width), NULL);
	gguf_add_tensor(meta, tensor);
}

/** @brief Gives the full name of a weight of a block. */

static std::string weight_name(uint32_t layer, const char *suffix)
{
	return "blk." + std::to_string(layer) + "." + suffix;
}

/** @brief Adds the weights of one block that belong to a shard. The shards alternate. */

static void add_block(gguf_context *meta, ggml_context *ctx, const Fixture &fixture, uint32_t layer,
		      const Weights &w, size_t index, size_t count)
{
	static const size_t widths[] = {H, H, H, EW, H, H, H, SW};
	static const size_t rows[] = {E, EW, EW, H, 1, SW, SW, H};
	size_t id;

	for (id = 0; id < snr::moe::weight_count; id++) {
		const std::string name = weight_name(layer, suffixes[id]);
		const bool router = id == snr::moe::weight_router ||
				    id == snr::moe::weight_shared_router;
		const bool swap = fixture.transposed && id == snr::moe::weight_router;

		if (id % count != index || fixture.skip == name)
			continue;
		add_tensor(meta, ctx, name.c_str(), router ? fixture.router_type : fixture.type,
			   w.values[id], swap ? rows[id] : widths[id], swap ? widths[id] : rows[id]);
	}
	if (fixture.merged)
		add_tensor(meta, ctx, weight_name(layer, "ffn_gate_up_exps.weight").c_str(),
			   GGML_TYPE_F32, floats(2 * H * EW * E), H, 2 * EW);
}

/**
 * @brief Writes the shard of the given index, for a model with block 0 only.
 *
 * The model has no block count.
 */

static void write_shard(const char *path, const Weights &w, const Fixture &fixture, size_t index,
			size_t count)
{
	ggml_init_params params = {4 * 1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();

	if (count > 1) {
		gguf_set_val_u16(meta, "split.count", static_cast<uint16_t>(count));
		gguf_set_val_u16(meta, "split.no", static_cast<uint16_t>(index));
		gguf_set_val_i32(meta, "split.tensors.count", snr::moe::weight_count);
	}
	if (!index) {
		gguf_set_val_str(meta, "general.architecture", "qwen4exp");
		gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
		gguf_set_val_u32(meta, "qwen4exp.expert_count", E);
		gguf_set_val_u32(meta, "qwen4exp.expert_used_count", fixture.used);
		if (fixture.groups)
			gguf_set_val_u32(meta, "qwen4exp.expert_group_count", fixture.groups);
		if (fixture.dense_only) {
			gguf_set_val_u32(meta, "qwen4exp.feed_forward_length", SW);
		} else {
			gguf_set_val_u32(meta, "qwen4exp.expert_feed_forward_length", EW);
			gguf_set_val_u32(meta, "qwen4exp.expert_shared_feed_forward_length", SW);
		}
	}

	add_block(meta, ctx, fixture, 0, w, index, count);

	check(gguf_write_to_file(meta, path, false), "write fixture");
	gguf_free(meta);
	ggml_free(ctx);
}

/** @brief Writes a synthetic model with several blocks as one unsplit file. */

static void write_blocks(const std::string &path, const std::vector<Block> &blocks,
			 const Header &header)
{
	ggml_init_params params = {4 * 1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();

	gguf_set_val_str(meta, "general.architecture", "qwen4exp");
	gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
	gguf_set_val_u32(meta, "qwen4exp.expert_count", header.experts);
	gguf_set_arr_data(meta, "qwen4exp.expert_used_count", GGUF_TYPE_UINT32, header.used.data(),
			  header.used.size());
	gguf_set_val_u32(meta, "qwen4exp.expert_feed_forward_length", EW);
	gguf_set_val_u32(meta, "qwen4exp.expert_shared_feed_forward_length", SW);
	if (header.blocks)
		gguf_set_val_u32(meta, "qwen4exp.block_count", header.blocks);
	if (header.nextn >= 0)
		gguf_set_val_u32(meta, "qwen4exp.nextn_predict_layers",
				 static_cast<uint32_t>(header.nextn));

	for (const Block &block : blocks)
		add_block(meta, ctx, block.fixture, block.layer, block.weights, 0, 1);
	if (header.extra)
		add_tensor(meta, ctx, header.extra, GGML_TYPE_F32, floats(1), 1, 1);

	check(gguf_write_to_file(meta, path.c_str(), false), "write blocks");
	gguf_free(meta);
	ggml_free(ctx);
}

/** @brief Gives a valid model, with F32 routers and the other weights in the given type. */

static Fixture valid_fixture(ggml_type type)
{
	Fixture fixture = {};

	fixture.type = type;
	fixture.router_type = GGML_TYPE_F32;
	fixture.used = K;

	return fixture;
}

/** @brief Compares all the values of a run with the scalar reference. */

static void check_result(const Result &got, const Reference &want, double tolerance)
{
	check(got.routes == want.routes, "routes");
	check_values(got.weights, want.weights, "route weights", 1e-5);
	check_values(got.routed, want.routed, "routed experts", tolerance);
	check_values(got.shared, want.shared, "gated shared expert", tolerance);
	check_values(got.output, want.output, "output", tolerance);
}

/** @brief Checks that the rows of a batch do not depend on each other. */

static void test_single_rows(const Stage &stage, const floats &x, const Result &batch,
			     double tolerance)
{
	const size_t used = static_cast<size_t>(stage.used);
	Result all, part;
	size_t t;

	for (t = 0; t < T; t++) {
		const floats row(x.data() + t * H, x.data() + (t + 1) * H);

		if (stage.run(row, &part) < 0) {
			check(false, "single-row run");
			return;
		}
		check(part.routes.size() == used && part.output.size() == H, "single-row shapes");
		all.routes.insert(all.routes.end(), part.routes.begin(), part.routes.end());
		all.weights.insert(all.weights.end(), part.weights.begin(), part.weights.end());
		all.routed.insert(all.routed.end(), part.routed.begin(), part.routed.end());
		all.shared.insert(all.shared.end(), part.shared.begin(), part.shared.end());
		all.output.insert(all.output.end(), part.output.begin(), part.output.end());
	}

	check(all.routes == batch.routes, "single and batched routes");
	check_values(all.weights, doubles(batch.weights.begin(), batch.weights.end()),
		     "single and batched route weights", 1e-5);
	check_values(all.routed, doubles(batch.routed.begin(), batch.routed.end()),
		     "single and batched routed experts", tolerance);
	check_values(all.shared, doubles(batch.shared.begin(), batch.shared.end()),
		     "single and batched shared expert", tolerance);
	check_values(all.output, doubles(batch.output.begin(), batch.output.end()),
		     "single and batched output", tolerance);
}

/** @brief Runs a valid model, batched then row by row. */

static void test_model(ggml_backend_t backend, const std::vector<std::string> &paths,
		       const Weights &w, const Fixture &fixture, const char *what)
{
	/*
	 * With BF16 and Q8_0, GGML also rounds the input of each product to 8 bits.
	 * This rounding may differ between a batch and a single row.
	 */

	const bool exact = fixture.type == GGML_TYPE_F32;
	const floats x = make_input();
	const Reference want = scalar_stage(w, x, fixture.used);
	Stage stage = {};
	Result got;
	size_t i;

	fprintf(stderr, "model: %s\n", what);
	for (i = 0; i < paths.size(); i++)
		write_shard(paths[i].c_str(), w, fixture, i, paths.size());
	if (Stage::create(&stage, backend, paths) < 0) {
		check(false, "create");
		stage.close();
		return;
	}

	check(stage.hidden == static_cast<int64_t>(H) && stage.experts == static_cast<int64_t>(E) &&
	      stage.used == static_cast<int64_t>(fixture.used) &&
	      stage.expert_width == static_cast<int64_t>(EW) &&
	      stage.shared_width == static_cast<int64_t>(SW), "dimensions");
	if (stage.run(x, &got) < 0) {
		check(false, "batched run");
	} else {
		if (fixture.used == K)
			check(got.routes == std::vector<int32_t>(expected_routes,
								 expected_routes + T * K),
			      "routes derived by hand");
		check_result(got, want, exact ? 2e-5 : 0.05);
		test_single_rows(stage, x, got, exact ? 2e-5 : 0.01);
	}

	size_t budget = 16 * 1024 * 1024;
	if (!stage.enable_device_graph(&budget)) {
		for (size_t i = 0; i < T; i++) {
			const floats row(x.begin() + i * H, x.begin() + (i + 1) * H);
			Result reference;
			floats output;
			check(!stage.run(row, &reference), "uncached expert row");
			check(!stage.run_output(row, &output), "reusable expert row");
			check(output == reference.output, "reusable expert graph is exact");
		}
		for (unsigned rows = 2; rows <= 3 && rows <= T; rows++) {
			const floats input(x.begin(), x.begin() + rows * H);
			floats reference, output;
			check(!stage.enable_device_graph(&budget, rows), "enable independent batched expert graph");
			for (unsigned i = 0; i < rows; i++) {
				floats scalar;
				const floats row(input.begin() + i * H, input.begin() + (i + 1) * H);
				check(!stage.run_output(row, &scalar), "scalar expert reference");
				reference.insert(reference.end(), scalar.begin(), scalar.end());
			}
			check(!stage.run_independent(input, &output), "reusable independent expert batch");
			check(output == reference, "independent graph equals separate scalar graphs");
		}
	} else {
		check(false, "enable reusable expert graph");
	}

	stage.close();
}

/** @brief Checks the refused inputs, and that the stage still works after them. */

static void test_refusals(ggml_backend_t backend, const std::string &path, const Weights &w)
{
	const Fixture fixture = valid_fixture(GGML_TYPE_F32);
	const Stage unloaded = {};
	const floats x = make_input();
	Stage stage = {};
	floats input;
	Result out;

	fprintf(stderr, "refused inputs\n");
	write_shard(path.c_str(), w, fixture, 0, 1);
	if (Stage::create(&stage, backend, {path}) < 0) {
		check(false, "create");
		stage.close();
		return;
	}

	check_rejected(stage.run(floats(), &out), "run accepts an empty input");
	input = x;
	input.pop_back();
	check_rejected(stage.run(input, &out), "run accepts an incomplete token");
	input = floats((snr::moe::max_tokens + 1) * H);
	check_rejected(stage.run(input, &out), "run accepts too many tokens");
	for (float value : {NAN, INFINITY, -INFINITY}) {
		input = x;
		input[T * H - 1] = value;
		check_rejected(stage.run(input, &out), "run accepts a non-finite input");
	}
	input = x;
	input[0] = FLT_MAX;
	check_rejected(stage.run(input, &out), "run accepts an input that overflows the router");

	/* The router stays finite, but the product of gate and up does not. */

	input = x;
	for (float &value : input)
		value *= 1e30f;
	check_rejected(stage.run(input, &out), "run accepts a non-finite result");
	check_rejected(unloaded.run(x, &out), "run accepts a stage without weights");

	if (stage.run(x, &out) < 0)
		check(false, "run after refusals");
	else
		check_result(out, scalar_stage(w, x, K), 2e-5);

	stage.close();
}

/** @brief Checks that a model is refused with a ValueError. */

static void check_model(ggml_backend_t backend, const std::string &path, const Weights &w,
			const Fixture &fixture, const char *what)
{
	Stage stage = {};

	write_shard(path.c_str(), w, fixture, 0, 1);
	check_rejected(Stage::create(&stage, backend, {path}), what);
	stage.close();
}

static void test_bad_models(ggml_backend_t backend, const std::vector<std::string> &paths,
			    const Weights &w)
{
	const Fixture valid = valid_fixture(GGML_TYPE_F32);
	Fixture fixture;
	Stage stage = {};
	Weights bad;

	fprintf(stderr, "refused models\n");
	for (const char *suffix : suffixes) {
		fixture = valid;
		fixture.skip = weight_name(0, suffix);
		check_model(backend, paths[0], w, fixture, suffix);
	}

	fixture = valid;
	fixture.transposed = true;
	check_model(backend, paths[0], w, fixture, "create accepts a transposed router");
	fixture = valid;
	fixture.merged = true;
	check_model(backend, paths[0], w, fixture, "create accepts merged gate and up experts");
	fixture = valid;
	fixture.type = GGML_TYPE_F16;
	check_model(backend, paths[0], w, fixture, "create accepts F16 experts");
	fixture = valid;
	fixture.router_type = GGML_TYPE_BF16;
	check_model(backend, paths[0], w, fixture, "create accepts BF16 routers");
	fixture = valid;
	fixture.used = E + 1;
	check_model(backend, paths[0], w, fixture, "create accepts more used experts than experts");
	fixture = valid;
	fixture.groups = 2;
	check_model(backend, paths[0], w, fixture, "create accepts expert groups");

	/* In the last expert, so that all the slices must be checked. */

	bad = w;
	bad.values[snr::moe::weight_down].back() = NAN;
	check_model(backend, paths[0], bad, valid, "create accepts a NaN weight");

	write_shard(paths[0].c_str(), w, valid, 0, 2);
	write_shard(paths[1].c_str(), w, valid, 1, 2);
	check_rejected(Stage::create(&stage, backend, {paths[1], paths[0]}),
		       "create accepts reordered shards");
	stage.close();
	check_rejected(Stage::create(&stage, backend, {paths[0]}), "create accepts a missing shard");
	stage.close();
}

/*
 * Blocks 0, 1, 10 and 12 of 13, with different weights. Block 12 is an MTP block: it
 * has weights, so that only its position can refuse it. "blk.1" also starts "blk.10".
 */

static std::vector<Block> make_blocks(void)
{
	std::vector<Block> blocks;

	for (uint32_t layer : {0, 1, 10, 12})
		blocks.push_back({layer, make_weights(100 * layer), valid_fixture(GGML_TYPE_F32)});

	return blocks;
}

/** @brief A valid header for make_blocks(). */

static Header make_header(void)
{
	return {13, 1, E, std::vector<uint32_t>(13, K), NULL};
}

/** @brief Loads several blocks of one model together, and compares each with its own weights. */

static void test_blocks(ggml_backend_t backend, const std::string &path)
{
	const std::vector<Block> blocks = make_blocks();
	const floats x = make_input();
	Stage stages[3] = {}, implicit = {};
	Result results[3], out;
	bool loaded = true;
	size_t i;

	fprintf(stderr, "several blocks\n");
	write_blocks(path, blocks, make_header());
	for (i = 0; i < 3; i++)
		if (Stage::create(&stages[i], backend, {path}, blocks[i].layer) < 0) {
			check(false, "create block");
			loaded = false;
		}

	if (loaded) {
		for (i = 0; i < 3; i++) {
			check(stages[i].layer == blocks[i].layer, "stage layer");
			check(!stages[i].run(x, &results[i]), "run block");
			check_result(results[i], scalar_stage(blocks[i].weights, x, K), 2e-5);
		}
		check(results[0].output != results[1].output && results[1].output != results[2].output &&
		      results[0].output != results[2].output, "different blocks give the same output");
	}

	if (Stage::create(&implicit, backend, {path}) < 0 || implicit.run(x, &out) < 0)
		check(false, "create and run without a layer");
	else
		check(!implicit.layer && out.routes == results[0].routes &&
		      out.output == results[0].output, "the default block is not block 0");

	implicit.close();
	for (Stage &stage : stages)
		stage.close();
}

/** @brief Checks that a block is refused with a ValueError, for the expected reason. */

static void check_block(ggml_backend_t backend, const std::string &path, uint32_t layer,
			const char *reason, const char *what)
{
	Stage stage = {};
	const int rc = Stage::create(&stage, backend, {path}, layer);

	check(rc == -1 && sp_err_is(&ValueError) && strstr(sp_err_format(), reason), what);
	sp_err_clear();
	stage.close();
}

/** @brief Checks the refused positions and block fields. */

static void test_bad_headers(ggml_backend_t backend, const std::string &path)
{
	const std::vector<Block> blocks = make_blocks();
	Header header = make_header();

	fprintf(stderr, "refused blocks\n");
	write_blocks(path, blocks, header);
	check_block(backend, path, 2, "missing weight: blk.2.",
		    "create accepts a block without weights");
	check_block(backend, path, 12, "out of range", "create accepts an MTP block");
	check_block(backend, path, 13, "out of range", "create accepts a block after the last one");
	check_block(backend, path, UINT32_MAX, "out of range", "create accepts the largest index");

	header.nextn = 13;
	write_blocks(path, blocks, header);
	check_block(backend, path, 1, "invalid block count", "create accepts MTP blocks only");
	header = make_header();
	header.blocks = 0;
	write_blocks(path, blocks, header);
	check_block(backend, path, 1, "qwen4exp.block_count", "create accepts a missing block count");
	header = make_header();
	header.experts = 0;
	write_blocks(path, blocks, header);
	check_block(backend, path, 1, "block 1 is dense", "create accepts a dense model");
	header = make_header();
	header.used.pop_back();
	write_blocks(path, blocks, header);
	check_block(backend, path, 1, "12 entries for 13 blocks", "create accepts a short array");
	header = make_header();
	header.used[10] = K - 1;
	write_blocks(path, blocks, header);
	check_block(backend, path, 10, "differs between block 0 and block 10",
		    "create accepts another expert count in block 10");
	header = make_header();
	header.extra = "blk.1.ffn_gate.weight";
	write_blocks(path, blocks, header);
	check_block(backend, path, 1, "holds dense", "create accepts dense weights in a routed block");
}

/** @brief Checks the refused weights of block 10. The same weights are valid in the others. */

static void test_bad_blocks(ggml_backend_t backend, const std::string &path)
{
	const std::vector<Block> valid = make_blocks();
	std::vector<Block> blocks = valid;

	blocks[2].fixture.skip = "blk.10.ffn_down_shexp.weight";
	write_blocks(path, blocks, make_header());
	check_block(backend, path, 10, "missing weight: blk.10.ffn_down_shexp.weight",
		    "create accepts a missing weight in block 10");
	blocks = valid;
	blocks[2].fixture.transposed = true;
	write_blocks(path, blocks, make_header());
	check_block(backend, path, 10, "mismatch: blk.10.ffn_gate_inp.weight",
		    "create accepts a transposed router in block 10");
	blocks = valid;
	blocks[2].fixture.merged = true;
	write_blocks(path, blocks, make_header());
	check_block(backend, path, 10, "merged gate and up",
		    "create accepts merged experts in block 10");
}

static void test_all(ggml_backend_t backend, const std::vector<std::string> &paths)
{
	const std::vector<std::string> single = {paths[0]};
	const Weights w = make_weights();
	Fixture fixture = valid_fixture(GGML_TYPE_F32);

	test_model(backend, single, w, fixture, "F32");
	fixture.used = 1;
	test_model(backend, single, w, fixture, "F32, one routed expert");
	fixture = valid_fixture(GGML_TYPE_F32);
	fixture.dense_only = true;
	test_model(backend, single, w, fixture, "F32, widths derived from the dense one");
	test_model(backend, single, w, valid_fixture(GGML_TYPE_BF16), "BF16");
	test_model(backend, paths, w, valid_fixture(GGML_TYPE_Q8_0), "Q8_0, two shards");
	test_refusals(backend, paths[0], w);
	test_bad_models(backend, paths, w);
	test_blocks(backend, paths[0]);
	test_bad_headers(backend, paths[0]);
	test_bad_blocks(backend, paths[0]);
}

SP_PROGRAM int main(void)
{
	char first[] = "/tmp/snr-moe-XXXXXX", second[] = "/tmp/snr-moe-XXXXXX";
	ggml_backend_t backend;
	int fd;

	sp_init();
	backend = ggml_backend_cpu_init();
	if (!backend) {
		fprintf(stderr, "cannot start the CPU backend\n");
		return 1;
	}
	ggml_backend_cpu_set_n_threads(backend, 2);

	for (char *path : {first, second}) {
		fd = mkstemp(path);
		if (fd < 0) {
			perror("mkstemp");
			if (path == second)
				unlink(first);
			ggml_backend_free(backend);
			return 1;
		}
		::close(fd);
	}

	test_all(backend, {first, second});

	unlink(first);
	unlink(second);
	ggml_backend_free(backend);
	fprintf(stderr, "SNR mixture of experts: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
