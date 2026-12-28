/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Compares the hyper-connection stages with scalar formulas that do not use GGML. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <client/snr/hc.h>

#include <stdlib.h>
#include <unistd.h>
#include <cmath>
#include <string>

using snr::hc::HyperConnection;

typedef std::vector<float> floats;

constexpr size_t H = 4;
constexpr size_t S = 2;
constexpr size_t R = 3;
constexpr size_t T = 3;
constexpr size_t HS = H * S;

/* A large epsilon makes a misplaced one visible. */

constexpr float eps = 0.25f;

static int failures;

/** @brief The weights of one module, rows stored one after the other. */

struct Weights {
	floats gamma;
	floats down;
	floats up;
	floats inject;
};

/** @brief What a package says about its block, and the block of its tensor names. */

struct Identity {
	uint32_t version;
	gguf_type layer_type;	/* GGUF_TYPE_COUNT omits the field. */
	uint32_t layer;
	uint32_t block;
};

constexpr Identity block_zero = {1, GGUF_TYPE_COUNT, 0, 0};
constexpr Identity block_five = {2, GGUF_TYPE_UINT32, 5, 5};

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

/** @brief Compares a result with the scalar reference. */

static void check_values(const floats &got, const std::vector<double> &want, const char *what)
{
	size_t i;

	if (got.size() != want.size()) {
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

static Weights make_weights(size_t seed)
{
	Weights w;

	w.gamma = pattern(HS, seed);
	for (float &value : w.gamma)
		value = 1.0f + value / 4.0f;
	w.down = pattern(HS * R, seed + 1);
	w.up = pattern(R * HS, seed + 2);
	w.inject = pattern(HS * S, seed + 3);

	return w;
}

/** @brief Rounds to the 8 significant bits of BF16, ties to even, without GGML. */

static double round_bf16(double value)
{
	int exponent;
	const double mantissa = std::frexp(value, &exponent);

	return std::ldexp(std::nearbyint(std::ldexp(mantissa, 8)), exponent - 8);
}

/** @brief Gives matrices that use all the BF16 bits and that BF16 stores exactly. */

static Weights make_bf16_weights(size_t seed)
{
	Weights w = make_weights(seed);

	for (floats *matrix : {&w.down, &w.up, &w.inject})
		for (float &value : *matrix)
			value = static_cast<float>(round_bf16(value / 3.0));

	return w;
}

static double sigmoid(double x)
{
	return 1.0 / (1.0 + std::exp(-x));
}

/** @brief Normalizes each stream of each token on its own, then applies gamma. */

static std::vector<double> scalar_norm(const Weights &w, const floats &x)
{
	std::vector<double> out(x.size());
	size_t t, s, h, at;
	double sum;

	for (t = 0; t < T; t++) {
		for (s = 0; s < S; s++) {
			at = t * HS + s * H;
			sum = 0;
			for (h = 0; h < H; h++)
				sum += static_cast<double>(x[at + h]) * x[at + h];
			for (h = 0; h < H; h++)
				out[at + h] = x[at + h] / std::sqrt(sum / H + eps) * w.gamma[s * H + h];
		}
	}

	return out;
}

/**
 * @brief Computes the pre-mixer: low-rank gate, mean over the streams, scatter weights.
 *
 * @param bf16  Round the input of each matrix product, as GGML does with BF16 weights.
 */

static void scalar_pre(const Weights &w, const floats &x, bool bf16, std::vector<double> *mixed,
		       std::vector<double> *inject)
{
	const std::vector<double> n = scalar_norm(w, x);
	std::vector<double> in = n;
	size_t t, s, r, i;
	double low[R], sum;

	if (bf16)
		for (double &value : in)
			value = round_bf16(value);

	mixed->assign(T * H, 0);
	inject->assign(T * S, 0);
	for (t = 0; t < T; t++) {
		for (r = 0; r < R; r++) {
			sum = 0;
			for (i = 0; i < HS; i++)
				sum += w.down[r * HS + i] * in[t * HS + i];
			sum /= S;
			low[r] = sum * sigmoid(sum);
			if (bf16)
				low[r] = round_bf16(low[r]);
		}

		for (i = 0; i < HS; i++) {
			sum = 0;
			for (r = 0; r < R; r++)
				sum += w.up[i * R + r] * low[r];
			(*mixed)[t * H + i % H] += n[t * HS + i] * sigmoid(sum) / S;
		}

		for (s = 0; s < S; s++)
			for (i = 0; i < HS; i++)
				(*inject)[t * S + s] += w.inject[s * HS + i] * in[t * HS + i] / S;
	}
}

static std::vector<double> scalar_post(const floats &residual, const floats &block,
				       const floats &inject)
{
	std::vector<double> out(residual.size());
	size_t t, s, h;

	for (t = 0; t < T; t++)
		for (s = 0; s < S; s++)
			for (h = 0; h < H; h++)
				out[t * HS + s * H + h] = residual[t * HS + s * H + h] +
					2.0 * sigmoid(inject[t * S + s]) * block[t * H + h];

	return out;
}

/** @brief Adds a matrix to a package, converted to a type. */

static void add_matrix(gguf_context *meta, ggml_context *ctx, const std::string &name,
		       ggml_type type, const floats &values, size_t input)
{
	ggml_tensor *tensor;

	tensor = ggml_new_tensor_2d(ctx, type, static_cast<int64_t>(input),
				    static_cast<int64_t>(values.size() / input));
	ggml_set_name(tensor, name.c_str());
	ggml_quantize_chunk(type, values.data(), tensor->data, 0, tensor->ne[1], tensor->ne[0], NULL);
	gguf_add_tensor(meta, tensor);
}

/**
 * @brief Writes both modules: attn with separate weights, ffn with merged ones.
 *
 * @param up_input  First dimension of the attn up matrix: R, or another one to
 *                  get a package that must be refused.
 * @param type      Type of the matrices. Gamma is always F32.
 * @param identity  Version, layer field and tensor names.
 * @param extra     Adds a tensor with this name, unless it is NULL.
 */

static bool write_package(const char *path, const Weights &attn, const Weights &ffn,
			  size_t up_input, ggml_type type, const Identity &identity = block_zero,
			  const char *extra = NULL)
{
	const std::string prefix = "blk." + std::to_string(identity.block) + ".hc_";
	ggml_init_params params = {1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();
	floats merged = ffn.down;
	bool ok;

	merged.insert(merged.end(), ffn.inject.begin(), ffn.inject.end());

	gguf_set_val_str(meta, "general.architecture", "qwen4exp");
	gguf_set_val_u32(meta, "snr.hc_package.version", identity.version);
	if (identity.layer_type == GGUF_TYPE_UINT32)
		gguf_set_val_u32(meta, "snr.hc_package.layer", identity.layer);
	else if (identity.layer_type == GGUF_TYPE_INT32)
		gguf_set_val_i32(meta, "snr.hc_package.layer", static_cast<int32_t>(identity.layer));
	gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
	gguf_set_val_u32(meta, "qwen4exp.hyper_connection.count", S);
	gguf_set_val_u32(meta, "qwen4exp.hyper_connection.low_rank", R);
	gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", eps);

	/* Gamma is accepted flat, as converted, and already reshaped. */

	add_matrix(meta, ctx, prefix + "attn_norm.weight", GGML_TYPE_F32, attn.gamma, HS);
	add_matrix(meta, ctx, prefix + "attn_down.weight", type, attn.down, HS);
	add_matrix(meta, ctx, prefix + "attn_up.weight", type, attn.up, up_input);
	add_matrix(meta, ctx, prefix + "attn_inject.weight", type, attn.inject, HS);
	add_matrix(meta, ctx, prefix + "ffn_norm.weight", GGML_TYPE_F32, ffn.gamma, H);
	add_matrix(meta, ctx, prefix + "ffn_down_inject.weight", type, merged, HS);
	add_matrix(meta, ctx, prefix + "ffn_up.weight", type, ffn.up, R);
	if (extra)
		add_matrix(meta, ctx, extra, GGML_TYPE_F32, attn.gamma, HS);

	ok = gguf_write_to_file(meta, path, false);
	gguf_free(meta);
	ggml_free(ctx);

	return ok;
}

/** @brief Compares every stage of one module, then checks the refused inputs. */

static void test_module(const char *path, const char *module, const Weights &w, bool bf16,
			uint32_t layer = 0)
{
	HyperConnection hc = {};
	const floats rows = pattern(T * H, 40);
	const floats x = pattern(T * HS, 50);
	const floats block = pattern(T * H, 60);
	floats out, mixed, inject, bad;
	std::vector<double> want, want_inject;
	size_t i;

	fprintf(stderr, "block %u, module %s, %s\n", layer, module, bf16 ? "BF16" : "F32");
	if (HyperConnection::create(&hc, path, module, layer) < 0) {
		check(false, "create");
		hc.close();
		return;
	}

	want.clear();
	for (i = 0; i < T * HS; i++)
		want.push_back(rows[i / HS * H + i % H]);
	check(!hc.init(rows, &out), "init status");
	check_values(out, want, "init");

	check(!hc.norm(x, &out), "norm status");
	check_values(out, scalar_norm(w, x), "norm");

	scalar_pre(w, x, bf16, &want, &want_inject);
	check(!hc.pre(x, &mixed, &inject), "pre status");
	check_values(mixed, want, "pre mixed");
	check_values(inject, want_inject, "pre inject");

	/* Use a fixed injection: a wrong pre() must not hide or cause a post() failure. */

	inject = pattern(T * S, 70);
	check(!hc.post(x, block, inject, &out), "post status");
	check_values(out, scalar_post(x, block, inject), "post");

	bad = x;
	bad.pop_back();
	check_rejected(hc.norm(bad, &out), "norm accepts an incomplete token");
	check_rejected(hc.pre(bad, &mixed, &inject), "pre accepts an incomplete token");
	check_rejected(hc.pre(floats(), &mixed, &inject), "pre accepts an empty input");

	inject = pattern(T * S, 70);
	check_rejected(hc.post(bad, block, inject, &out), "post accepts an incomplete residual");
	bad.assign(block.begin(), block.end() - H);
	check_rejected(hc.post(x, bad, inject, &out), "post accepts a shorter block");
	bad.assign(inject.begin(), inject.end() - S);
	check_rejected(hc.post(x, block, bad, &out), "post accepts a shorter injection");

	bad = x;
	bad[1] = NAN;
	check_rejected(hc.pre(bad, &mixed, &inject), "pre accepts a non-finite value");

	hc.close();
}

/** @brief Checks that a package is refused for a reason, not only because of another defect. */

static void check_refused(const char *path, uint32_t layer, const char *reason, const char *what)
{
	HyperConnection hc = {};
	const int rc = HyperConnection::create(&hc, path, "attn", layer);

	check(rc == -1 && sp_err_is(&ValueError) && strstr(sp_err_format(), reason), what);
	sp_err_clear();
	hc.close();
}

/** @brief Loads a block other than 0, then refuses every contradictory identity. */

static void test_layers(const char *path)
{
	const Weights attn = make_weights(3);
	const Weights ffn = make_weights(13);
	const struct {
		Identity identity;
		const char *extra;
		const char *reason;
		const char *what;
	} refused[] = {
		{{2, GGUF_TYPE_COUNT, 5, 5}, NULL, "package layer", "create accepts a missing layer"},
		{{2, GGUF_TYPE_INT32, 5, 5}, NULL, "package layer", "create accepts a mistyped layer"},
		{{2, GGUF_TYPE_UINT32, 4, 5}, NULL, "holds block 4", "create accepts a wrong layer field"},
		{{2, GGUF_TYPE_UINT32, 5, 4}, NULL, "unexpected tensor", "create accepts tensors of block 4"},
		{{2, GGUF_TYPE_UINT32, 5, 50}, NULL, "unexpected tensor", "create accepts tensors of block 50"},
		{{1, GGUF_TYPE_COUNT, 0, 5}, NULL, "holds block 0", "create accepts block 5 in version 1"},
		{{1, GGUF_TYPE_UINT32, 5, 5}, NULL, "version 1", "create accepts a layer in version 1"},
		{{3, GGUF_TYPE_UINT32, 5, 5}, NULL, "package version", "create accepts version 3"},
		{block_five, "blk.6.hc_attn_norm.weight", "unexpected tensor", "create accepts a second block"},
	};

	if (write_package(path, attn, ffn, R, GGML_TYPE_F32, block_five)) {
		test_module(path, "attn", attn, false, 5);
		test_module(path, "ffn", ffn, false, 5);
		check_refused(path, 0, "holds block 5", "create reads block 5 as block 0");
		check_refused(path, 4, "holds block 5", "create reads block 5 as block 4");
	} else {
		check(false, "write block-5 fixture");
	}

	for (const auto &test : refused) {
		if (write_package(path, attn, ffn, R, GGML_TYPE_F32, test.identity, test.extra))
			check_refused(path, 5, test.reason, test.what);
		else
			check(false, "write refused fixture");
	}

	if (write_package(path, attn, ffn, HS, GGML_TYPE_F32, block_five))
		check_refused(path, 5, "shape/type mismatch", "create accepts a transposed weight in block 5");
	else
		check(false, "write transposed block-5 fixture");
}

SP_PROGRAM int main(void)
{
	char path[] = "/tmp/snr-hc-test-XXXXXX";
	const Weights attn = make_weights(1);
	const Weights ffn = make_weights(11);
	const Weights attn_bf16 = make_bf16_weights(1);
	const Weights ffn_bf16 = make_bf16_weights(11);
	HyperConnection hc = {};
	int fd;

	sp_init();
	fd = mkstemp(path);
	if (fd < 0) {
		perror("mkstemp");
		return 1;
	}
	::close(fd);

	if (write_package(path, attn, ffn, R, GGML_TYPE_F32)) {
		test_module(path, "attn", attn, false);
		test_module(path, "ffn", ffn, false);
		check_rejected(HyperConnection::create(&hc, path, "moe"), "create accepts an unknown module");
		hc.close();
		check(!HyperConnection::create(&hc, path, "attn"), "create without a layer");
		hc.close();
		check_refused(path, 5, "holds block 0", "create reads block 0 as block 5");
	} else {
		check(false, "write fixture");
	}

	if (write_package(path, attn_bf16, ffn_bf16, R, GGML_TYPE_BF16)) {
		test_module(path, "attn", attn_bf16, true);
		test_module(path, "ffn", ffn_bf16, true);
	} else {
		check(false, "write BF16 fixture");
	}

	if (write_package(path, attn, ffn, R, GGML_TYPE_F16)) {
		check_rejected(HyperConnection::create(&hc, path, "attn"), "create accepts separate F16 weights");
		hc.close();
		check_rejected(HyperConnection::create(&hc, path, "ffn"), "create accepts merged F16 weights");
		hc.close();
	} else {
		check(false, "write F16 fixture");
	}

	/* Same number of values, transposed dimensions. */

	if (write_package(path, attn, ffn, HS, GGML_TYPE_F32)) {
		check_rejected(HyperConnection::create(&hc, path, "attn"), "create accepts a transposed weight");
		hc.close();
	} else {
		check(false, "write transposed fixture");
	}

	test_layers(path);

	unlink(path);
	fprintf(stderr, "SNR HC: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
