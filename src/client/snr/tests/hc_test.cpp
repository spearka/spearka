/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Compares the hyper-connection stages with scalar formulas that do not use GGML. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <client/snr/hc.h>

#include <stdlib.h>
#include <unistd.h>
#include <cmath>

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

/** @brief Computes the pre-mixer: low-rank gate, mean over the streams, scatter weights. */

static void scalar_pre(const Weights &w, const floats &x, std::vector<double> *mixed,
		       std::vector<double> *inject)
{
	const std::vector<double> n = scalar_norm(w, x);
	size_t t, s, r, i;
	double low[R], sum;

	mixed->assign(T * H, 0);
	inject->assign(T * S, 0);
	for (t = 0; t < T; t++) {
		for (r = 0; r < R; r++) {
			sum = 0;
			for (i = 0; i < HS; i++)
				sum += w.down[r * HS + i] * n[t * HS + i];
			sum /= S;
			low[r] = sum * sigmoid(sum);
		}

		for (i = 0; i < HS; i++) {
			sum = 0;
			for (r = 0; r < R; r++)
				sum += w.up[i * R + r] * low[r];
			(*mixed)[t * H + i % H] += n[t * HS + i] * sigmoid(sum) / S;
		}

		for (s = 0; s < S; s++)
			for (i = 0; i < HS; i++)
				(*inject)[t * S + s] += w.inject[s * HS + i] * n[t * HS + i] / S;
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

/** @brief Adds an FP32 matrix to a package. */

static void add_matrix(gguf_context *meta, ggml_context *ctx, const char *name,
		       const floats &values, size_t input)
{
	ggml_tensor *tensor;

	tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, static_cast<int64_t>(input),
				    static_cast<int64_t>(values.size() / input));
	ggml_set_name(tensor, name);
	memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
	gguf_add_tensor(meta, tensor);
}

/**
 * @brief Writes both modules: attn with separate weights, ffn with merged ones.
 *
 * @param up_input  First dimension of the attn up matrix: R, or another one to
 *                  get a package that must be refused.
 */

static bool write_package(const char *path, const Weights &attn, const Weights &ffn,
			  size_t up_input)
{
	ggml_init_params params = {1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();
	floats merged = ffn.down;
	bool ok;

	merged.insert(merged.end(), ffn.inject.begin(), ffn.inject.end());

	gguf_set_val_str(meta, "general.architecture", "qwen4exp");
	gguf_set_val_u32(meta, "snr.hc_package.version", 1);
	gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
	gguf_set_val_u32(meta, "qwen4exp.hyper_connection.count", S);
	gguf_set_val_u32(meta, "qwen4exp.hyper_connection.low_rank", R);
	gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", eps);

	/* Gamma is accepted flat, as converted, and already reshaped. */

	add_matrix(meta, ctx, "blk.0.hc_attn_norm.weight", attn.gamma, HS);
	add_matrix(meta, ctx, "blk.0.hc_attn_down.weight", attn.down, HS);
	add_matrix(meta, ctx, "blk.0.hc_attn_up.weight", attn.up, up_input);
	add_matrix(meta, ctx, "blk.0.hc_attn_inject.weight", attn.inject, HS);
	add_matrix(meta, ctx, "blk.0.hc_ffn_norm.weight", ffn.gamma, H);
	add_matrix(meta, ctx, "blk.0.hc_ffn_down_inject.weight", merged, HS);
	add_matrix(meta, ctx, "blk.0.hc_ffn_up.weight", ffn.up, R);

	ok = gguf_write_to_file(meta, path, false);
	gguf_free(meta);
	ggml_free(ctx);

	return ok;
}

/** @brief Compares every stage of one module, then checks the refused inputs. */

static void test_module(const char *path, const char *module, const Weights &w)
{
	HyperConnection hc = {};
	const floats rows = pattern(T * H, 40);
	const floats x = pattern(T * HS, 50);
	const floats block = pattern(T * H, 60);
	floats out, mixed, inject, bad;
	std::vector<double> want, want_inject;
	size_t i;

	fprintf(stderr, "module %s\n", module);
	if (HyperConnection::create(&hc, path, module) < 0) {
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

	scalar_pre(w, x, &want, &want_inject);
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

SP_PROGRAM int main(void)
{
	char path[] = "/tmp/snr-hc-test-XXXXXX";
	const Weights attn = make_weights(1);
	const Weights ffn = make_weights(11);
	HyperConnection hc = {};
	int fd;

	sp_init();
	fd = mkstemp(path);
	if (fd < 0) {
		perror("mkstemp");
		return 1;
	}
	::close(fd);

	if (write_package(path, attn, ffn, R)) {
		test_module(path, "attn", attn);
		test_module(path, "ffn", ffn);
		check_rejected(HyperConnection::create(&hc, path, "moe"), "create accepts an unknown module");
		hc.close();
	} else {
		check(false, "write fixture");
	}

	/* Same number of values, transposed dimensions. */

	if (write_package(path, attn, ffn, HS)) {
		check_rejected(HyperConnection::create(&hc, path, "attn"), "create accepts a transposed weight");
		hc.close();
	} else {
		check(false, "write transposed fixture");
	}

	unlink(path);
	fprintf(stderr, "SNR HC: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
