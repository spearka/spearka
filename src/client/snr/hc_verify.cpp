/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Checks the hyper-connection library on a real weight package. Prints metrics only. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <client/snr/hc.h>

#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

using snr::hc::HyperConnection;

typedef std::vector<float> floats;
typedef std::vector<double> doubles;

constexpr off_t max_package = 64 * 1024 * 1024;
constexpr size_t max_rows = 8;
constexpr size_t default_tokens = 2;
constexpr size_t max_verified_tokens = 4;
constexpr size_t q8_block = 32;
constexpr size_t q8_bytes = 34;

/* Unit roundoff of FP32: the largest relative error of one operation. */

constexpr double u = 0x1p-24;

static int failures;

/**
 * @brief Weights of one module, decoded here, and the scalar reference.
 *
 * Only the GGUF parser is shared with the library. Every formula is in double.
 * Each reference value has its own tolerance, which follows the FP32 operations
 * of the GGML CPU kernels. See the README for the assumptions.
 */

class Reference
{
	size_t hidden;
	size_t streams;
	size_t rank;
	double eps;
	floats gamma;
	floats up;
	floats down_inject;

	void activation(const doubles &x, const doubles &error, bool rounded, doubles *out,
			doubles *out_error) const;

public:
	ggml_type type;

	/**
	 * @brief Decodes the three tensors of a module.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if a tensor or the epsilon is missing or not supported.
	 */

	int load(const gguf_context *meta, ggml_context *weights, const HyperConnection &hc,
		 const char *module);

	/** @brief Normalizes each stream of each token, then applies gamma. */

	void norm(const floats &x, doubles *out, doubles *tolerance) const;

	/**
	 * @brief Computes the block input and the raw scatter weights.
	 * @param rounded  Round the matrix product inputs as GGML does; false is a control.
	 */

	void pre(const floats &x, bool rounded, doubles *mixed, doubles *mixed_tolerance,
		 doubles *inject, doubles *inject_tolerance) const;

	/** @brief Adds the weighted block output to each residual stream. */

	void post(const floats &residual, const floats &block, const floats &inject, doubles *out,
		  doubles *tolerance) const;
};

/** @brief Identifies a compared result in the report. */

struct Stage {
	const char *input;
	const char *module;
	const char *name;
	const char *type;
	size_t width;
	double library_ms;
	double reference_ms;
};

static double now_ms(void)
{
	const std::chrono::duration<double, std::milli> time =
		std::chrono::steady_clock::now().time_since_epoch();

	return time.count();
}

static double sigmoid(double x)
{
	return 1.0 / (1.0 + std::exp(-x));
}

/**
 * @brief Rounds to a binary format, ties to even.
 * @param bits      Significant bits: 8 for BF16, 11 for FP16.
 * @param exponent  Exponent of the smallest subnormal: -133 for BF16, -24 for FP16.
 */

static double round_binary(double value, int bits, int exponent)
{
	int magnitude;

	std::frexp(value, &magnitude);
	exponent = std::max(exponent, magnitude - bits);

	return std::ldexp(std::nearbyint(std::ldexp(value, -exponent)), exponent);
}

static double round_bf16(double value)
{
	return round_binary(value, 8, -133);
}

/** @brief Gives the scale stored for a Q8_0 block: an FP32 division, then FP16. */

static double q8_scale(float maximum)
{
	return round_binary(maximum / 127.0f, 11, -24);
}

/** @brief Gives the integer stored for one value. GGML multiplies by the FP32 inverse. */

static double q8_level(float value, float maximum)
{
	const float inverse = maximum > 0 ? 127.0f / maximum : 0.0f;
	const float scaled = value * inverse;

	return std::clamp(static_cast<double>(std::nearbyint(scaled)), -127.0, 127.0);
}

/** @brief Decodes the IEEE FP16 scale of a Q8_0 weight block. */

static double decode_fp16(uint16_t bits)
{
	const int exponent = (bits >> 10) & 31;
	const int fraction = bits & 1023;
	double value;

	if (exponent)
		value = std::ldexp(1024 + fraction, exponent - 25);
	else
		value = std::ldexp(fraction, -24);

	return bits & 0x8000 ? -value : value;
}

/**
 * @brief Bounds the FP32 accumulation error of a dot product, relative to sum(|w * x|).
 *
 * The AVX2 kernels add one term per lane for every 32 values, then reduce the
 * lanes. With several tokens, GGML computes BF16 products with another kernel,
 * which has 8 lanes. Up to 16 operations, this is the worst case, depth * u.
 * Above, it is the probabilistic bound for independent errors, 4 * sqrt(depth) * u.
 */

static double accumulation(size_t size, ggml_type type, size_t tokens)
{
	const double step = type == GGML_TYPE_BF16 && tokens > 1 ? 8.0 : 32.0;
	const double depth = static_cast<double>(size) / step + 8.0;

	return std::min(depth, 4.0 * std::sqrt(depth)) * u;
}

/**
 * @brief Decodes a Q8_0 or BF16 matrix without the GGML conversions.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the shape, the type or the size differs.
 */

static int decode_matrix(const ggml_tensor *tensor, size_t input, size_t output, floats *values)
{
	const size_t count = input * output;
	const uint8_t *data;
	uint16_t half;
	uint32_t bits;
	size_t i, block;
	double scale;

	if (!tensor || tensor->ne[0] != static_cast<int64_t>(input) ||
	    tensor->ne[1] != static_cast<int64_t>(output) ||
	    ggml_nelements(tensor) != static_cast<int64_t>(count))
		return SP_RAISE_INT(&ValueError, "missing HC matrix or unexpected shape");

	data = static_cast<const uint8_t *>(tensor->data);
	values->resize(count);
	if (tensor->type == GGML_TYPE_BF16 && ggml_nbytes(tensor) == count * sizeof(half)) {
		for (i = 0; i < count; i++) {
			memcpy(&half, data + i * sizeof(half), sizeof(half));
			bits = static_cast<uint32_t>(half) << 16;
			memcpy(&(*values)[i], &bits, sizeof(bits));
		}
		return 0;
	}

	if (tensor->type != GGML_TYPE_Q8_0 || input % q8_block ||
	    ggml_nbytes(tensor) != count / q8_block * q8_bytes)
		return SP_RAISE_INT(&ValueError, "the verified HC matrices are Q8_0 or BF16");

	/* An FP16 scale times an 8-bit integer is exact in FP32. */

	for (block = 0; block < count / q8_block; block++) {
		memcpy(&half, data + block * q8_bytes, sizeof(half));
		scale = decode_fp16(half);
		for (i = 0; i < q8_block; i++)
			(*values)[block * q8_block + i] = static_cast<float>(
				scale * static_cast<int8_t>(data[block * q8_bytes + sizeof(half) + i]));
	}

	return 0;
}

int Reference::load(const gguf_context *meta, ggml_context *weights, const HyperConnection &hc,
		    const char *module)
{
	char name[GGML_MAX_NAME];
	const ggml_tensor *tensor, *matrix;
	const float *data;
	int64_t field;

	hidden = static_cast<size_t>(hc.hidden);
	streams = static_cast<size_t>(hc.streams);
	rank = static_cast<size_t>(hc.rank);

	field = gguf_find_key(meta, "qwen4exp.attention.layer_norm_rms_epsilon");
	if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_FLOAT32)
		return SP_RAISE_INT(&ValueError, "missing RMSNorm epsilon");
	eps = gguf_get_val_f32(meta, field);

	snprintf(name, sizeof(name), "blk.0.hc_%s_norm.weight", module);
	tensor = ggml_get_tensor(weights, name);
	if (!tensor || tensor->type != GGML_TYPE_F32 ||
	    ggml_nelements(tensor) != static_cast<int64_t>(hidden * streams))
		return SP_RAISE_INT(&ValueError, "missing HC gamma or unexpected shape/type");
	data = static_cast<const float *>(tensor->data);
	gamma.assign(data, data + hidden * streams);

	snprintf(name, sizeof(name), "blk.0.hc_%s_up.weight", module);
	matrix = ggml_get_tensor(weights, name);
	if (decode_matrix(matrix, rank, hidden * streams, &up) < 0)
		return -1;
	type = matrix->type;

	snprintf(name, sizeof(name), "blk.0.hc_%s_down_inject.weight", module);
	matrix = ggml_get_tensor(weights, name);
	if (decode_matrix(matrix, hidden * streams, rank + streams, &down_inject) < 0)
		return -1;
	if (matrix->type != type)
		return SP_RAISE_INT(&ValueError, "the HC matrices of a module have different types");

	return 0;
}

/**
 * @brief Rounds the input of a matrix product to the type GGML uses with the weights.
 *
 * An FP32 error of the library can move a value over a rounding boundary. The
 * output error is the largest change that the input error can cause: it is
 * zero for most BF16 values, and one step next to a boundary.
 */

void Reference::activation(const doubles &x, const doubles &error, bool rounded, doubles *out,
			   doubles *out_error) const
{
	size_t start, i;
	double largest, largest_error, value, bound;
	float limits[2], inputs[2];

	*out = x;
	out_error->assign(x.size(), 0);
	if (!rounded)
		return;

	if (type == GGML_TYPE_BF16) {
		for (i = 0; i < x.size(); i++) {
			value = round_bf16(x[i]);
			(*out)[i] = value;
			(*out_error)[i] = std::max(std::fabs(round_bf16(x[i] - error[i]) - value),
						   std::fabs(round_bf16(x[i] + error[i]) - value));
		}
		return;
	}

	for (start = 0; start < x.size(); start += q8_block) {
		largest = 0;
		largest_error = 0;
		for (i = start; i < start + q8_block; i++) {
			largest = std::max(largest, std::fabs(x[i]));
			largest_error = std::max(largest_error, error[i]);
		}
		limits[0] = static_cast<float>(std::max(0.0, largest - largest_error));
		limits[1] = static_cast<float>(largest + largest_error);

		for (i = start; i < start + q8_block; i++) {
			value = q8_scale(static_cast<float>(largest)) *
				q8_level(static_cast<float>(x[i]), static_cast<float>(largest));
			inputs[0] = static_cast<float>(x[i] - error[i]);
			inputs[1] = static_cast<float>(x[i] + error[i]);

			/* The scale and the integer are monotonic: their limits bound the product. */

			bound = limits[0] > 0 ? 0 : 2.0 * limits[1];
			for (float scale_limit : limits)
				for (float level_limit : limits)
					for (float input : inputs)
						bound = std::max(bound, std::fabs(q8_scale(scale_limit) *
							q8_level(input, level_limit) - value));
			(*out)[i] = value;
			(*out_error)[i] = bound;
		}
	}
}

void Reference::norm(const floats &x, doubles *out, doubles *tolerance) const
{
	size_t start, h;
	double sum, scale;

	out->resize(x.size());
	tolerance->resize(x.size());
	for (start = 0; start < x.size(); start += hidden) {
		sum = 0;
		for (h = 0; h < hidden; h++)
			sum += static_cast<double>(x[start + h]) * x[start + h];
		scale = 1.0 / std::sqrt(sum / static_cast<double>(hidden) + eps);

		/* GGML sums the squares in double: about 6 FP32 roundings remain. */

		for (h = 0; h < hidden; h++) {
			(*out)[start + h] = x[start + h] * scale *
					    gamma[(start + h) % (hidden * streams)];
			(*tolerance)[start + h] = 8.0 * u * std::fabs((*out)[start + h]);
		}
	}
}

void Reference::pre(const floats &x, bool rounded, doubles *mixed, doubles *mixed_tolerance,
		    doubles *inject, doubles *inject_tolerance) const
{
	const size_t width = hidden * streams;
	const size_t tokens = x.size() / width;
	const double count = static_cast<double>(streams);
	const double down_rounding = accumulation(width, type, tokens);
	const double up_rounding = accumulation(rank, type, tokens);
	doubles normalized, normalized_error, n(width), n_error(width), in, in_error;
	doubles low(rank), low_error(rank), gate_in, gate_error;
	size_t t, r, i;
	double sum, magnitude, moved, term, error;

	norm(x, &normalized, &normalized_error);
	mixed->assign(tokens * hidden, 0);
	mixed_tolerance->assign(tokens * hidden, 0);
	inject->resize(tokens * streams);
	inject_tolerance->resize(tokens * streams);

	for (t = 0; t < tokens; t++) {
		std::copy_n(normalized.data() + t * width, width, n.data());
		std::copy_n(normalized_error.data() + t * width, width, n_error.data());
		activation(n, n_error, rounded, &in, &in_error);

		for (r = 0; r < rank + streams; r++) {
			sum = 0;
			magnitude = 0;
			moved = 0;
			for (i = 0; i < width; i++) {
				term = down_inject[r * width + i] * in[i];
				sum += term;
				magnitude += std::fabs(term);
				moved += std::fabs(down_inject[r * width + i]) * in_error[i];
			}
			sum /= count;
			error = (down_rounding * magnitude + moved) / count + u * std::fabs(sum);

			if (r >= rank) {
				(*inject)[t * streams + r - rank] = sum;
				(*inject_tolerance)[t * streams + r - rank] = error;
				continue;
			}

			/* The slope of SiLU is below 1.1; its vector kernel is accurate to 6 u. */

			low[r] = sum * sigmoid(sum);
			low_error[r] = 1.1 * error + 8.0 * u * std::fabs(low[r]);
		}

		activation(low, low_error, rounded, &gate_in, &gate_error);
		for (i = 0; i < width; i++) {
			sum = 0;
			magnitude = 0;
			moved = 0;
			for (r = 0; r < rank; r++) {
				term = up[i * rank + r] * gate_in[r];
				sum += term;
				magnitude += std::fabs(term);
				moved += std::fabs(up[i * rank + r]) * gate_error[r];
			}
			error = up_rounding * magnitude + moved;

			/* The slope of the sigmoid is at most 1/4. 24 u: 8 for the norm, 16 for
			 * the exponential, the division, the product and the mean.
			 */

			sum = sigmoid(sum);
			(*mixed)[t * hidden + i % hidden] += n[i] * sum / count;
			(*mixed_tolerance)[t * hidden + i % hidden] +=
				std::fabs(n[i]) * (0.25 * error + 24.0 * u * sum) / count;
		}
	}
}

void Reference::post(const floats &residual, const floats &block, const floats &inject,
		     doubles *out, doubles *tolerance) const
{
	size_t i, stream, t;
	double added;

	out->resize(residual.size());
	tolerance->resize(residual.size());
	for (i = 0; i < residual.size(); i++) {
		stream = i / hidden;
		t = stream / streams;
		added = 2.0 * sigmoid(inject[stream]) * block[t * hidden + i % hidden];
		(*out)[i] = residual[i] + added;
		(*tolerance)[i] = 8.0 * u * std::fabs(added) + 2.0 * u * std::fabs((*out)[i]);
	}
}

/**
 * @brief Prints the metrics of one result and counts a failure.
 * @param control  Reference without activation rounding, or NULL.
 */

static void report(const Stage &stage, const floats &got, const doubles &want,
		   const doubles &tolerance, const doubles *control)
{
	double difference, largest, squares, reference, allowed, ratio, control_ratio;
	size_t i, outside;
	bool ok;

	if (got.size() != want.size() || got.empty()) {
		failures++;
		printf("input=%s module=%s stage=%s FAIL: wrong result size\n", stage.input,
		       stage.module, stage.name);
		return;
	}

	largest = 0;
	squares = 0;
	reference = 0;
	allowed = 0;
	ratio = 0;
	control_ratio = 0;
	outside = 0;
	for (i = 0; i < want.size(); i++) {
		difference = std::fabs(got[i] - want[i]);
		if (!(difference <= tolerance[i]))
			outside++;
		largest = std::max(largest, difference);
		squares += difference * difference;
		reference += want[i] * want[i];
		allowed += tolerance[i] * tolerance[i];
		if (tolerance[i] > 0) {
			ratio = std::max(ratio, difference / tolerance[i]);
			if (control)
				control_ratio = std::max(control_ratio,
							 std::fabs((*control)[i] - want[i]) / tolerance[i]);
		}
	}

	/* A zero reference would compare nothing. */

	ok = !outside && reference > 0;
	if (!ok)
		failures++;

	printf("input=%s module=%s stage=%s type=%s shape=%zux%zu max_abs=%.3e rms=%.3e "
	       "normalized=%.3e tolerance_normalized=%.3e worst_ratio=%.3f outside=%zu",
	       stage.input, stage.module, stage.name, stage.type, stage.width,
	       got.size() / stage.width, largest,
	       std::sqrt(squares / static_cast<double>(want.size())),
	       reference > 0 ? std::sqrt(squares / reference) : 0.0,
	       reference > 0 ? std::sqrt(allowed / reference) : 0.0, ratio, outside);
	if (control)
		printf(" unrounded_ratio=%.1f", control_ratio);
	printf(" library_ms=%.2f reference_ms=%.2f %s\n", stage.library_ms, stage.reference_ms,
	       ok ? "ok" : "FAIL");
}

/**
 * @brief Runs one module as the reference graph does: norm and pre, block, post.
 *
 * Each stage gets the library's FP32 inputs, so errors do not add up between stages.
 *
 * @param x  Residual streams; receives the streams after the module.
 * @return 0 if the library ran, -1 with pending error.
 */

static int verify_module(const char *input, const char *module, const HyperConnection &hc,
			 const Reference &reference, floats *x)
{
	const size_t hidden = static_cast<size_t>(hc.hidden);
	const size_t streams = static_cast<size_t>(hc.streams);
	floats out, mixed, inject, block;
	doubles want, tolerance, want_inject, inject_tolerance;
	doubles control, control_inject, unused, unused_inject;
	Stage stage = {input, module, "norm", "F32", hidden * streams, 0, 0};
	double start;
	size_t i, row;

	start = now_ms();
	if (hc.norm(*x, &out) < 0)
		return -1;
	stage.library_ms = now_ms() - start;
	start = now_ms();
	reference.norm(*x, &want, &tolerance);
	stage.reference_ms = now_ms() - start;
	report(stage, out, want, tolerance, NULL);

	start = now_ms();
	if (hc.pre(*x, &mixed, &inject) < 0)
		return -1;
	stage.library_ms = now_ms() - start;
	start = now_ms();
	reference.pre(*x, true, &want, &tolerance, &want_inject, &inject_tolerance);
	stage.reference_ms = now_ms() - start;
	reference.pre(*x, false, &control, &unused, &control_inject, &unused_inject);

	stage.type = ggml_type_name(reference.type);
	stage.name = "pre_mixed";
	stage.width = hidden;
	report(stage, mixed, want, tolerance, &control);
	stage.name = "pre_inject";
	stage.width = streams;
	report(stage, inject, want_inject, inject_tolerance, &control_inject);

	/* Synthetic: the real token mixer or MoE is not run here. */

	block.resize(mixed.size());
	for (i = 0; i < mixed.size(); i++) {
		row = i / hidden * hidden;
		block[i] = 0.5f * mixed[row + (i + 7) % hidden] - 0.25f * mixed[i];
	}

	start = now_ms();
	if (hc.post(*x, block, inject, &out) < 0)
		return -1;
	stage.library_ms = now_ms() - start;
	start = now_ms();
	reference.post(*x, block, inject, &want, &tolerance);
	stage.reference_ms = now_ms() - start;
	stage.name = "post_synthetic";
	stage.type = "F32";
	stage.width = hidden * streams;
	report(stage, out, want, tolerance, NULL);
	*x = out;

	return 0;
}

/**
 * @brief Reads the first rows of a local FP32 file.
 * @return 0 on success, -1 with pending error.
 * @exception OSError if the file cannot be read.
 * @exception ValueError if it does not hold complete rows, or fewer than needed.
 */

static int read_rows(const char *path, size_t hidden, size_t tokens, floats *rows)
{
	const size_t bytes = hidden * sizeof(float);
	FILE *file;
	struct stat st;
	size_t count, got;

	file = fopen(path, "rb");
	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open the input rows");
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
	    st.st_size > max_package || static_cast<size_t>(st.st_size) % bytes ||
	    static_cast<size_t>(st.st_size) / bytes < tokens) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "the input must hold enough complete FP32 rows");
	}

	count = std::min(static_cast<size_t>(st.st_size) / bytes, max_rows) * hidden;
	rows->resize(count);
	got = fread(rows->data(), sizeof(float), count, file);
	fclose(file);
	if (got != count)
		return SP_RAISE_INT(&OSError, "cannot read the input rows");

	return 0;
}

/**
 * @brief Opens the package a second time, for the reference.
 * @return 0 on success, -1 with pending error.
 * @exception OSError if the package cannot be opened.
 * @exception ValueError if it is not a bounded GGUF file with six tensors.
 */

static int open_package(const char *path, gguf_context **meta, ggml_context **weights)
{
	const gguf_init_params params = {false, weights};
	FILE *file;
	struct stat st;

	file = fopen(path, "rb");
	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open HC weight package");
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size > max_package) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "HC weight package is not a bounded regular file");
	}

	*meta = gguf_init_from_file_ptr(file, params);
	fclose(file);
	if (!*meta || !*weights || gguf_get_n_tensors(*meta) != 6)
		return SP_RAISE_INT(&ValueError, "expected an HC package with six tensors");

	return 0;
}

/** @brief Verifies init, then both modules on the init streams and on distinct ones. */

static int verify(const char *package, const char *input, size_t tokens, HyperConnection *attn,
		  HyperConnection *ffn, gguf_context **meta, ggml_context **weights)
{
	Reference attn_reference = {}, ffn_reference = {};
	floats rows, first, x;
	doubles want, tolerance;
	size_t hidden, streams, count, t, s, h;
	Stage stage = {"embedding", "shared", "init", "F32", 0, 0, 0};
	double start;
	float scale;

	if (HyperConnection::create(attn, package, "attn") < 0 ||
	    HyperConnection::create(ffn, package, "ffn") < 0 ||
	    open_package(package, meta, weights) < 0 ||
	    attn_reference.load(*meta, *weights, *attn, "attn") < 0 ||
	    ffn_reference.load(*meta, *weights, *ffn, "ffn") < 0)
		return -1;

	hidden = static_cast<size_t>(attn->hidden);
	streams = static_cast<size_t>(attn->streams);
	if (read_rows(input, hidden, tokens, &rows) < 0)
		return -1;
	count = rows.size() / hidden;
	first.assign(rows.data(), rows.data() + tokens * hidden);

	/* init only copies: this is the one stage with a zero tolerance. */

	stage.width = hidden * streams;
	start = now_ms();
	if (attn->init(first, &x) < 0)
		return -1;
	stage.library_ms = now_ms() - start;
	start = now_ms();
	for (t = 0; t < tokens; t++)
		for (s = 0; s < streams; s++)
			for (h = 0; h < hidden; h++)
				want.push_back(first[t * hidden + h]);
	stage.reference_ms = now_ms() - start;
	tolerance.assign(want.size(), 0);
	report(stage, x, want, tolerance, NULL);

	if (verify_module("init", "attn", *attn, attn_reference, &x) < 0 ||
	    verify_module("init", "ffn", *ffn, ffn_reference, &x) < 0)
		return -1;

	/* Identical streams hide a permutation. Give each its own row, shift, sign and scale. */

	x.resize(tokens * streams * hidden);
	for (t = 0; t < tokens; t++) {
		for (s = 0; s < streams; s++) {
			scale = std::ldexp(s % 2 ? -1.0f : 1.0f, 1 - static_cast<int>(s));
			for (h = 0; h < hidden; h++)
				x[(t * streams + s) * hidden + h] = scale *
					rows[(t + s) % count * hidden + (h + 11 * s) % hidden];
		}
	}

	if (verify_module("distinct", "attn", *attn, attn_reference, &x) < 0)
		return -1;

	return verify_module("distinct", "ffn", *ffn, ffn_reference, &x);
}

SP_PROGRAM int main(int argc, char **argv)
{
	HyperConnection attn = {}, ffn = {};
	gguf_context *meta = NULL;
	ggml_context *weights = NULL;
	size_t tokens = default_tokens;
	int rc;

	sp_init();
	if (argc == 4 && strlen(argv[3]) == 1 && argv[3][0] >= '0' && argv[3][0] <= '9')
		tokens = static_cast<size_t>(argv[3][0] - '0');
	else if (argc != 3)
		tokens = 0;
	if (!tokens || tokens > max_verified_tokens) {
		fprintf(stderr, "usage: snr-hc-verify HC_GGUF ROWS_F32 [TOKENS, 1 to %zu]\n",
			max_verified_tokens);
		return 2;
	}

	rc = verify(argv[1], argv[2], tokens, &attn, &ffn, &meta, &weights);
	if (rc < 0)
		fprintf(stderr, "SNR HC verify: %s\n", sp_err_format());
	else
		printf("SNR HC verify: tokens=%zu failures=%d\n", tokens, failures);

	attn.close();
	ffn.close();
	if (meta)
		gguf_free(meta);
	if (weights)
		ggml_free(weights);

	return rc < 0 || failures ? 1 : 0;
}
