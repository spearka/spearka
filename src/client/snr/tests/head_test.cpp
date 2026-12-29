/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Compares the output head with scalar formulas that do not use GGML, then runs snr-head-verify. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <common/sp_hash.h>
#include <client/snr/head.h>

#include <stdlib.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using snr::head::OutputHead;

typedef std::vector<float> floats;
typedef std::vector<double> doubles;

/* Q8_0 needs rows of a multiple of 32 values. Three streams make the mean inexact. */

constexpr size_t H = 32;
constexpr size_t S = 3;
constexpr size_t R = 32;
constexpr size_t V = 7;
constexpr size_t T = 3;
constexpr size_t HS = H * S;

constexpr size_t q8_block = 32;
constexpr size_t q8_bytes = 34;

/* A large epsilon makes a misplaced one visible. */

constexpr float eps = 0.25f;

/* The SKIP_RETURN_CODE of the test on a device. */

constexpr int skip_status = 77;

static int failures;
static std::string root;

/** @brief The weights as stored in the packages, decoded without GGML. */

struct Weights {
	floats gamma;
	floats down;
	floats up;
	floats projection;
};

/** @brief A pair of packages, and the defects of the refused ones. */

struct Fixture {
	ggml_type type = GGML_TYPE_F32;		/* Of the three matrices. */
	bool tied = false;
	size_t down_input = HS;
	uint32_t version = 1;
	uint32_t vocabulary = V;
	const char *omit = NULL;
	const char *extra = NULL;
	bool foreign = false;			/* The digest is that of other bytes. */
};

/** @brief Counts and prints a failed condition. */

static void check(bool ok, const std::string &what)
{
	if (ok)
		return;

	failures++;
	fprintf(stderr, "FAIL %s%s%s\n", what.c_str(), sp_err() ? ": " : "", sp_err_format());
	sp_err_clear();
}

/** @brief Compares a result with the scalar reference. */

static void check_values(const floats &got, const doubles &want, const std::string &what)
{
	size_t i;

	if (got.size() != want.size()) {
		check(false, what + ": wrong size");
		return;
	}

	for (i = 0; i < want.size(); i++) {
		if (!(std::fabs(got[i] - want[i]) <= 2e-5 * (1.0 + std::fabs(want[i])))) {
			fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g\n", what.c_str(), i,
				static_cast<double>(got[i]), want[i]);
			check(false, what);
			return;
		}
	}
}

/** @brief Gives deterministic values in [-1.375, 1.375] times a scale. */

static floats pattern(size_t size, size_t seed, float scale)
{
	floats values(size);
	size_t i;

	for (i = 0; i < size; i++)
		values[i] = scale * (static_cast<float>((i * 7 + i * i * 3 + seed * 5) % 23) - 11.0f) / 8.0f;

	return values;
}

static double sigmoid(double x)
{
	return 1.0 / (1.0 + std::exp(-x));
}

/** @brief Rounds to a number of significant bits, ties to even. */

static double round_bits(double value, int bits)
{
	int exponent;
	const double mantissa = std::frexp(value, &exponent);

	return std::ldexp(std::nearbyint(std::ldexp(mantissa, bits)), exponent - bits);
}

/** @brief Rounds the input of a matrix product as GGML does for a type of weights. */

static doubles activation(const doubles &x, ggml_type type)
{
	doubles out = x;
	size_t start, i;
	float largest, inverse;
	double scale;

	if (type == GGML_TYPE_BF16)
		for (double &value : out)
			value = round_bits(value, 8);
	if (type != GGML_TYPE_Q8_0)
		return out;

	/* One FP16 scale for 32 integers. The values here are far from the FP16 subnormals. */

	for (start = 0; start < x.size(); start += q8_block) {
		largest = 0;
		for (i = start; i < start + q8_block; i++)
			largest = std::max(largest, std::fabs(static_cast<float>(x[i])));
		scale = round_bits(largest / 127.0f, 11);
		inverse = largest > 0 ? 127.0f / largest : 0.0f;
		for (i = start; i < start + q8_block; i++)
			out[i] = scale * std::nearbyint(static_cast<float>(x[i]) * inverse);
	}

	return out;
}

/** @brief Decodes the bytes of an F32, BF16 or Q8_0 tensor. Another type, only refused, gives nothing. */

static floats decode(const ggml_tensor *tensor)
{
	if (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_BF16 &&
	    tensor->type != GGML_TYPE_Q8_0)
		return {};

	const uint8_t *data = static_cast<const uint8_t *>(tensor->data);
	floats values(static_cast<size_t>(ggml_nelements(tensor)));
	uint16_t half;
	uint32_t bits;
	double scale;
	size_t i;

	for (i = 0; i < values.size(); i++) {
		if (tensor->type == GGML_TYPE_BF16) {
			memcpy(&half, data + i * sizeof(half), sizeof(half));
			bits = static_cast<uint32_t>(half) << 16;
			memcpy(&values[i], &bits, sizeof(bits));
		} else if (tensor->type == GGML_TYPE_Q8_0) {
			const uint8_t *block = data + i / q8_block * q8_bytes;

			memcpy(&half, block, sizeof(half));
			scale = std::ldexp((half & 1023) + (half >> 10 ? 1024 : 0),
					   std::max(half >> 10, 1) - 25);
			values[i] = static_cast<float>(
				scale * static_cast<int8_t>(block[sizeof(half) + i % q8_block]));
		} else {
			memcpy(&values[i], data + i * sizeof(float), sizeof(float));
		}
	}

	return values;
}

/** @brief Multiplies a matrix, rows one after the other, by a vector. */

static doubles product(const floats &matrix, const doubles &x)
{
	doubles out(matrix.size() / x.size());
	size_t i;

	for (i = 0; i < matrix.size(); i++)
		out[i / x.size()] += matrix[i] * x[i % x.size()];

	return out;
}

/** @brief Computes the mean stream and the logits of one token. */

static void scalar_head(const Weights &w, ggml_type type, const floats &x, doubles *mixed,
			doubles *logits)
{
	doubles n(HS), low, gate;
	double sum;
	size_t s, h, i;

	for (s = 0; s < S; s++) {
		sum = 0;
		for (h = 0; h < H; h++)
			sum += static_cast<double>(x[s * H + h]) * x[s * H + h];
		for (h = 0; h < H; h++)
			n[s * H + h] = x[s * H + h] / std::sqrt(sum / H + eps) * w.gamma[s * H + h];
	}

	low = product(w.down, activation(n, type));
	for (double &value : low)
		value = value / S * sigmoid(value / S);
	gate = product(w.up, activation(low, type));

	mixed->assign(H, 0);
	for (i = 0; i < HS; i++)
		(*mixed)[i % H] += n[i] * sigmoid(gate[i]) / S;
	*logits = product(w.projection, activation(*mixed, type));
}

/** @brief Adds a tensor of a type to a package. @return The tensor. */

static ggml_tensor *add_tensor(gguf_context *meta, ggml_context *ctx, const char *name,
			       ggml_type type, const floats &values, size_t input)
{
	ggml_tensor *tensor;

	tensor = ggml_new_tensor_2d(ctx, type, static_cast<int64_t>(input),
				    static_cast<int64_t>(values.size() / input));
	ggml_set_name(tensor, name);
	ggml_quantize_chunk(type, values.data(), tensor->data, 0, tensor->ne[1], tensor->ne[0], NULL);
	gguf_add_tensor(meta, tensor);

	return tensor;
}

static std::string head_path(void)
{
	return root + "/head.gguf";
}

static std::string client_path(void)
{
	return root + "/client.gguf";
}

/** @brief Writes the head package and, if the output is tied, the client package. */

static Weights write_packages(const Fixture &fixture)
{
	ggml_init_params params = {1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *head = gguf_init_empty();
	gguf_context *client = gguf_init_empty();
	const floats projection = pattern(V * H, 5, 0.5f);
	const floats down = pattern(HS * R, 3, 0.125f);
	const floats up = pattern(R * HS, 4, 0.5f);
	const ggml_tensor *tensor;
	Weights w;

	w.gamma = pattern(HS, 2, 0.25f);
	for (float &value : w.gamma)
		value += 1.0f;

	gguf_set_val_str(head, "general.architecture", "qwen4exp");
	gguf_set_val_u32(head, "qwen4exp.embedding_length", H);
	gguf_set_val_u32(head, "qwen4exp.hyper_connection.count", S);
	gguf_set_val_u32(head, "qwen4exp.hyper_connection.low_rank", R);
	gguf_set_val_f32(head, "qwen4exp.attention.layer_norm_rms_epsilon", eps);
	gguf_set_val_u32(head, "snr.head_package.version", fixture.version);
	gguf_set_val_u32(head, "snr.head_package.vocabulary", fixture.vocabulary);
	gguf_set_val_bool(head, "snr.head_package.tied", fixture.tied);

	add_tensor(head, ctx, "output_hc_norm.weight", GGML_TYPE_F32, w.gamma, HS);
	tensor = add_tensor(head, ctx, "output_hc_down.weight", fixture.type, down, fixture.down_input);
	w.down = decode(tensor);
	if (!fixture.omit || strcmp(fixture.omit, "output_hc_up.weight"))
		w.up = decode(add_tensor(head, ctx, "output_hc_up.weight", fixture.type, up, R));
	if (fixture.extra)
		add_tensor(head, ctx, fixture.extra, GGML_TYPE_F32, w.gamma, HS);

	if (fixture.tied) {
		gguf_set_val_str(client, "general.architecture", "qwen4exp");
		gguf_set_val_u32(client, "snr.client_package.version", 1);
		tensor = add_tensor(client, ctx, "token_embd.weight", fixture.type, projection, H);
		gguf_set_val_str(head, "snr.head_package.embedding_sha256",
				 sp_sha256_hex_bytes(tensor->data,
						     ggml_nbytes(tensor) - (fixture.foreign ? 1 : 0)));
		check(gguf_write_to_file(client, client_path().c_str(), false), "write client package");
	} else {
		tensor = add_tensor(head, ctx, "output.weight", fixture.type, projection, H);
	}
	w.projection = decode(tensor);
	check(gguf_write_to_file(head, head_path().c_str(), false), "write head package");

	gguf_free(head);
	gguf_free(client);
	ggml_free(ctx);

	return w;
}

/** @brief Compares the graph with the scalar formulas, for a type and a place of the projection. */

static void test_values(ggml_type type, bool tied)
{
	const std::string what = std::string(ggml_type_name(type)) + (tied ? " tied" : " untied");
	const Weights w = write_packages({.type = type, .tied = tied});
	OutputHead head = {};
	floats x, mixed, logits;
	doubles want_mixed, want_logits;
	size_t t;

	if (OutputHead::create(&head, head_path().c_str(), tied ? client_path().c_str() : NULL) < 0) {
		check(false, what + " create");
		head.close();
		return;
	}
	check(head.hidden == H && head.streams == S && head.rank == R && head.vocabulary == V &&
	      head.tied == tied && head.projection_type() == type, what + " properties");

	for (t = 0; t < T; t++) {
		x = pattern(HS, 20 + t, 1.0f + static_cast<float>(t));
		scalar_head(w, type, x, &want_mixed, &want_logits);
		for (int threads : {1, 2}) {
			check(!head.run(x, threads, &mixed, &logits), what + " run");
			check_values(mixed, want_mixed, what + " mixed");
			check_values(logits, want_logits, what + " logits");
		}
	}

	head.close();
}

/** @brief Checks that a pair of packages is refused for a reason. */

static void check_refused(const Fixture &fixture, const char *embedding, const char *reason,
			  const char *what)
{
	OutputHead head = {};
	int rc;

	write_packages(fixture);
	rc = OutputHead::create(&head, head_path().c_str(), embedding);
	check(rc == -1 && sp_err_is(&ValueError) && strstr(sp_err_format(), reason), what);
	sp_err_clear();
	head.close();
}

static void test_refusals(void)
{
	const std::string client = client_path();
	const char *const path = client.c_str();
	const floats x = pattern(HS, 20, 1.0f);
	OutputHead head = {};
	floats bad, logits = {1.0f};

	check_refused({.tied = true}, NULL, "is tied", "create accepts a tied head alone");
	check_refused({}, path, "not tied", "create accepts an unused client package");
	check_refused({.tied = true, .foreign = true}, path, "another model",
		      "create accepts a foreign embedding");
	check_refused({.type = GGML_TYPE_F16}, NULL, "shape/type mismatch", "create accepts F16");
	check_refused({.down_input = R}, NULL, "shape/type mismatch", "create accepts a transposed weight");
	check_refused({.vocabulary = V + 1}, NULL, "shape/type mismatch",
		      "create accepts another vocabulary");
	check_refused({.version = 2}, NULL, "snr.head_package.version", "create accepts version 2");
	check_refused({.omit = "output_hc_up.weight"}, NULL, "number of tensors",
		      "create accepts a missing weight");
	check_refused({.extra = "output.scale"}, NULL, "number of tensors",
		      "create accepts an extra tensor");
	check_refused({.omit = "output_hc_up.weight", .extra = "output.scale"}, NULL,
		      "missing head weight", "create accepts a replaced weight");

	write_packages({});
	if (OutputHead::create(&head, head_path().c_str(), NULL) < 0) {
		check(false, "create for the refused inputs");
		head.close();
		return;
	}

	bad.assign(x.begin(), x.end() - 1);
	check(head.run(bad, 1, NULL, &logits) == -1 && sp_err_is(&ValueError), "run accepts a short row");
	sp_err_clear();
	bad = x;
	bad[1] = NAN;
	check(head.run(bad, 1, NULL, &logits) == -1 && sp_err_is(&ValueError), "run accepts a NaN");
	sp_err_clear();
	check(head.run(x, 0, NULL, &logits) == -1 && sp_err_is(&ValueError), "run accepts 0 threads");
	sp_err_clear();
	check(logits.size() == 1, "a refused run changes its output");

	head.close();
}

/** @brief Checks the settings of the projection, without any device. */

static void test_placement(void)
{
	static const char *const refused[][3] = {
		{"gpu", NULL, NULL}, {NULL, "0", NULL}, {NULL, NULL, "1"}, {"cpu", "0", NULL},
		{"cuda", "64", NULL}, {"cuda", "-1", NULL}, {"cuda", NULL, "0"},
	};
	snr::head::Placement placement;

	check(!placement.parse(NULL, NULL, NULL) && !placement.cuda, "the default is not the CPU");
	check(!placement.parse("cpu", NULL, NULL) && !placement.cuda, "parse cpu");
	check(!placement.parse("cuda", "3", "700") && placement.cuda && placement.device == 3 &&
	      placement.memory_limit == 700, "parse cuda");

	for (const auto &values : refused) {
		snr::head::Placement other;

		check(other.parse(values[0], values[1], values[2]) == -1 && sp_err_is(&ValueError),
		      "parse accepts a wrong setting");
		sp_err_clear();
	}
}

/** @brief Checks that a device that cannot be used is an error, not a reason to use the CPU. */

static void test_device_refused(const snr::head::Placement &placement, const sp_exc_type *type,
				const char *what)
{
	OutputHead head = {};

	write_packages({});
	check(!OutputHead::create(&head, head_path().c_str(), NULL), "create for a refused device");
	check(head.place(placement) == -1 && sp_err_is(type), what);
	sp_err_clear();
	head.close();
}

/**
 * @brief Compares the projection of a device with the product of the same mean stream.
 *
 * The device rounds the input of BF16 and Q8_0 products in its own way. The bound is a little more
 * than half a step of Q8_0 on each value, which is larger than the rounding of BF16.
 */

static void test_device(ggml_type type, bool tied, unsigned device)
{
	const std::string what = std::string("cuda ") + ggml_type_name(type) + (tied ? " tied" : " untied");
	const Weights w = write_packages({.type = type, .tied = tied});
	const std::string client = client_path();
	const char *const embedding = tied ? client.c_str() : NULL;
	OutputHead cpu = {}, cuda = {};
	floats x, mixed, cpu_mixed, logits, cpu_logits;
	doubles want;
	double largest, weights, bound;
	size_t t, i, h;

	if (OutputHead::create(&cpu, head_path().c_str(), embedding) < 0 ||
	    OutputHead::create(&cuda, head_path().c_str(), embedding) < 0 ||
	    cuda.place({.cuda = true, .device = device}) < 0) {
		check(false, what + " create");
		cpu.close();
		cuda.close();
		return;
	}
	check(cuda.device_bytes() > 0 && !cpu.device_bytes(), what + " place");

	/* The backend records a graph that it sees again: the later rows use the recorded one. */

	for (t = 0; t < 3 * T; t++) {
		x = pattern(HS, 20 + t, 1.0f + static_cast<float>(t % T));
		check(!cpu.run(x, 2, &cpu_mixed, &cpu_logits), what + " CPU run");
		check(!cuda.run(x, 2, &mixed, &logits), what + " run");
		check(mixed == cpu_mixed, what + ": the mean stream is not that of the CPU");
		if (mixed.size() != H || logits.size() != V) {
			check(false, what + ": wrong size");
			break;
		}

		want = product(w.projection, doubles(mixed.begin(), mixed.end()));
		largest = 0;
		for (float value : mixed)
			largest = std::max(largest, std::fabs(static_cast<double>(value)));
		for (i = 0; i < V; i++) {
			weights = 0;
			for (h = 0; h < H; h++)
				weights += std::fabs(static_cast<double>(w.projection[i * H + h]));
			bound = 2e-5 * (1.0 + std::fabs(want[i]));
			if (type != GGML_TYPE_F32)
				bound += weights * largest / 250.0;
			if (!(std::fabs(logits[i] - want[i]) <= bound)) {
				fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g within %.3g\n", what.c_str(),
					i, static_cast<double>(logits[i]), want[i], bound);
				check(false, what + " logits");
			}
		}
	}

	x[0] = NAN;
	cpu_logits = logits;
	check(cuda.run(x, 2, &mixed, &logits) == -1 && sp_err_is(&ValueError), what + " accepts a NaN");
	sp_err_clear();
	check(logits == cpu_logits, what + ": a refused run changes its output");

	cpu.close();
	cuda.close();
}

static std::string read_file(const std::string &path)
{
	std::ifstream file(path, std::ios::binary);

	return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

/** @brief Runs the program on an input. @return Its exit status, or -1. */

static int run_program(const std::string &program, const std::string &options,
		       const std::string &input, const std::string &output)
{
	const std::string command = "'" + program + "' --head-package '" + head_path() + "' " + options +
				    " --input-f32 '" + input + "' --output-f32 '" + output +
				    "' > /dev/null 2>&1";
	const int status = system(command.c_str());

	return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

/** @brief Checks the file program: values, private output, and what it refuses. */

static void test_program(const std::string &program)
{
	const std::string directory = root + "/out";
	const std::string input = root + "/streams.f32";
	const std::string output = directory + "/logits.f32";
	const std::string client = "--client-package '" + client_path() + "'";
	OutputHead head = {};
	floats rows, x, logits;
	std::string want;
	struct stat st;
	std::error_code error;
	size_t t;

	write_packages({.type = GGML_TYPE_Q8_0, .tied = true});
	if (OutputHead::create(&head, head_path().c_str(), client_path().c_str()) < 0) {
		check(false, "create for the program");
		head.close();
		return;
	}
	for (t = 0; t < T; t++) {
		x = pattern(HS, 20 + t, 1.0f);
		rows.insert(rows.end(), x.begin(), x.end());
		check(!head.run(x, 2, NULL, &logits), "run for the program");
		want.append(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
	}
	head.close();

	std::filesystem::create_directory(directory, error);
	std::ofstream(input, std::ios::binary)
		.write(reinterpret_cast<const char *>(rows.data()),
		       static_cast<std::streamsize>(rows.size() * sizeof(float)));

	check(run_program(program, "", input, output) == 1, "the program accepts a tied head alone");
	check(std::filesystem::is_empty(directory, error), "a refused run leaves a file");
	check(!run_program(program, client, input, output), "program status");
	check(!stat(output.c_str(), &st) && (st.st_mode & 0777) == 0600, "the output is not private");
	check(want.size() == T * V * sizeof(float) && read_file(output) == want, "program output");
	check(run_program(program, client, input, output) == 1, "the program overwrites a file");
	check(read_file(output) == want, "an existing output changed");
	std::filesystem::remove(output, error);

	check(!run_program(program, client + " --backend cpu", input, output), "program status with cpu");
	check(read_file(output) == want, "an explicit cpu backend changes the output");
	std::filesystem::remove(output, error);
	check(run_program(program, client + " --device 0", input, output) == 1,
	      "the program accepts a device for the CPU");
	check(run_program(program, client + " --backend cuda --device 63", input, output) == 1,
	      "the program accepts a missing device");
	check(std::filesystem::is_empty(directory, error), "a refused backend leaves a file");

	std::filesystem::resize_file(input, rows.size() * sizeof(float) - 4, error);
	check(run_program(program, client, input, output) == 1, "the program accepts an incomplete row");

	/* The bad row is the last one: the first ones are already computed. */

	rows.back() = NAN;
	std::ofstream(input, std::ios::binary)
		.write(reinterpret_cast<const char *>(rows.data()),
		       static_cast<std::streamsize>(rows.size() * sizeof(float)));
	check(run_program(program, client, input, output) == 1, "the program accepts a NaN");
	check(std::filesystem::is_empty(directory, error), "a failed run leaves a file");
}

/** @brief Tells whether the device exists, for a build with CUDA support. */

static bool device_exists(unsigned device)
{
	OutputHead head = {};
	bool missing = false;

	write_packages({});
	if (OutputHead::create(&head, head_path().c_str(), NULL) < 0)
		check(false, "create for the search of a device");
	else if (head.place({.cuda = true, .device = device}) < 0)
		missing = strstr(sp_err_format(), "no CUDA device") != NULL;
	sp_err_clear();
	head.close();

	return !missing;
}

/** @brief Runs the program on a device. Its values are those of test_device(). */

static void test_device_program(const std::string &program, unsigned device)
{
	const std::string input = root + "/device-streams.f32";
	const std::string output = root + "/device-logits.f32";
	const floats x = pattern(HS, 20, 1.0f);
	std::error_code error;

	write_packages({.type = GGML_TYPE_Q8_0});
	std::ofstream(input, std::ios::binary)
		.write(reinterpret_cast<const char *>(x.data()),
		       static_cast<std::streamsize>(x.size() * sizeof(float)));
	check(!run_program(program, "--backend cuda --device " + std::to_string(device), input, output),
	      "program status on a device");
	check(read_file(output).size() == V * sizeof(float), "program output on a device");
	std::filesystem::remove(output, error);
}

/** @brief Runs the checks that need a device. @return false if there is none. */

static bool test_cuda(const std::string &program, unsigned device)
{
	if (!device_exists(device))
		return false;

	for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
		test_device(type, false, device);
		test_device(type, true, device);
	}
	test_device_refused({.cuda = true, .device = device, .memory_limit = 1}, &MemoryError,
			    "place ignores the memory limit");
	test_device_program(program, device);

	return true;
}

SP_PROGRAM int main(int argc, char **argv)
{
	char directory[] = "/tmp/snr-head-test-XXXXXX";
	std::error_code error;
	snr::head::Placement placement;
	bool skipped = false;

	sp_init();
	if ((argc != 2 && argc != 4) || (argc == 4 && (strcmp(argv[2], "--cuda") ||
						       placement.parse("cuda", argv[3], NULL) < 0))) {
		fprintf(stderr, "usage: snr-head-test SNR_HEAD_VERIFY [--cuda DEVICE]\n");
		return 1;
	}
	if (!mkdtemp(directory)) {
		perror("mkdtemp");
		return 1;
	}
	root = directory;

	if (placement.cuda) {
		skipped = !test_cuda(argv[1], placement.device);
	} else {
		for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
			test_values(type, false);
			test_values(type, true);
		}
		test_refusals();
		test_placement();
		test_device_refused({.cuda = true, .device = snr::head::max_device}, &RuntimeError,
				    "place accepts a missing device");
		test_program(argv[1]);
	}

	std::filesystem::remove_all(root, error);
	fprintf(stderr, "SNR head: %d failure(s)%s\n", failures,
		skipped ? ", SKIPPED: no such CUDA device" : "");
	if (failures)
		return 1;

	return skipped ? skip_status : 0;
}
